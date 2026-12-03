"""Evaluate the fine-tuned Faster R-CNN the way Victoria evaluated YOLO11s.

Two stages, so scoring can be rerun anywhere without a GPU:

  infer  (GPU)  runs the checkpoint on the val images at conf 0.001, max 300
                boxes, and writes raw_predictions.json.gz plus speed.json
  score  (CPU)  reads that file and writes everything below

Outputs in --out (mirrors YOLO/yolo_deliverables/condition_evaluation/):
  condition_results.csv            her exact columns, her 4 subsets, 10 classes
  team_condition_results.csv       disjoint team subsets plus the 1,600 and snow lists,
                                   for 10 classes and the 8 headline classes
  per_class_ap.csv                 mAP50-95 per class per subset
  <condition>/confusion_matrix.{csv,png}, confusion_matrix_normalized.png
  success_failure_analysis/        per_image_results.csv, condition_summary.csv,
                                   <condition>/success_k_*.jpg, failure_k_*.jpg
  speed.json                       ms per image at batch 16 (her setting) and batch 1 (team rule)
And the team-schema file results/faster_rcnn_finetuned/predictions.json
(boxes with score >= 0.25, the team's precision/recall cutoff, to keep it git-sized).

    python evaluate_conditions.py infer --data data/ --images .../images/100k --weights runs/frcnn/weights/best.pt --out ../condition_evaluation
    python evaluate_conditions.py score --data data/ --images .../images/100k --out ../condition_evaluation
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import (CLASSES, HEADLINE_IDS, NC, TEAM_NAME, BDDDetection, build_model,
                    collate, confusion_update, image_counts, image_stats,
                    load_annotations, predict, summarize)

REPO = Path(__file__).resolve().parents[3]
VICTORIA = ["clear", "rainy", "snowy", "night"]
CONF_REPORT = 0.25   # Ultralytics confusion-matrix and team precision/recall cutoff


# ------------------------------------------------------------------ infer

def infer(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    recs = load_annotations(Path(a.data) / "annotations_val.json")
    if a.limit:
        recs = recs[: a.limit]
    model = build_model(pretrained=False, size=a.imgsz).to(device)
    ck = torch.load(a.weights, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    ds = BDDDetection(recs, Path(a.images) / "val", a.imgsz)
    dl = torch.utils.data.DataLoader(ds, batch_size=16, num_workers=a.workers, collate_fn=collate)
    preds = []
    t0 = time.time()
    for images, _, metas in dl:
        for p in predict(model, images, metas, device, amp):
            preds.append({"name": p["name"],
                          "boxes": np.round(p["boxes"], 2).tolist(),
                          "scores": np.round(p["scores"], 4).tolist(),
                          "classes": p["classes"].tolist()})
    print(f"inference on {len(preds)} images in {(time.time() - t0) / 60:.1f} min")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"weights": str(a.weights), "epoch": int(ck.get("epoch", -1)) + 1,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "input_size": f"long side {a.imgsz}", "conf": 0.001, "max_det": 300}
    with gzip.open(out / "raw_predictions.json.gz", "wt") as f:
        json.dump({"meta": meta, "images": preds}, f)

    speed = {"device": meta["device"]}
    for bs in (16, 1):
        speed[f"batch{bs}_ms_per_image"] = benchmark(model, ds, bs, device, amp)
    speed["note"] = ("model forward only on preloaded images, after 20 warmup batches; "
                     "Faster R-CNN's forward includes its own resize and NMS")
    (out / "speed.json").write_text(json.dumps(speed, indent=2))
    print(speed)


@torch.no_grad()
def benchmark(model, ds, bs, device, amp, n_images=320, warmup=20):
    items = [ds[i] for i in range(min(len(ds), max(n_images, bs * 2)))]
    batches = [items[i:i + bs] for i in range(0, len(items) - bs + 1, bs)]
    batches = [[im.to(device).float().div_(255) for im, _, _ in b] for b in batches]
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for i in range(warmup):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            model(batches[i % len(batches)])
    sync()
    t0 = time.perf_counter()
    for b in batches:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            model(b)
    sync()
    return round((time.perf_counter() - t0) * 1000 / (len(batches) * bs), 3)


# ------------------------------------------------------------------ score

def score(a):
    out = Path(a.out)
    with gzip.open(out / "raw_predictions.json.gz", "rt") as f:
        raw = json.load(f)
    preds = {p["name"]: p for p in raw["images"]}
    recs = {r["name"]: r for r in load_annotations(Path(a.data) / "annotations_val.json")}
    subsets = json.loads((Path(a.data) / "subsets.json").read_text())
    speed = json.loads((out / "speed.json").read_text()) if (out / "speed.json").exists() else {}
    ms16 = speed.get("batch16_ms_per_image", float("nan"))

    stats = {}
    for name, p in preds.items():
        r = recs[name]
        stats[name] = image_stats(r["boxes"], r["classes"], p["boxes"], p["scores"], p["classes"])

    def subset_stats(key):
        return [stats[n] for n in subsets.get(key, []) if n in stats]

    # Her table: same columns, same subsets, 10 classes.
    rows, per_class = [], []
    for cond in VICTORIA:
        m = summarize(subset_stats(f"victoria/{cond}"))
        if m is None:
            continue
        rows.append({"condition": cond, "precision": m["precision"], "recall": m["recall"],
                     "mAP50": m["mAP50"], "mAP50-95": m["mAP50-95"],
                     "inference_ms_per_image": ms16,
                     "inference_fps": 1000.0 / ms16 if ms16 == ms16 and ms16 > 0 else 0.0})
        per_class.append({"subset": f"victoria/{cond}", "classes": "10", **m["per_class_ap50_95"]})
    write_csv(out / "condition_results.csv", rows)

    team_rows = []
    keys = [k for k in subsets if k.startswith("team/")] + ["shared_val_1600", "snow_val_400", "all"]
    for key in keys:
        for label, ids in (("10", None), ("8 headline", HEADLINE_IDS)):
            m = summarize(subset_stats(key), ids)
            if m is None:
                continue
            team_rows.append({"subset": key, "classes": label, "images": m["images"],
                              "instances": m["instances"], "precision": m["precision"],
                              "recall": m["recall"], "mAP50": m["mAP50"], "mAP50-95": m["mAP50-95"]})
            per_class.append({"subset": key, "classes": label, **m["per_class_ap50_95"]})
    write_csv(out / "team_condition_results.csv", team_rows)
    write_csv(out / "per_class_ap.csv", per_class, fields=["subset", "classes"] + CLASSES)

    # Confusion matrices and per-image counts at conf 0.25, as Ultralytics plots them.
    per_image, summary = [], []
    sfa = out / "success_failure_analysis"
    for cond in VICTORIA:
        names = [n for n in subsets.get(f"victoria/{cond}", []) if n in preds]
        if not names:
            continue
        mat = np.zeros((NC + 1, NC + 1), dtype=np.int64)
        tot = {}
        cond_rows = []
        for n in names:
            r, p = recs[n], preds[n]
            keep = np.asarray(p["scores"]) >= CONF_REPORT
            pb = np.asarray(p["boxes"]).reshape(-1, 4)[keep]
            pc = np.asarray(p["classes"], dtype=int)[keep]
            confusion_update(mat, r["boxes"], r["classes"], pb, pc)
            c = image_counts(r["boxes"], r["classes"], pb, pc)
            cond_rows.append({"condition": cond, "image": n, **c})
            for k, v in c.items():
                tot[k] = tot.get(k, 0) + v
        per_image += cond_rows
        summary.append({"condition": cond, "images": len(names), **tot})
        save_confusion(mat, out / cond, cond)
        if a.images:
            save_examples(cond_rows, recs, preds, Path(a.images) / "val", sfa / cond)
    write_csv(sfa / "per_image_results.csv", per_image)
    write_csv(sfa / "condition_summary.csv", summary)

    write_team_predictions(raw, preds, a.team_out)
    print(f"wrote results to {out}")
    for r in rows:
        print(f"  {r['condition']:6s} P {r['precision']:.4f} R {r['recall']:.4f} "
              f"mAP50 {r['mAP50']:.4f} mAP50-95 {r['mAP50-95']:.4f}")


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def save_confusion(mat, folder, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    names = CLASSES + ["background"]
    with open(folder / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["predicted \\ true"] + names)
        for n, row in zip(names, mat):
            w.writerow([n] + row.tolist())
    for norm in (False, True):
        m = mat.astype(float)
        if norm:
            m = m / (m.sum(0, keepdims=True) + 1e-9)
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(m, cmap="Blues")
        ax.set_xticks(range(len(names)), names, rotation=90)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        for i in range(len(names)):
            for j in range(len(names)):
                if m[i, j] > 0:
                    ax.text(j, i, f"{m[i, j]:.2f}" if norm else int(m[i, j]),
                            ha="center", va="center", fontsize=6)
        ax.set_title(f"Faster R-CNN, {title}" + (" (normalized)" if norm else ""))
        fig.tight_layout()
        fig.savefig(folder / ("confusion_matrix_normalized.png" if norm else "confusion_matrix.png"), dpi=150)
        plt.close(fig)


def save_examples(rows, recs, preds, image_dir, folder, k=5):
    """Five successes (most objects found with nothing missed or false) and five failures (most errors)."""
    from PIL import Image, ImageDraw

    def errors(r):
        return r["missed_detections"] + r["false_positives"] + r["classification_errors"]

    rich = [r for r in rows if r["ground_truth_objects"] >= 3]
    success = sorted([r for r in rich if errors(r) == 0], key=lambda r: -r["true_positives"])[:k]
    if len(success) < k:
        rest = sorted(rich, key=lambda r: (errors(r) / r["ground_truth_objects"], -r["true_positives"]))
        success += [r for r in rest if r not in success][: k - len(success)]
    failure = sorted(rows, key=lambda r: -errors(r))[:k]

    folder.mkdir(parents=True, exist_ok=True)
    for tag, picks in (("success", success), ("failure", failure)):
        for i, r in enumerate(picks, 1):
            path = image_dir / r["image"]
            if not path.exists():
                continue
            img = Image.open(path).convert("RGB")
            d = ImageDraw.Draw(img)
            g = recs[r["image"]]
            for b in g["boxes"]:
                d.rectangle(b, outline=(0, 200, 0), width=2)
            p = preds[r["image"]]
            for b, s, c in zip(p["boxes"], p["scores"], p["classes"]):
                if s >= CONF_REPORT:
                    d.rectangle(b, outline=(230, 30, 30), width=2)
                    d.text((b[0] + 2, b[1] + 1), f"{CLASSES[c]} {s:.2f}", fill=(230, 30, 30))
            img.save(folder / f"{tag}_{i}_{r['image']}", quality=90)


def write_team_predictions(raw, preds, team_out=None):
    meta = raw["meta"]
    images = []
    for name, p in preds.items():
        dets = [{"category": TEAM_NAME.get(CLASSES[c], CLASSES[c]), "bbox": b, "score": s}
                for b, s, c in zip(p["boxes"], p["scores"], p["classes"]) if s >= CONF_REPORT]
        images.append({"image_id": name, "predictions": dets})
    doc = {"model": "faster_rcnn_finetuned",
           "weights": f"torchvision Faster R-CNN R50-FPN v2, COCO start, fine-tuned on BDD100K train (epoch {meta['epoch']})",
           "input_size": meta["input_size"], "device": meta["device"],
           "score_threshold": CONF_REPORT,
           "note": "all 10 BDD classes; rider and traffic sign are outside the headline 8",
           "images": images}
    path = Path(team_out) if team_out else REPO / "results/faster_rcnn_finetuned/predictions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["infer", "score", "all"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--images", help="folder holding val/; needed for infer and example images")
    ap.add_argument("--weights")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--team-out", help="where to write the team-schema predictions.json")
    a = ap.parse_args()
    if a.stage in ("infer", "all"):
        infer(a)
    if a.stage in ("score", "all"):
        score(a)


if __name__ == "__main__":
    main()
