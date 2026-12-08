"""Fine-tune Faster R-CNN on BDD100K in Victoria's YOLO11s configuration.

Matched to the "YOLO11s Training Configuration" tab of the team notes doc:
full 70k train split, 10 classes, COCO-pretrained start, input long side 640,
batch 16, lr0 0.01, weight decay 0.0005, seed 42, deterministic cuDNN, AMP,
8 workers, early-stopping patience 10, a checkpoint every epoch, full 10k val
scored each epoch with the same metric code as Ultralytics.

Differences that cannot be matched, stated in the README:
- epochs (Faster R-CNN is about 10x slower per image; budget set by --epochs)
- optimizer: SGD with momentum 0.937 (MuSGD is Ultralytics-only)
- augmentation: horizontal flip only (mosaic and HSV are YOLO-pipeline features)
- warmup: 1,000 iterations instead of 3 epochs

Writes to --run: results.csv (her column style), args.json, weights/last.pt,
weights/best.pt, weights/epoch{N}.pt.

    python train.py --data data/ --images /scratch/.../images/100k --run runs/frcnn
    python train.py ... --resume                    # continue from weights/last.pt
    python train.py ... --limit-train 2000 --epochs 1 --val-limit 500   # smoke test
"""

from __future__ import annotations

import argparse
import csv
import functools
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import (BDDDetection, build_model, collate, fitness, image_stats,
                    load_annotations, predict, seed_everything, summarize)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder from prepare_bdd100k.py")
    ap.add_argument("--images", required=True, help="folder holding train/ and val/ images")
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16, help="effective batch (images per optimizer step)")
    ap.add_argument("--accum", type=int, default=1,
                    help="split each batch into this many forward/backward passes (for 16 GB GPUs)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--lrf", type=float, default=0.01, help="final lr = lr0 * lrf (Ultralytics default)")
    ap.add_argument("--momentum", type=float, default=0.937)
    ap.add_argument("--weight-decay", type=float, default=0.0005)
    ap.add_argument("--warmup-iters", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-weights", default="",
                    help="start from these model weights (comma-separated: the best by val fitness) (e.g. an earlier run's best.pt) with a fresh "
                         "optimizer and lr schedule; ignored once this run has its own last.pt")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--train-split", default="train", help="'val' only for local smoke tests")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--fit-hours", type=float, default=0,
                    help="after epoch 1, lower --epochs so the whole run fits in this many hours "
                         "(one 8 h job, no re-queueing); the lr schedule follows the new count")
    ap.add_argument("--save-every", type=int, default=10,
                    help="keep weights/epoch{N}.pt only every N epochs and the final one (scratch file quota)")
    ap.add_argument("--max-hours", type=float, default=0,
                    help="stop cleanly after an epoch if the next one would not finish in time "
                         "(Great Lakes course jobs are capped at 8 h; the next chained job resumes)")
    return ap.parse_args()


def _worker_init(seed, worker_id):
    np.random.seed(seed + worker_id)


def loader(ds, batch, workers, shuffle, seed):
    # Training order comes from a sampler keyed on (seed, epoch) via set_epoch(), so a
    # resumed job sees exactly the order an uninterrupted run would have seen.
    sampler = (torch.utils.data.DistributedSampler(ds, num_replicas=1, rank=0, shuffle=True,
                                                   seed=seed, drop_last=False) if shuffle else None)
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, sampler=sampler, shuffle=False, num_workers=workers, collate_fn=collate,
        pin_memory=True, persistent_workers=workers > 0, generator=g,
        worker_init_fn=functools.partial(_worker_init, seed))


@torch.no_grad()
def validate(model, dl, records_by_name, device, amp):
    model.eval()
    stats = []
    for images, _, metas in dl:
        for p in predict(model, images, metas, device, amp):
            r = records_by_name[p["name"]]
            stats.append(image_stats(r["boxes"], r["classes"], p["boxes"], p["scores"], p["classes"]))
    return summarize(stats)


def atomic_save(obj, path):
    """Write to a temp file, then rename: a kill mid-save never leaves a corrupt checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# Settings that define the training schedule; a resumed job must match the checkpoint exactly.
SCHEDULE_KEYS = ["epochs", "lr0", "lrf", "batch", "accum", "seed", "patience", "warmup_iters",
                 "momentum", "weight_decay", "imgsz", "limit_train", "train_split"]


def main():
    a = parse()
    seed_everything(a.seed)
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = not a.no_amp and device.type == "cuda"
    run = Path(a.run)
    (run / "weights").mkdir(parents=True, exist_ok=True)

    train_recs = load_annotations(Path(a.data) / f"annotations_{a.train_split}.json")
    val_recs = load_annotations(Path(a.data) / "annotations_val.json")
    if a.limit_train:
        train_recs = train_recs[: a.limit_train]
    if a.val_limit:
        val_recs = val_recs[: a.val_limit]
    by_name = {r["name"]: r for r in val_recs}
    images = Path(a.images)
    micro = a.batch // a.accum
    train_dl = loader(BDDDetection(train_recs, images / a.train_split, a.imgsz, train=True),
                      micro, a.workers, True, a.seed)
    val_dl = loader(BDDDetection(val_recs, images / "val", a.imgsz), a.batch, a.workers, False, a.seed)
    print(f"train {len(train_recs)} images, val {len(val_recs)} images, device {device}, amp {amp}")

    model = build_model(pretrained=True, size=a.imgsz).to(device)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": a.weight_decay},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=a.lr0, momentum=a.momentum, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    lf = lambda e: max(1 - e / a.epochs, 0) * (1.0 - a.lrf) + a.lrf  # Ultralytics linear schedule

    start, best, best_epoch, elapsed = 0, -1.0, -1, 0.0
    if a.resume and (run / "weights/last.pt").exists():
        ck = torch.load(run / "weights/last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best, best_epoch, elapsed = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["elapsed"]
        bad = {k: (ck["args"].get(k), getattr(a, k)) for k in SCHEDULE_KEYS
               if k in ck["args"] and ck["args"][k] != getattr(a, k)}
        if bad:
            print("refusing to resume: this job's settings differ from the checkpoint "
                  "(checkpoint, this job): " + ", ".join(f"{k}={v}" for k, v in bad.items()))
            sys.exit(2)
        print(f"resumed at epoch {start + 1}/{a.epochs}, best fitness {best:.4f} (epoch {best_epoch + 1}), "
              f"schedule check passed")
    elif a.init_weights:   # comma-separated: start from the candidate with the best val fitness
        cands = [(p, torch.load(p, map_location="cpu", weights_only=False))
                 for p in a.init_weights.split(",") if Path(p).exists()]
        pick, ck0 = max(cands, key=lambda c: fitness(c[1]["metrics"]))
        for p, c in cands:
            print(f"init candidate {p}: fitness {fitness(c['metrics']):.4f}")
        model.load_state_dict(ck0["model"])
        print(f"initialized from {pick}; fresh optimizer and schedule")
    # per-job RNG stream continues from where the run is, not from job 1's draws
    seed_everything(a.seed + start)
    (run / "args.json").write_text(json.dumps(vars(a), indent=2))

    results_csv = run / "results.csv"
    fields = ["epoch", "time", "train/loss_classifier", "train/loss_box_reg",
              "train/loss_objectness", "train/loss_rpn_box_reg",
              "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
              "metrics/mAP50-95(B)", "lr/pg0"]
    if not results_csv.exists():
        with open(results_csv, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    nb = len(train_dl) // a.accum   # optimizer steps per epoch
    job_start, epoch_secs = time.time(), []
    for epoch in itertools.count(start):   # a.epochs can shrink after epoch 1 (--fit-hours)
        if epoch >= a.epochs:
            break
        if a.max_hours and epoch_secs:
            left = a.max_hours * 3600 - (time.time() - job_start)
            if left < 1.1 * max(epoch_secs):
                print(f"stopping before epoch {epoch + 1}: {left / 3600:.2f} h left in this job, "
                      f"an epoch takes {max(epoch_secs) / 3600:.2f} h; resubmit to resume")
                (run / "CONTINUE").write_text(str(epoch))
                return
        e0 = time.time()
        train_dl.sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        sums, n = {}, 0
        opt.zero_grad(set_to_none=True)
        for k, (imgs, targets, _) in enumerate(train_dl):
            i = k // a.accum
            if i >= nb:
                break
            it = epoch * nb + i
            lr = a.lr0 * lf(epoch)
            if it < a.warmup_iters:
                lr *= (it + 1) / a.warmup_iters
            for g in opt.param_groups:
                g["lr"] = lr

            imgs = [im.to(device, non_blocking=True).float().div_(255) for im in imgs]
            targets = [{kk: v.to(device, non_blocking=True) for kk, v in t.items()} for t in targets]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                losses = model(imgs, targets)
            loss = sum(losses.values())
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at epoch {epoch + 1} iter {i}: {losses}")
            scaler.scale(loss / a.accum).backward()
            for kk, v in losses.items():
                sums[kk] = sums.get(kk, 0.0) + v.item() / a.accum
            if (k + 1) % a.accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            n += 1
            if i % a.log_every == 0:
                rate = (i + 1) * a.batch / (time.time() - t0)
                eta = (nb - i - 1) * a.batch / max(rate, 1e-9) / 60
                print(f"epoch {epoch + 1}/{a.epochs} iter {i}/{nb} loss {loss.item():.3f} "
                      f"lr {lr:.5f} {rate:.1f} img/s, epoch eta {eta:.0f} min", flush=True)

        train_s = time.time() - t0
        m = validate(model, val_dl, by_name, device, amp)
        elapsed += time.time() - t0
        f = fitness(m)
        print(f"epoch {epoch + 1}: train {train_s / 60:.1f} min, val P {m['precision']:.3f} "
              f"R {m['recall']:.3f} mAP50 {m['mAP50']:.4f} mAP50-95 {m['mAP50-95']:.4f}", flush=True)
        if f > best:
            best, best_epoch = f, epoch
        ck = {"model": model.state_dict(), "optimizer": opt.state_dict(),
              "scaler": scaler.state_dict(), "epoch": epoch, "best": best,
              "best_epoch": best_epoch, "elapsed": elapsed, "metrics": m, "args": vars(a)}
        if best_epoch == epoch:
            atomic_save({"model": model.state_dict(), "epoch": epoch, "metrics": m}, run / "weights/best.pt")
        if (epoch + 1) % a.save_every == 0 or epoch + 1 == a.epochs:
            atomic_save({"model": model.state_dict(), "epoch": epoch, "metrics": m},
                        run / f"weights/epoch{epoch + 1}.pt")
        atomic_save(ck, run / "weights/last.pt")   # last.pt last: it is the resume point
        with open(results_csv, "a", newline="") as fh:
            csv.writer(fh).writerow([
                epoch + 1, round(elapsed, 2),
                *(round(sums.get(k, 0.0) / max(n, 1), 5) for k in
                  ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]),
                round(m["precision"], 5), round(m["recall"], 5),
                round(m["mAP50"], 5), round(m["mAP50-95"], 5), round(lr, 6)])

        epoch_secs.append(time.time() - e0)
        if a.fit_hours and epoch == 0:
            fit = max(1, int((a.fit_hours * 3600 - (time.time() - job_start)) // epoch_secs[0]) + 1)
            if fit < a.epochs:
                print(f"epoch took {epoch_secs[0] / 60:.1f} min; setting epochs {a.epochs} -> {fit} to fit {a.fit_hours} h")
                a.epochs = fit
                ck["args"] = vars(a)
                atomic_save(ck, run / "weights/last.pt")
                (run / "args.json").write_text(json.dumps(vars(a), indent=2))
        if epoch - best_epoch >= a.patience:
            print(f"early stop: no improvement for {a.patience} epochs")
            break

    (run / "CONTINUE").unlink(missing_ok=True)
    (run / "DONE").write_text(str(best_epoch + 1))
    print(f"done; best epoch {best_epoch + 1}, fitness {best:.4f}")


if __name__ == "__main__":
    main()
