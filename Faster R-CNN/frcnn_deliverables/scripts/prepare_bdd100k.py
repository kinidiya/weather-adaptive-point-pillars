"""Convert the official BDD100K 2018 labels into the training/eval files.

Reads bdd100k_labels.zip (or an unzipped labels directory with 100k/train and
100k/val), keeps the 10 detection classes, clips boxes to the image and drops
zero-area boxes. That rule reproduces Victoria's YOLO label set exactly
(185,526 validation boxes), so both models are trained and scored against
the same ground truth.

Writes to --out:
  annotations_train.json, annotations_val.json   boxes per image
  metadata_val.csv                                same columns as her configs/metadata_val.csv
  subsets.json                                    image lists per condition (see below)

Subsets:
  victoria/{clear,rainy,snowy,night}   her rules in create_eval_subsets.py (overlapping:
                                       "clear" includes clear nights)
  team/{night,rainy,snowy,clear,other} disjoint, assigned in that order; clear is
                                       daytime only; undefined weather or time left out
  shared_val_1600, snow_val_400        the team's sampled lists from Dataset/subsets

    python prepare_bdd100k.py --labels /path/bdd100k_labels.zip --out data/
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

from common import CLASSES, IMG_H, IMG_W

REPO = Path(__file__).resolve().parents[3]


def iter_labels(src: Path, split: str):
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                if n.startswith(f"100k/{split}/") and n.endswith(".json"):
                    yield json.loads(z.read(n))
    else:
        for p in sorted((src / "100k" / split).glob("*.json")):
            yield json.loads(p.read_text())


def convert(d: dict):
    boxes, classes, raw = [], [], 0
    for fr in d.get("frames", []):
        for o in fr.get("objects", []):
            if o.get("category") not in CLASSES or "box2d" not in o:
                continue
            raw += 1
            b = o["box2d"]
            x1, x2 = (min(max(v, 0.0), IMG_W) for v in (b["x1"], b["x2"]))
            y1, y2 = (min(max(v, 0.0), IMG_H) for v in (b["y1"], b["y2"]))
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            boxes.append([round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)])
            classes.append(CLASSES.index(o["category"]))
    a = d.get("attributes", {})
    return {
        "name": d["name"] + ".jpg",
        "weather": a.get("weather", "undefined"),
        "scene": a.get("scene", "undefined"),
        "timeofday": a.get("timeofday", "undefined"),
        "boxes": boxes,
        "classes": classes,
    }, raw


def team_condition(r):
    if r["weather"] == "undefined" or r["timeofday"] == "undefined":
        return None
    if r["timeofday"] == "night":
        return "night"
    if r["weather"] == "rainy":
        return "rainy"
    if r["weather"] == "snowy":
        return "snowy"
    if r["weather"] == "clear" and r["timeofday"] == "daytime":
        return "clear"
    return "other"


def read_list(path: Path):
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return [row["image_id"] for row in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="bdd100k_labels.zip or its unzipped folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-root", help="if given, drop images missing from <root>/<split>/ (smoke tests only)")
    ap.add_argument("--splits", default="train,val")
    args = ap.parse_args()

    src, out = Path(args.labels), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    for split in args.splits.split(","):
        records, raw_total, kept = [], 0, Counter()
        for d in iter_labels(src, split):
            r, raw = convert(d)
            if args.image_root and not (Path(args.image_root) / split / r["name"]).exists():
                continue
            raw_total += raw
            kept.update(CLASSES[c] for c in r["classes"])
            records.append(r)
        records.sort(key=lambda r: r["name"])
        with open(out / f"annotations_{split}.json", "w") as f:
            json.dump({"classes": CLASSES, "images": records}, f)
        report[split] = {"images": len(records), "raw_boxes": raw_total,
                         "kept_boxes": sum(kept.values()), "per_class": dict(kept)}
        print(f"{split}: {len(records)} images, {sum(kept.values())} boxes kept of {raw_total}")

        if split == "val":
            with open(out / "metadata_val.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image", "split", "weather", "scene", "timeofday", "num_objects"])
                for r in records:
                    w.writerow([r["name"], "val", r["weather"], r["scene"], r["timeofday"], len(r["classes"])])

            names = {r["name"] for r in records}
            subsets = {
                "victoria/clear": [r["name"] for r in records if r["weather"] == "clear"],
                "victoria/rainy": [r["name"] for r in records if r["weather"] == "rainy"],
                "victoria/snowy": [r["name"] for r in records if r["weather"] == "snowy"],
                "victoria/night": [r["name"] for r in records if r["timeofday"] == "night"],
            }
            for cond in ["night", "rainy", "snowy", "clear", "other"]:
                subsets[f"team/{cond}"] = [r["name"] for r in records if team_condition(r) == cond]
            for key, csv_name in [("shared_val_1600", "shared_val.csv"), ("snow_val_400", "snow_val.csv")]:
                lst = read_list(REPO / "Dataset/subsets" / csv_name)
                if lst:
                    subsets[key] = [n for n in lst if n in names]
            subsets["all"] = sorted(names)
            with open(out / "subsets.json", "w") as f:
                json.dump(subsets, f)
            for k, v in subsets.items():
                print(f"  {k}: {len(v)} images")

    with open(out / "prepare_report.json", "w") as f:
        json.dump(report, f, indent=2)
    if "val" in report and not args.image_root:
        ok = report["val"]["kept_boxes"] == 185526
        print("val boxes match Victoria's 185,526:", ok)


if __name__ == "__main__":
    main()
