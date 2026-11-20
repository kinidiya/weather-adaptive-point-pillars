"""Build the shared validation list from the BDD100K val labels.

Writes Dataset/subsets/shared_val.csv: 400 images per condition, seed 535.
An image is assigned to the first matching condition in configs/shared.yaml.

shared_val.csv is the list RT-DETR already scored. Do not regenerate it.
"""

import csv
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LABELS = REPO / "Dataset/raw/labels_2018/100k/val"
OUT = REPO / "Dataset/subsets/shared_val.csv"
ALL = REPO / "Dataset/subsets/all_val.csv"
SEED = 535
PER_CONDITION = 400
ORDER = ("nighttime", "rainy", "clear", "other")


def condition_of(attributes: dict) -> str | None:
    weather = attributes.get("weather")
    timeofday = attributes.get("timeofday")
    if timeofday == "night":
        return "nighttime"
    if weather == "rainy":
        return "rainy"
    if weather == "clear" and timeofday == "daytime":
        return "clear"
    if weather and weather != "undefined" and timeofday and timeofday != "undefined":
        return "other"
    return None


def main() -> None:
    pools: dict[str, list[dict]] = {name: [] for name in ORDER}
    skipped = 0
    for path in LABELS.glob("*.json"):
        attributes = json.loads(path.read_text()).get("attributes", {})
        condition = condition_of(attributes)
        if condition is None:
            skipped += 1
            continue
        pools[condition].append(
            {
                "image_id": path.stem + ".jpg",
                "condition": condition,
                "weather": attributes.get("weather", ""),
                "timeofday": attributes.get("timeofday", ""),
            }
        )

    all_rows = []
    for name in ORDER:
        pool = sorted(pools[name], key=lambda row: row["image_id"])
        all_rows.extend(pool)
    ALL.parent.mkdir(parents=True, exist_ok=True)
    with ALL.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "condition", "weather", "timeofday"])
        writer.writeheader()
        writer.writerows(all_rows)

    rng = random.Random(SEED)
    chosen = []
    for name in ORDER:
        pool = pools[name]
        if len(pool) < PER_CONDITION:
            raise SystemExit(f"{name} has {len(pool)} images, need {PER_CONDITION}")
        picked = rng.sample(pool, PER_CONDITION)
        picked.sort(key=lambda row: row["image_id"])
        chosen.extend(picked)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "condition", "weather", "timeofday"])
        writer.writeheader()
        writer.writerows(chosen)

    print(f"Wrote {len(chosen)} rows to {OUT.relative_to(REPO)}")
    print("available", {name: len(pools[name]) for name in ORDER}, "skipped", skipped)


if __name__ == "__main__":
    main()
