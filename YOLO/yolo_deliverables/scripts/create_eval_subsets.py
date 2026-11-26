import csv
from pathlib import Path

root = Path.cwd()
metadata = root / "metadata_val.csv"

groups = {
    "clear": lambda r: r["weather"] == "clear",
    "rainy": lambda r: r["weather"] == "rainy",
    "snowy": lambda r: r["weather"] == "snowy",
    "night": lambda r: r["timeofday"] == "night",
}

with open(metadata, newline="") as f:
    rows = list(csv.DictReader(f))

for group, condition in groups.items():
    selected = [r for r in rows if condition(r)]

    image_dir = root / "eval_subsets" / group / "images" / "val"
    label_dir = root / "eval_subsets" / group / "labels" / "val"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    missing_images = []
    missing_labels = []

    for row in selected:
        name = row["image"]
        image = root / "images" / "val" / name
        label = root / "labels" / "val" / (Path(name).stem + ".txt")

        if not image.exists():
            missing_images.append(name)
            continue

        if not label.exists():
            missing_labels.append(name)
            continue

        (image_dir / name).symlink_to(image)
        (label_dir / label.name).symlink_to(label)

    print(f"\n{group.upper()}")
    print("Metadata images:", len(selected))
    print("Linked images:", len(list(image_dir.iterdir())))
    print("Linked labels:", len(list(label_dir.iterdir())))
    print("Missing images:", len(missing_images))
    print("Missing labels:", len(missing_labels))

    if missing_images or missing_labels:
        print("WARNING: Check missing files!")
