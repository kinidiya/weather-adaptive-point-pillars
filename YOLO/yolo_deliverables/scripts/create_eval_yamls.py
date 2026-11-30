from pathlib import Path
import yaml

root = Path.cwd()

names = {
    0: "person",
    1: "rider",
    2: "car",
    3: "truck",
    4: "bus",
    5: "train",
    6: "motor",
    7: "bike",
    8: "traffic light",
    9: "traffic sign",
}

for group in ["clear", "rainy", "snowy", "night"]:
    data = {
        "path": str(root / "eval_subsets" / group),
        "val": "images/val",
        "names": names,
    }

    output = root / "eval_subsets" / group / "dataset.yaml"

    with open(output, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print(f"Created: {output}")
