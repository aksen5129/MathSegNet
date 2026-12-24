
from pathlib import Path
from collections import Counter
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "annotations"

for dataset_name in ["baseline", "content"]:

    dataset = DATA_ROOT / dataset_name

    print("\n" + "=" * 50)
    print("DATASET:", dataset_name)
    print("=" * 50)

    yaml_path = dataset / "data.yaml"

    if yaml_path.exists():
        with open(yaml_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        print("Classes:", config.get("names"))
        print("Class count:", config.get("nc"))

    for split in ["train", "valid", "test"]:

        split_path = dataset / split

        if not split_path.exists():
            continue

        images = [
            p for p in (split_path / "images").glob("*")
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
        ]

        labels = list((split_path / "labels").glob("*.txt"))

        class_counts = Counter()
        label_formats = Counter()

        for label in labels:
            for line in label.read_text(encoding="utf-8").splitlines():

                values = line.split()

                if not values:
                    continue

                class_counts[int(values[0])] += 1

                if len(values) == 5:
                    label_formats["Detection BBox"] += 1
                elif len(values) >= 7 and len(values) % 2 == 1:
                    label_formats["Segmentation Polygon"] += 1
                else:
                    label_formats["Other"] += 1

        print(f"\n[{split.upper()}]")
        print("Images:", len(images))
        print("Label files:", len(labels))
        print("Class distribution:", dict(class_counts))
        print("Label format:", dict(label_formats))
