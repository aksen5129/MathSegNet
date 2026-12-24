"""STEP 8: export MathSegNet STEP 6 page annotations to YOLO detection format."""
import argparse
import csv
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw

ELEMENT_CLASSES = [
    "equation", "geometry", "graph", "instruction",
    "question_choice", "question_number", "table", "text",
]
CLASSES = ["question_region"] + ELEMENT_CLASSES
SPLITS = {"train": "train", "valid": "val", "test": "test"}
COLORS = ["#dc2486", "#0071bc", "#16a34a", "#ea580c", "#7c3aed",
          "#0891b2", "#b45309", "#dc2626", "#334155"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def safe_child(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path outside dataset: {relative}")
    return path


def normalize(box, w, h, page_id):
    x1, y1, x2, y2 = map(float, box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError(f"Nonfinite box: {page_id} {box}")
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Invalid box: {page_id} {box}, image={(w,h)}")
    return ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)


def preview(image, objects, path):
    canvas = image.copy()
    canvas.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    sx, sy = canvas.width / image.width, canvas.height / image.height
    draw = ImageDraw.Draw(canvas)
    # Parent first, elements on top. Coordinates are from the original page.
    for class_id, box in objects:
        x1, y1, x2, y2 = [float(v) for v in box]
        xy = (x1*sx, y1*sy, x2*sx, y2*sy)
        color = COLORS[class_id]
        draw.rectangle(xy, outline=color, width=3 if class_id == 0 else 1)
        txt = CLASSES[class_id]
        px, py = max(0, int(xy[0])), max(0, int(xy[1])-12)
        bb = draw.textbbox((px, py), txt)
        draw.rectangle(bb, fill=color)
        draw.text((px, py), txt, fill="white")
    canvas.save(path)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root/"data/hierarchical")
    parser.add_argument("--out", type=Path, default=root/"data/baseline_single_yolo")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    src, out = args.source.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}. Choose another --out.")
    if src == out or out.is_relative_to(src):
        raise ValueError("Output must be outside the STEP 6 dataset.")

    classes = read_json(src/"classes.json")
    if classes["element"] != ELEMENT_CLASSES:
        raise ValueError(f"Unexpected source classes: {classes['element']}")
    with (src/"manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty manifest")
    seen, exams = set(), defaultdict(set)
    for row in rows:
        pid = row["page_id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", pid) or pid in (".", ".."):
            raise ValueError(f"Unsafe page id: {pid}")
        if pid.casefold() in seen:
            raise ValueError(f"Duplicate page id: {pid}")
        seen.add(pid.casefold())
        if row["split"] not in SPLITS:
            raise ValueError(f"Unknown split: {row['split']}")
        exams[row["exam_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in exams.values()):
        raise ValueError("Exam overlap between splits")
    page_counts = Counter(SPLITS[r["split"]] for r in rows)
    if not page_counts["train"] or not page_counts["val"]:
        raise ValueError("Train and validation must both contain pages")
    class_counts = {s: Counter() for s in page_counts}
    mapping_rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after the entire export succeeds.
    with tempfile.TemporaryDirectory(prefix=".step8_", dir=out.parent) as temp:
        stage = Path(temp)/"dataset"
        for split in page_counts:
            for sub in ("images", "labels"):
                (stage/sub/split).mkdir(parents=True)
            if not args.no_preview:
                (stage/"previews"/split).mkdir(parents=True)

        for row in rows:
            pid, split = row["page_id"], SPLITS[row["split"]]
            ann = read_json(safe_child(src, row["annotation"]))
            for k in ("page_id", "exam_id", "split", "image"):
                if ann[k] != row[k]:
                    raise ValueError(f"Manifest/annotation mismatch: {pid}, {k}")
            if ann["element_classes"] != ELEMENT_CLASSES:
                raise ValueError(f"Class mapping mismatch: {pid}")
            with Image.open(safe_child(src, row["image"])) as opened:
                image = opened.convert("RGB")
            w, h = image.size
            if (w, h) != (ann["width"], ann["height"]):
                raise ValueError(f"Image/annotation size mismatch: {pid}")
            qs, es = ann["questions"], ann["elements"]
            if len(qs) != int(row["questions"]) or len(es) != int(row["elements"]):
                raise ValueError(f"Manifest/count mismatch: {pid}")
            qids = {q["instance_id"] for q in qs}
            if len(qids) != len(qs) or len({e["object_id"] for e in es}) != len(es):
                raise ValueError(f"Duplicate object IDs: {pid}")
            objects = [(0, q["bbox_xyxy"]) for q in qs]
            for e in es:
                cid = e["element_class_id"]
                if not isinstance(cid, int) or not 0 <= cid < len(ELEMENT_CLASSES):
                    raise ValueError(f"Invalid class id: {pid} {cid}")
                if ELEMENT_CLASSES[cid] != e["class"]:
                    raise ValueError(f"Class name/id mismatch: {pid}")
                parent = e["parent_id"]
                if parent is None:
                    if e["parent_status"] != "external":
                        raise ValueError(f"Unresolved parent: {pid}")
                elif parent not in qids or e["parent_status"] != "assigned":
                    raise ValueError(f"Invalid parent: {pid}")
                objects.append((cid + 1, e["bbox_xyxy"]))
            # Class 0 = parent; 1..8 = original element IDs + 1.
            lines = []
            for cid, box in objects:
                vals = normalize(box, w, h, pid)
                lines.append(f"{cid} " + " ".join(f"{v:.10f}" for v in vals))
                class_counts[split][cid] += 1
            image_rel = Path("images")/split/f"{pid}.png"
            label_rel = Path("labels")/split/f"{pid}.txt"
            # Lossless RGB export; same dimensions and pixel geometry as STEP 6.
            image.save(stage/image_rel)
            (stage/label_rel).write_text("\n".join(lines)+("\n" if lines else ""), encoding="utf-8")
            if not args.no_preview:
                preview(image, objects, stage/"previews"/split/f"{pid}.png")
            mapping_rows.append({
                "page_id": pid, "exam_id": row["exam_id"], "split": split,
                "source_image": row["image"], "source_annotation": row["annotation"],
                "image": image_rel.as_posix(), "label": label_rel.as_posix(),
                "questions": len(qs), "elements": len(es),
            })

        yaml_lines = [
            "path: " + json.dumps(out.as_posix(), ensure_ascii=False),
            "train: images/train", "val: images/val",
        ]
        if page_counts["test"]:
            yaml_lines.append("test: images/test")
        yaml_lines += ["names:"] + [f"  {i}: {name}" for i, name in enumerate(CLASSES)]
        (stage/"dataset.yaml").write_text("\n".join(yaml_lines)+"\n", encoding="utf-8")
        with (stage/"page_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(mapping_rows[0]))
            writer.writeheader()
            writer.writerows(mapping_rows)

        ordered_splits = [s for s in ("train", "val", "test") if s in class_counts]
        summary = {
            "status": "PASS",
            "source": str(src), "output": str(out),
            "classes": {i: name for i, name in enumerate(CLASSES)},
            "splits": {},
            "warnings": [],
        }
        for split in ordered_splits:
            counts = class_counts[split]
            summary["splits"][split] = {
                "pages": page_counts[split],
                "questions": counts[0],
                "elements": sum(counts[i] for i in range(1, len(CLASSES))),
                "objects": sum(counts.values()),
                "exams": sorted({r["exam_id"] for r in mapping_rows if r["split"] == split}),
                "class_counts": {name: counts[i] for i, name in enumerate(CLASSES)},
            }
            for i, name in enumerate(CLASSES):
                if counts[i] == 0:
                    summary["warnings"].append(f"No {name} objects in {split}")
        if "test" not in class_counts:
            summary["warnings"].append("No independent test split; use validation for development only.")
        with (stage/"class_distribution.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["class_id", "class_name", *ordered_splits, "total"])
            for i, name in enumerate(CLASSES):
                values = [class_counts[s][i] for s in ordered_splits]
                writer.writerow([i, name, *values, sum(values)])
        (stage/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        if out.exists():
            raise FileExistsError(f"Output appeared during export: {out}")
        stage.rename(out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("SINGLE YOLO DATASET EXPORT OK")


if __name__ == "__main__":
    main()
