
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "hierarchical"


def ioa(element, question):
    x1 = max(element[0], question[0])
    y1 = max(element[1], question[1])
    x2 = min(element[2], question[2])
    y2 = min(element[3], question[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)
    area = (element[2]-element[0]) * (element[3]-element[1])

    return intersection / max(area, 1e-8)


with (DATA / "manifest.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

report = {}

for split in ("train", "valid"):
    values = []
    violations = []
    external = 0
    excluded = 0
    unresolved = 0

    for row in rows:
        if row["split"] != split:
            continue

        annotation = json.loads(
            (DATA / row["annotation"]).read_text(
                encoding="utf-8-sig"
            )
        )

        questions = {
            q["instance_id"]: q["bbox_xyxy"]
            for q in annotation["questions"]
        }

        for e in annotation["elements"]:
            if e["class"] == "instruction":
                excluded += 1
                continue

            parent = e["parent_id"]

            if parent is None:
                if e["parent_status"] == "external":
                    external += 1
                else:
                    unresolved += 1
                continue

            if parent not in questions:
                unresolved += 1
                continue

            score = ioa(
                e["bbox_xyxy"], questions[parent]
            )
            values.append(score)

            if score < 0.99:
                violations.append({
                    "page_id": row["page_id"],
                    "object_id": e["object_id"],
                    "class": e["class"],
                    "parent_id": parent,
                    "IoA": round(score, 5)
                })

    report[split] = {
        "assigned_elements": len(values),
        "external_elements": external,
        "excluded_instruction": excluded,
        "unresolved_parents": unresolved,
        "mean_IoA": sum(values) / max(len(values), 1),
        "violations_below_099": len(violations),
        "violation_details": violations
    }

print(json.dumps(report, indent=2, ensure_ascii=False))
