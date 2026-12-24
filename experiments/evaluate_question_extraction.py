"""MathSegNet STEP 10-6 / 11. Offline evaluation of saved predictions.
Defaults to the final B, C and D runs. Use --runs for other ablations.
Run from MathSegNet: python experiments/evaluate_question_extraction.py
Optional: --runs results/step9_training/... results/step10_training/...
No image data, CUDA, checkpoints or training needed. Source files are read-only.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'instruction', 'table'}
DEFAULT_RUNS = (
    ("step9_training/single_head_control_v1", "single", 0.0),  # B
    ("step9_training/dual_head_v1", "dual", 0.0),              # C
    ("step10_training/hierarchy_w05_01", "dual", 0.5),        # D
)
LINK_IOA = 0.50
FOREIGN_IOA = 0.50


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])


def overlap(a, b, *, ioa=False):
    x, y, X, Y = a
    l, t, r, z = b
    inter = area((max(l,x), max(t,y), min(r,X), min(z,Y)))
    return inter / max(1e-10, area(a) if ioa else area(a)+area(b)-inter)


def box(obj):
    return obj['bbox_xyxy']


def match(pred, gt, threshold, by_class=False):
    # Confidence-ordered, one-to-one matching within one page.
    used = set()
    result = {}
    for i, det in enumerate(pred):
        options = [(overlap(box(det), box(g)), j) for j, g in enumerate(gt)
                   if j not in used and (not by_class or det['class_name'] == g['class'])]
        score, j = max(options, default=(0, -1))
        if j >= 0 and score >= threshold:
            result[i] = j
            used.add(j)
    return result


def measure(ann, page, conf, iou, cover, *, link_ioa=LINK_IOA, foreign_ioa=FOREIGN_IOA):
    if list(page['original_size_hw']) != [ann['height'], ann['width']]:
        raise ValueError(f"Different coordinate systems: {page['page_id']}")
    gtq = ann['questions']
    ids = {q['instance_id']: j for j, q in enumerate(gtq)}
    if len(ids) != len(gtq):
        raise ValueError('Duplicate question IDs')
    gte = [e for e in ann['elements'] if e['class'] not in SKIP and e['parent_id'] is not None]
    parent = [ids[e['parent_id']] for e in gte]
    ds = sorted((d for d in page['detections'] if d['confidence'] >= conf),
                key=lambda d: -d['confidence'])
    qs = [d for d in ds if d['class_name'] == 'question_region']
    es = [d for d in ds if d['class_name'] not in SKIP | {'question_region'}]
    qm = match(qs, gtq, iou)
    em = match(es, gte, iou, by_class=True)
    rev = {g: p for p, g in qm.items()}
    c = Counter(gt_questions=len(gtq), pred_questions=len(qs), matched_questions=len(qm),
                gt_elements=len(gte), pred_elements=len(es), matched_elements=len(em),
                correct_links=0, complete_crops=0, missing_content=0, foreign_content=0,
                violations=0, max_ioa_sum=0.0)
    # Inference heuristic uses predicted boxes only. Ties go to higher confidence.
    for i, e in enumerate(es):
        values = [overlap(box(e), box(q), ioa=True) for q in qs]
        score = max(values, default=0.0)
        c['max_ioa_sum'] += score
        c['violations'] += int(score < cover)
        if i in em and score >= link_ioa and qm.get(values.index(score)) == parent[em[i]]:
            c['correct_links'] += 1
    details = []
    for j, q in enumerate(gtq):
        own = [k for k, v in enumerate(parent) if v == j]
        if not own:
            raise ValueError(f"No eligible child GT in {ann['page_id']}, question {j}")
        missed, foreign = [], []
        if j not in rev:
            status = 'unmatched_question'
        else:
            crop = box(qs[rev[j]])
            for k, e in enumerate(gte):
                fraction = overlap(box(e), crop, ioa=True)
                if parent[k] == j and fraction < cover:
                    missed.append(e['object_id'])
                if parent[k] != j and fraction >= foreign_ioa:
                    foreign.append(e['object_id'])
            c['missing_content'] += int(bool(missed))
            c['foreign_content'] += int(bool(foreign))
            c['complete_crops'] += int(not missed and not foreign)
            status = 'complete' if not missed and not foreign else 'incomplete_or_mixed'
        details.append(dict(page_id=ann['page_id'], instance_id=q['instance_id'],
                            status=status, insufficient_coverage=missed, foreign_elements=foreign))
    return c, details


def ratio(a, b):
    return round(a/b, 6) if b else None


def summarize(c):
    return dict(gt_questions=c['gt_questions'], predicted_questions=c['pred_questions'],
                matched_questions=c['matched_questions'], complete_crops=c['complete_crops'],
                complete_crop_rate=ratio(c['complete_crops'], c['gt_questions']),
                complete_crop_precision=ratio(c['complete_crops'], c['pred_questions']),
                crops_missing_content=c['missing_content'], crops_with_foreign_content=c['foreign_content'],
                gt_elements=c['gt_elements'], predicted_elements=c['pred_elements'],
                matched_elements=c['matched_elements'], correct_links=c['correct_links'],
                link_recall=ratio(c['correct_links'], c['gt_elements']),
                link_precision_over_all_predictions=ratio(c['correct_links'], c['pred_elements']),
                mean_max_ioa=ratio(c['max_ioa_sum'], c['pred_elements']),
                violations=c['violations'], violation_rate=ratio(c['violations'], c['pred_elements']))


def discover(root):
    """Use the final experiment identities, independent of the measured mAP."""
    paths = []
    for rel, arch, weight in DEFAULT_RUNS:
        run = root / "results" / rel
        for filename in ("best_metrics.json", "predictions.json"):
            if not (run / filename).is_file():
                raise FileNotFoundError(
                    f"Missing {run / filename}. Use --runs for custom experiment folders."
                )
        metrics = read(run / "best_metrics.json")
        actual = (metrics.get("status"), metrics.get("architecture"),
                  metrics.get("hierarchy_weight"))
        if actual != ("PASS", arch, weight):
            raise ValueError(
                f"{run}: expected PASS, {arch}, hierarchy_weight={weight}, got {actual}"
            )
        paths.append(run)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--runs', nargs='+', type=Path, help='Run folders relative to project root or absolute paths')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--iou', type=float, default=0.50)
    p.add_argument('--cover', type=float, default=0.90)
    a = p.parse_args()
    if not all(0 < x <= 1 for x in [a.conf,a.iou,a.cover]):
        p.error('Thresholds must be in (0,1].')
    root = a.root.resolve()
    data = root/'data'/'hierarchical'
    with (data/'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split']=='valid']
    annotations = {}
    for r in rows:
        ann = read(data/r['annotation'])
        if ann['page_id'] != r['page_id'] or ann['split'] != 'valid' or r['page_id'] in annotations:
            raise ValueError('Invalid or duplicate validation page.')
        annotations[r['page_id']] = ann
    if not annotations:
        raise ValueError('No valid pages.')
    runs = [root/path for path in a.runs] if a.runs else discover(root)
    result = {'protocol': {'conf': a.conf, 'match_iou': a.iou, 'own_ioa_min': a.cover,
                           'foreign_ioa_min': FOREIGN_IOA, 'link_ioa_min': LINK_IOA, 'excluded': sorted(SKIP),
                           'pages': len(rows), 'split':'valid'}, 'models': []}
    detail = []
    for run in runs:
        d = read(run/'predictions.json')
        if d['coordinate_space'] != 'original_page_xyxy_pixels' or d['confidence_threshold'] > a.conf:
            raise ValueError(f'Incompatible predictions in {run}')
        if len(d['pages']) != len(annotations) or {x['page_id'] for x in d['pages']} != set(annotations):
            raise ValueError(f'Validation pages differ in {run}')
        total = Counter()
        pages = {}
        for page in d['pages']:
            pid = page['page_id']
            counts, info = measure(annotations[pid], page, a.conf, a.iou, a.cover)
            total.update(counts)
            pages[pid] = summarize(counts)
            detail.extend(dict(run=run.name, **x) for x in info)
        if not a.runs and (total['gt_questions'], total['gt_elements']) != (46,322):
            raise ValueError('These reference runs expect 46 GT questions and 322 GT elements.')
        result['models'].append({'run': run.name, **summarize(total), 'by_page': pages})
        print(run.name, json.dumps(summarize(total), indent=2))
    dest = root/'results'/'step10_evaluation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True, exist_ok=False)
    (dest/'extraction_summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    (dest/'question_details.json').write_text(json.dumps(detail, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Saved:',dest)


if __name__ == '__main__':
    main()
