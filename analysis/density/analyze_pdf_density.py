from pathlib import Path
import argparse
import math

import cv2
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/annotations/content'
IMAGES = DATA / 'train/images'
LABELS = DATA / 'train/labels'
RENDERS = ROOT / 'data/processed/images'
BBOXES = ROOT / 'data/processed/bboxes'
MANIFEST = ROOT / 'data/splits/density_pairs.csv'
OUT = ROOT / 'outputs/density_pdf'
RESULTS = ROOT / 'results/density_pdf'
CROPS = ROOT / 'data/processed/density_crops'
TYPES = ('text', 'vector', 'image')
EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def read_image(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Cannot read image: {path}')
    return img


def init_manifest():
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        print(f'Already exists; not overwritten: {MANIFEST}')
        return
    paths = sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in EXTS)
    pd.DataFrame([{'image': p.name, 'page_id': '', 'verified': '', 'notes': ''}
                  for p in paths], columns=['image', 'page_id', 'verified', 'notes']).to_csv(
        MANIFEST, index=False, encoding='utf-8-sig')
    print(f'Manifest created: {MANIFEST} ({len(paths)} images)')


def names_from_yaml():
    with (DATA / 'data.yaml').open(encoding='utf-8') as f:
        raw = yaml.safe_load(f)['names']
    return {i: str(n) for i, n in enumerate(raw)} if isinstance(raw, list) else {int(i): str(n) for i, n in raw.items()}


def labels_for(image_name, names):
    path = LABELS / (Path(image_name).stem + '.txt')
    for idx, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines()):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f'Expected detection label: {path}:{idx+1}')
        cid = int(fields[0])
        cx, cy, bw, bh = map(float, fields[1:])
        if not all(math.isfinite(x) for x in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
            raise ValueError(f'Invalid label: {path}:{idx+1}')
        yield idx, names[cid], (cx, cy, bw, bh)


def pixel_box(coords, w, h):
    cx, cy, bw, bh = coords
    return (max(0, math.floor((cx-bw/2)*w)), max(0, math.floor((cy-bh/2)*h)),
            min(w, math.ceil((cx+bw/2)*w)), min(h, math.ceil((cy+bh/2)*h)))


def instruction_inside_question(roi, question_boxes, threshold=0.90):
    """Return (parent_id, overlap fraction) for an instruction inside a question."""
    x0, y0, x1, y1 = roi
    area = (x1-x0)*(y1-y0)
    if area <= 0:
        return None
    best = None
    for parent_id, (a,b,c,d) in question_boxes:
        overlap = max(0, min(x1,c)-max(x0,a))*max(0, min(y1,d)-max(y0,b))
        fraction = overlap / area
        if fraction >= threshold and (best is None or fraction > best[1]):
            best = (parent_id, fraction)
    return best


def load_pair(row):
    source = read_image(IMAGES / row.image)
    render = read_image(RENDERS / f'{row.page_id}.png')
    with (BBOXES / f'{row.page_id}.json').open(encoding='utf-8') as f:
        info = json.load(f)
    h, w = render.shape[:2]
    if (info['width'], info['height']) != (w, h) or info.get('dpi') != 200:
        raise ValueError(f'JSON/image mismatch or DPI != 200: {row.page_id}')
    return source, render, info


def preview_pair(row, names):
    source, render, _ = load_pair(row)
    labels = list(labels_for(row.image, names))
    fig, axes = plt.subplots(1, 2, figsize=(14, 10))
    palette = plt.get_cmap('tab10')
    color = {name: palette(i % 10) for i, name in names.items()}
    for ax, img, title in zip(axes, [source, render], ['Roboflow GT', 'PDF render / projected GT']):
        h, w = img.shape[:2]
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for idx, name, coords in labels:
            x0, y0, x1, y1 = pixel_box(coords, w, h)
            if x1 <= x0 or y1 <= y0:
                continue
            ax.add_patch(Rectangle((x0,y0), x1-x0, y1-y0, fill=False,
                                   edgecolor=color[name], linewidth=0.9))
            ax.text(x0, y0, f'{idx}:{name}', fontsize=5, color='white',
                    bbox={'facecolor': color[name], 'edgecolor':'none', 'pad':0.6})
        ax.set_title(f'{title} ({w}x{h})')
        ax.axis('off')
    fig.suptitle(f'{row.image}  /  {row.page_id}')
    fig.tight_layout()
    folder = OUT / 'alignment'
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{Path(row.image).stem}.png', dpi=170)
    plt.close(fig)


def cc_maps(binary):
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = np.zeros_like(binary)
    n = 0
    for x, y, w, h, area in stats[1:]:
        if area < 3:
            continue
        boxes[y:y+h, x:x+w] = 1
        n += 1
    return n, boxes


def pdf_maps(objects, roi, page_w, page_h):
    x0, y0, x1, y1 = roi
    maps = np.zeros((3, y1-y0, x1-x0), dtype=np.uint8)
    counts = dict.fromkeys(TYPES, 0)
    large_overlap = 0
    for obj in objects:
        kind = obj['type']
        if kind not in TYPES:
            continue
        a, b, c, d = map(int, obj['bbox_px'])
        l, t, r, bottom = max(a,x0), max(b,y0), min(c,x1), min(d,y1)
        if r <= l or bottom <= t:
            continue
        # Count if the object's centre lies inside the GT crop.
        if x0 <= (a+c)/2 < x1 and y0 <= (b+d)/2 < y1:
            counts[kind] += 1
        # Occupancy uses all intersecting boxes, clipped to the crop.
        maps[TYPES.index(kind), t-y0:bottom-y0, l-x0:r-x0] = 1
        if (c-a)*(d-b) >= 0.5*page_w*page_h:
            large_overlap += 1
    return counts, maps, large_overlap


def save_example(name, sample):
    crop, binary, cc, maps = sample
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    pixel_heat = cv2.boxFilter(binary.astype(np.float32), -1, (15,15), normalize=True)
    object_heat = cv2.boxFilter(maps.any(axis=0).astype(np.float32), -1, (15,15), normalize=True)
    values = [cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), binary, cc, pixel_heat, *maps, object_heat]
    titles = ['Raster', 'Foreground', 'CC BBox', 'Pixel local density', 'PDF Text', 'PDF Vector', 'PDF Image', 'PDF local occupancy']
    for i, (ax, val, title) in enumerate(zip(axes.flat, values, titles)):
        ax.imshow(val, **({} if i == 0 else {'cmap': 'hot' if i in (3,7) else 'gray','vmin':0,'vmax':1}))
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(OUT / f'example_{name}.png', dpi=160)
    plt.close(fig)


def analyze(rows, names):
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CROPS.mkdir(parents=True, exist_ok=True)
    if rows.page_id.duplicated().any():
        raise ValueError('Duplicate verified page_id: use one unaugmented image per PDF page for this experiment.')
    records, examples, excluded = [], {}, []
    for row in rows.itertuples(index=False):
        _, render, info = load_pair(row)
        h, w = render.shape[:2]
        labels = list(labels_for(row.image, names))
        question_boxes = [(idx, pixel_box(coords, w, h))
                          for idx, name, coords in labels if name == 'question_region']
        skipped = 0
        for idx, name, coords in labels:
            roi = pixel_box(coords, w, h)
            x0, y0, x1, y1 = roi
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f'Empty GT: {row.image}:{idx}')
            if name == 'instruction':
                match = instruction_inside_question(roi, question_boxes)
                if match is not None:
                    parent_id, fraction = match
                    excluded.append({'image': row.image, 'page_id': row.page_id,
                                     'object_id': idx, 'class': name,
                                     'parent_id': parent_id, 'overlap_fraction': fraction,
                                     'reason': 'instruction_inside_question'})
                    skipped += 1
                    continue
            crop = render[y0:y1, x0:x1]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            n_cc, cc = cc_maps(binary)
            counts, maps, large = pdf_maps(info['objects'], roi, w, h)
            area = binary.size
            factor = 10000 / area
            sample_id = f'{row.page_id}_{idx:04d}'
            rec = {'sample_id':sample_id, 'image':row.image, 'page_id':row.page_id,
                   'source_pdf':info['source_pdf'], 'class':name,
                   'width':x1-x0,'height':y1-y0,'area_px':area,
                   'x0':x0,'y0':y0,'x1':x1,'y1':y1,
                   'pixel_density':float(binary.mean()), 'cc_count':n_cc,
                   'cc_bbox_density':n_cc*factor, 'cc_bbox_occupancy':float(cc.mean()),
                   'pdf_object_count':sum(counts.values()),
                   'pdf_object_density':sum(counts.values())*factor,
                   'pdf_object_occupancy':float(maps.any(axis=0).mean()),
                   'large_pdf_box_overlap_count':large}
            for i, kind in enumerate(TYPES):
                rec[f'pdf_{kind}_count'] = counts[kind]
                rec[f'pdf_{kind}_density'] = counts[kind]*factor
                rec[f'pdf_{kind}_occupancy'] = float(maps[i].mean())
            records.append(rec)
            np.savez_compressed(CROPS / f'{sample_id}.npz', gray=gray,
                                binary=binary, cc_bbox_map=cc, pdf_object_map=maps)
            if name not in examples:
                examples[name] = (crop, binary, cc, maps)
        print(f'Processed: {row.page_id} (excluded internal instructions: {skipped})')
    if not records:
        raise RuntimeError('No GT samples found.')
    pd.DataFrame(excluded, columns=['image','page_id','object_id','class','parent_id',
                                    'overlap_fraction','reason']).to_csv(
        RESULTS / 'excluded_labels.csv', index=False, encoding='utf-8-sig')
    print(f'Total excluded internal instructions: {len(excluded)}')
    df = pd.DataFrame(records)
    df.to_csv(RESULTS / 'density_metrics.csv', index=False, encoding='utf-8-sig')
    metrics = ['pixel_density','cc_bbox_density','cc_bbox_occupancy','pdf_object_density',
               'pdf_object_occupancy'] + [f'pdf_{t}_{m}' for t in TYPES for m in ('density','occupancy')]
    group = df.groupby('class')
    summary = group[metrics].agg(['count','mean','median','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.insert(0, 'page_count', group['page_id'].nunique())
    summary.insert(1, 'exam_count', group['source_pdf'].nunique())
    summary.to_csv(RESULTS / 'density_summary.csv', encoding='utf-8-sig')
    print(df.groupby('class').agg(n=('sample_id','size'), pages=('page_id','nunique'),
          pixel=('pixel_density','median'), pdf_objects=('pdf_object_density','median')).round(4))
    for name, sample in examples.items():
        save_example(name, sample)
    # All classes are recorded, but the parent question region is plotted separately.
    for metric in metrics:
        for is_parent, tag in [(False,'elements'), (True,'question_region')]:
            sub = df[df['class'].eq('question_region') == is_parent]
            classes = [name for name in names.values() if name in set(sub['class'])]
            if not classes:
                continue
            arrays = [sub.loc[sub['class'].eq(name), metric].to_numpy() for name in classes]
            fig, ax = plt.subplots(figsize=(max(6, len(classes)*1.45),5))
            ax.boxplot(arrays, showmeans=True, showfliers=False)
            rng = np.random.default_rng(42)
            for j, vals in enumerate(arrays,1):
                ax.scatter(j+rng.uniform(-0.12,0.12,len(vals)), vals, s=8, alpha=0.4)
            ax.set_xticks(range(1,len(classes)+1))
            ax.set_xticklabels([f'{name}\n(n={len(a)})' for name,a in zip(classes,arrays)], rotation=20, ha='right')
            ax.set_ylabel('Fraction (0–1)' if 'occupancy' in metric or metric=='pixel_density' else 'Count per 10,000 px²')
            ax.set_title(metric)
            ax.grid(axis='y',alpha=0.25)
            fig.tight_layout()
            fig.savefig(OUT / f'compare_{metric}_{tag}.png',dpi=160)
            plt.close(fig)
    print(f'Completed: {len(rows)} pages, {len(df)} GT regions')
    print('Results:', RESULTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['init','preview','analyze'])
    args = parser.parse_args()
    if args.mode == 'init':
        init_manifest()
        return
    names = names_from_yaml()
    rows = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    for c in ['image','page_id','verified']:
        rows[c] = rows[c].str.strip()
    rows = rows[rows.page_id.ne('')]
    if args.mode == 'analyze':
        rows = rows[rows.verified.str.lower().eq('yes')]
    if rows.empty:
        raise RuntimeError('No mapped rows (analyze requires verified=yes).')
    if rows.image.duplicated().any():
        raise ValueError('Duplicate image names in manifest.')
    if args.mode == 'preview':
        for row in rows.itertuples(index=False):
            preview_pair(row, names)
            print(f'Preview: {row.image}')
    else:
        analyze(rows, names)

if __name__ == '__main__':
    main()
