"""MathSegNet STEP 4: paired pixel and PDF-object projection analysis.
Run from project root: python analysis/projection/analyze_projection.py
Reads the STEP 3 manifest, not a glob of potentially stale crops.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / 'results/density_pdf/density_metrics.csv'
CROPS = ROOT / 'data/processed/density_crops'
OUT = ROOT / 'outputs/projection'
RESULTS = ROOT / 'results/projection'
FEATURES = ROOT / 'data/processed/projection_features'
KINDS = ('pixel', 'object_union', 'pdf_text', 'pdf_vector', 'pdf_image')
AXES = ('H', 'V')


def resample_profile(profile, bins):
    # Integrate piecewise-constant native profile over equal normalized bins.
    # Preserves the mean even if the input length is not divisible by bins.
    p = np.asarray(profile, dtype=np.float64)
    edges = np.linspace(0, p.size, bins + 1)
    cumulative = np.r_[0., np.cumsum(p)]
    return (np.diff(np.interp(edges, np.arange(p.size + 1), cumulative))
            / (p.size / bins)).astype(np.float32)


def profiles(mask):
    # H: row density, y axis. V: column density, x axis.
    return mask.mean(axis=1), mask.mean(axis=0)


def read_sample(row):
    with np.load(CROPS / f'{row.sample_id}.npz', allow_pickle=False) as z:
        gray = z['gray']
        binary = z['binary']
        maps = z['pdf_object_map']
    shape = (int(row.height), int(row.width))
    if gray.shape != shape or binary.shape != shape or maps.shape != (3, *shape):
        raise ValueError(f'Shape mismatch: {row.sample_id}')
    if not np.isin(binary, [0, 1]).all() or not np.isin(maps, [0, 1]).all():
        raise ValueError(f'Expected 0/1 maps: {row.sample_id}')
    masks = [binary, maps.any(axis=0), *maps]
    if not np.isclose(binary.mean(), row.pixel_density, atol=1e-7):
        raise ValueError(f'Pixel density mismatch: {row.sample_id}')
    if not np.isclose(masks[1].mean(), row.pdf_object_occupancy, atol=1e-7):
        raise ValueError(f'PDF occupancy mismatch: {row.sample_id}')
    return gray, masks


def save_class_plot(name, items, bins, out):
    x = (np.arange(bins) + .5) / bins
    fig, axes = plt.subplots(2, 5, figsize=(18, 6), sharex=True, sharey=True)
    arr = np.stack([item['profiles'] for item in items])
    for k, kind in enumerate(KINDS):
        for a, axis in enumerate(AXES):
            ax = axes[a, k]
            vals = arr[:, k, a, :]
            q25, median, q75 = np.quantile(vals, [.25, .5, .75], axis=0)
            if len(vals) <= 10:
                for v in vals:
                    ax.plot(x, v, alpha=.4, linewidth=.8)
            if len(vals) > 1:
                ax.fill_between(x, q25, q75, alpha=.22, label='IQR')
            ax.plot(x, median, linewidth=1.4, label='Median')
            ax.set_title(f'{kind} / {axis}')
            ax.set_ylim(-.02, 1.02)
            ax.set_xlim(0, 1)
            ax.grid(alpha=.2)
            if k == 0:
                ax.set_ylabel('Fraction')
            if a == 1:
                ax.set_xlabel('Normalized position')
    fig.suptitle(f'{name} | n={len(items)} | normalized occupancy profiles')
    fig.tight_layout()
    fig.savefig(out / f'class_{name}.png', dpi=140)
    plt.close(fig)


def save_example(row, gray, masks, out):
    fig, axes = plt.subplots(3, 5, figsize=(17, 8))
    for k, (kind, mask) in enumerate(zip(KINDS, masks)):
        ax = axes[0, k]
        ax.imshow(gray if k == 0 else mask, cmap='gray', vmin=0, vmax=255 if k == 0 else 1)
        ax.set_title('Raster' if k == 0 else kind)
        ax.axis('off')
        for a, profile in enumerate(profiles(mask)):
            ax = axes[a+1, k]
            ax.plot(np.arange(len(profile)), profile, linewidth=1)
            ax.set_ylim(-.02, 1.02)
            ax.set_title(f'{kind} / {AXES[a]}')
            ax.set_xlabel('y (px)' if a == 0 else 'x (px)')
            ax.grid(alpha=.2)
            if k == 0:
                ax.set_ylabel('Fraction')
    fig.suptitle(f'{row["class"]} | {row["sample_id"]} | native profiles')
    fig.tight_layout()
    fig.savefig(out / f'{row["class"]}_{row["sample_id"]}.png', dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bins', type=int, default=128)
    args = parser.parse_args()
    if args.bins < 2:
        parser.error('--bins must be at least 2')
    bins = args.bins
    df = pd.read_csv(METRICS, encoding='utf-8-sig', dtype={'sample_id': str})
    if df.empty or df.sample_id.duplicated().any():
        raise ValueError('Empty or duplicate STEP 3 sample IDs')
    # Separate output by bin count; STEP 3 files are read-only.
    out, results, features = [p / f'bins_{bins}' for p in (OUT, RESULTS, FEATURES)]
    for p in (out, results, features, out/'examples'):
        p.mkdir(parents=True, exist_ok=True)
    # Choose up to 3 examples per class, spanning the sorted pixel-density range.
    # This is illustrative only; every sample is used in aggregate plots.
    example_ids = set()
    for _, group in df.groupby('class'):
        group = group.sort_values(['pixel_density', 'sample_id'])
        indices = np.linspace(0, len(group)-1, min(3, len(group))).round().astype(int)
        example_ids.update(group.iloc[indices].sample_id)
    groups, records, manifest = {}, [], []
    for row in df.itertuples(index=False):
        gray, masks = read_sample(row)
        native = [profiles(mask) for mask in masks]
        fixed = np.stack([[resample_profile(p, bins) for p in pair] for pair in native])
        for k in range(len(KINDS)):
            if not np.allclose(fixed[k].mean(axis=1), masks[k].mean(), atol=1e-6):
                raise AssertionError(f'Projection mean mismatch: {row.sample_id}')
        # Store native profiles (variable length) as well as normalized features.
        path = features / f'{row.sample_id}.npz'
        np.savez_compressed(path, profiles=fixed, pixel_projection=fixed[0],
                            object_union_projection=fixed[1], object_projection=fixed[2:],
                            native_H=np.stack([pair[0] for pair in native]).astype(np.float32),
                            native_V=np.stack([pair[1] for pair in native]).astype(np.float32),
                            kinds=np.array(KINDS), axes=np.array(AXES),
                            width=int(row.width), height=int(row.height))
        meta = df.loc[df.sample_id == row.sample_id].iloc[0]
        name = meta['class']
        groups.setdefault(name, []).append({'profiles': fixed})
        info = {'sample_id': row.sample_id, 'class': name, 'page_id': row.page_id,
                'source_pdf': row.source_pdf, 'width': int(row.width), 'height': int(row.height)}
        manifest.append({**info, 'feature_file': path.relative_to(ROOT).as_posix()})
        for k, kind in enumerate(KINDS):
            for a, axis in enumerate(AXES):
                p = native[k][a]
                r = fixed[k, a]
                records.append({**info, 'kind': kind, 'axis': axis,
                                'native_length': len(p), 'mean': float(p.mean()),
                                'std_native': float(p.std()),
                                'zero_fraction_native': float((p == 0).mean()),
                                'std_fixed': float(r.std()),
                                'mean_abs_diff_fixed': float(np.abs(np.diff(r)).mean())})
        if row.sample_id in example_ids:
            save_example(meta, gray, masks, out/'examples')
    pd.DataFrame(manifest).to_csv(results/'projection_manifest.csv', index=False, encoding='utf-8-sig')
    long = pd.DataFrame(records)
    long.to_csv(results/'projection_metrics.csv', index=False, encoding='utf-8-sig')
    stats = ['mean', 'std_native', 'zero_fraction_native', 'std_fixed', 'mean_abs_diff_fixed']
    group = long.groupby(['class','kind','axis'])
    summary = group[stats].agg(['mean','median','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.insert(0, 'n', group.size())
    summary.to_csv(results/'projection_summary.csv', encoding='utf-8-sig')
    # Per-exam summaries expose differences in the two source documents.
    exam = long.groupby(['source_pdf','class','kind','axis'])[stats].agg(['count','median'])
    exam.columns = ['_'.join(c) for c in exam.columns]
    exam.to_csv(results/'projection_by_exam.csv', encoding='utf-8-sig')
    for name, items in groups.items():
        save_class_plot(name, items, bins, out)
    # Compare median pixel and object-union profiles for sibling classes only.
    for kind_index in (0, 1):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
        x = (np.arange(bins) + .5) / bins
        for name, items in groups.items():
            if name == 'question_region':
                continue
            arr = np.stack([i['profiles'][kind_index] for i in items])
            for a, ax in enumerate(axes):
                ax.plot(x, np.median(arr[:,a,:], axis=0), label=f'{name} (n={len(items)})')
        for a, ax in enumerate(axes):
            ax.set_title(f'{KINDS[kind_index]} / {AXES[a]}')
            ax.set_ylim(-.02, 1.02)
            ax.set_xlabel('Normalized position')
            ax.grid(alpha=.2)
        axes[0].set_ylabel('Fraction')
        axes[1].legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left')
        fig.tight_layout()
        fig.savefig(out/f'compare_{KINDS[kind_index]}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
    print(f'Completed: {len(df)} samples, {df.page_id.nunique()} pages, {df.source_pdf.nunique()} PDFs')
    print(df.groupby('class').size().to_string())
    print(f'Features: {features}\nPlots: {out}\nResults: {results}')


if __name__ == '__main__':
    main()
