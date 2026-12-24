"""STEP 10-4/5: train Dual Head + Hierarchical Consistency Loss.

Reuses the locally validated STEP 9 training epoch, optimizer settings,
NMS/evaluator, class mapping, and checkpoint convention. No existing file
needs to be overwritten. Run from the MathSegNet root.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import ultralytics
import train_dual_head as step9

from hierarchy_loss import HierarchyCriterion

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def hierarchy_phase(criterion, weight):
    """Temporarily route the STEP 9 loop's loss calculation through STEP 10.

    The original epoch/evaluation loops (including the user's NMS fix)
    are reused verbatim. Only the objective changes. Accumulate detached
    scalars, never keep an autograd graph in the logger.
    """
    original = step9.forward_loss
    stats = {"pages": 0, "h_page_sum": 0.0,
             "matched_pairs": 0, "eligible_pairs": 0, "batches": 0,
             "nonzero_hierarchy_batches": 0}

    def forward_loss(model, passed_criterion, images, targets, architecture):
        if architecture != "dual" or passed_criterion is not criterion:
            raise RuntimeError("Hierarchy training requires the original dual architecture.")
        q_gt, e_gt = step9.detection_batches(targets, images.shape, images.device)
        q_raw, e_raw, _ = model(images)
        q, e, h, pairs = criterion(q_raw, e_raw, q_gt, e_gt, targets)
        if not bool(torch.isfinite(h)):
            raise RuntimeError("Nonfinite hierarchy loss.")
        h_value = float(h.detach())
        if h_value < 0:
            raise RuntimeError("Hierarchy penalty must be nonnegative.")
        bs = len(targets)
        stats["pages"] += bs
        stats["h_page_sum"] += h_value * bs
        stats["matched_pairs"] += pairs["matched_pairs"]
        stats["eligible_pairs"] += pairs["eligible_pairs"]
        stats["batches"] += 1
        stats["nonzero_hierarchy_batches"] += int(h_value > 0)
        # Explicit zero-weight path for a matched ablation control.
        total = q + e if weight == 0.0 else q + e + weight * h
        return total, q, e, (q_raw, e_raw)

    step9.forward_loss = forward_loss
    try:
        yield stats
    finally:
        step9.forward_loss = original


def finish_stats(s):
    if not s["pages"] or not s["eligible_pairs"]:
        raise RuntimeError("No eligible hierarchy pairs were observed.")
    if not s["matched_pairs"]:
        raise RuntimeError("No positive parent-child pairs were matched.")
    return {
        "hierarchy_loss": s["h_page_sum"] / s["pages"],
        "eligible_pairs": s["eligible_pairs"],
        "matched_pairs": s["matched_pairs"],
        "pair_coverage": s["matched_pairs"] / s["eligible_pairs"],
        "batches": s["batches"],
        "nonzero_hierarchy_batches": s["nonzero_hierarchy_batches"],
    }


def evaluate(model, criterion, loader, args, device, previews=None, retain_predictions=False):
    with hierarchy_phase(criterion, args.hierarchy_weight) as stats:
        metrics, predictions = step9.evaluate(
            model, criterion, loader, "dual", device,
            previews=previews, retain_predictions=retain_predictions
        )
    s = finish_stats(stats)
    metrics.update({
        "validation_detection_loss": metrics["validation_question_loss"] + metrics["validation_element_loss"],
        "validation_hierarchy_loss": s["hierarchy_loss"],
        "validation_matched_pairs": s["matched_pairs"],
        "validation_eligible_pairs": s["eligible_pairs"],
        "validation_pair_coverage": s["pair_coverage"],
        "validation_nonzero_hierarchy_batches": s["nonzero_hierarchy_batches"],
    })
    return metrics, predictions


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; see results.csv.", flush=True)
        return
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, keys, title in [
        (axes[0, 0], ["train/detection_loss", "val/detection_loss"], "Detection loss (Q + E)"),
        (axes[0, 1], ["train/hierarchy_loss", "val/hierarchy_loss"], "Hierarchy loss (unweighted)"),
        (axes[1, 0], ["metrics/mAP50", "metrics/mAP50-95"], "Detection mAP"),
        (axes[1, 1], ["metrics/precision", "metrics/recall", "train/pair_coverage", "val/pair_coverage"], "Detection and pair coverage"),
    ]:
        for key in keys:
            ax.plot(epochs, [r[key] for r in rows], label=key)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 1].set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default="yolo11m.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=736)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hierarchy-weight", type=float, default=1.0)
    p.add_argument("--gt-margin-pixels", type=float, default=1.0)
    p.add_argument("--run-name", required=True)
    args = p.parse_args()
    args.architecture = "dual"  # STEP 9 checkpoint/evaluator compatibility.
    if min(args.epochs, args.batch_size, args.height, args.width, args.patience) <= 0:
        raise ValueError("Positive training settings required.")
    if args.height % 32 or args.width % 32 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Invalid size or LR.")
    if not math.isfinite(args.hierarchy_weight) or args.hierarchy_weight < 0:
        raise ValueError("Hierarchy weight must be finite and nonnegative.")
    if not math.isfinite(args.gt_margin_pixels) or args.gt_margin_pixels < 0:
        raise ValueError("GT margin must be finite and nonnegative.")
    if not Path(args.weights).is_file():
        raise FileNotFoundError(args.weights)
    if tuple(step9.ELEMENT_CLASSES) != step9.ELEMENT_NAMES:
        raise RuntimeError("Unexpected STEP 6 class mapping.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    device = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    run = ROOT / "results" / "step10_training" / args.run_name
    if run.exists():
        raise FileExistsError(f"Run exists: {run}; choose another run name.")
    data = ROOT / "data" / "hierarchical"
    size = (args.height, args.width)
    train = step9.HierarchicalPageDataset(data, "train", size)
    val = step9.HierarchicalPageDataset(data, "valid", size)
    batch_args = dict(batch_size=args.batch_size, num_workers=0,
                      pin_memory=device.type == "cuda", collate_fn=step9.collate_pages)
    train_loader = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(args.seed), **batch_args)
    val_loader = DataLoader(val, shuffle=False, **batch_args)
    model = step9.make_model("dual", args.weights).to(device)
    criterion = HierarchyCriterion(model, margin_px=args.gt_margin_pixels)
    decay, no_decay = [], []
    for param in model.parameters():
        if param.requires_grad:
            (decay if param.ndim > 1 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 5e-4},
         {"params": no_decay, "weight_decay": 0.0}], lr=args.lr
    )

    run.mkdir(parents=True)
    (run / "weights").mkdir()
    config = {**vars(args), "method": "dual_head_hierarchy",
              "train_pages": len(train), "val_pages": len(val),
              "parameters": sum(param.numel() for param in model.parameters()),
              "torch": torch.__version__, "ultralytics": ultralytics.__version__,
              "optimizer": "AdamW", "weight_decay": 5e-4, "precision": "FP32",
              "warmup_epochs": 3, "gradient_clip_norm": 10.0,
              "augmentation": "none; fixed STEP6 letterbox",
              "active_classes": step9.ACTIVE, "class_names": step9.NAMES,
              "conf": step9.CONF, "nms_iou": step9.NMS_IOU, "max_det": step9.MAX_DET,
              "selection_metric": "mAP50-95",
              "step9_trainer_sha256": hashlib.sha256(Path(step9.__file__).read_bytes()).hexdigest(),
              "hierarchy_loss_sha256": hashlib.sha256((ROOT / "models" / "hierarchy_loss.py").read_bytes()).hexdigest()}
    (run / "args.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows, best, best_epoch = [], -1.0, 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        with hierarchy_phase(criterion, args.hierarchy_weight) as stats:
            total, q, e = step9.train_epoch(model, criterion, train_loader, optimizer, epoch, args, device)
        s = finish_stats(stats)
        if epoch == 1 and args.hierarchy_weight > 0 and not s["nonzero_hierarchy_batches"]:
            raise RuntimeError("Hierarchy loss was zero in every first-epoch batch.")
        expected = q + e + args.hierarchy_weight * s["hierarchy_loss"]
        if not math.isclose(total, expected, rel_tol=1e-5, abs_tol=1e-5):
            raise RuntimeError("Training loss decomposition mismatch.")
        metrics, _ = evaluate(model, criterion, val_loader, args, device)
        overall = metrics["overall"]
        row = {
            "epoch": epoch, "time": time.perf_counter() - start,
            "train/loss": total, "train/question_loss": q, "train/element_loss": e,
            "train/detection_loss": q + e, "train/hierarchy_loss": s["hierarchy_loss"],
            "train/matched_pairs": s["matched_pairs"], "train/eligible_pairs": s["eligible_pairs"],
            "train/pair_coverage": s["pair_coverage"], "train/nonzero_hierarchy_batches": s["nonzero_hierarchy_batches"],
            "val/loss": metrics["validation_loss"], "val/question_loss": metrics["validation_question_loss"],
            "val/element_loss": metrics["validation_element_loss"], "val/detection_loss": metrics["validation_detection_loss"],
            "val/hierarchy_loss": metrics["validation_hierarchy_loss"],
            "val/matched_pairs": metrics["validation_matched_pairs"], "val/eligible_pairs": metrics["validation_eligible_pairs"],
            "val/pair_coverage": metrics["validation_pair_coverage"],
            "metrics/precision": overall["precision"], "metrics/recall": overall["recall"],
            "metrics/mAP50": overall["mAP50"], "metrics/mAP50-95": overall["mAP50-95"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        expected_val = row["val/detection_loss"] + args.hierarchy_weight * row["val/hierarchy_loss"]
        if not math.isclose(row["val/loss"], expected_val, rel_tol=1e-5, abs_tol=1e-5):
            raise RuntimeError("Validation loss decomposition mismatch.")
        rows.append(row)
        with (run / "results.csv").open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        score = overall["mAP50-95"]
        if score is None or not math.isfinite(score):
            raise RuntimeError("Invalid validation mAP.")
        if score > best:
            best, best_epoch = score, epoch
            step9.checkpoint(run / "weights" / "best.pt", model, args, epoch, metrics)
            (run / "best_metrics.json").write_text(
                json.dumps({"epoch": epoch, **metrics}, indent=2), encoding="utf-8")
        step9.checkpoint(run / "weights" / "last.pt", model, args, epoch, metrics)
        print(f"Epoch {epoch:03d}/{args.epochs} | train={total:.4f} | "
              f"H_train={s['hierarchy_loss']:.6f} | H_val={row['val/hierarchy_loss']:.6f} | "
              f"pairs={s['matched_pairs']}/{s['eligible_pairs']} | "
              f"mAP50={overall['mAP50']:.4f} | mAP50-95={score:.4f} | best_epoch={best_epoch}", flush=True)
        if epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    saved = torch.load(run / "weights" / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state"], strict=True)
    metrics, preds = evaluate(model, criterion, val_loader, args, device,
                              previews=run / "previews", retain_predictions=True)
    best_row = rows[best_epoch - 1]
    summary = {"status": "PASS", "architecture": "dual", "method": "dual_head_hierarchy",
               "best_epoch": best_epoch, "completed_epochs": len(rows),
               "parameters": config["parameters"], "hierarchy_weight": args.hierarchy_weight,
               "gt_margin_pixels": args.gt_margin_pixels,
               "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
               "best_epoch_train_hierarchy_loss": best_row["train/hierarchy_loss"],
               "best_epoch_train_pair_coverage": best_row["train/pair_coverage"],
               **metrics}
    (run / "best_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run / "predictions.json").write_text(json.dumps({
        "coordinate_space": "original_page_xyxy_pixels", "confidence_threshold": step9.CONF,
        "class_mapping": step9.NAMES, "pages": preds}, indent=2), encoding="utf-8")
    plot(rows, run / "results.png")
    print(json.dumps(summary, indent=2), flush=True)
    print("STEP 10 TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
