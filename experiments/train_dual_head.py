"""STEP 9-3: reproducible common training/validation loop (single or dual).

Requires STEP 6 data, STEP 7 SharedYOLOBackbone, STEP 9-2 dual_head_yolo.py.
The dual experiment has no hierarchical loss. Checkpoints are custom state dicts.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.engine.validator import BaseValidator
try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "datasets"))
from dual_head_yolo import (
    DualHeadYOLO, JointDetectionLoss, HeadLossView, create_head,
    SharedYOLOBackbone, detection_batches, ELEMENT_NAMES, INSTRUCTION_ID,
)
from hierarchical_page_dataset import (
    HierarchicalPageDataset, collate_pages, ELEMENT_CLASSES,
)

NAMES = dict(enumerate(("question_region",) + ELEMENT_NAMES))
IGNORED = 1 + INSTRUCTION_ID
ACTIVE = [i for i in NAMES if i != IGNORED]
CONF, NMS_IOU, MAX_DET = 0.001, 0.7, 300
THRESHOLDS = torch.linspace(0.5, 0.95, 10)
COLORS = ("#1d4ed8", "#0891b2", "#b45309", "#9333ea", "#ea580c",
          "#db2777", "#dc2626", "#7c3aed", "#16a34a")


class SingleHeadControl(nn.Module):
    """Matched control: one shared feature extractor and one 9-class head."""
    def __init__(self, weights):
        super().__init__()
        source = YOLO(str(weights)).model.float().cpu()
        self.backbone = SharedYOLOBackbone(source_model=source)
        self.head, self.transfer = create_head(source.model[-1], len(NAMES))

    def forward(self, x):
        features = self.backbone(x)
        return self.head(list(features.values()))


def join_targets(q, e):
    # Preserve global class IDs and group targets by image index.
    ids = torch.cat((q["batch_idx"], e["batch_idx"]))
    order = ids.argsort(stable=True)
    return {
        "batch_idx": ids[order],
        "cls": torch.cat((q["cls"], e["cls"] + 1))[order],
        "bboxes": torch.cat((q["bboxes"], e["bboxes"]))[order],
    }


def make_model(architecture, weights):
    if architecture == "dual":
        return DualHeadYOLO(weights)
    return SingleHeadControl(weights)


def make_criterion(model, architecture):
    if architecture == "dual":
        return JointDetectionLoss(model)
    return v8DetectionLoss(HeadLossView(model.head))


def forward_loss(model, criterion, images, targets, architecture):
    q_gt, e_gt = detection_batches(targets, images.shape, images.device)
    if architecture == "dual":
        q_pred, e_pred, _ = model(images)
        q, e, _, _ = criterion(q_pred, e_pred, q_gt, e_gt, images.shape[0])
        return q + e, q, e, (q_pred, e_pred)
    raw = model(images)
    loss, _ = criterion(raw, join_targets(q_gt, e_gt))
    return loss.sum() / images.shape[0], None, None, raw


def decoded(raw):
    # In eval mode, standard Detect returns (decoded, training_output).
    result = raw[0] if isinstance(raw, tuple) else raw
    if not torch.is_tensor(result) or result.ndim != 3:
        raise RuntimeError(f"Unexpected decoded Detect output: {type(result)}")
    return result.float()


def global_predictions(raw, architecture):
    """Map both heads into a common global 9-class score vector for NMS."""
    if architecture == "single":
        result = decoded(raw).clone()
        if result.shape[1] != 4 + len(NAMES):
            raise RuntimeError(f"Unexpected single-head shape: {result.shape}")
    else:
        q, e = map(decoded, raw)
        if q.shape[1] != 5 or e.shape[1] != 4 + len(ELEMENT_NAMES):
            raise RuntimeError(f"Unexpected dual-head shapes: {q.shape}, {e.shape}")
        q_global = q.new_zeros((q.shape[0], 4 + len(NAMES), q.shape[2]))
        e_global = e.new_zeros((e.shape[0], 4 + len(NAMES), e.shape[2]))
        q_global[:, :4] = q[:, :4]
        q_global[:, 4:5] = q[:, 4:5]
        e_global[:, :4] = e[:, :4]
        e_global[:, 5:] = e[:, 4:]
        result = torch.cat((q_global, e_global), dim=2)
    result[:, 4 + IGNORED] = 0  # instruction cannot enter evaluation
    if not torch.isfinite(result).all():
        raise RuntimeError("Nonfinite decoded predictions.")
    return result


def original_boxes(boxes, target):
    """Undo STEP 6 letterboxing and clip to the source page dimensions."""
    boxes = boxes.detach().float().cpu().clone()
    sx, sy = target["scale_xy"]
    px, py = target["pad_xy"]
    h, w = target["original_size"]
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / sx).clamp(0, w)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / sy).clamp(0, h)
    return boxes


def original_gt(target):
    labels = target["element_labels"].long()
    keep = labels != INSTRUCTION_ID
    q = target["question_boxes"]
    e = target["element_boxes"][keep]
    boxes = torch.cat((q, e))
    classes = torch.cat((torch.zeros(len(q), dtype=torch.long), labels[keep]+1))
    return original_boxes(boxes, target), classes, boxes


def result_metrics(tp, conf, pred_cls, target_cls, page_counts):
    """Official AP integration; present-class macro average, not micro average."""
    if len(target_cls) == 0:
        raise RuntimeError("Validation split contains no target annotations.")
    counts = Counter(int(x) for x in target_cls)
    pred_counts = Counter(int(x) for x in pred_cls)
    values = {}
    if len(conf) and bool(tp.any()):
        result = ap_per_class(tp, conf, pred_cls, target_cls, plot=False, names=NAMES)
        p, r, ap, ids = result[2], result[3], result[5], result[6]
        for i, cls in enumerate(ids):
            values[int(cls)] = [float(p[i]), float(r[i]), float(ap[i, 0]), float(ap[i].mean())]
    rows = []
    for cls in ACTIVE:
        if counts[cls]:
            p, r, ap50, ap95 = values.get(cls, [0.0]*4)
        else:
            p = r = ap50 = ap95 = None
        rows.append({"class_id": cls, "class_name": NAMES[cls],
                     "images": page_counts[cls], "instances": counts[cls],
                     "predictions_at_conf_0.001": pred_counts[cls],
                     "precision": p, "recall": r, "mAP50": ap50, "mAP50-95": ap95})
    valid = [v for v in rows if v["instances"] > 0]
    def average(items):
        return {k: float(np.mean([v[k] for v in items])) if items else None
                for k in ("precision", "recall", "mAP50", "mAP50-95")}
    return {"overall": average(valid),
            "question": average([v for v in valid if v["class_id"] == 0]),
            "element": average([v for v in valid if v["class_id"] != 0]),
            "classes": rows,
            "evaluated_classes": len(valid),
            "validation_instances": int(len(target_cls))}


def draw_preview(image, boxes, classes, scores, path):
    # Smaller labels than the default Ultralytics montage; parent boxes first.
    a = (image.detach().cpu().permute(1, 2, 0).numpy()*255).round().clip(0,255).astype(np.uint8)
    canvas = Image.fromarray(a)
    draw = ImageDraw.Draw(canvas)
    order = sorted(range(len(classes)), key=lambda i: (int(classes[i]) != 0, int(classes[i])))
    for i in order:
        cid = int(classes[i]); b = [float(x) for x in boxes[i]]
        color = COLORS[cid]
        draw.rectangle(b, outline=color, width=3 if cid == 0 else 1)
        label = NAMES[cid] if scores is None else f"{NAMES[cid]} {float(scores[i]):.2f}"
        px = max(0, min(canvas.width-1, int(b[0])))
        py = max(0, int(b[1])-12)
        draw.rectangle(draw.textbbox((px,py),label), fill=color)
        draw.text((px,py),label,fill="white")
    canvas.save(path)


@torch.no_grad()
def evaluate(model, criterion, loader, architecture, device, previews=None, retain_predictions=False):
    model.eval()
    all_tp, all_conf, all_cls, all_gt = [], [], [], []
    page_counts = Counter()
    loss_total = q_total = e_total = 0.0
    seen = 0
    predictions = []
    matcher = SimpleNamespace(iouv=THRESHOLDS, niou=len(THRESHOLDS))
    if previews is not None:
        previews.mkdir(parents=True, exist_ok=True)
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        loss, q, e, raw = forward_loss(model, criterion, images, targets, architecture)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite validation loss.")
        bs = len(targets)
        loss_total += float(loss) * bs
        if q is not None:
            q_total += float(q)*bs
            e_total += float(e)*bs
        merged = global_predictions(raw, architecture)
        detected = []

        for bi in range(merged.shape[0]):
            detected.extend(
                non_max_suppression(
                    merged[bi:bi+1],
                    conf_thres=CONF,
                    iou_thres=NMS_IOU,
                    classes=ACTIVE,
                    agnostic=False,
                    multi_label=True,
                    max_det=MAX_DET,
                    nc=len(NAMES),
                    max_time_img=30.0,
                )
            )
        if len(detected) != len(targets):
            raise RuntimeError("NMS batch size mismatch.")
        for bi, (det, target) in enumerate(zip(detected, targets)):
            det = det.detach().cpu().float()
            gt_boxes, gt_classes, gt_input = original_gt(target)
            pred_boxes = original_boxes(det[:, :4], target)
            pred_cls = det[:, 5].long()
            # Reuse the same matching implementation used by the Ultralytics
            # validator; both class and pairwise IoU must agree.
            if len(det) and len(gt_classes):
                iou = box_iou(gt_boxes, pred_boxes)
                matched = BaseValidator.match_predictions(
                    matcher, pred_cls, gt_classes, iou
                ).numpy().astype(bool)
            else:
                matched = np.zeros((len(det), len(THRESHOLDS)), dtype=bool)
            all_tp.append(matched)
            all_conf.append(det[:, 4].numpy())
            all_cls.append(pred_cls.numpy())
            all_gt.append(gt_classes.numpy())
            page_counts.update(set(gt_classes.tolist()))
            if retain_predictions:
                predictions.append({
                    "page_id": target["page_id"], "exam_id": target["exam_id"],
                    "original_size_hw": list(target["original_size"]),
                    "detections": [
                        {"class_id": int(c), "class_name": NAMES[int(c)],
                         "confidence": float(s), "bbox_xyxy": [float(x) for x in b]}
                        for b,s,c in zip(pred_boxes.tolist(), det[:,4].tolist(), pred_cls.tolist())
                    ],
                })
            if previews is not None and seen + bi < 8:
                keep = det[:,4] >= 0.25
                pid = target["page_id"]
                draw_preview(images[bi], gt_input, gt_classes, None, previews/f"{pid}_labels.png")
                draw_preview(images[bi], det[keep,:4], pred_cls[keep], det[keep,4],
                             previews/f"{pid}_pred.png")
        seen += bs
    metrics = result_metrics(
        np.concatenate(all_tp), np.concatenate(all_conf),
        np.concatenate(all_cls), np.concatenate(all_gt), page_counts
    )
    metrics["validation_pages"] = seen
    metrics["validation_loss"] = loss_total / seen
    metrics["validation_question_loss"] = q_total / seen if architecture == "dual" else None
    metrics["validation_element_loss"] = e_total / seen if architecture == "dual" else None
    return metrics, predictions


def train_epoch(model, criterion, loader, optimizer, epoch, args, device):
    model.train()
    sums = [0.0, 0.0, 0.0]
    seen = 0
    steps = len(loader)
    total_steps = args.epochs * steps
    warmup_steps = min(3*steps, total_steps)
    for step, (images, targets) in enumerate(loader):
        index = (epoch-1)*steps + step
        if index < warmup_steps:
            factor = 0.1 + 0.9*(index+1)/max(warmup_steps,1)
        else:
            phase = (index-warmup_steps)/max(total_steps-warmup_steps-1,1)
            factor = 1.0 - 0.99*phase
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * factor
        images = images.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss, q, e, _ = forward_loss(model, criterion, images, targets, args.architecture)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Nonfinite training loss at epoch {epoch}, step {step}.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        bs = len(targets)
        sums[0] += float(loss.detach())*bs
        if q is not None:
            sums[1] += float(q.detach())*bs
            sums[2] += float(e.detach())*bs
        seen += bs
        del loss, q, e, _
    return (sums[0]/seen, sums[1]/seen if args.architecture=="dual" else None,
            sums[2]/seen if args.architecture=="dual" else None)


def checkpoint(path, model, args, epoch, metrics):
    # Store state_dict only. The supplied trainer reconstructs the architecture.
    tmp = path.with_suffix(".tmp")
    torch.save({"model_state": model.state_dict(), "architecture": args.architecture,
                "epoch": epoch, "mAP50": metrics["overall"]["mAP50"],
                "mAP50-95": metrics["overall"]["mAP50-95"],
                "config": vars(args)}, tmp)
    os.replace(tmp, path)


def plot_results(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; results.csv still contains all metrics.")
        return
    x = [v["epoch"] for v in rows]
    fig, axs = plt.subplots(2, 2, figsize=(10,7))
    axs[0,0].plot(x,[v["train/loss"] for v in rows],label="train")
    axs[0,0].plot(x,[v["val/loss"] for v in rows],label="validation")
    axs[0,0].set_title("Detection loss"); axs[0,0].legend()
    for key,title,ax in (("metrics/mAP50","mAP50",axs[0,1]),
                         ("metrics/mAP50-95","mAP50-95",axs[1,0])):
        ax.plot(x,[v[key] for v in rows]); ax.set_title(title); ax.set_ylim(0,1)
    for key in ("metrics/precision","metrics/recall"):
        axs[1,1].plot(x,[v[key] for v in rows],label=key.split("/")[-1])
    axs[1,1].set_ylim(0,1); axs[1,1].legend()
    for ax in axs.flat: ax.set_xlabel("Epoch"); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("dual","single"), default="dual")
    parser.add_argument("--weights", default="yolo11m.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=736)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.height, args.width, args.patience) <= 0 or args.lr <= 0:
        raise ValueError("Positive hyperparameters required.")
    if args.height % 32 or args.width % 32:
        raise ValueError("Input dimensions must be divisible by 32.")
    if not Path(args.weights).is_file():
        raise FileNotFoundError(args.weights)
    if tuple(ELEMENT_CLASSES) != ELEMENT_NAMES:
        raise RuntimeError("Unexpected class mapping in STEP 6.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    device = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    run = ROOT/"results/step9_training"/args.run_name
    if run.exists():
        raise FileExistsError(f"Run exists: {run}; choose a new --run-name.")
    data = ROOT/"data/hierarchical"
    size = (args.height,args.width)
    train = HierarchicalPageDataset(data,"train",size)
    val = HierarchicalPageDataset(data,"valid",size)
    batch_args = dict(batch_size=args.batch_size, num_workers=0,
                      pin_memory=device.type=="cuda", collate_fn=collate_pages)
    train_loader = DataLoader(train,shuffle=True,generator=torch.Generator().manual_seed(args.seed),**batch_args)
    val_loader = DataLoader(val,shuffle=False,**batch_args)
    model = make_model(args.architecture,args.weights).to(device)
    criterion = make_criterion(model,args.architecture)
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 5e-4},
         {"params": no_decay,"weight_decay": 0.0}], lr=args.lr
    )
    run.mkdir(parents=True,exist_ok=False)
    (run/"weights").mkdir()
    config = {**vars(args),"train_pages":len(train),"val_pages":len(val),
              "parameters":sum(p.numel() for p in model.parameters()),
              "torch":torch.__version__,"ultralytics":ultralytics.__version__,
              "optimizer":"AdamW","weight_decay":5e-4,"precision":"FP32",
              "warmup_epochs":3,"gradient_clip_norm":10.0,
              "augmentation":"none; fixed STEP6 letterbox 1024x736 by default",
              "hierarchy_weight":0.0,"active_classes":ACTIVE,
              "class_names":NAMES,"conf":CONF,"nms_iou":NMS_IOU,"max_det":MAX_DET}
    (run/"args.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(json.dumps(config,indent=2),flush=True)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows=[]; best=-1.0; best_epoch=0; start=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        train_loss,q_loss,e_loss = train_epoch(model,criterion,train_loader,optimizer,epoch,args,device)
        metrics,_ = evaluate(model,criterion,val_loader,args.architecture,device)
        overall = metrics["overall"]
        row={"epoch":epoch,"time":time.perf_counter()-start,"train/loss":train_loss,
             "train/question_loss":q_loss,"train/element_loss":e_loss,
             "val/loss":metrics["validation_loss"],
             "val/question_loss":metrics["validation_question_loss"],
             "val/element_loss":metrics["validation_element_loss"],
             "metrics/precision":overall["precision"],"metrics/recall":overall["recall"],
             "metrics/mAP50":overall["mAP50"],"metrics/mAP50-95":overall["mAP50-95"],
             "lr":optimizer.param_groups[0]["lr"]}
        rows.append(row)
        file=run/"results.csv"
        with file.open("a",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            if epoch==1: writer.writeheader()
            writer.writerow(row)
        score=overall["mAP50-95"]
        if score is None or not math.isfinite(score):
            raise RuntimeError("Invalid validation mAP.")
        if score > best:
            best=score; best_epoch=epoch
            checkpoint(run/"weights/best.pt",model,args,epoch,metrics)
            (run/"best_metrics.json").write_text(
                json.dumps({"epoch":epoch,**metrics},indent=2),encoding="utf-8"
            )
        checkpoint(run/"weights/last.pt",model,args,epoch,metrics)
        print(f"Epoch {epoch:03d}/{args.epochs} | train={train_loss:.4f} | "
              f"val={row['val/loss']:.4f} | mAP50={overall['mAP50']:.4f} | "
              f"mAP50-95={score:.4f} | best_epoch={best_epoch}",flush=True)
        if epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}",flush=True); break
    # Evaluate the retained best state and save original-page predictions.
    best_checkpoint=torch.load(run/"weights/best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(best_checkpoint["model_state"],strict=True)
    metrics,preds=evaluate(model,criterion,val_loader,args.architecture,device,
                           previews=run/"previews",retain_predictions=True)
    summary={"status":"PASS","architecture":args.architecture,"best_epoch":best_epoch,
             "completed_epochs":len(rows),"parameters":config["parameters"],
             "hierarchy_weight":0.0,
             "peak_allocated_mib":torch.cuda.max_memory_allocated(device)/1024**2 if device.type=="cuda" else None,
             **metrics}
    (run/"best_metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (run/"predictions.json").write_text(json.dumps({"coordinate_space":"original_page_xyxy_pixels",
                     "confidence_threshold":CONF,"class_mapping":NAMES,"pages":preds},indent=2),
                     encoding="utf-8")
    plot_results(rows,run/"results.png")
    print(json.dumps(summary,indent=2),flush=True)
    print("STEP 9 TRAINING COMPLETE",flush=True)


if __name__ == "__main__":
    main()
