"""STEP 9-2: real-data dual detection smoke test, exactly one optimizer step."""
import argparse
import json
import math
from pathlib import Path
import sys

import torch
import ultralytics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "datasets"))
from dual_head_yolo import (
    DualHeadYOLO, JointDetectionLoss, detection_batches, ELEMENT_NAMES,
    INSTRUCTION_ID, STRIDES,
)
from hierarchical_page_dataset import (
    HierarchicalPageDataset, collate_pages, ELEMENT_CLASSES,
)


def finite_positive(value, label):
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"{label} must be finite and positive: {value}")


def choose_real_pages(data, batch_size):
    selected = []
    for i, row in enumerate(data.rows):
        if int(row["questions"]) > 0 and int(row["elements"]) > 0:
            item = data[i]
            if (item[1]["element_labels"] != INSTRUCTION_ID).any():
                selected.append(item)
                if len(selected) == batch_size:
                    return collate_pages(selected)
    raise RuntimeError("Not enough training pages with both task targets.")


def raw_shape(pred, nc, batch_size, anchor_count, reg_max):
    """Check new (dict) and legacy (list-of-feature-map) raw formats."""
    if isinstance(pred, dict):
        box, score = pred["boxes"], pred["scores"]
        expected_box = (batch_size, 4*reg_max, anchor_count)
        expected_score = (batch_size, nc, anchor_count)
        if tuple(box.shape) != expected_box or tuple(score.shape) != expected_score:
            raise RuntimeError(f"Unexpected Detect output: {box.shape}, {score.shape}")
        if not torch.isfinite(box).all() or not torch.isfinite(score).all():
            raise RuntimeError("Nonfinite Detect logits.")
        return {"boxes": list(box.shape), "scores": list(score.shape)}
    if isinstance(pred, (list, tuple)):
        count = sum(t.shape[2]*t.shape[3] for t in pred)
        if count != anchor_count or any(
            t.shape[0] != batch_size or t.shape[1] != nc+4*reg_max
            or not torch.isfinite(t).all() for t in pred
        ):
            raise RuntimeError("Unexpected legacy Detect output.")
        return {"maps": [list(t.shape) for t in pred]}
    raise TypeError(f"Unexpected training output type: {type(pred)}")


def decoded_shape(pred, nc, batch_size, count):
    decoded = pred[0] if isinstance(pred, tuple) else pred
    if not torch.is_tensor(decoded) or tuple(decoded.shape) != (batch_size, 4+nc, count):
        raise RuntimeError(f"Unexpected inference output: {type(decoded)}, {getattr(decoded, 'shape', None)}")
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Nonfinite inference predictions.")
    if (decoded[:, 2:4] < 0).any():
        raise RuntimeError("Negative decoded width/height.")
    return list(decoded.shape)


def update_probe(module, name):
    """Choose a parameter with a finite, nonzero actual task gradient."""
    selected = None
    for param in module.parameters():
        if param.grad is not None:
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Nonfinite gradient in {name}.")
            if selected is None and param.grad.abs().max().item() > 0:
                selected = param
    if selected is None:
        raise RuntimeError(f"No nonzero parameter gradient in {name}.")
    return selected, selected.detach().clone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolo11m.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=736)
    parser.add_argument("--run-name", default="step9_dual_check_01")
    args = parser.parse_args()

    if args.batch_size < 1 or min(args.height, args.width) < 32:
        raise ValueError("Invalid batch size or input size.")
    if args.height % 32 or args.width % 32:
        raise ValueError("Height and width must be divisible by 32.")
    if tuple(ELEMENT_CLASSES) != ELEMENT_NAMES:
        raise ValueError("STEP 6 class IDs differ from expected mapping.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    run = ROOT / "results/dual_head" / args.run_name
    if run.exists():
        raise FileExistsError(f"Run exists: {run}. Choose another --run-name.")
    data_root = ROOT / "data/hierarchical"
    size = (args.height, args.width)
    train = HierarchicalPageDataset(data_root, "train", size)
    valid = HierarchicalPageDataset(data_root, "valid", size)
    images, targets = choose_real_pages(train, args.batch_size)
    images = images.to(device)
    qb, eb = detection_batches(targets, images.shape, device)
    if len(qb["cls"]) == 0 or len(eb["cls"]) == 0:
        raise RuntimeError("Expected both tasks to have real ground truth.")
    if (eb["cls"] == INSTRUCTION_ID).any():
        raise RuntimeError("Instruction was not excluded.")

    model = DualHeadYOLO(args.weights).to(device)
    criterion = JointDetectionLoss(model)
    # A single diagnostic step; not the optimizer schedule for final training.
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4
    )
    model.train()
    calls = [0]
    hook = model.backbone.register_forward_hook(
        lambda *_: calls.__setitem__(0, calls[0] + 1)
    )
    try:
        q_pred, e_pred, feats = model(images)
    finally:
        hook.remove()
    if calls[0] != 1:
        raise RuntimeError(f"Expected one shared forward call, got {calls[0]}.")
    anchor_count = sum((args.height//s)*(args.width//s) for s in STRIDES)
    shapes = {
        "question": raw_shape(q_pred, 1, args.batch_size, anchor_count,
                              model.question_head.reg_max),
        "element": raw_shape(e_pred, len(ELEMENT_NAMES), args.batch_size,
                             anchor_count, model.element_head.reg_max),
    }
    qloss, eloss, q_components, e_components = criterion(
        q_pred, e_pred, qb, eb, args.batch_size
    )
    for value, label in ((qloss.item(), "question_loss"),
                         (eloss.item(), "element_loss")):
        finite_positive(value, label)
    for label, items in (("question", q_components), ("element", e_components)):
        if not all(math.isfinite(v) for v in items.values()):
            raise RuntimeError(f"Nonfinite components for {label}: {items}")
        # On the selected nonempty pages, a positive regression loss gives
        # evidence of actual box supervision, not only background BCE.
        finite_positive(items["box_loss"], f"{label}/box_loss")

    shared = next(p for p in model.backbone.layers[0].parameters()
                  if p.requires_grad and p.ndim == 4)
    gq = torch.autograd.grad(qloss, shared, retain_graph=True)[0]
    ge = torch.autograd.grad(eloss, shared, retain_graph=True)[0]
    optimizer.zero_grad(set_to_none=True)
    joint = qloss + eloss
    joint.backward()
    gj = shared.grad
    for label, grad in (("question", gq), ("element", ge), ("joint", gj)):
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError(f"Nonfinite or absent shared gradient: {label}")
        finite_positive(grad.norm().item(), label + "_shared_grad_norm")
    expected = gq.double() + ge.double()
    actual = gj.double()
    rel_error = (actual-expected).norm().item() / max(
        expected.norm().item(), actual.norm().item(), 1e-12
    )
    if not math.isfinite(rel_error) or rel_error > 1e-3:
        raise RuntimeError(f"Joint gradient residual too large: {rel_error}")

    probes = {name: update_probe(module, name) for name, module in (
        ("backbone", model.backbone), ("question_head", model.question_head),
        ("element_head", model.element_head),
    )}
    optimizer.step()
    changed = {n: not torch.equal(p.detach(), before) for n, (p, before) in probes.items()}
    if not all(changed.values()):
        raise RuntimeError(f"Parameters failed to update: {changed}")

    # Verify evaluation decoding on one validation page without optimization.
    model.eval()
    with torch.no_grad():
        val_image, val_target = valid[0]
        vq, ve, _ = model(val_image.unsqueeze(0).to(device))
        inference_shapes = {
            "question": decoded_shape(vq, 1, 1, anchor_count),
            "element": decoded_shape(ve, len(ELEMENT_NAMES), 1, anchor_count),
        }

    num = lambda module: sum(p.numel() for p in module.parameters())
    report = {
        "status": "PASS",
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "device": str(device), "weights": str(args.weights),
        "input_size": list(size), "train_pages": [t["page_id"] for t in targets],
        "validation_page": val_target["page_id"],
        "train_dataset_pages": len(train), "validation_dataset_pages": len(valid),
        "parameters": {"backbone_neck": num(model.backbone),
                       "question_head": num(model.question_head),
                       "element_head": num(model.element_head), "total": num(model)},
        "pretrained_transfer": model.transfer,
        "class_mapping": {"question": {"0": "question_region"},
                          "element": dict(enumerate(ELEMENT_NAMES)),
                          "excluded_element_class_id": INSTRUCTION_ID,
                          "excluded_class_name": "instruction"},
        "question_targets": int(len(qb["cls"])),
        "element_targets": int(len(eb["cls"])),
        "instruction_targets": 0,
        "shared_forward_calls": calls[0],
        "feature_shapes": {k: list(v.shape) for k, v in feats.items()},
        "training_output_shapes": shapes,
        "inference_output_shapes": inference_shapes,
        "loss": {"question": qloss.item(), "element": eloss.item(),
                 "joint": joint.item(), "question_components": q_components,
                 "element_components": e_components,
                 "hierarchy_weight": 0.0},
        "gradient": {"question_shared_norm": gq.norm().item(),
                     "element_shared_norm": ge.norm().item(),
                     "joint_shared_norm": gj.norm().item(),
                     "relative_residual": rel_error,
                     "gradient_sum_matches": True},
        "parameters_changed_after_step": changed,
        "optimizer_steps": 1,
        "checkpoint_saved": False,
    }
    if device.type == "cuda":
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
    run.mkdir(parents=True, exist_ok=False)
    (run/"dual_head_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print("DUAL HEAD DETECTION CHECK PASSED")


if __name__ == "__main__":
    main()
