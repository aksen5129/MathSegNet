"""STEP 10-3: real CUDA forward/backward diagnostic, without modifying checkpoints."""
import argparse
import json
import sys
from pathlib import Path

import torch
import ultralytics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "datasets"))

from dual_head_yolo import DualHeadYOLO, detection_batches
from hierarchical_page_dataset import HierarchicalPageDataset, collate_pages
from hierarchy_loss import HierarchyCriterion, boundary_penalty


def unit_check(device):
    q_gt = torch.tensor([[0., 0., 100., 100.]], device=device)
    e_gt = torch.tensor([[10., 10., 101., 40.]], device=device)
    assert boundary_penalty(e_gt, q_gt, e_gt, q_gt).item() == 0
    e = torch.tensor([[10., 10., 120., 40.]], device=device, requires_grad=True)
    q = q_gt.clone().requires_grad_()
    loss = boundary_penalty(e, q, e_gt, q_gt).mean()
    loss.backward()
    assert loss.item() > 0 and e.grad.abs().sum() > 0 and q.grad.abs().sum() > 0
    # Disjoint predicted boxes still provide a usable gradient.
    outside = torch.tensor([[150., 10., 170., 40.]], device=device, requires_grad=True)
    disjoint = boundary_penalty(outside, q.detach(), e_gt, q_gt).mean()
    disjoint.backward()
    assert disjoint.item() > 0 and outside.grad.abs().sum() > 0
    return {"gt_boundary_tolerated": True, "positive_violation_gradient": True,
            "disjoint_violation_gradient": True}


def norm(grads):
    values = [g.detach().float().square().sum() for g in grads if g is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolo11m.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pages", type=int, default=2)
    parser.add_argument("--run-name", default="step10_hierarchy_check_01")
    args = parser.parse_args()
    if not 1 <= args.pages <= 4:
        raise ValueError("--pages must be 1..4.")
    torch.manual_seed(42)
    device = torch.device(args.device)
    out = ROOT / "results" / "hierarchy" / args.run_name
    if out.exists():
        raise FileExistsError(out)
    unit = unit_check(device)
    data = HierarchicalPageDataset(ROOT / "data" / "hierarchical", "train", (1024, 736))
    images, targets = collate_pages([data[i] for i in range(min(args.pages, len(data)))])
    images = images.to(device)
    model = DualHeadYOLO(args.weights).to(device).train()
    criterion = HierarchyCriterion(model)
    q_raw, e_raw, _ = model(images)
    q_batch, e_batch = detection_batches(targets, images.shape, device)
    q, e, h, counts = criterion(q_raw, e_raw, q_batch, e_batch, targets)

    # Verify detection loss is unchanged from the STEP 9 native wrapper.
    with torch.no_grad():
        q0, e0, _, _ = criterion.det(q_raw, e_raw, q_batch, e_batch, len(targets))
    unchanged = bool(torch.allclose(q, q0, rtol=1e-5, atol=1e-5) and
                     torch.allclose(e, e0, rtol=1e-5, atol=1e-5))
    groups = {"backbone_neck": model.backbone, "question_head": model.question_head,
              "element_head": model.element_head}
    params = {k: [p for p in module.parameters() if p.requires_grad] for k, module in groups.items()}
    flat = [p for ps in params.values() for p in ps]
    gradients = torch.autograd.grad(h, flat, allow_unused=True, retain_graph=True)
    grad_norms, offset = {}, 0
    for k, ps in params.items():
        grad_norms[k] = norm(gradients[offset:offset+len(ps)])
        offset += len(ps)
    weight = 1.0  # Diagnostic only; no fitting on validation.
    joint = q + e + weight * h
    joint.backward()
    finite_joint = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in flat)
    passed = (unchanged and counts["matched_pairs"] > 0 and
              bool(torch.isfinite(joint)) and h.item() > 0 and
              finite_joint and all(x > 0 for x in grad_norms.values()))
    report = {"status": "PASS" if passed else "FAIL", "torch": torch.__version__,
              "ultralytics": ultralytics.__version__, "device": str(device),
              "pages": [t["page_id"] for t in targets],
              "synthetic_checks": unit, **counts,
              "pair_coverage": counts["matched_pairs"] / max(counts["eligible_pairs"], 1),
              "question_loss": float(q.detach()), "element_loss": float(e.detach()),
              "hierarchy_loss": float(h.detach()), "joint_loss": float(joint.detach()),
              "diagnostic_hierarchy_weight": weight, "gt_margin_pixels": 1.0,
              "step9_detection_loss_unchanged": unchanged,
              "hierarchy_only_gradient_norms": grad_norms,
              "joint_gradients_finite": finite_joint, "optimizer_steps": 0}
    out.mkdir(parents=True)
    (out / "hierarchy_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise RuntimeError("Hierarchy diagnostic failed; inspect report before training.")


if __name__ == "__main__":
    main()
