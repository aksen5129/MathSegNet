"""STEP 10: GT-aware, differentiable parent-child boundary consistency.

Reuses STEP 9's YOLO losses and native positive assignment. No NMS, no
extra learnable parameters, no validation-label-dependent inference.
"""
import torch
from dual_head_yolo import JointDetectionLoss, INSTRUCTION_ID


def edge_offsets(e, q):
    # Positive means the element extends beyond the corresponding parent edge.
    return torch.cat((q[..., :2] - e[..., :2], e[..., 2:] - q[..., 2:]), -1)


def boundary_penalty(e, q, e_gt, q_gt, margin_px=1.0):
    # Annotation-specific allowances; GT and margin are in input-image pixels.
    allowed = edge_offsets(e_gt, q_gt).relu() + margin_px
    wh = (e_gt[..., 2:] - e_gt[..., :2]).clamp_min(8.0)
    scale = torch.cat((wh, wh), -1)
    return ((edge_offsets(e, q) - allowed).relu() / scale).mean(dim=-1)


def aligned_iou(a, b):
    inter = (torch.minimum(a[:, 2:], b[:, 2:]) -
             torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    bb = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter / (aa + bb - inter).clamp_min(1e-9)


def one_box_per_gt(pred, fg, gt_idx, assigned_boxes, gt):
    """Pick highest-IoU native positive for each GT (selection is detached)."""
    n = len(gt)
    pos = fg.nonzero(as_tuple=True)[0]
    if n == 0 or len(pos) == 0:
        return pred.new_zeros((n, 4)), torch.zeros(n, dtype=torch.bool, device=pred.device)
    ids = gt_idx[pos].long()
    if bool(((ids < 0) | (ids >= n)).any()):
        raise RuntimeError("YOLO assignment index is not local to its image.")
    # Verify native assignment order rather than silently connecting wrong parents.
    if not torch.allclose(assigned_boxes[pos].float(), gt[ids].float(),
                          atol=0.02, rtol=1e-5):
        raise RuntimeError("YOLO assignment GT order or coordinate mismatch.")
    with torch.no_grad():
        quality = aligned_iou(pred[pos].detach(), gt[ids])
        mask = torch.arange(n, device=pred.device)[:, None] == ids[None, :]
        valid = mask.any(dim=1)
        best = quality[None, :].expand(n, -1).masked_fill(~mask, -1).argmax(1)
    return pred[pos[best]], valid


class HierarchyCriterion:
    def __init__(self, model, margin_px=1.0):
        if margin_px < 0:
            raise ValueError("margin_px must be nonnegative.")
        self.det = JointDetectionLoss(model)
        self.margin_px = float(margin_px)

    @staticmethod
    def _head(loss_fn, raw, batch):
        # Same native gain-scaled loss as STEP 9 after batch-size normalization.
        if not hasattr(loss_fn, "get_assigned_targets_and_loss"):
            raise RuntimeError("Expected the STEP 9 Ultralytics 8.4.x loss API.")
        raw = raw[1] if isinstance(raw, tuple) else raw
        if not isinstance(raw, dict) or not {"boxes", "scores", "feats"} <= raw.keys():
            raise RuntimeError("Unexpected raw Detect output schema.")
        assignment, loss, _ = loss_fn.get_assigned_targets_and_loss(raw, batch)
        fg, idx, gt_boxes, anchors, stride = assignment
        # Decode from raw regression logits again WITHOUT detach, in pixel xyxy.
        pred = loss_fn.bbox_decode(anchors, raw["boxes"].permute(0, 2, 1).contiguous()) * stride
        return loss.sum(), pred, fg, idx, gt_boxes

    def __call__(self, q_raw, e_raw, q_batch, e_batch, targets):
        q_loss, q_pred, q_fg, q_idx, q_assigned = self._head(self.det.question, q_raw, q_batch)
        e_loss, e_pred, e_fg, e_idx, e_assigned = self._head(self.det.element, e_raw, e_batch)
        penalties = []
        eligible, matched = 0, 0
        device = q_pred.device
        for i, target in enumerate(targets):
            q_gt = target["question_boxes"].to(device).float()
            keep = target["element_labels"] != INSTRUCTION_ID
            e_gt = target["element_boxes"][keep].to(device).float()
            parent = target["element_parent_indices"][keep].to(device).long()
            qp, q_ok = one_box_per_gt(q_pred[i], q_fg[i], q_idx[i], q_assigned[i], q_gt)
            ep, e_ok = one_box_per_gt(e_pred[i], e_fg[i], e_idx[i], e_assigned[i], e_gt)
            if bool((parent >= len(q_gt)).any()):
                raise RuntimeError("Parent index outside question annotations.")
            eligible += int((parent >= 0).sum())
            if not len(q_gt) or not len(e_gt):
                continue
            safe_parent = parent.clamp_min(0)
            use = (parent >= 0) & e_ok & q_ok[safe_parent]
            matched += int(use.sum())
            if bool(use.any()):
                p = safe_parent[use]
                penalties.append(boundary_penalty(ep[use], qp[p], e_gt[use], q_gt[p],
                                                  self.margin_px))
        # Differentiable zero when no matched positive pair exists in a batch.
        h_loss = torch.cat(penalties).mean() if penalties else (q_pred.sum() + e_pred.sum()) * 0
        return q_loss, e_loss, h_loss, {"eligible_pairs": eligible, "matched_pairs": matched}
