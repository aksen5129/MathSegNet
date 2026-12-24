"""MathSegNet STEP 9: shared YOLO11m features, two independent Detect heads.

The two task losses are independent. No hierarchy regularizer is applied here.
Compatible pretrained tensors are copied into both new heads.
"""
from pathlib import Path
from types import SimpleNamespace
import inspect
import sys

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.modules import Detect
from ultralytics.utils.loss import v8DetectionLoss

sys.path.insert(0, str(Path(__file__).resolve().parent / "backbones"))
from shared_yolo import SharedYOLOBackbone

ELEMENT_NAMES = (
    "equation", "geometry", "graph", "instruction",
    "question_choice", "question_number", "table", "text",
)
INSTRUCTION_ID = ELEMENT_NAMES.index("instruction")
CHANNELS = (256, 512, 512)  # verified YOLO11m P3/P4/P5
STRIDES = (8, 16, 32)


def create_head(source, num_classes):
    """Construct a separate Detect head and transfer shape-compatible weights."""
    legacy = bool(getattr(source, "legacy", False))
    previous_legacy = Detect.legacy
    kwargs = {"nc": num_classes, "ch": CHANNELS}
    signature = inspect.signature(Detect.__init__).parameters
    if "reg_max" in signature:
        kwargs["reg_max"] = int(source.reg_max)
    if "end2end" in signature:
        kwargs["end2end"] = False
    Detect.legacy = legacy
    try:
        head = Detect(**kwargs)
    finally:
        Detect.legacy = previous_legacy
    head.legacy = legacy
    if int(head.reg_max) != int(source.reg_max):
        raise RuntimeError("Source and new head regression bins differ.")
    # Detect.stride is often a plain tensor; register it so .to(device)
    # moves it together with the model before creating the loss objects.
    strides = source.stride.detach().float().cpu().clone()
    if tuple(int(s) for s in strides) != STRIDES:
        raise RuntimeError(f"Unexpected YOLO strides: {strides.tolist()}")
    del head.stride
    head.register_buffer("stride", strides, persistent=False)
    head.bias_init()
    original = source.state_dict()
    new = head.state_dict()
    # A different number of classes requires new final classifier weights.
    matched = {k: v for k, v in original.items()
               if k in new and tuple(v.shape) == tuple(new[k].shape)}
    head.load_state_dict(matched, strict=False)
    # At least the pretrained regression branches must have transferred.
    if not any(k.startswith("cv2.") for k in matched):
        raise RuntimeError("No compatible pretrained box-branch tensors.")
    return head, {"transferred_tensors": len(matched),
                  "total_state_tensors": len(new),
                  "new_tensors": sorted(set(new) - set(matched))}


class DualHeadYOLO(nn.Module):
    """One backbone/neck forward, two independent YOLO Detect forwards."""
    def __init__(self, weights="yolo11m.pt"):
        super().__init__()
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Expected local pretrained checkpoint: {weights}")
        source_model = YOLO(str(weights)).model.float().cpu()
        source = source_model.model[-1]
        if not isinstance(source, Detect) or getattr(source, "end2end", False):
            raise TypeError("Expected a standard non-end-to-end YOLO11 Detect checkpoint.")
        self.backbone = SharedYOLOBackbone(source_model=source_model)
        self.question_head, q_transfer = create_head(source, 1)
        self.element_head, e_transfer = create_head(source, len(ELEMENT_NAMES))
        self.transfer = {"question": q_transfer, "element": e_transfer}

    def forward(self, image):
        features = self.backbone(image)
        if tuple(features) != ("P3", "P4", "P5"):
            raise RuntimeError("Unexpected feature ordering.")
        if tuple(f.shape[1] for f in features.values()) != CHANNELS:
            raise RuntimeError("Use the verified YOLO11m backbone, not YOLO11n.")
        # Separate list objects, same shared tensors. Some Detect versions
        # replace list entries during their forward methods.
        q = self.question_head(list(features.values()))
        e = self.element_head(list(features.values()))
        return q, e, features


class HeadLossView:
    """Minimal model interface consumed by Ultralytics v8DetectionLoss."""
    def __init__(self, head):
        self.head = head
        self.model = [head]
        self.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, cls_pw=0.0)
        self.class_weights = None

    def parameters(self):
        return self.head.parameters()


def _xyxy_to_xywh_normalized(boxes, height, width):
    boxes = boxes.float()
    x1, y1, x2, y2 = boxes.unbind(-1)
    norm = torch.stack(((x1+x2)/(2*width), (y1+y2)/(2*height),
                        (x2-x1)/width, (y2-y1)/height), dim=-1)
    if not torch.isfinite(norm).all() or (norm < 0).any() or (norm > 1).any():
        raise ValueError("Invalid normalized target boxes.")
    if (norm[:, 2:] <= 0).any():
        raise ValueError("Nonpositive normalized box size.")
    return norm


def detection_batches(targets, image_shape, device):
    """Prepare separate YOLO batches from the existing STEP 6 annotations.

    Element class IDs remain 0..7. Instruction (3) has no positive targets;
    all other indices are preserved. Parent IDs are retained in STEP 6 targets
    for STEP 10, but intentionally do not affect the STEP 9 losses.
    """
    height, width = map(int, image_shape[-2:])
    parts = {"q": [[], [], []], "e": [[], [], []]}
    for i, target in enumerate(targets):
        if tuple(target["input_size"]) != (height, width):
            raise ValueError("Image and target input shape differ.")
        q = target["question_boxes"]
        el = target["element_labels"].long()
        eb = target["element_boxes"]
        if len(el) != len(eb):
            raise ValueError("Element label count mismatch.")
        if (el < 0).any() or (el >= len(ELEMENT_NAMES)).any():
            raise ValueError("Invalid element class ID.")
        keep = el != INSTRUCTION_ID
        for name, boxes, labels in (
            ("q", q, torch.zeros(len(q), dtype=torch.long)),
            ("e", eb[keep], el[keep]),
        ):
            parts[name][0].append(torch.full((len(boxes),), i, dtype=torch.float32))
            parts[name][1].append(labels.reshape(-1, 1).float())
            parts[name][2].append(_xyxy_to_xywh_normalized(boxes, height, width))
    return tuple({
        "batch_idx": torch.cat(parts[name][0]).to(device),
        "cls": torch.cat(parts[name][1]).to(device),
        "bboxes": torch.cat(parts[name][2]).to(device),
    } for name in ("q", "e"))


def _component_dict(items):
    if isinstance(items, dict):
        return {str(k): float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
                for k, v in items.items()}
    values = items.detach().flatten().cpu().tolist()
    if len(values) != 3:
        raise RuntimeError(f"Unexpected YOLO loss components: {values}")
    return dict(zip(("box_loss", "cls_loss", "dfl_loss"), values))


class JointDetectionLoss:
    """Use the same YOLO detection loss separately for each head."""
    def __init__(self, model):
        # Instantiate after model.to(device) so stride and assigner match CUDA.
        self.question = v8DetectionLoss(HeadLossView(model.question_head))
        self.element = v8DetectionLoss(HeadLossView(model.element_head))

    def __call__(self, q_preds, e_preds, q_batch, e_batch, batch_size):
        q, q_items = self.question(q_preds, q_batch)
        e, e_items = self.element(e_preds, e_batch)
        # Ultralytics loss multiplies by batch size; use per-image loss for
        # this custom optimizer. Supports scalar or three-component vector.
        q = q.sum() / batch_size
        e = e.sum() / batch_size
        return q, e, _component_dict(q_items), _component_dict(e_items)
