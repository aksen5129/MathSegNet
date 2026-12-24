"""STEP 7: YOLO11 Backbone + Neck, without its original prediction head."""
from pathlib import Path
import torch
from torch import nn


class SharedYOLOBackbone(nn.Module):
    names = ('P3', 'P4', 'P5')
    strides = (8, 16, 32)

    def __init__(self, weights='yolo11n.pt', *, source_model=None):
        super().__init__()
        if source_model is None:
            from ultralytics import YOLO
            # A bare official checkpoint name may be downloaded by Ultralytics.
            if str(weights) != 'yolo11n.pt' and not Path(weights).is_file():
                raise FileNotFoundError(weights)
            source_model = YOLO(str(weights)).model
        source_model.float()
        layers = list(source_model.model)
        if len(layers) != 24 or layers[-1].__class__.__name__ not in ('Detect', 'Segment'):
            raise ValueError('Expected standard 24-layer YOLO11 Detect/Segment graph.')
        self.output_indices = tuple(layers[-1].f)
        if self.output_indices != (16, 19, 22):
            raise ValueError(f'Unexpected head inputs: {self.output_indices}')
        if any(getattr(m, 'i', None) != i for i,m in enumerate(layers)):
            raise ValueError('Unexpected layer indexing in checkpoint.')
        self.layers = nn.ModuleList(layers[:-1])
        # Keep only tensors needed by skip connections and the three outputs.
        self.keep = set(self.output_indices)
        for i, m in enumerate(self.layers):
            for j in ([m.f] if isinstance(m.f, int) else m.f):
                if j != -1:
                    self.keep.add(j if j >= 0 else i + j)
        self.requires_grad_(True)  # Ultralytics loaded weights may be frozen.

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or any(s % 32 for s in x.shape[-2:]):
            raise ValueError('Expected BCHW RGB with H and W divisible by 32.')
        cache = []
        for i, m in enumerate(self.layers):
            f = m.f
            if isinstance(f, int):
                inp = x if f == -1 else cache[f]
            else:
                inp = [x if j == -1 else cache[j] for j in f]
            x = m(inp)
            cache.append(x if i in self.keep else None)
        return {name: cache[i] for name, i in zip(self.names, self.output_indices)}
