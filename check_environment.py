
import sys
import torch
import torchvision
import cv2
import pymupdf
import numpy as np
import matplotlib
import pandas
import scipy
import sklearn
import skimage
import ultralytics

print("=" * 50)
print("MathSegNet Environment Check")
print("=" * 50)

print("Python Path:", sys.executable)
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("CUDA Version:", torch.version.cuda)

assert torch.cuda.is_available(), "CUDA is not available"

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))

memory = torch.cuda.get_device_properties(0)
print("VRAM:", round(memory.total_memory / 1024**3, 2), "GB")

print("\n=== Library Check ===")

print("OpenCV:", cv2.__version__)
print("PyMuPDF:", pymupdf.__version__)
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Pandas:", pandas.__version__)
print("SciPy:", scipy.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Scikit-image:", skimage.__version__)
print("Ultralytics:", ultralytics.__version__)


# Conv1D Test
print("\n=== Conv1D Test ===")

x1 = torch.randn(1, 1, 256).to(device)

conv1 = torch.nn.Conv1d(
    in_channels=1,
    out_channels=16,
    kernel_size=3,
    padding=1
).to(device)

y1 = conv1(x1)
y1.mean().backward()

print("Input:", x1.shape)
print("Output:", y1.shape)
print("Backward:", conv1.weight.grad is not None)


# Conv2D Test
print("\n=== Conv2D Test ===")

x2 = torch.randn(1, 3, 256, 256).to(device)

conv2 = torch.nn.Conv2d(
    in_channels=3,
    out_channels=32,
    kernel_size=3,
    padding=1
).to(device)

y2 = conv2(x2)
y2.mean().backward()

print("Input:", x2.shape)
print("Output:", y2.shape)
print("Backward:", conv2.weight.grad is not None)

print("\nDevice:", device)
print("Environment Ready")
