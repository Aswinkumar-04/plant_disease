
import torch
from vision_mamba import VisionMamba

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

model = VisionMamba().to(device)

# Test with 4 RGB leaf images
dummy_images = torch.randn(
    4, 3, 224, 224
).to(device)

features = model(dummy_images)

print("Input shape:", dummy_images.shape)
print("Output feature shape:", features.shape)

print("GPU memory used:",
      round(torch.cuda.memory_allocated() / 1024**3, 3),
      "GB" if device.type == "cuda" else "GB")

assert features.shape == (4, 128)

print("\nSUCCESS: Vision Mamba branch is working!")
