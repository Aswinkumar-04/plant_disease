
import torch
from resnet_branch import ResNetBranch

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# Load ResNet branch
model = ResNetBranch(pretrained=True).to(device)
model.eval()

# Create 4 sample RGB images
dummy_images = torch.randn(
    4, 3, 224, 224
).to(device)

# Extract features
with torch.no_grad():
    features = model(dummy_images)

print("\n========== RESNET TEST ==========")
print("Input shape:", dummy_images.shape)
print("Output feature shape:", features.shape)

print(
    "GPU memory used:",
    round(torch.cuda.memory_allocated() / 1024**3, 3),
    "GB"
)

assert features.shape == (4, 512)

print("\nSUCCESS: ResNet-18 branch is working!")
