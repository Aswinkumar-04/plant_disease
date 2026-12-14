
import torch
from resmamba import ResMamba

# Select GPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

# Create ResMamba model
model = ResMamba(
    num_classes=15,
    pretrained=True
).to(device)

model.eval()

# Create 4 sample leaf images
dummy_images = torch.randn(
    4, 3, 224, 224
).to(device)

# Test forward pass
with torch.no_grad():

    predictions = model(dummy_images)

print("\n========== RESMAMBA TEST ==========")

print("Input shape:", dummy_images.shape)

print("Prediction shape:", predictions.shape)

print("Predicted class IDs:", predictions.argmax(dim=1).tolist())

print(
    "GPU memory used:",
    round(
        torch.cuda.memory_allocated() / 1024**3,
        3
    ),
    "GB"
)

assert predictions.shape == (4, 15)

print("\nSUCCESS: RESMAMBA HYBRID MODEL IS WORKING!")
