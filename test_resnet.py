
import torch
from torchvision.models import resnet18, ResNet18_Weights

print("Loading pretrained ResNet-18...")

weights = ResNet18_Weights.DEFAULT

model = resnet18(weights=weights)

model.eval()

print("SUCCESS: ResNet-18 loaded!")
print("Architecture:", model.__class__.__name__)
print("Total parameters:", sum(p.numel() for p in model.parameters()))
