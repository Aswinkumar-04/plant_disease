
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNetBranch(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None

        # Load pretrained ResNet-18
        self.model = resnet18(weights=weights)

        # Remove the original 1000-class classification layer
        self.model.fc = nn.Identity()

    def forward(self, x):

        features = self.model(x)

        return features
