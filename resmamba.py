
import torch
import torch.nn as nn

from resnet_branch import ResNetBranch
from vision_mamba import VisionMamba


class ResMamba(nn.Module):

    def __init__(self, num_classes=15, pretrained=True):

        super().__init__()

        # Branch 1: ResNet-18
        self.resnet_branch = ResNetBranch(
            pretrained=pretrained
        )

        # Branch 2: Vision Mamba
        self.mamba_branch = VisionMamba(
            image_size=224,
            patch_size=16,
            dim=128,
            depth=2,
            state_dim=16
        )

        # Feature fusion: 512 + 128 = 640
        self.fusion = nn.Sequential(
            nn.Linear(640, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Final classification layer
        self.classifier = nn.Linear(
            256,
            num_classes
        )

    def forward(self, x):

        # Extract ResNet features
        resnet_features = self.resnet_branch(x)

        # Extract Vision Mamba features
        mamba_features = self.mamba_branch(x)

        # Combine both feature branches
        combined_features = torch.cat(
            [resnet_features, mamba_features],
            dim=1
        )

        # Feature fusion
        fused_features = self.fusion(
            combined_features
        )

        # Predict disease classes
        output = self.classifier(
            fused_features
        )

        return output
