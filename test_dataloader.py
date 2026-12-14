
import os
import csv
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Dataset paths
DATA_PATH = "data_splits"

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Custom dataset class
class PlantDataset(Dataset):

    def __init__(self, csv_file, class_to_idx, transform=None):
        self.data = []

        with open(csv_file, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            for row in reader:
                self.data.append(row)

        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]

        image_path = row["image_path"]
        label_name = row["label"]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[label_name]

        return image, label


# Read training labels to create a consistent class mapping
with open(os.path.join(DATA_PATH, "train.csv"), "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    class_names = sorted(set(row["label"] for row in reader))

class_to_idx = {
    name: index for index, name in enumerate(class_names)
}

print("Number of classes:", len(class_names))
print("Class mapping:", class_to_idx)


# Create datasets
train_dataset = PlantDataset(
    os.path.join(DATA_PATH, "train.csv"),
    class_to_idx,
    transform
)

valid_dataset = PlantDataset(
    os.path.join(DATA_PATH, "valid.csv"),
    class_to_idx,
    transform
)

test_dataset = PlantDataset(
    os.path.join(DATA_PATH, "test.csv"),
    class_to_idx,
    transform
)


# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


# Test one batch
images, labels = next(iter(train_loader))

print("\n========== DATALOADER TEST ==========")
print("Training images:", len(train_dataset))
print("Validation images:", len(valid_dataset))
print("Testing images:", len(test_dataset))

print("\nImage batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("First 5 labels:", labels[:5].tolist())

print("\nSUCCESS: PyTorch DataLoader is working!")
