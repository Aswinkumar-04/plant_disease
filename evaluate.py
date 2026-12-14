
import os
import csv
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import numpy as np

from resmamba import ResMamba

# ==============================
# CONFIGURATION
# ==============================

DATA_PATH = "data_splits"
MODEL_PATH = "checkpoints/best_resmamba.pth"
BATCH_SIZE = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Evaluation device:", device)

# ==============================
# LOAD SAVED CHECKPOINT
# ==============================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

class_names = checkpoint["class_names"]
class_to_idx = checkpoint["class_to_idx"]

model = ResMamba(
    num_classes=len(class_names),
    pretrained=False
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Saved model loaded successfully!")
print("Best saved epoch:", checkpoint["epoch"])
print("Best validation accuracy:", checkpoint["best_accuracy"])

# ==============================
# TEST TRANSFORM
# ==============================

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==============================
# TEST DATASET
# ==============================

class PlantDataset(Dataset):

    def __init__(self, csv_file, transform=None):
        self.data = []

        with open(csv_file, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            self.data = list(reader)

        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]

        image = Image.open(row["image_path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = class_to_idx[row["label"]]

        return image, label


test_dataset = PlantDataset(
    os.path.join(DATA_PATH, "test.csv"),
    test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(test_dataset))

# ==============================
# MODEL EVALUATION
# ==============================

all_predictions = []
all_labels = []

with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(test_loader):

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

        if (batch_idx + 1) % 100 == 0:
            print(
                f"Test batch: {batch_idx + 1}/{len(test_loader)}"
            )

# ==============================
# CALCULATE METRICS
# ==============================

accuracy = accuracy_score(all_labels, all_predictions)

print("\n========== RESMAMBA TEST RESULTS ==========")

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )
)

# ==============================
# CONFUSION MATRIX
# ==============================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

os.makedirs("results", exist_ok=True)

np.savetxt(
    "results/confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)

print("\nConfusion matrix saved:")
print("results/confusion_matrix.csv")

print("\n========== EVALUATION COMPLETED ==========")
