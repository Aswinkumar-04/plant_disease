
import os
import csv
import time
import random
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

from resmamba import ResMamba


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = "data_splits"
SAVE_PATH = "checkpoints"

OLD_MODEL_PATH = os.path.join(
    SAVE_PATH, "best_resmamba.pth"
)

NEW_MODEL_PATH = os.path.join(
    SAVE_PATH, "best_resmamba_finetuned.pth"
)

BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.00001

SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

os.makedirs(SAVE_PATH, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. IMPROVED IMAGE AUGMENTATION
# ==========================================

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        224,
        scale=(0.85, 1.0),
        ratio=(0.9, 1.1)
    ),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=20),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.15,
        hue=0.03
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


valid_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 3. DATASET CLASS
# ==========================================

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

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[label_name]

        return image, label


# ==========================================
# 4. LOAD EXISTING CHECKPOINT
# ==========================================

if not os.path.exists(OLD_MODEL_PATH):
    raise FileNotFoundError(
        "Original checkpoint not found: " + OLD_MODEL_PATH
    )

checkpoint = torch.load(
    OLD_MODEL_PATH,
    map_location=device,
    weights_only=False
)

class_names = checkpoint["class_names"]

class_to_idx = {
    name: index
    for index, name in enumerate(class_names)
}

num_classes = len(class_names)

print("\nOriginal model loaded successfully!")
print("Original saved epoch:", checkpoint["epoch"])
print("Original validation accuracy:",
      checkpoint["best_accuracy"])

print("Number of classes:", num_classes)


# ==========================================
# 5. VERIFY DATASET CLASSES
# ==========================================

def read_labels(csv_path):

    with open(csv_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return set(row["label"] for row in reader)


train_labels = read_labels(
    os.path.join(DATA_PATH, "train.csv")
)

valid_labels = read_labels(
    os.path.join(DATA_PATH, "valid.csv")
)

if train_labels != set(class_names):
    raise ValueError(
        "Training CSV classes do not match checkpoint classes!"
    )

if valid_labels != set(class_names):
    raise ValueError(
        "Validation CSV classes do not match checkpoint classes!"
    )


# ==========================================
# 6. LOAD DATASETS
# ==========================================

train_dataset = PlantDataset(
    os.path.join(DATA_PATH, "train.csv"),
    class_to_idx,
    train_transform
)

valid_dataset = PlantDataset(
    os.path.join(DATA_PATH, "valid.csv"),
    class_to_idx,
    valid_transform
)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(valid_dataset))


# ==========================================
# 7. HANDLE CLASS IMBALANCE
# ==========================================

class_counts = Counter(
    row["label"] for row in train_dataset.data
)

sample_weights = [
    1.0 / class_counts[row["label"]]
    for row in train_dataset.data
]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)


# ==========================================
# 8. LOAD PREVIOUSLY TRAINED RESMAMBA
# ==========================================

model = ResMamba(
    num_classes=num_classes,
    pretrained=False
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print("\nExisting ResMamba weights loaded!")
print("Starting fine-tuning...")


# ==========================================
# 9. LOSS, OPTIMIZER AND SCHEDULER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# ==========================================
# 10. TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 100 == 0:

            print(
                f"Batch {batch_idx + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    return (
        total_loss / len(train_loader),
        100 * correct / total
    )


# ==========================================
# 11. VALIDATION FUNCTION
# ==========================================

def validate():

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return (
        total_loss / len(valid_loader),
        100 * correct / total
    )


# ==========================================
# 12. FINE-TUNING LOOP
# ==========================================

best_accuracy = -1.0

print("\n========== RESMAMBA FINE-TUNING STARTED ==========")

for epoch in range(EPOCHS):

    start_time = time.time()

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    train_loss, train_accuracy = train_one_epoch()

    valid_loss, valid_accuracy = validate()

    scheduler.step(valid_loss)

    elapsed = time.time() - start_time

    print("\nTraining Loss:", round(train_loss, 4))
    print("Training Accuracy:", round(train_accuracy, 2), "%")

    print("Validation Loss:", round(valid_loss, 4))
    print("Validation Accuracy:", round(valid_accuracy, 2), "%")

    print("Learning Rate:", optimizer.param_groups[0]["lr"])
    print("Time:", round(elapsed, 2), "seconds")

    if valid_accuracy > best_accuracy:

        best_accuracy = valid_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "class_to_idx": class_to_idx,
                "epoch": epoch + 1,
                "best_accuracy": best_accuracy
            },
            NEW_MODEL_PATH
        )

        print("New fine-tuned model saved!")


print("\n========== FINE-TUNING COMPLETED ==========")

print("Best validation accuracy:", round(best_accuracy, 2), "%")

print("New model saved at:", NEW_MODEL_PATH)
print("Original model remains unchanged.")
