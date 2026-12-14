
import os
import csv
import random
from collections import Counter

random.seed(42)

DATASET_PATH = os.path.join("PlantVillage", "PlantVillage")
OUTPUT_PATH = "data_splits"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

if not os.path.isdir(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

os.makedirs(OUTPUT_PATH, exist_ok=True)

splits = {
    "train": [],
    "valid": [],
    "test": []
}

class_names = sorted([
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
])

print("Number of classes:", len(class_names))

for class_name in class_names:

    class_path = os.path.join(DATASET_PATH, class_name)

    images = [
        os.path.join(class_path, filename)
        for filename in os.listdir(class_path)
        if filename.lower().endswith(IMAGE_EXTENSIONS)
    ]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * 0.70)
    valid_end = train_end + int(total * 0.15)

    splits["train"].extend(
        [(image, class_name) for image in images[:train_end]]
    )

    splits["valid"].extend(
        [(image, class_name) for image in images[train_end:valid_end]]
    )

    splits["test"].extend(
        [(image, class_name) for image in images[valid_end:]]
    )

    print(f"{class_name}: {total} images")

# Save CSV files
for split_name, records in splits.items():

    random.shuffle(records)

    csv_path = os.path.join(
        OUTPUT_PATH, f"{split_name}.csv"
    )

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)
        writer.writerow(["image_path", "label"])
        writer.writerows(records)

    print(f"\n{split_name}: {len(records)} images saved")

print("\n========== DATASET SUMMARY ==========")

for split_name, records in splits.items():
    print(split_name, Counter(label for _, label in records))

print("\nSUCCESS: Dataset preparation completed!")
print("CSV files saved inside:", OUTPUT_PATH)
