
import os
from collections import Counter

# 1. Inspect PlantVillage classes
print("\n========== PLANTVILLAGE CLASSES ==========")

pv_path = "PlantVillage"

if os.path.exists(pv_path):
    classes = [
        d for d in os.listdir(pv_path)
        if os.path.isdir(os.path.join(pv_path, d))
    ]

    for cls in sorted(classes):
        folder = os.path.join(pv_path, cls)
        count = sum(
            1 for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        print(f"{cls}: {count}")

    print("Total classes:", len(classes))


# 2. Inspect PlantDoc YOLO labels
print("\n========== PLANTDOC LABEL ANALYSIS ==========")

names = [
    "Apple Scab Leaf", "Apple leaf", "Apple rust leaf",
    "Bell_pepper leaf spot", "Bell_pepper leaf",
    "Blueberry leaf", "Cherry leaf", "Corn Gray leaf spot",
    "Corn leaf blight", "Corn rust leaf", "Peach leaf",
    "Potato leaf early blight", "Potato leaf late blight",
    "Potato leaf", "Raspberry leaf", "Soyabean leaf",
    "Soybean leaf", "Squash Powdery mildew leaf",
    "Strawberry leaf", "Tomato Early blight leaf",
    "Tomato Septoria leaf spot", "Tomato leaf bacterial spot",
    "Tomato leaf late blight", "Tomato leaf mosaic virus",
    "Tomato leaf yellow virus", "Tomato leaf",
    "Tomato mold leaf", "Tomato two spotted spider mites leaf",
    "grape leaf black rot", "grape leaf"
]

for split in ["train", "valid", "test"]:
    label_dir = os.path.join("plant_doc", split, "labels")

    class_counts = Counter()
    empty = 0
    multiple = 0
    total = 0
    samples = []

    for filename in os.listdir(label_dir):
        if not filename.endswith(".txt"):
            continue

        total += 1
        path = os.path.join(label_dir, filename)

        with open(path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            empty += 1
            continue

        image_classes = set()

        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                class_counts[class_id] += 1
                image_classes.add(class_id)

        if len(image_classes) > 1:
            multiple += 1

        if len(samples) < 2:
            samples.append(lines[:2])

    print(f"\n{split.upper()}: {total} label files")
    print("Empty labels:", empty)
    print("Images with multiple classes:", multiple)

    for class_id, count in sorted(class_counts.items()):
        print(f"{class_id}: {names[class_id]} = {count}")

    print("Sample annotations:", samples)
