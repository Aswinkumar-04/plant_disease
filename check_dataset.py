
import os

datasets = ["PlantVillage", "plant_doc"]

image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

for dataset in datasets:
    print("\n" + "=" * 50)
    print("DATASET:", dataset)
    print("=" * 50)

    if not os.path.exists(dataset):
        print("Dataset folder not found!")
        continue

    total_images = 0

    for root, dirs, files in os.walk(dataset):
        images = [
            f for f in files
            if f.lower().endswith(image_extensions)
        ]

        if images:
            class_name = os.path.relpath(root, dataset)
            print(f"{class_name}: {len(images)} images")
            total_images += len(images)

    print("\nTotal images:", total_images)
