
import os

for dataset in ["PlantVillage", "plant_doc"]:
    print("\n==========", dataset, "==========")

    for root, dirs, files in os.walk(dataset):
        level = root.replace(dataset, "").count(os.sep)

        if level > 2:
            dirs[:] = []
            continue

        print("\nFolder:", root)
        print("Subfolders:", dirs[:20])
        print("Number of files:", len(files))
        print("Sample files:", files[:3])
