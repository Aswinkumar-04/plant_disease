
import os

base = "plant_doc"

for folder in ["train", "valid", "test"]:
    print("\n==========", folder.upper(), "==========")

    folder_path = os.path.join(base, folder)

    for root, dirs, files in os.walk(folder_path):
        level = root.replace(folder_path, "").count(os.sep)

        if level > 2:
            continue

        print("\nFolder:", root)
        print("Subfolders:", dirs[:10])
        print("Files:", files[:5])

# Check dataset configuration
yaml_path = os.path.join(base, "data.yaml")

if os.path.exists(yaml_path):
    print("\n========== DATA.YAML ==========")
    with open(yaml_path, "r") as f:
        print(f.read())
else:
    print("\ndata.yaml not found")
