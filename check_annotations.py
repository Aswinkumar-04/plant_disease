
import os
from collections import Counter

for split in ["train", "valid", "test"]:

    folder = os.path.join("plant_doc", split, "labels")

    print("\n==========", split.upper(), "==========")

    if not os.path.exists(folder):
        print("Labels folder not found:", folder)
        continue

    counts = Counter()
    empty = 0
    total = 0

    for filename in os.listdir(folder):

        if not filename.endswith(".txt"):
            continue

        total += 1

        path = os.path.join(folder, filename)

        with open(path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            empty += 1
            continue

        for line in lines:
            parts = line.split()

            if len(parts) >= 5:
                counts[int(parts[0])] += 1

    print("Total annotation files:", total)
    print("Empty annotations:", empty)
    print("Class IDs:", dict(sorted(counts.items())))
