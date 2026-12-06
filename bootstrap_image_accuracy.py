import json
import random
from collections import defaultdict

PATH = (
    "data/experiments/labeled_density_full/results/"
    "gemini_2_5_flash_labeled_full_semantic_rescored_final.json"
)

BOOTSTRAPS = 20000
random.seed(42)

with open(PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

images = defaultdict(list)

for row in data["results"]:
    if row.get("category") == "spatial_reasoning":
        images[row["image_id"]].append(row)

groups = defaultdict(list)

for image_id, rows in images.items():
    successful = [r for r in rows if r.get("error") is None]

    # Keep only images with every spatial response available.
    if len(successful) != len(rows):
        continue

    accuracy = sum(
        r["semantic_is_correct"] for r in successful
    ) / len(successful)

    condition = rows[0]["object_count_condition"]
    groups[condition].append(accuracy)

print("IMAGE-LEVEL BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 65)

for condition in sorted(groups):
    values = groups[condition]
    bootstrap_means = []

    for _ in range(BOOTSTRAPS):
        sample = random.choices(values, k=len(values))
        bootstrap_means.append(sum(sample) / len(sample))

    bootstrap_means.sort()

    lower = bootstrap_means[int(0.025 * BOOTSTRAPS)] * 100
    upper = bootstrap_means[int(0.975 * BOOTSTRAPS)] * 100
    mean = sum(values) / len(values) * 100

    print(f"\nObjects: {condition}")
    print(f"Complete images: {len(values)}")
    print(f"Mean image accuracy: {mean:.2f}%")
    print(f"95% image-bootstrap CI: [{lower:.2f}%, {upper:.2f}%]")

print("\nNote: These intervals describe uncertainty across sampled images.")
print("Only nine complete images are available per condition.")
