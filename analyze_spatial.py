import json
import math
from collections import defaultdict

path = (
    "data/experiments/labeled_density_full/results/"
    "gemini_2_5_flash_labeled_full_semantic_rescored_final.json"
)

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

results = data["results"]
groups = defaultdict(list)

for row in results:
    if (
        row.get("category") == "spatial_reasoning"
        and row.get("error") is None
        and isinstance(row.get("semantic_is_correct"), bool)
    ):
        groups[row["object_count_condition"]].append(row)

def wilson_interval(correct, total, z=1.96):
    if total == 0:
        return 0.0, 0.0

    p = correct / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = (
        z * math.sqrt(
            p * (1 - p) / total + z**2 / (4 * total**2)
        ) / denominator
    )
    return (center - margin) * 100, (center + margin) * 100

print("SPATIAL REASONING ACCURACY BY OBJECT COUNT")
print("-" * 65)

for condition in sorted(groups):
    rows = groups[condition]
    total = len(rows)
    correct = sum(row["semantic_is_correct"] for row in rows)
    accuracy = correct / total * 100
    low, high = wilson_interval(correct, total)

    print(f"\nObjects: {condition}")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"95% Wilson CI: [{low:.2f}%, {high:.2f}%]")
    print(f"Unique images: {len(set(r['image_id'] for r in rows))}")

print("\nTotal successful spatial responses:", sum(map(len, groups.values())))
