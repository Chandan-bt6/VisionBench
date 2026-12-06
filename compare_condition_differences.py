import json
import random
from collections import defaultdict

PATH = (
    "data/experiments/labeled_density_full/results/"
    "gemini_2_5_flash_labeled_full_semantic_rescored_final.json"
)

N = 20000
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

    if len(successful) != len(rows):
        continue

    accuracy = (
        sum(r["semantic_is_correct"] for r in successful)
        / len(successful)
    )

    groups[rows[0]["object_count_condition"]].append(accuracy)

def percentile(sorted_values, p):
    index = round((len(sorted_values) - 1) * p)
    return sorted_values[index] * 100

comparisons = [(3, 5), (3, 8), (5, 8)]

print("PAIRWISE IMAGE-LEVEL BOOTSTRAP COMPARISONS")
print("=" * 65)

for a, b in comparisons:
    differences = []

    for _ in range(N):
        sample_a = random.choices(groups[a], k=len(groups[a]))
        sample_b = random.choices(groups[b], k=len(groups[b]))

        mean_a = sum(sample_a) / len(sample_a)
        mean_b = sum(sample_b) / len(sample_b)

        differences.append(mean_a - mean_b)

    differences.sort()

    observed = (
        sum(groups[a]) / len(groups[a])
        - sum(groups[b]) / len(groups[b])
    ) * 100

    low = percentile(differences, 0.025)
    high = percentile(differences, 0.975)

    print(f"\n{a} objects vs {b} objects")
    print(f"Observed accuracy difference: {observed:+.2f} percentage points")
    print(f"95% bootstrap CI: [{low:+.2f}, {high:+.2f}]")
    print("Interval includes zero:", low <= 0 <= high)

print("\nPositive difference means the first condition performed better.")
