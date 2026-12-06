import json
from collections import defaultdict

path = (
    "data/experiments/labeled_density_full/results/"
    "gemini_2_5_flash_labeled_full_semantic_rescored_final.json"
)

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

images = defaultdict(list)

for row in data["results"]:
    if (
        row.get("category") == "spatial_reasoning"
        and row.get("error") is None
        and isinstance(row.get("semantic_is_correct"), bool)
    ):
        images[row["image_id"]].append(row)

conditions = defaultdict(list)

for image_id, rows in images.items():
    condition = rows[0]["object_count_condition"]
    correct = sum(r["semantic_is_correct"] for r in rows)
    total = len(rows)

    image_accuracy = correct / total * 100
    all_correct = correct == total

    conditions[condition].append({
        "image_id": image_id,
        "correct": correct,
        "total": total,
        "accuracy": image_accuracy,
        "all_correct": all_correct
    })

print("IMAGE-LEVEL SPATIAL REASONING ANALYSIS")
print("=" * 65)

for condition in sorted(conditions):
    rows = conditions[condition]
    mean_accuracy = sum(r["accuracy"] for r in rows) / len(rows)
    fully_correct = sum(r["all_correct"] for r in rows)

    print(f"\nObject count: {condition}")
    print(f"Images: {len(rows)}")
    print(f"Mean image accuracy: {mean_accuracy:.2f}%")
    print(f"Images with every spatial answer correct: {fully_correct}/{len(rows)}")
    print("Per-image results:")

    for r in sorted(rows, key=lambda x: x["image_id"]):
        print(
            f"  Image {r['image_id']}: "
            f"{r['correct']}/{r['total']} "
            f"({r['accuracy']:.1f}%)"
        )
