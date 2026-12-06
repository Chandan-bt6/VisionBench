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
    if row.get("category") == "spatial_reasoning":
        images[row["image_id"]].append(row)

conditions = defaultdict(list)

for image_id, rows in images.items():
    condition = rows[0]["object_count_condition"]
    successful = [r for r in rows if r.get("error") is None]

    complete = len(successful) == len(rows)
    accuracy = None

    if successful:
        correct = sum(r["semantic_is_correct"] for r in successful)
        accuracy = correct / len(successful) * 100

    conditions[condition].append({
        "image_id": image_id,
        "attempts": len(rows),
        "successful": len(successful),
        "complete": complete,
        "accuracy": accuracy
    })

print("COMPLETE-IMAGE ACCURACY COMPARISON")
print("=" * 65)

for condition in sorted(conditions):
    rows = conditions[condition]
    complete_images = [r for r in rows if r["complete"]]
    partial_images = [r for r in rows if not r["complete"]]

    mean_all = sum(r["accuracy"] for r in rows if r["accuracy"] is not None) / len(
        [r for r in rows if r["accuracy"] is not None]
    )

    mean_complete = (
        sum(r["accuracy"] for r in complete_images) / len(complete_images)
        if complete_images else None
    )

    print(f"\nObject count: {condition}")
    print(f"Total images: {len(rows)}")
    print(f"Complete images: {len(complete_images)}")
    print(f"Partial images: {len(partial_images)}")
    print(f"Mean accuracy, all available responses: {mean_all:.2f}%")
    print(
        "Mean accuracy, complete images only: "
        + (f"{mean_complete:.2f}%" if mean_complete is not None else "N/A")
    )

    if partial_images:
        print("Excluded partial images:")
        for r in partial_images:
            print(
                f"  Image {r['image_id']}: "
                f"{r['successful']}/{r['attempts']} responses available"
            )
