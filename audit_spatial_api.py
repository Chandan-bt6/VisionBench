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
    successful = sum(r.get("error") is None for r in rows)
    errors = len(rows) - successful

    conditions[condition].append({
        "image_id": image_id,
        "attempts": len(rows),
        "successful": successful,
        "api_errors": errors
    })

print("SPATIAL API FAILURE AUDIT")
print("=" * 65)

for condition in sorted(conditions):
    rows = conditions[condition]
    attempts = sum(r["attempts"] for r in rows)
    successful = sum(r["successful"] for r in rows)
    errors = sum(r["api_errors"] for r in rows)

    print(f"\nObject count: {condition}")
    print(f"Attempts: {attempts}")
    print(f"Successful: {successful}")
    print(f"API errors: {errors}")
    print(f"Response coverage: {successful / attempts * 100:.2f}%")

    for r in sorted(rows, key=lambda x: x["image_id"]):
        if r["api_errors"] > 0:
            print(
                f"  Image {r['image_id']}: "
                f"{r['successful']}/{r['attempts']} successful, "
                f"{r['api_errors']} API errors"
            )
