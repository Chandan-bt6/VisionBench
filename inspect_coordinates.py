import json
from pathlib import Path

path = Path(
    "data/experiments/labeled_density_full/objects_8/metadata/"
    "metadata_8_05_labeled.json"
)

with path.open("r", encoding="utf-8") as file:
    metadata = json.load(file)

for obj in metadata["objects"]:
    print(
        obj["label"],
        "center_x =", obj["center"]["x"],
        "center_y =", obj["center"]["y"]
    )

max_x = max(obj["center"]["x"] for obj in metadata["objects"])

print("\nMaximum center_x:", max_x)
print("Objects tied for farthest right:")

for obj in metadata["objects"]:
    if obj["center"]["x"] == max_x:
        print(obj["label"])