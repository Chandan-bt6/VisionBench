
import json
import os
import math
import re
from itertools import combinations

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
METADATA_DIR = os.path.join(PROJECT_DIR, "data", "metadata")
QA_PATH = os.path.join(PROJECT_DIR, "data", "qa_dataset.json")
IMAGES_DIR = os.path.join(PROJECT_DIR, "data", "images")


def load_metadata():
    metadata_by_id = {}

    for filename in os.listdir(METADATA_DIR):
        if not filename.startswith("metadata_") or not filename.endswith(".json"):
            continue

        path = os.path.join(METADATA_DIR, filename)

        with open(path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        image_id = metadata["image_id"]

        if image_id in metadata_by_id:
            raise ValueError(f"Duplicate metadata image_id: {image_id}")

        metadata_by_id[image_id] = metadata

    return metadata_by_id


def get_center(obj):
    center = obj.get("center")

    if isinstance(center, dict):
        return center["x"], center["y"]

    if all(k in obj for k in ("x", "y", "size")):
        return obj["x"] + obj["size"] / 2, obj["y"] + obj["size"] / 2

    if "position" in obj and "size" in obj:
        x = obj["position"]["x"]
        y = obj["position"]["y"]
        size = obj["size"]
        return x + size / 2, y + size / 2

    return None


def normalize(value):
    return str(value).strip().lower()


def expected_spatial_answer(question, objects):
    positioned = []

    for obj in objects:
        center = get_center(obj)

        if center is None:
            return None

        positioned.append({
            "id": obj["object_id"],
            "x": center[0],
            "y": center[1]
        })

    if not positioned:
        return None

    if question == "Which object is farthest to the left?":
        result = min(positioned, key=lambda o: o["x"])
        return f"Object {result['id']}"

    if question == "Which object is farthest to the right?":
        result = max(positioned, key=lambda o: o["x"])
        return f"Object {result['id']}"

    if question == "Which object is highest in the image?":
        result = min(positioned, key=lambda o: o["y"])
        return f"Object {result['id']}"

    if question == "Which two objects have the closest centers?":
        pairs = []

        for a, b in combinations(positioned, 2):
            distance = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            pairs.append((distance, a["id"], b["id"]))

        if not pairs:
            return None

        pairs.sort(key=lambda p: p[0])

        # Do not validate an ambiguous closest pair.
        if len(pairs) > 1 and math.isclose(
            pairs[0][0], pairs[1][0], abs_tol=1e-9
        ):
            return None

        _, id_a, id_b = pairs[0]
        return f"Object {id_a} and Object {id_b}"

    # Validate left/right comparison questions.
    match = re.fullmatch(
        r"Is object (\d+) to the left of object (\d+)\?",
        question
    )

    if match:
        id_a, id_b = map(int, match.groups())

        obj_a = next((o for o in positioned if o["id"] == id_a), None)
        obj_b = next((o for o in positioned if o["id"] == id_b), None)

        if obj_a is None or obj_b is None:
            return None

        return "yes" if obj_a["x"] < obj_b["x"] else "no"

    return None


def validate():
    with open(QA_PATH, "r", encoding="utf-8") as file:
        qa_data = json.load(file)

    metadata_by_id = load_metadata()

    errors = []
    checked = 0
    question_ids = set()

    for item in qa_data:
        checked += 1

        image_id = item.get("image_id")
        question_id = item.get("question_id", "unknown")
        question = item.get("question", "")
        answer = item.get("answer", "")
        category = item.get("category", "")

        def report(message):
            errors.append(f"{question_id}: {message}")

        # Unique question IDs
        if question_id in question_ids:
            report("Duplicate question_id")

        question_ids.add(question_id)

        # Image and metadata checks
        if image_id not in metadata_by_id:
            report(f"No metadata found for image_id {image_id}")
            continue

        image_path = os.path.join(IMAGES_DIR, f"image_{image_id}.png")

        if not os.path.exists(image_path):
            report(f"Image file missing: image_{image_id}.png")

        metadata = metadata_by_id[image_id]
        objects = metadata.get("objects", [])

        # Category-specific ground-truth checks
        if category == "counting":
            expected = str(len(objects))

        elif category == "ocr":
            expected = metadata.get("text_overlay")

        elif category == "color_recognition":
            match = re.search(r"object (\d+)", question, re.IGNORECASE)

            if not match:
                report("Cannot identify object ID in color question")
                continue

            object_id = int(match.group(1))
            obj = next(
                (o for o in objects if o["object_id"] == object_id),
                None
            )

            if obj is None:
                report(f"Object {object_id} does not exist")
                continue

            expected = obj["color"]

        elif category == "shape_recognition":
            match = re.search(r"object (\d+)", question, re.IGNORECASE)

            if not match:
                report("Cannot identify object ID in shape question")
                continue

            object_id = int(match.group(1))
            obj = next(
                (o for o in objects if o["object_id"] == object_id),
                None
            )

            if obj is None:
                report(f"Object {object_id} does not exist")
                continue

            expected = obj["type"]

        elif category == "spatial_reasoning":
            expected = expected_spatial_answer(question, objects)

            if expected is None:
                report("Could not independently verify spatial answer")
                continue

        else:
            report(f"Unknown category: {category}")
            continue

        if normalize(answer) != normalize(expected):
            report(
                f"Incorrect answer. Stored: '{answer}', "
                f"Expected: '{expected}'"
            )

    print("\n========== VISIONBENCH QA VALIDATION ==========")
    print(f"Total questions checked: {checked}")
    print(f"Validation errors: {len(errors)}")

    if errors:
        print("\nERROR DETAILS:")
        for error in errors:
            print("-", error)
    else:
        print("\nAll QA answers passed the implemented checks.")

    print("===============================================\n")


if __name__ == "__main__":
    validate()
