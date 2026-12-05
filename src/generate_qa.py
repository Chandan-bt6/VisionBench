
import json
import os
import math

# Paths
PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
METADATA_DIR = os.path.join(PROJECT_DIR, "data", "metadata")
IMAGES_DIR = os.path.join(PROJECT_DIR, "data", "images")
QA_OUTPUT_PATH = os.path.join(PROJECT_DIR, "data", "qa_dataset.json")


def get_object_center(obj):
    """Return the center coordinates of an object."""

    # Option 1: center stored as a dictionary
    center = obj.get("center")

    if isinstance(center, dict):
        return center["x"], center["y"]

    # Option 2: center stored as a list/tuple
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        return center[0], center[1]

    # Option 3: calculate center from x, y and size
    if all(key in obj for key in ("x", "y", "size")):
        return (
            obj["x"] + obj["size"] / 2,
            obj["y"] + obj["size"] / 2
        )

    return None


def add_question(qa_data, image_id, category, question, answer, difficulty="easy"):
    """Add one consistently structured QA item."""

    question_id = f"img_{image_id}_q_{len(qa_data) + 1}"

    qa_data.append({
        "question_id": question_id,
        "image_id": image_id,
        "image_path": f"data/images/image_{image_id}.png",
        "category": category,
        "difficulty": difficulty,
        "question": question,
        "answer": str(answer)
    })


def generate_qa_for_image(metadata, qa_data):
    image_id = metadata["image_id"]
    objects = metadata.get("objects", [])
    text_overlay = metadata.get("text_overlay")

    # Check that the corresponding image exists.
    image_path = os.path.join(IMAGES_DIR, f"image_{image_id}.png")

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image missing for image_id {image_id}: {image_path}"
        )

    # Assign a fallback ID for older metadata.
    for index, obj in enumerate(objects):
        obj.setdefault("object_id", index + 1)

    # 1. Counting
    add_question(
        qa_data,
        image_id,
        "counting",
        "How many total objects are in the image?",
        len(objects)
    )

    # 2. OCR
    if text_overlay:
        add_question(
            qa_data,
            image_id,
            "ocr",
            "What text is written on the image?",
            text_overlay
        )

    # 3. Color and shape recognition
    for obj in objects:
        object_id = obj["object_id"]

        add_question(
            qa_data,
            image_id,
            "color_recognition",
            f"What is the color of object {object_id}?",
            obj["color"]
        )

        add_question(
            qa_data,
            image_id,
            "shape_recognition",
            f"What is the shape of object {object_id}?",
            obj["type"]
        )

    # 4. Spatial reasoning
    positioned_objects = []

    for obj in objects:
        center = get_object_center(obj)

        if center is not None:
            x, y = center
            positioned_objects.append({
                "object_id": obj["object_id"],
                "x": x,
                "y": y
            })

    # Only generate spatial questions when every object has coordinates.
    if len(positioned_objects) == len(objects) and len(objects) >= 2:

        # Leftmost object: only ask when there is a unique answer.
        left_sorted = sorted(positioned_objects, key=lambda obj: obj["x"])

        if left_sorted[0]["x"] != left_sorted[1]["x"]:
            add_question(
                qa_data,
                image_id,
                "spatial_reasoning",
                "Which object is farthest to the left?",
                f"Object {left_sorted[0]['object_id']}",
                "medium"
            )

        # Rightmost object.
        right_sorted = sorted(
            positioned_objects,
            key=lambda obj: obj["x"],
            reverse=True
        )

        if right_sorted[0]["x"] != right_sorted[1]["x"]:
            add_question(
                qa_data,
                image_id,
                "spatial_reasoning",
                "Which object is farthest to the right?",
                f"Object {right_sorted[0]['object_id']}",
                "medium"
            )

        # Highest object (smallest y-coordinate).
        top_sorted = sorted(positioned_objects, key=lambda obj: obj["y"])

        if top_sorted[0]["y"] != top_sorted[1]["y"]:
            add_question(
                qa_data,
                image_id,
                "spatial_reasoning",
                "Which object is highest in the image?",
                f"Object {top_sorted[0]['object_id']}",
                "medium"
            )

        # Compare the leftmost and rightmost objects.
        left_obj = left_sorted[0]
        right_obj = right_sorted[-1]

        if left_obj["x"] < right_obj["x"]:
            add_question(
                qa_data,
                image_id,
                "spatial_reasoning",
                f"Is object {left_obj['object_id']} to the left of object {right_obj['object_id']}?",
                "yes",
                "medium"
            )

        # Find the uniquely closest pair of objects.
        pairs = []

        for i in range(len(positioned_objects)):
            for j in range(i + 1, len(positioned_objects)):
                obj_a = positioned_objects[i]
                obj_b = positioned_objects[j]

                distance = math.hypot(
                    obj_a["x"] - obj_b["x"],
                    obj_a["y"] - obj_b["y"]
                )

                pairs.append((distance, obj_a, obj_b))

        pairs.sort(key=lambda pair: pair[0])

        if len(pairs) == 1 or (
            pairs[0][0] < pairs[1][0]
            and not math.isclose(pairs[0][0], pairs[1][0], abs_tol=1e-9)
        ):
            _, obj_a, obj_b = pairs[0]

            add_question(
                qa_data,
                image_id,
                "spatial_reasoning",
                "Which two objects have the closest centers?",
                f"Object {obj_a['object_id']} and Object {obj_b['object_id']}",
                "hard"
            )

    elif objects:
        print(
            f"Warning: image {image_id} has no complete position data. "
            "Spatial questions were skipped."
        )


def generate_qa():
    qa_data = []
    seen_image_ids = set()

    if not os.path.isdir(METADATA_DIR):
        raise FileNotFoundError(f"Metadata directory not found: {METADATA_DIR}")

    metadata_files = sorted(
        filename
        for filename in os.listdir(METADATA_DIR)
        if filename.startswith("metadata_") and filename.endswith(".json")
    )

    if not metadata_files:
        raise ValueError("No metadata JSON files found.")

    for filename in metadata_files:
        filepath = os.path.join(METADATA_DIR, filename)

        with open(filepath, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        if "image_id" not in metadata:
            raise ValueError(f"Missing image_id in {filename}")

        image_id = metadata["image_id"]

        if image_id in seen_image_ids:
            raise ValueError(f"Duplicate image_id found: {image_id}")

        seen_image_ids.add(image_id)

        generate_qa_for_image(metadata, qa_data)

    os.makedirs(os.path.dirname(QA_OUTPUT_PATH), exist_ok=True)

    with open(QA_OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(qa_data, file, indent=4)

    print(f"\nGenerated {len(qa_data)} QA pairs.")
    print(f"Images processed: {len(seen_image_ids)}")

    print("\nQuestions by category:")
    category_counts = {}

    for item in qa_data:
        category = item["category"]
        category_counts[category] = category_counts.get(category, 0) + 1

    for category, count in sorted(category_counts.items()):
        print(f"{category}: {count}")

    print(f"\nDataset saved to: {QA_OUTPUT_PATH}")


if __name__ == "__main__":
    generate_qa()
