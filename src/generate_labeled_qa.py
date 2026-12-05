
import json
import math
from itertools import combinations
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_DIR / "data" / "experiments" / "labeled_density_full"
OUTPUT_FILE = DATA_ROOT / "qa_dataset.json"

OBJECT_COUNTS = (3, 5, 8)
# Minimum coordinate separation for reliable extreme-position questions.
MIN_EXTREME_GAP = 5.0

# Minimum difference between the two shortest pair distances.
MIN_CLOSEST_PAIR_GAP = 5.0

def add_question(items, metadata, category, question, answer):
    items.append({
        "question_id": f"img_{metadata['image_id']}_q_{len(items) + 1}",
        "image_id": metadata["image_id"],
        "image_file": metadata["image_file"],
        "object_count_condition": metadata["object_count_condition"],
        "replicate_index": metadata["replicate_index"],
        "category": category,
        "question": question,
        "answer": str(answer)
    })


def get_unique_extreme(
    objects,
    coordinate,
    find_max=False,
    min_gap=MIN_EXTREME_GAP
):
    """
    Return the uniquely extreme object only when it is
    sufficiently separated from the second-best candidate.
    """

    if len(objects) < 2:
        return None

    values = [
        (obj["center"][coordinate], obj)
        for obj in objects
    ]

    values.sort(
        key=lambda item: item[0],
        reverse=find_max
    )

    best_value, best_object = values[0]
    second_value, _ = values[1]

    gap = abs(best_value - second_value)

    if gap < min_gap:
        return None

    return best_object


def generate_questions(metadata):
    items = []
    objects = metadata["objects"]

    # 1. Counting
    add_question(
        items, metadata, "counting",
        "How many total objects are in the image?",
        len(objects)
    )

    # 2. OCR
    if metadata.get("text_overlay"):
        add_question(
            items, metadata, "ocr",
            "What text is written at the top-left of the image?",
            metadata["text_overlay"]
        )

    # 3. Object-specific recognition using visible labels
    for obj in objects:
        label = obj["label"]

        add_question(
            items, metadata, "color_recognition",
            f"What is the color of object {label}?",
            obj["color"]
        )

        add_question(
            items, metadata, "shape_recognition",
            f"What is the shape of object {label}?",
            obj["type"]
        )

    # 4. Spatial reasoning using visible labels

    # Generate extreme-position questions only when answers are unique.
    left = get_unique_extreme(
        objects, coordinate="x", find_max=False
    )

    right = get_unique_extreme(
        objects, coordinate="x", find_max=True
    )

    top = get_unique_extreme(
        objects, coordinate="y", find_max=False
    )

    if left is not None:
        add_question(
            items, metadata, "spatial_reasoning",
            "Which labeled object is farthest to the left?",
            left["label"]
        )

    if right is not None:
        add_question(
            items, metadata, "spatial_reasoning",
            "Which labeled object is farthest to the right?",
            right["label"]
        )

    if top is not None:
        add_question(
            items, metadata, "spatial_reasoning",
            "Which labeled object is highest in the image?",
            top["label"]
        )

    # Compare leftmost and rightmost only when both are unique.
    if (
        left is not None
        and right is not None
        and left["label"] != right["label"]
    ):
        add_question(
            items, metadata, "spatial_reasoning",
            f"Is object {left['label']} to the left of object {right['label']}?",
            "yes"
        )

    # 5. Closest pair: generate only when the minimum distance is unique.
    pairs = []

    for a, b in combinations(objects, 2):
        ax, ay = a["center"]["x"], a["center"]["y"]
        bx, by = b["center"]["x"], b["center"]["y"]

        distance = math.hypot(ax - bx, ay - by)
        pairs.append((distance, a["label"], b["label"]))

    pairs.sort()

    if (len(pairs) == 1 or (
        pairs[1][0] - pairs[0][0]
        >= MIN_CLOSEST_PAIR_GAP)):
        _, label_a, label_b = pairs[0]

        add_question(
            items, metadata, "spatial_reasoning",
            "Which two objects have the closest centers?",
            f"{label_a} and {label_b}"
        )

    return items


def validate_questions(items, metadata):
    errors = []
    labels = {obj["label"] for obj in metadata["objects"]}

    for item in items:

        if item["category"] in (
            "color_recognition",
            "shape_recognition"
        ):
            target = item["question"].split("object ")[-1].rstrip("?")

            if target not in labels:
                errors.append(
                    f"{item['question_id']}: unknown label {target}"
                )

        if not item["answer"]:
            errors.append(
                f"{item['question_id']}: empty answer"
            )

    return errors


def main():
    all_questions = []
    all_metadata = []

    for count in OBJECT_COUNTS:
        metadata_dir = (
            DATA_ROOT / f"objects_{count}" / "metadata"
        )

        for metadata_path in sorted(metadata_dir.glob("*.json")):
            with metadata_path.open("r", encoding="utf-8") as f:
                metadata = json.load(f)

            questions = generate_questions(metadata)
            errors = validate_questions(questions, metadata)

            if errors:
                raise ValueError("\n".join(errors))

            all_metadata.append(metadata)
            all_questions.extend(questions)

            print(
                f"{metadata['image_file']}: "
                f"{len(questions)} questions | validation passed"
            )

    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(all_questions, f, indent=4)

    print("\n========== LABELED QA SUMMARY ==========")
    print(f"Images: {len(all_metadata)}")
    print(f"Questions: {len(all_questions)}")

    for category in (
        "counting",
        "ocr",
        "color_recognition",
        "shape_recognition",
        "spatial_reasoning"
    ):
        total = sum(
            1 for q in all_questions
            if q["category"] == category
        )
        print(f"{category}: {total}")

    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
