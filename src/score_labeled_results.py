
import json
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_ROOT = (
    PROJECT_DIR
    / "data"
    / "experiments"
    / "labeled_density_full"
)
QA_PATH = DATA_ROOT / "qa_dataset_before_thresholds.json"

INPUT_PATH = (
    DATA_ROOT
    / "results"
    / "gemini_2_5_flash_labeled_full.json"
)

OUTPUT_PATH = (
    DATA_ROOT
    / "results"
    / "gemini_2_5_flash_labeled_full_semantic_rescored.json"
)

def normalize(text):
    if text is None:
        return ""

    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def load_metadata():
    metadata_by_id = {}

    for path in DATA_ROOT.glob("objects_*/metadata/*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        metadata_by_id[data["image_id"]] = data

    return metadata_by_id

def resolve_object_labels(answer, metadata):
    """Resolve explicit labels or color-shape descriptions to labels."""

    text = normalize(answer)
    objects = metadata.get("objects", [])
    labels = {obj["label"] for obj in objects}

    # Explicit labels, e.g. Object A, label B.
    explicit = re.findall(
        r"\b(?:object|label)\s*([a-h])\b",
        text
    )

    if len(explicit) == 1 and explicit[0].upper() in labels:
        return {explicit[0].upper()}

    # Match descriptions such as 'purple square'.
    matches = set()

    for obj in objects:
        color = normalize(obj["color"])
        shape = normalize(obj["type"])

        if color in text and shape in text:
            matches.add(obj["label"])

    if matches:
        return matches

    # Standalone labels are accepted only when unambiguous.
    tokens = set(text.upper().split())
    label_matches = tokens.intersection(labels)

    if len(label_matches) == 1:
        return label_matches

    return set()

def extract_pair_labels(answer, metadata):
    """Extract exactly two valid object labels from an answer."""

    text = normalize(answer).upper()

    valid_labels = {
        str(obj["label"]).upper()
        for obj in metadata.get("objects", [])
    }

    # Extract standalone A-H labels.
    found = re.findall(r"\b[A-H]\b", text)

    # Handle compact answers such as "CD".
    if not found and len(text) == 2 and all(
    char in valid_labels for char in text
):
        found = list(text)

    # Keep only labels that exist in this image.
    found = [label for label in found if label in valid_labels]

    # A valid closest-pair answer must contain exactly two
    # distinct labels.
    if len(found) != 2 or found[0] == found[1]:
        return None

    return set(found)


def score_spatial(prediction, expected, question, metadata):

    if "closest centers" in question.lower():

        predicted_pair = extract_pair_labels(
            prediction, metadata
        )

        expected_pair = extract_pair_labels(
            expected, metadata
        )

        if predicted_pair is None or expected_pair is None:
            return None

        return predicted_pair == expected_pair

    predicted = resolve_object_labels(prediction, metadata)
    expected_labels = resolve_object_labels(expected, metadata)

    if not predicted or not expected_labels:
        return None

    return predicted == expected_labels

def answers_match(prediction, expected, question, metadata):
    category_question = question.lower()

    if any(
        phrase in category_question
        for phrase in [
            "farthest to the left",
            "farthest to the right",
            "highest in the image",
            "closest centers",
        ]
    ):
        return score_spatial(
            prediction, expected, question, metadata
        )

    return normalize(prediction) == normalize(expected)

def main():
    qa_data = json.loads(
        QA_PATH.read_text(encoding="utf-8")
    )

    result_data = json.loads(
        INPUT_PATH.read_text(encoding="utf-8")
    )

    metadata_by_id = load_metadata()

    qa_by_id = {
        item["question_id"]: item
        for item in qa_data
    }

    correct = 0
    total = 0
    errors = 0
    missing_qa = 0
    unresolved = 0

    group_stats = {
        3: [0, 0],
        5: [0, 0],
        8: [0, 0],
    }

    category_stats = {}

    for record in result_data["results"]:
        if record.get("error"):
            errors += 1
            continue

        item = qa_by_id.get(record["question_id"])

        if item is None:
            missing_qa += 1
            continue

        metadata = metadata_by_id.get(item["image_id"])

        if metadata is None:
            unresolved += 1
            continue

        prediction = record.get("predicted_answer")
        expected = item["answer"]

        result = answers_match(
            prediction,
            expected,
            item["question"],
            metadata,
        )

        if result is None:
            unresolved += 1
            print("\n--- UNRESOLVED RESPONSE ---")
            print("Question ID:", record.get("question_id"))
            print("Question:", item["question"])
            print("Expected:", expected)
            print("Predicted:", prediction)
            print("Category:", item["category"])
            print("Image ID:", item["image_id"])
            continue

        record["semantic_is_correct"] = result

        total += 1
        condition = int(item["object_count_condition"])
        category = item["category"]

        group_stats[condition][1] += 1
        category_stats.setdefault(category, [0, 0])
        category_stats[category][1] += 1

        if result:
            correct += 1
            group_stats[condition][0] += 1
            category_stats[category][0] += 1

    result_data["semantic_scoring_method"] = (
        "Metadata-based object resolution for spatial answers; "
        "unordered label-set comparison for closest-center pairs; "
        "normalized exact match for other categories."
    )

    result_data["semantic_scoring_summary"] = {
        "scored_responses": total,
        "correct": correct,
        "api_errors": errors,
        "missing_qa_entries": missing_qa,
        "unresolved_responses": unresolved,
        "accuracy_percent": round(correct / total * 100, 2)
        if total else 0,
    }

    OUTPUT_PATH.write_text(
        json.dumps(result_data, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== SEMANTIC RESCORING ==========")
    print(f"Scored responses: {total}")
    print(f"Correct: {correct}")
    print(f"API errors: {errors}")
    print(f"Unresolved: {unresolved}")
    print(
        f"Accuracy: {correct / total * 100:.2f}%"
        if total else "Accuracy: N/A"
    )

    print("\nAccuracy by object count:")

    for condition, (right, count) in group_stats.items():
        accuracy = right / count * 100 if count else 0
        print(f"{condition} objects: {right}/{count} ({accuracy:.2f}%)")

    print("\nAccuracy by category:")

    for category, (right, count) in sorted(category_stats.items()):
        accuracy = right / count * 100 if count else 0
        print(f"{category}: {right}/{count} ({accuracy:.2f}%)")

    print(f"\nSaved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()