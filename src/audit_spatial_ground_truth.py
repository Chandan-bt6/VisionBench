
import json
import math
from pathlib import Path
from itertools import combinations
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_DIR / "data" / "experiments" / "labeled_density"
QA_PATH = DATA_ROOT / "qa_dataset.json"


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_metadata(item):
    condition = item["object_count_condition"]
    replicate = item["replicate_index"]

    metadata_filename = (
        f"metadata_{condition}_{replicate:02d}_labeled.json"
    )

    metadata_path = (
        DATA_ROOT
        / f"objects_{condition}"
        / "metadata"
        / metadata_filename
    )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}"
        )

    return load_json(metadata_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    return load_json(metadata_path)


def get_objects(metadata):
    return metadata["objects"]


def center(obj):
    return obj["center"]["x"], obj["center"]["y"]


def calculate_distance(obj_a, obj_b):
    ax, ay = center(obj_a)
    bx, by = center(obj_b)

    return math.hypot(ax - bx, ay - by)


def find_extreme(objects, axis, mode):
    values = {
        obj["label"]: obj["center"][axis]
        for obj in objects
    }

    target = (
        min(values.values())
        if mode == "min"
        else max(values.values())
    )

    winners = [
        label
        for label, value in values.items()
        if math.isclose(value, target, abs_tol=1e-9)
    ]

    return winners


def find_closest_pairs(objects):
    distances = []

    for obj_a, obj_b in combinations(objects, 2):
        pair = frozenset((obj_a["label"], obj_b["label"]))
        distance = calculate_distance(obj_a, obj_b)
        distances.append((pair, distance))

    minimum = min(distance for _, distance in distances)

    winners = [
        pair
        for pair, distance in distances
        if math.isclose(distance, minimum, abs_tol=1e-9)
    ]

    return winners, minimum



import re

def expected_pair(answer):
    """
    Extract two object labels from answers such as:
    'A and C'
    'Object A and Object C'
    """

    labels = re.findall(
        r"\b([A-H])\b",
        str(answer).upper()
    )

    if len(labels) != 2:
        return None

    return frozenset(labels)



def audit_question(item):
    metadata = get_metadata(item)
    objects = get_objects(metadata)
    category = item["category"]
    answer = item["answer"]
    question = item["question"]

    if category not in ("spatial_reasoning", "spatial"):
        return None

    question_lower = question.lower()
    expected = str(answer).strip().upper()

    if "farthest to the left" in question_lower:
        winners = find_extreme(objects, "x", "min")
        return winners, expected

    if "farthest to the right" in question_lower:
        winners = find_extreme(objects, "x", "max")
        return winners, expected

    if "highest" in question_lower:
        winners = find_extreme(objects, "y", "min")
        return winners, expected

    if "closest centers" in question_lower:
        winners, minimum = find_closest_pairs(objects)
        return winners, expected_pair(answer), minimum

    if "to the left of" in question_lower:
        # Extract the two labels from the question.
        import re

        labels = re.findall(
            r"object\s+([A-H])",
            question,
            flags=re.IGNORECASE
        )

        if len(labels) != 2:
            return "UNPARSEABLE", expected

        obj_a = next(
            obj for obj in objects
            if obj["label"] == labels[0].upper()
        )
        obj_b = next(
            obj for obj in objects
            if obj["label"] == labels[1].upper()
        )

        ax, _ = center(obj_a)
        bx, _ = center(obj_b)

        actual = "YES" if ax < bx else "NO"

        return actual, expected

    return "UNKNOWN_SPATIAL_QUESTION", expected


def main():
    if not QA_PATH.exists():
        raise FileNotFoundError(QA_PATH)

    qa_data = load_json(QA_PATH)

    checked = 0
    passed = 0
    failed = 0
    ambiguous = 0
    skipped = 0

    category_stats = Counter()

    print("\n========== SPATIAL GROUND-TRUTH AUDIT ==========\n")

    for item in qa_data:
        category = item["category"]

        if category not in ("spatial_reasoning", "spatial"):
            continue

        checked += 1
        qid = item["question_id"]
        question = item["question"]

        try:
            result = audit_question(item)

            if result is None:
                skipped += 1
                continue

            actual, expected = result[0], result[1]

            if actual == "UNKNOWN_SPATIAL_QUESTION":
                skipped += 1
                print(f"[SKIPPED] {qid}: {question}")
                continue

            if actual == "UNPARSEABLE":
                failed += 1
                category_stats["failed"] += 1
                print(f"[FAIL] {qid}: Could not parse question")
                continue

            if "closest centers" in question.lower():
                minimum = result[2]

                if len(actual) > 1:
                    ambiguous += 1
                    print(
                        f"[AMBIGUOUS] {qid}: Multiple closest pairs "
                        f"({len(actual)})"
                    )
                    continue

                correct = (
                    len(actual) == 1
                    and actual[0] == expected
                )

                print(
                    f"[{'PASS' if correct else 'FAIL'}] {qid}: "
                    f"Expected={sorted(expected) if expected else None}, "
                    f"Actual={sorted(actual[0]) if actual else None}, "
                    f"Distance={minimum:.2f}"
                )

            elif isinstance(actual, list):
                if len(actual) > 1:
                    ambiguous += 1
                    print(
                        f"[AMBIGUOUS] {qid}: "
                        f"Multiple valid labels: {actual}"
                    )
                    continue

                correct = (
                    len(actual) == 1
                    and actual[0] == expected
                )

                print(
                    f"[{'PASS' if correct else 'FAIL'}] {qid}: "
                    f"Expected={expected}, Actual={actual}"
                )

            else:
                correct = actual == expected

                print(
                    f"[{'PASS' if correct else 'FAIL'}] {qid}: "
                    f"Expected={expected}, Actual={actual}"
                )

            if correct:
                passed += 1
                category_stats["passed"] += 1
            else:
                failed += 1
                category_stats["failed"] += 1

        except Exception as error:
            failed += 1
            category_stats["failed"] += 1
            print(f"[ERROR] {qid}: {error}")

    # Debug: inspect the three closest-pair QA records
    print("\n========== CLOSEST-PAIR QA DEBUG ==========")

    debug_ids = {
        "img_3001_q_13",
        "img_5001_q_17",
        "img_8001_q_23",
    }

    for item in qa_data:
        if item["question_id"] in debug_ids:
            print("\nQuestion ID:", item["question_id"])
            print("Question:", item["question"])
            print("Expected answer:", repr(item["answer"]))

    print("\n========== AUDIT SUMMARY ==========")
    print(f"Spatial questions found: {checked}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Ambiguous: {ambiguous}")
    print(f"Skipped: {skipped}")

    audited = passed + failed

    if audited:
        print(
            f"Ground-truth consistency: "
            f"{passed}/{audited} ({passed / audited * 100:.2f}%)"
        )


if __name__ == "__main__":
    main()
