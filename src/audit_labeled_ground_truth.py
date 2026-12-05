
import json
import math
import re
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_DIR / "data" / "experiments" / "labeled_density_full"
QA_PATH = DATA_ROOT / "qa_dataset.json"

SPATIAL_CATEGORIES = {"spatial_reasoning", "spatial"}
VALID_CATEGORIES = {
    "counting",
    "ocr",
    "color_recognition",
    "shape_recognition",
    *SPATIAL_CATEGORIES,
}


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_metadata(item):
    condition = item["object_count_condition"]
    replicate = item["replicate_index"]

    filename = f"metadata_{condition}_{replicate:02d}_labeled.json"
    path = DATA_ROOT / f"objects_{condition}" / "metadata" / filename

    if not path.exists():
        raise FileNotFoundError(f"Metadata not found: {path}")

    return load_json(path)


def get_image_path(item):
    condition = item["object_count_condition"]
    return (
        DATA_ROOT
        / f"objects_{condition}"
        / "images"
        / item["image_file"]
    )


def center(obj):
    return obj["center"]["x"], obj["center"]["y"]


def distance(obj_a, obj_b):
    ax, ay = center(obj_a)
    bx, by = center(obj_b)
    return math.hypot(ax - bx, ay - by)


def extreme_labels(objects, axis, mode):
    values = [obj["center"][axis] for obj in objects]
    target = min(values) if mode == "min" else max(values)

    return [
        obj["label"]
        for obj in objects
        if math.isclose(
            obj["center"][axis],
            target,
            abs_tol=1e-9
        )
    ]


def closest_pairs(objects):
    pairs = []

    for a, b in combinations(objects, 2):
        pairs.append((
            frozenset((a["label"], b["label"])),
            distance(a, b)
        ))

    if not pairs:
        return [], None

    minimum = min(d for _, d in pairs)

    winners = [
        pair for pair, d in pairs
        if math.isclose(d, minimum, abs_tol=1e-9)
    ]

    return winners, minimum


def extract_pair(answer):
    labels = re.findall(r"\b([A-H])\b", str(answer).upper())

    if len(labels) != 2 or labels[0] == labels[1]:
        return None

    return frozenset(labels)


def extract_question_labels(question):
    return re.findall(
        r"\bobject\s+([A-H])\b",
        question,
        flags=re.IGNORECASE
    )


def validate_metadata(item, metadata):
    errors = []

    if metadata.get("image_id") != item.get("image_id"):
        errors.append("image_id mismatch")

    if metadata.get("image_file") != item.get("image_file"):
        errors.append("image filename mismatch")

    if metadata.get("object_count_condition") != item.get(
        "object_count_condition"
    ):
        errors.append("object_count_condition mismatch")

    if metadata.get("replicate_index") != item.get("replicate_index"):
        errors.append("replicate_index mismatch")

    objects = metadata.get("objects", [])
    labels = [obj.get("label") for obj in objects]

    if len(labels) != len(set(labels)):
        errors.append("duplicate object labels")

    expected_count = item.get("object_count_condition")

    if len(objects) != expected_count:
        errors.append(
            f"metadata object count mismatch: "
            f"expected {expected_count}, found {len(objects)}"
        )

    for obj in objects:
        if not obj.get("label"):
            errors.append("object missing label")

        if "center" not in obj:
            errors.append(f"{obj.get('label')}: missing center")
            continue

        if not all(axis in obj["center"] for axis in ("x", "y")):
            errors.append(f"{obj.get('label')}: incomplete center")

    return errors


def expected_answer(item, metadata):
    category = item["category"]
    question = item["question"]
    objects = metadata["objects"]

    labels = {
        obj["label"]: obj
        for obj in objects
    }

    if category == "counting":
        return str(len(objects))

    if category == "ocr":
        return str(metadata.get("text_overlay", ""))

    if category in ("color_recognition", "shape_recognition"):
        found = extract_question_labels(question)

        if len(found) != 1:
            raise ValueError("Could not identify exactly one object label")

        label = found[0].upper()

        if label not in labels:
            raise ValueError(f"Unknown object label: {label}")

        obj = labels[label]

        if category == "color_recognition":
            return str(obj["color"])

        return str(obj["type"])

    if category in SPATIAL_CATEGORIES:
        q = question.lower()

        if "farthest to the left" in q:
            return extreme_labels(objects, "x", "min")

        if "farthest to the right" in q:
            return extreme_labels(objects, "x", "max")

        if "highest" in q:
            return extreme_labels(objects, "y", "min")

        if "closest centers" in q:
            return closest_pairs(objects)

        if "to the left of" in q:
            found = extract_question_labels(question)

            if len(found) != 2:
                raise ValueError("Could not parse two labels in question")

            a, b = found[0].upper(), found[1].upper()

            if a not in labels or b not in labels:
                raise ValueError("Question refers to an unknown label")

            ax, _ = center(labels[a])
            bx, _ = center(labels[b])

            return "yes" if ax < bx else "no"

        raise ValueError("Unknown spatial question format")

    raise ValueError(f"Unsupported category: {category}")


def compare_answer(item, expected):
    category = item["category"]
    stored = str(item["answer"]).strip()

    if category in ("spatial_reasoning", "spatial"):
        question = item["question"].lower()

        if "closest centers" in question:
            winners, minimum = expected
            predicted_pair = extract_pair(stored)

            if len(winners) > 1:
                return "AMBIGUOUS", minimum

            if predicted_pair is None:
                return "FAIL", minimum

            return (
                "PASS" if predicted_pair == winners[0] else "FAIL",
                minimum
            )

        if isinstance(expected, list):
            if len(expected) > 1:
                return "AMBIGUOUS", None

            return (
                "PASS" if stored.upper() == expected[0].upper() else "FAIL",
                None
            )

        return (
            "PASS" if stored.lower() == expected.lower() else "FAIL",
            None
        )

    return (
        "PASS" if stored.lower() == str(expected).strip().lower() else "FAIL",
        None
    )


def main():
    if not QA_PATH.exists():
        raise FileNotFoundError(QA_PATH)

    qa_data = load_json(QA_PATH)

    counts = Counter()
    category_stats = defaultdict(Counter)
    seen_ids = set()

    print("\n========== COMPLETE GROUND-TRUTH AUDIT ==========\n")

    for item in qa_data:
        qid = item.get("question_id", "UNKNOWN_ID")
        category = item.get("category", "UNKNOWN_CATEGORY")

        counts["total"] += 1
        category_stats[category]["total"] += 1

        try:
            if qid in seen_ids:
                raise ValueError("Duplicate question_id")

            seen_ids.add(qid)

            if category not in VALID_CATEGORIES:
                raise ValueError(f"Unsupported category: {category}")

            required = (
                "image_id",
                "image_file",
                "object_count_condition",
                "replicate_index",
                "question",
                "answer",
            )

            missing = [key for key in required if key not in item]

            if missing:
                raise ValueError(f"Missing fields: {missing}")

            image_path = get_image_path(item)

            if not image_path.exists():
                raise FileNotFoundError(f"Image missing: {image_path}")

            metadata = get_metadata(item)

            metadata_errors = validate_metadata(item, metadata)

            if metadata_errors:
                raise ValueError("; ".join(metadata_errors))

            expected = expected_answer(item, metadata)
            status, extra = compare_answer(item, expected)

            counts[status.lower()] += 1
            category_stats[category][status.lower()] += 1

            if status == "PASS":
                print(f"[PASS] {qid}")

            elif status == "AMBIGUOUS":
                print(f"[AMBIGUOUS] {qid}: Ground truth has multiple valid answers")

            else:
                print(
                    f"[FAIL] {qid}: "
                    f"Stored={item['answer']}, "
                    f"Expected={expected}"
                )

            if extra is not None:
                print(f"       Closest distance: {extra:.2f}")

        except Exception as error:
            counts["error"] += 1
            category_stats[category]["error"] += 1
            print(f"[ERROR] {qid}: {error}")

    print("\n========== CATEGORY SUMMARY ==========")

    for category, stats in sorted(category_stats.items()):
        print(
            f"{category:22} "
            f"Total={stats['total']:3} "
            f"Pass={stats['pass']:3} "
            f"Fail={stats['fail']:3} "
            f"Ambiguous={stats['ambiguous']:3} "
            f"Error={stats['error']:3}"
        )

    print("\n========== OVERALL SUMMARY ==========")
    print(f"Total questions: {counts['total']}")
    print(f"Passed:          {counts['pass']}")
    print(f"Failed:          {counts['fail']}")
    print(f"Ambiguous:       {counts['ambiguous']}")
    print(f"Errors:          {counts['error']}")

    audited = counts["pass"] + counts["fail"]

    if audited:
        consistency = counts["pass"] / audited * 100
        print(f"Ground-truth consistency (excluding ambiguous/errors): "
              f"{consistency:.2f}%")

    print("\nAudit complete.")


if __name__ == "__main__":
    main()
