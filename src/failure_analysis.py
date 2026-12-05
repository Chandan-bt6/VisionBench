"""
VisionBench Failure Analysis v3
--------------------------------
Fixes the v2 pair-matching bug by comparing the MODEL'S PREDICTED
(color, shape) pair against every OTHER object's actual (color, shape)
pair in the SAME image.

Run from the project root:
    python src/failure_analysis.py

Default inputs:
    data/metadata/metadata_*.json
    data/results/gemini_2_5_flash_semantic_results.json

If your semantic results file has a different name, edit RESULTS_PATH below.
"""

import json
import re
from pathlib import Path
from collections import defaultdict

PROJECT_DIR = Path(__file__).resolve().parents[1]
METADATA_DIR = PROJECT_DIR / "data" / "metadata"
RESULTS_PATH = PROJECT_DIR / "data" / "results" / "gemini_2_5_flash_semantic_results.json"

COLOR_WORDS = {
    "red", "blue", "green", "yellow", "purple", "orange",
    "pink", "black", "white", "brown", "gray", "grey"
}
SHAPE_WORDS = {
    "circle", "square", "rectangle", "triangle", "pentagon",
    "hexagon", "star", "oval", "diamond"
}

def norm(value):
    return re.sub(r"\s+", " ", str(value or "").strip().lower())

def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def find_records(data):
    """Find a list of result-like dictionaries in common JSON layouts."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("results", "evaluations", "items", "questions", "data"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        # Some files wrap records one level deeper.
        for value in data.values():
            if isinstance(value, dict):
                found = find_records(value)
                if found:
                    return found
    return []

def first_value(record, keys):
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None

def extract_object_id(record):
    # Prefer an explicit object ID.
    value = first_value(record, ("object_id", "target_object_id", "target_id"))
    if value is not None:
        match = re.search(r"\d+", str(value))
        if match:
            return int(match.group())
    # The dataset's question text usually names "Object N".
    question = str(first_value(record, ("question", "prompt")) or "")
    match = re.search(r"\bobject\s*#?\s*(\d+)\b", question, re.I)
    if match:
        return int(match.group(1))
    # Some question IDs contain an object number, but do not assume it unless
    # the explicit question text is unavailable.
    return None

def extract_image_id(record):
    value = first_value(record, ("image_id", "imageId"))
    if value is not None:
        match = re.search(r"\d+", str(value))
        if match:
            return int(match.group())
    qid = str(first_value(record, ("question_id", "id")) or "")
    match = re.search(r"img[_-](\d+)", qid, re.I)
    if match:
        return int(match.group(1))
    image_path = str(first_value(record, ("image_path", "image_file")) or "")
    match = re.search(r"image[_-](\d+)", image_path, re.I)
    return int(match.group(1)) if match else None

def infer_category(record):
    category = norm(first_value(record, ("category", "question_type", "type")) or "")
    if "color" in category:
        return "color"
    if "shape" in category:
        return "shape"
    question = norm(first_value(record, ("question", "prompt")) or "")
    if "color" in question or "colour" in question:
        return "color"
    if "shape" in question or "what type of" in question:
        return "shape"
    return None

def extract_prediction(record):
    value = first_value(record, (
        "prediction", "model_prediction", "predicted_answer",
        "response", "answer", "output"
    ))
    if isinstance(value, dict):
        value = first_value(value, ("text", "answer", "content"))
    return str(value or "").strip()

def extract_expected(record):
    value = first_value(record, ("expected", "expected_answer", "ground_truth", "correct_answer"))
    return str(value or "").strip()

def extract_attribute(text, vocabulary):
    """Return a canonical attribute word if present in the model's answer."""
    s = norm(text)
    # Prefer whole-word matches. If several appear, return all for diagnostics.
    found = [word for word in vocabulary if re.search(r"\b" + re.escape(word) + r"\b", s)]
    return sorted(found, key=lambda x: s.find(x))

def load_metadata():
    scenes = {}
    for path in sorted(METADATA_DIR.glob("metadata_*.json")):
        data = load_json(path)
        image_id = data.get("image_id")
        if image_id is None:
            match = re.search(r"(\d+)", path.stem)
            if match:
                image_id = int(match.group(1))
        if image_id is None:
            continue
        objects = {}
        for obj in data.get("objects", []):
            oid = obj.get("object_id")
            if oid is None:
                continue
            objects[int(oid)] = {
                "color": norm(obj.get("color")),
                "shape": norm(obj.get("type", obj.get("shape")))
            }
        scenes[int(image_id)] = objects
    return scenes

def main():
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Could not find results file:\n{RESULTS_PATH}\n"
            "Edit RESULTS_PATH at the top of this script to point to your semantic results JSON."
        )

    scenes = load_metadata()
    records = find_records(load_json(RESULTS_PATH))
    if not records:
        raise ValueError("No result records found. Expected a JSON list or a dict containing a results/evaluations/items list.")

    # Keep one color and one shape result for each (image, object).
    observed = defaultdict(dict)
    for record in records:
        if not isinstance(record, dict):
            continue
        image_id = extract_image_id(record)
        object_id = extract_object_id(record)
        category = infer_category(record)
        if image_id is None or object_id is None or category not in ("color", "shape"):
            continue
        predicted = extract_prediction(record)
        expected = extract_expected(record)
        vocabulary = COLOR_WORDS if category == "color" else SHAPE_WORDS
        pred_words = extract_attribute(predicted, vocabulary)
        exp_words = extract_attribute(expected, vocabulary)
        observed[(image_id, object_id)][category] = {
            "prediction": pred_words[0] if len(pred_words) == 1 else (", ".join(pred_words) if pred_words else norm(predicted)),
            "expected": exp_words[0] if len(exp_words) == 1 else (", ".join(exp_words) if exp_words else norm(expected)),
            "raw_prediction": predicted,
            "raw_expected": expected,
        }

    both_wrong = []
    for (image_id, object_id), attrs in sorted(observed.items()):
        if "color" not in attrs or "shape" not in attrs:
            continue
        color, shape = attrs["color"], attrs["shape"]
        if color["prediction"] != color["expected"] and shape["prediction"] != shape["expected"]:
            both_wrong.append((image_id, object_id, color, shape))

    print("\n=== VisionBench Failure Analysis v3 ===")
    print(f"Result records read: {len(records)}")
    print(f"Scenes loaded: {len(scenes)}")
    print(f"Objects with both color AND shape wrong: {len(both_wrong)}")

    exact_pair_matches = 0
    reciprocal_edges = defaultdict(set)
    mapping = {}

    for image_id, object_id, color, shape in both_wrong:
        scene = scenes.get(image_id, {})
        predicted_pair = (norm(color["prediction"]), norm(shape["prediction"]))
        expected_pair = (norm(color["expected"]), norm(shape["expected"]))

        matches = [
            other_id for other_id, actual in scene.items()
            if other_id != object_id
            and (actual["color"], actual["shape"]) == predicted_pair
        ]
        mapping[(image_id, object_id)] = matches
        if matches:
            exact_pair_matches += 1

        print(f"\nImage {image_id} — Object {object_id}")
        print(f"  Actual pair:    {expected_pair[0]} {expected_pair[1]}")
        print(f"  Predicted pair: {predicted_pair[0]} {predicted_pair[1]}")
        if matches:
            for other_id in matches:
                actual = scene[other_id]
                print(f"  MATCH: predicted pair is exactly Object {other_id}'s actual pair "
                      f"({actual['color']} {actual['shape']})")
                reciprocal_edges[(image_id, object_id)].add(other_id)
        else:
            print("  MATCH: no other object has this exact color-shape pair")

    # Reciprocal pair swaps: A predicts B's pair and B predicts A's pair.
    reciprocal = []
    for (image_id, source), targets in reciprocal_edges.items():
        for target in targets:
            if source in reciprocal_edges.get((image_id, target), set()):
                pair = (image_id, min(source, target), max(source, target))
                if pair not in reciprocal:
                    reciprocal.append(pair)

    print("\n=== Summary ===")
    print(f"Exact predicted-pair match to another object: {exact_pair_matches}/{len(both_wrong)}")
    print(f"Reciprocal swaps detected: {len(reciprocal)}")
    if reciprocal:
        for image_id, a, b in sorted(reciprocal):
            print(f"  Image {image_id}: Object {a} <-> Object {b}")
    else:
        print("  None")

    print("\n=== Interpretation guardrail ===")
    print(
        "These are output-level attribute-pair matches. They show that the model's "
        "reported color+shape combination belongs to another object in the same scene. "
        "They do NOT prove why the model made the error or establish its internal attention mechanism."
    )

if __name__ == "__main__":
    main()
