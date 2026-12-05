import json
import math
import re
from collections import defaultdict
from pathlib import Path

# Run from the project root:
# python src/semantic_evaluator.py
PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "data" / "results"
METADATA_DIR = PROJECT_DIR / "data" / "metadata"

INPUT_PATH = RESULTS_DIR / "gemini_2_5_flash_semantic_results.json"
OUTPUT_PATH = RESULTS_DIR / "gemini_2_5_flash_dual_v4_results.json"

OBJECT_ID_PATTERN = re.compile(r"\bobjects?\s*(\d+(?:\s*(?:,|and|&)\s*\d+)*)", re.IGNORECASE)


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "").strip().lower()).strip(" .,!?:;")


def image_index_from_question_id(question_id):
    match = re.match(r"img_(\d+)_q_", str(question_id))
    if not match:
        raise ValueError(f"Cannot extract image index from question_id: {question_id}")
    return int(match.group(1))


def load_metadata(image_index, cache):
    if image_index not in cache:
        path = METADATA_DIR / f"metadata_{image_index}.json"
        if not path.exists():
            raise FileNotFoundError(f"Metadata file not found: {path}")
        with path.open("r", encoding="utf-8") as file:
            cache[image_index] = json.load(file)
    return cache[image_index]


def extract_object_ids(text):
    found = set()
    for group in OBJECT_ID_PATTERN.findall(str(text or "")):
        found.update(int(value) for value in re.findall(r"\d+", group))
    return sorted(found)


def get_expected_ids(answer):
    return extract_object_ids(answer)


def object_center(obj):
    center = obj.get("center")
    if isinstance(center, dict) and "x" in center and "y" in center:
        return float(center["x"]), float(center["y"])
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        return float(center[0]), float(center[1])
    position = obj.get("position", {})
    x, y, size = position.get("x"), position.get("y"), obj.get("size")
    if x is None or y is None or size is None:
        raise ValueError(f"Object {obj.get('object_id')} has no usable center/position")
    return float(x) + float(size) / 2, float(y) + float(size) / 2


def build_description_index(objects):
    index = defaultdict(list)
    for obj in objects:
        color = normalize(obj.get("color", ""))
        shape = normalize(obj.get("type", obj.get("shape", "")))
        if color and shape:
            index[f"{color} {shape}"].append(int(obj["object_id"]))
    return {phrase: sorted(set(ids)) for phrase, ids in index.items()}


def extract_description_groups(prediction, objects):
    text = normalize(prediction)
    groups = []
    for phrase, ids in build_description_index(objects).items():
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            groups.append({"phrase": phrase, "candidate_ids": ids[:]})
    return groups


def choose_extreme(candidate_ids, objects, axis, direction):
    by_id = {int(obj["object_id"]): obj for obj in objects}
    if not candidate_ids:
        return []
    def coordinate(object_id):
        x, y = object_center(by_id[object_id])
        return x if axis == "x" else y
    target = (min if direction == "min" else max)(coordinate(i) for i in candidate_ids)
    return sorted(i for i in candidate_ids
                  if math.isclose(coordinate(i), target, abs_tol=1e-9))


def resolve_closest_pair(groups, objects):
    if len(groups) != 2:
        return None, "Closest-center resolution requires exactly two distinct descriptions."
    by_id = {int(obj["object_id"]): obj for obj in objects}
    pairs = []
    for a in groups[0]["candidate_ids"]:
        for b in groups[1]["candidate_ids"]:
            if a == b:
                continue
            ax, ay = object_center(by_id[a])
            bx, by = object_center(by_id[b])
            pairs.append((math.hypot(ax - bx, ay - by), a, b))
    if not pairs:
        return None, "No distinct object pair could be formed."
    best_distance = min(row[0] for row in pairs)
    winners = sorted({
        tuple(sorted((a, b))) for distance, a, b in pairs
        if math.isclose(distance, best_distance, abs_tol=1e-9)
    })
    if len(winners) != 1:
        return None, "The closest described pair is tied; no unique resolution is possible."
    return list(winners[0]), "Question relation uniquely selects the closest pair."


def qualifier_conflict(prediction, groups, objects):
    """Reject contradictory explicit clues instead of letting the question rescue them."""
    text = normalize(prediction)
    if len(groups) != 1 or len(groups[0]["candidate_ids"]) < 2:
        return None
    ids = groups[0]["candidate_ids"]
    by_id = {int(obj["object_id"]): obj for obj in objects}
    selections = []

    if re.search(r"\blargest\b|\bbiggest\b", text):
        size = max(float(by_id[i].get("size", 0)) for i in ids)
        selections.append(("largest", {i for i in ids
                           if math.isclose(float(by_id[i].get("size", 0)), size)}))
    if re.search(r"\bsmallest\b", text):
        size = min(float(by_id[i].get("size", 0)) for i in ids)
        selections.append(("smallest", {i for i in ids
                           if math.isclose(float(by_id[i].get("size", 0)), size)}))
    if re.search(r"\bon the right\b|\brightmost\b", text):
        selections.append(("rightmost", set(choose_extreme(ids, objects, "x", "max"))))
    if re.search(r"\bon the left\b|\bleftmost\b", text):
        selections.append(("leftmost", set(choose_extreme(ids, objects, "x", "min"))))
    if re.search(r"\bhighest\b|\bon top\b|\btopmost\b", text):
        selections.append(("highest", set(choose_extreme(ids, objects, "y", "min"))))

    for index, (name_a, set_a) in enumerate(selections):
        for name_b, set_b in selections[index + 1:]:
            if set_a.isdisjoint(set_b):
                return (f"Prediction contains conflicting qualifiers: {name_a} selects "
                        f"{sorted(set_a)}, while {name_b} selects {sorted(set_b)}.")
    return None


def classify_ids(predicted_ids, expected_ids):
    predicted_ids = sorted(set(predicted_ids))
    expected_ids = sorted(set(expected_ids))
    if not expected_ids:
        return "unresolved", "Ground-truth object IDs could not be extracted."
    if predicted_ids == expected_ids:
        return "correct", "Predicted object IDs match the ground truth."
    if predicted_ids and set(predicted_ids).issubset(set(expected_ids)):
        return "partially_correct", "Some required objects were identified, but the full answer was not."
    if predicted_ids:
        return "incorrect", "Predicted object IDs differ from the ground truth."
    return "unresolved", "No reliable object IDs could be extracted."


def evaluate_spatial_dual(result, metadata):
    objects = metadata.get("objects", [])
    expected = get_expected_ids(result.get("expected_answer", ""))
    question = normalize(result.get("question", ""))
    prediction = normalize(result.get("predicted_answer", ""))
    valid_ids = {int(obj["object_id"]) for obj in objects}
    explicit_ids = extract_object_ids(prediction)
    groups = extract_description_groups(prediction, objects)
    ambiguous = [
        {"phrase": g["phrase"], "candidate_object_ids": g["candidate_ids"]}
        for g in groups if len(g["candidate_ids"]) > 1
    ]

    # STRICT: only what the model explicitly identifies. Never use the question
    # to choose among visually ambiguous candidates.
    strict_ids = []
    strict_reason = ""
    strict_forced_status = None

    if explicit_ids:
        invalid = sorted(set(explicit_ids) - valid_ids)
        if invalid:
            strict_forced_status = "unresolved"
            strict_reason = f"Prediction references IDs absent from metadata: {invalid}."
        else:
            strict_ids = explicit_ids
            strict_reason = "Explicit object IDs stated by the model."
    else:
        unique_groups = [g for g in groups if len(g["candidate_ids"]) == 1]
        strict_ids = sorted({g["candidate_ids"][0] for g in unique_groups})
        if ambiguous and strict_ids:
            strict_reason = "At least one object is uniquely identified; another description is ambiguous."
        elif ambiguous:
            strict_reason = "The visual description matches multiple objects; no unique identity was stated."
        elif strict_ids:
            strict_reason = "All extracted visual descriptions uniquely identify objects."
        else:
            strict_reason = "No object ID or recognized color-shape description was found."

    conflict = qualifier_conflict(prediction, groups, objects)
    if conflict:
        strict_forced_status = "incorrect"
        strict_ids = []
        strict_reason = conflict

    if strict_forced_status:
        strict_status = strict_forced_status
    elif ambiguous and strict_ids and len(expected) > 1:
        # Keep the identified subset for partial-credit assessment. The expected
        # answer is used only here for scoring, not to infer the model's meaning.
        strict_status, _ = classify_ids(strict_ids, expected)
        if strict_status == "correct":
            strict_reason += " The uniquely identified objects cover the full answer."
        elif strict_status == "partially_correct":
            strict_reason += " Partial credit: one or more required objects remain ambiguous."
        else:
            strict_reason = "The uniquely identified object(s) do not match the required set."
    else:
        strict_status, score_reason = classify_ids(strict_ids, expected)
        if strict_status in ("incorrect", "unresolved") or not strict_reason:
            strict_reason = score_reason

    # CONTEXT-ASSISTED: may use the relation explicitly asked in the question
    # to disambiguate descriptions, but never consults the expected answer.
    context_ids = strict_ids[:]
    context_reason = strict_reason
    context_forced_status = strict_forced_status

    if not conflict and not explicit_ids and groups:
        if ("which object is highest" in question or "highest in the image" in question):
            candidates = sorted({i for g in groups for i in g["candidate_ids"]})
            if any(len(g["candidate_ids"]) > 1 for g in groups):
                context_ids = choose_extreme(candidates, objects, "y", "min")
                context_reason = "Context-assisted: selected the highest object among the described candidates."
        elif "farthest to the right" in question or "rightmost" in question:
            candidates = sorted({i for g in groups for i in g["candidate_ids"]})
            if any(len(g["candidate_ids"]) > 1 for g in groups):
                context_ids = choose_extreme(candidates, objects, "x", "max")
                context_reason = "Context-assisted: selected the rightmost object among the described candidates."
        elif "which two objects" in question and "closest centers" in question:
            if len(groups) == 2 and any(len(g["candidate_ids"]) > 1 for g in groups):
                pair, why = resolve_closest_pair(groups, objects)
                if pair is not None:
                    context_ids = pair
                    context_reason = "Context-assisted: " + why

    if context_forced_status:
        context_status = context_forced_status
    else:
        context_status, context_score_reason = classify_ids(context_ids, expected)
        if not context_reason or context_status in ("incorrect", "unresolved"):
            context_reason = context_score_reason

    return {
        "expected_object_ids_v4": expected,
        "description_groups_v4": groups,
        "ambiguous_matches_v4": ambiguous,
        "strict": {
            "predicted_object_ids": strict_ids,
            "status": strict_status,
            "reason": strict_reason,
        },
        "context_assisted": {
            "predicted_object_ids": context_ids,
            "status": context_status,
            "reason": context_reason,
        },
    }


def evaluate_non_spatial(result):
    expected = normalize(result.get("expected_answer", ""))
    predicted = normalize(result.get("predicted_answer", ""))
    status = "correct" if expected == predicted else "incorrect"
    reason = "Normalized exact-answer comparison."
    return {
        "strict": {"predicted_object_ids": [], "status": status, "reason": reason},
        "context_assisted": {"predicted_object_ids": [], "status": status, "reason": reason},
    }


def summarize(results, mode):
    stats = defaultdict(lambda: {
        "total": 0, "correct": 0, "incorrect": 0,
        "partially_correct": 0, "unresolved": 0
    })
    for item in results:
        category = normalize(item.get("category", "unknown")).replace(" ", "_")
        status = item[f"evaluation_{mode}_v4"]["status"]
        stats[category]["total"] += 1
        stats[category][status] += 1

    totals = {key: sum(row[key] for row in stats.values())
              for key in ("correct", "incorrect", "partially_correct", "unresolved")}
    total = len(results)
    fully_resolved = totals["correct"] + totals["incorrect"]
    scored = fully_resolved + totals["partially_correct"]
    return {
        "total_questions": total,
        **totals,
        "fully_resolved_questions": fully_resolved,
        "scored_questions_including_partial": scored,
        "fully_resolved_coverage_percent": round(fully_resolved / total * 100, 2) if total else 0.0,
        "accuracy_on_fully_resolved_percent": round(
            totals["correct"] / fully_resolved * 100, 2) if fully_resolved else None,
        "conservative_full_credit_accuracy_percent": round(
            totals["correct"] / total * 100, 2) if total else 0.0,
        "category_statistics": dict(stats),
    }


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input results not found: {INPUT_PATH}\n"
            "Make sure the original semantic results JSON is in data/results."
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        source = json.load(file)
    source_results = source.get("results", [])
    if not isinstance(source_results, list):
        raise ValueError("Input JSON must contain a 'results' list.")

    metadata_cache = {}
    evaluated = []
    for original in source_results:
        item = dict(original)
        category = normalize(item.get("category", "")).replace(" ", "_")
        if category == "spatial_reasoning":
            image_index = image_index_from_question_id(item.get("question_id", ""))
            metadata = load_metadata(image_index, metadata_cache)
            dual = evaluate_spatial_dual(item, metadata)
        else:
            dual = evaluate_non_spatial(item)

        item["evaluation_strict_v4"] = dual["strict"]
        item["evaluation_context_assisted_v4"] = dual["context_assisted"]
        if category == "spatial_reasoning":
            item["expected_object_ids_v4"] = dual["expected_object_ids_v4"]
            item["description_groups_v4"] = dual["description_groups_v4"]
            item["ambiguous_matches_v4"] = dual["ambiguous_matches_v4"]
        evaluated.append(item)

    strict_summary = summarize(evaluated, "strict")
    context_summary = summarize(evaluated, "context_assisted")
    output = {
        "model": source.get("model", "unknown"),
        "evaluation_version": 4,
        "evaluation_policy": {
            "strict": (
                "Scores only identities explicitly stated by the model. It does not use "
                "the question's spatial relation to choose among ambiguous descriptions. "
                "A uniquely identified subset of a multi-object answer can receive partial credit."
            ),
            "context_assisted": (
                "May use the relation stated in the question (highest, rightmost, closest "
                "centers) to disambiguate the model's described candidate objects. It never "
                "uses the expected answer to infer a prediction. Contradictory explicit "
                "qualifiers remain incorrect."
            ),
            "non_spatial": "Uses normalized exact-answer comparison in both modes."
        },
        "summary": {
            "strict": strict_summary,
            "context_assisted": context_summary,
        },
        "results": evaluated,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n=== VisionBench Dual Evaluation v4 ===")
    print(f"Model: {output['model']}")
    for mode, summary in (("STRICT", strict_summary),
                          ("CONTEXT-ASSISTED", context_summary)):
        print(f"\n{mode}")
        print(f"  Total: {summary['total_questions']}")
        print(f"  Correct: {summary['correct']}")
        print(f"  Incorrect: {summary['incorrect']}")
        print(f"  Partially correct: {summary['partially_correct']}")
        print(f"  Unresolved: {summary['unresolved']}")
        print(f"  Fully resolved coverage: {summary['fully_resolved_coverage_percent']}%")
        print(f"  Accuracy on fully resolved: {summary['accuracy_on_fully_resolved_percent']}%")
        print(f"  Conservative full-credit accuracy: "
              f"{summary['conservative_full_credit_accuracy_percent']}%")
        print("  By category:")
        for category, stats in summary["category_statistics"].items():
            print(
                f"    {category}: {stats['correct']} correct, "
                f"{stats['incorrect']} incorrect, "
                f"{stats['partially_correct']} partial, "
                f"{stats['unresolved']} unresolved / {stats['total']} total"
            )

    print(f"\nSaved dual evaluation to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
