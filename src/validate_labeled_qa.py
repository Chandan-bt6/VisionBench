
import json
import math
from pathlib import Path
from itertools import combinations

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiments" / "labeled_density_full"

def main():
    with (DATA / "qa_dataset.json").open(encoding="utf-8") as f:
        questions = json.load(f)

    metadata_by_image = {}

    for path in DATA.glob("objects_*/metadata/*.json"):
        with path.open(encoding="utf-8") as f:
            meta = json.load(f)
        metadata_by_image[meta["image_id"]] = meta

    errors = []

    for q in questions:
        meta = metadata_by_image.get(q["image_id"])

        if meta is None:
            errors.append(f"{q['question_id']}: missing metadata")
            continue

        if q["image_file"] != meta["image_file"]:
            errors.append(f"{q['question_id']}: image filename mismatch")
            continue

        objects = meta["objects"]
        labels = {o["label"]: o for o in objects}
        category = q["category"]
        question = q["question"]
        expected = None

        if category == "counting":
            expected = str(len(objects))

        elif category == "ocr":
            expected = meta["text_overlay"]

        elif category in ("color_recognition", "shape_recognition"):
            label = question.split("object ")[-1].rstrip("?")
            obj = labels.get(label)

            if obj is None:
                errors.append(f"{q['question_id']}: unknown object label")
                continue

            expected = (
                obj["color"] if category == "color_recognition"
                else obj["type"]
            )

        elif category == "spatial_reasoning":
            if question.startswith("Which labeled object is farthest to the left?"):
                obj = min(objects, key=lambda o: o["center"]["x"])
                expected = obj["label"]

            elif question.startswith("Which labeled object is farthest to the right?"):
                obj = max(objects, key=lambda o: o["center"]["x"])
                expected = obj["label"]

            elif question.startswith("Which labeled object is highest"):
                obj = min(objects, key=lambda o: o["center"]["y"])
                expected = obj["label"]

            elif question.startswith("Is object "):
                parts = question.split()

                label_a = parts[2]
                label_b = parts[8].rstrip("?")

                a = labels[label_a]
                b = labels[label_b]

                expected = (
        "yes" if a["center"]["x"] < b["center"]["x"]
        else "no"
    )

            elif question.startswith("Which two objects"):
                pairs = []

                for a, b in combinations(objects, 2):
                    distance = math.hypot(
                        a["center"]["x"] - b["center"]["x"],
                        a["center"]["y"] - b["center"]["y"]
                    )
                    pairs.append((distance, a["label"], b["label"]))

                pairs.sort()

                if (
                    len(pairs) > 1
                    and pairs[1][0] - pairs[0][0] < 5.0
                    ):
                    errors.append(f"{q['question_id']}: ambiguous closest-pair ground truth")
                    continue

                expected = f"{pairs[0][1]} and {pairs[0][2]}"

            else:
                errors.append(f"{q['question_id']}: unknown spatial question")
                continue

        if expected is not None and str(q["answer"]).lower() != str(expected).lower():
            errors.append(
                f"{q['question_id']}: stored={q['answer']}, expected={expected}"
            )

    print("========== INDEPENDENT VALIDATION ==========")
    print(f"Questions checked: {len(questions)}")
    print(f"Validation errors: {len(errors)}")

    for error in errors:
        print("-", error)

    if not errors:
        print("All answers match the metadata.")

if __name__ == "__main__":
    main()
