import argparse
import json
import math
import random
import re
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_DIR / "config" / "density_experiment.json"
OUTPUT_ROOT = PROJECT_DIR / "data" / "experiments" / "density_full"


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def boxes_overlap(a, b, gap):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (
        ax2 + gap <= bx1 or ax1 >= bx2 + gap
        or ay2 + gap <= by1 or ay1 >= by2 + gap
    )


def draw_object(draw, object_id, rng, cfg, existing):
    width = height = cfg["image_size"]
    margin = cfg["margin"]
    min_size, max_size = cfg["object_size_range"]
    gap = cfg["min_gap"]

    for _ in range(cfg["max_placement_attempts"]):
        size = rng.randint(min_size, max_size)
        x = rng.randint(margin, width - margin - size)
        y = rng.randint(margin, height - margin - size)
        bbox = [x, y, x + size, y + size]

        if any(boxes_overlap(bbox, item["bbox"], gap) for item in existing):
            continue

        shape = rng.choice(cfg["object_types"])
        color = rng.choice(cfg["colors"])

        if shape == "circle":
            draw.ellipse(bbox, fill=color)
        elif shape == "square":
            draw.rectangle(bbox, fill=color)
        elif shape == "triangle":
            draw.polygon([
                (x + size / 2, y),
                (x, y + size),
                (x + size, y + size)
            ], fill=color)
        elif shape == "pentagon":
            draw.polygon([
                (x + size / 2, y),
                (x + size, y + size * 0.4),
                (x + size * 0.8, y + size),
                (x + size * 0.2, y + size),
                (x, y + size * 0.4)
            ], fill=color)
        else:
            raise ValueError(f"Unsupported shape: {shape}")

        return {
            "object_id": object_id,
            "type": shape,
            "color": color,
            "position": {"x": x, "y": y},
            "size": size,
            "bbox": bbox,
            "center": {"x": x + size / 2, "y": y + size / 2}
        }

    raise RuntimeError(
        f"Could not place object {object_id}. "
        "Try reducing object_size_range or min_gap."
    )


def make_image(cfg, object_count, replicate_index):
    # Paired seeds: the first 3 objects are identical across 3/5/8 groups
    # for a given replicate, unless a placement collision forces a retry.
    image_seed = cfg["base_seed"] + replicate_index
    image_id = object_count * 1000 + replicate_index
    image_name = f"image_{object_count}_{replicate_index:02d}.png"
    metadata_name = f"metadata_{object_count}_{replicate_index:02d}.json"

    image = Image.new("RGB", (cfg["image_size"], cfg["image_size"]), "white")
    draw = ImageDraw.Draw(image)
    objects = []

    for object_id in range(1, object_count + 1):
        # Independent per-object RNG prevents extra objects from changing
        # the random attributes/placement sequence of earlier objects.
        object_rng = random.Random(image_seed * 10000 + object_id)
        obj = draw_object(draw, object_id, object_rng, cfg, objects)
        objects.append(obj)

    overlay = None
    if cfg["text_overlays"]["enabled"]:
        overlay_rng = random.Random(image_seed + 999_983)
        overlay = overlay_rng.choice(cfg["text_overlays"]["options"])
        draw.text((10, 10), overlay, fill="black", font=ImageFont.load_default())

    group_dir = OUTPUT_ROOT / f"objects_{object_count}"
    image_dir = group_dir / "images"
    metadata_dir = group_dir / "metadata"
    image_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    image.save(image_dir / image_name)
    metadata = {
        "image_id": image_id,
        "image_file": image_name,
        "image_size": {"width": cfg["image_size"], "height": cfg["image_size"]},
        "random_seed": image_seed,
        "replicate_index": replicate_index,
        "object_count_condition": object_count,
        "objects": objects,
        "text_overlay": overlay
    }
    with (metadata_dir / metadata_name).open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    return metadata, image_dir / image_name


def center(obj):
    c = obj.get("center")
    if isinstance(c, dict):
        return c["x"], c["y"]
    return None


def add_qa(items, metadata, image_rel, category, question, answer, difficulty="easy"):
    items.append({
        "question_id": f"img_{metadata['image_id']}_q_{len(items) + 1}",
        "image_id": metadata["image_id"],
        "image_path": image_rel.as_posix(),
        "object_count_condition": metadata["object_count_condition"],
        "replicate_index": metadata["replicate_index"],
        "category": category,
        "difficulty": difficulty,
        "question": question,
        "answer": str(answer)
    })


def make_qa(metadata, image_rel):
    items = []
    objects = metadata["objects"]
    image_id = metadata["image_id"]

    add_qa(items, metadata, image_rel, "counting",
           "How many total objects are in the image?", len(objects))

    if metadata.get("text_overlay"):
        add_qa(items, metadata, image_rel, "ocr",
               "What text is written on the image?", metadata["text_overlay"])

    for obj in objects:
        oid = obj["object_id"]
        add_qa(items, metadata, image_rel, "color_recognition",
               f"What is the color of object {oid}?", obj["color"])
        add_qa(items, metadata, image_rel, "shape_recognition",
               f"What is the shape of object {oid}?", obj["type"])

    positioned = []
    for obj in objects:
        xy = center(obj)
        if xy is None:
            raise ValueError(f"Missing center in image {image_id}, object {obj['object_id']}")
        positioned.append({"object_id": obj["object_id"], "x": xy[0], "y": xy[1]})

    if len(positioned) >= 2:
        left = sorted(positioned, key=lambda o: o["x"])
        right = sorted(positioned, key=lambda o: o["x"], reverse=True)
        top = sorted(positioned, key=lambda o: o["y"])

        if left[0]["x"] != left[1]["x"]:
            add_qa(items, metadata, image_rel, "spatial_reasoning",
                   "Which object is farthest to the left?",
                   f"Object {left[0]['object_id']}", "medium")
        if right[0]["x"] != right[1]["x"]:
            add_qa(items, metadata, image_rel, "spatial_reasoning",
                   "Which object is farthest to the right?",
                   f"Object {right[0]['object_id']}", "medium")
        if top[0]["y"] != top[1]["y"]:
            add_qa(items, metadata, image_rel, "spatial_reasoning",
                   "Which object is highest in the image?",
                   f"Object {top[0]['object_id']}", "medium")

        left_obj, right_obj = left[0], right[0]
        if left_obj["object_id"] != right_obj["object_id"]:
            add_qa(items, metadata, image_rel, "spatial_reasoning",
                   f"Is object {left_obj['object_id']} to the left of object {right_obj['object_id']}?",
                   "yes", "medium")

        pairs = []
        for a, b in combinations(positioned, 2):
            d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            pairs.append((d, a["object_id"], b["object_id"]))
        pairs.sort()
        if len(pairs) == 1 or (
            pairs[0][0] < pairs[1][0]
            and not math.isclose(pairs[0][0], pairs[1][0], abs_tol=1e-9)
        ):
            _, a_id, b_id = pairs[0]
            add_qa(items, metadata, image_rel, "spatial_reasoning",
                   "Which two objects have the closest centers?",
                   f"Object {a_id} and Object {b_id}", "hard")
    return items


def validate_dataset(qa_items, metadata_records):
    errors = []
    metadata_by_id = {m["image_id"]: m for m in metadata_records}
    seen_qids = set()

    for item in qa_items:
        qid = item["question_id"]
        if qid in seen_qids:
            errors.append(f"{qid}: duplicate question_id")
        seen_qids.add(qid)

        image_id = item["image_id"]
        metadata = metadata_by_id.get(image_id)
        if metadata is None:
            errors.append(f"{qid}: metadata missing for image_id {image_id}")
            continue

        if item["object_count_condition"] != len(metadata["objects"]):
            errors.append(f"{qid}: object-count condition does not match metadata")

        category = item["category"]
        question = item["question"]
        answer = item["answer"]
        objects = metadata["objects"]

        if category == "counting":
            expected = str(len(objects))
        elif category == "ocr":
            expected = str(metadata.get("text_overlay"))
        elif category in ("color_recognition", "shape_recognition"):
            match = re.search(r"object\s+(\d+)", question, re.I)
            if not match:
                errors.append(f"{qid}: cannot parse target object ID")
                continue
            oid = int(match.group(1))
            obj = next((o for o in objects if o["object_id"] == oid), None)
            if obj is None:
                errors.append(f"{qid}: target object {oid} missing")
                continue
            expected = obj["color"] if category == "color_recognition" else obj["type"]
        elif category == "spatial_reasoning":
            centers = [{"id": o["object_id"], "x": center(o)[0], "y": center(o)[1]}
                       for o in objects]
            if question == "Which object is farthest to the left?":
                ordered = sorted(centers, key=lambda o: o["x"])
                if len(ordered) < 2 or ordered[0]["x"] == ordered[1]["x"]:
                    errors.append(f"{qid}: ambiguous leftmost object")
                    continue
                expected = f"Object {ordered[0]['id']}"
            elif question == "Which object is farthest to the right?":
                ordered = sorted(centers, key=lambda o: o["x"], reverse=True)
                if len(ordered) < 2 or ordered[0]["x"] == ordered[1]["x"]:
                    errors.append(f"{qid}: ambiguous rightmost object")
                    continue
                expected = f"Object {ordered[0]['id']}"
            elif question == "Which object is highest in the image?":
                ordered = sorted(centers, key=lambda o: o["y"])
                if len(ordered) < 2 or ordered[0]["y"] == ordered[1]["y"]:
                    errors.append(f"{qid}: ambiguous highest object")
                    continue
                expected = f"Object {ordered[0]['id']}"
            elif question == "Which two objects have the closest centers?":
                pairs = sorted(
                    (math.hypot(a["x"] - b["x"], a["y"] - b["y"]), a["id"], b["id"])
                    for a, b in combinations(centers, 2)
                )
                if len(pairs) > 1 and math.isclose(pairs[0][0], pairs[1][0], abs_tol=1e-9):
                    errors.append(f"{qid}: ambiguous closest pair")
                    continue
                expected = f"Object {pairs[0][1]} and Object {pairs[0][2]}"
            else:
                match = re.fullmatch(
                    r"Is object (\d+) to the left of object (\d+)\?", question, re.I
                )
                if not match:
                    errors.append(f"{qid}: unsupported spatial question")
                    continue
                a_id, b_id = map(int, match.groups())
                a = next((o for o in centers if o["id"] == a_id), None)
                b = next((o for o in centers if o["id"] == b_id), None)
                if a is None or b is None:
                    errors.append(f"{qid}: spatial target object missing")
                    continue
                expected = "yes" if a["x"] < b["x"] else "no"
        else:
            errors.append(f"{qid}: unknown category {category}")
            continue

        if str(answer).strip().lower() != str(expected).strip().lower():
            errors.append(f"{qid}: answer mismatch; stored={answer!r}, expected={expected!r}")

    return errors


def main():
    parser = argparse.ArgumentParser(description="Generate and validate VisionBench object-density experiment.")
    parser.add_argument("--images-per-group", type=int, default=None,
                        help="Override config for a small test, e.g. --images-per-group 1")
    parser.add_argument("--clean", action="store_true",
                        help="Delete only the existing density experiment output before regenerating.")
    args = parser.parse_args()

    cfg = load_config()
    images_per_group = args.images_per_group or cfg["images_per_group"]
    if images_per_group < 1:
        raise ValueError("--images-per-group must be at least 1")

    if args.clean and OUTPUT_ROOT.exists():
        import shutil
        shutil.rmtree(OUTPUT_ROOT)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_metadata, all_qa = [], []

    for object_count in cfg["object_counts"]:
        for replicate_index in range(1, images_per_group + 1):
            metadata, image_path = make_image(cfg, object_count, replicate_index)
            group_dir = OUTPUT_ROOT / f"objects_{object_count}"
            image_rel = image_path.relative_to(PROJECT_DIR)
            qa = make_qa(metadata, image_rel)
            all_metadata.append(metadata)
            all_qa.extend(qa)
            print(
                f"Generated {image_path.name} | objects={object_count} "
                f"| replicate={replicate_index}"
            )

    # A single QA file simplifies evaluation while preserving group labels.
    qa_path = OUTPUT_ROOT / "qa_dataset.json"
    with qa_path.open("w", encoding="utf-8") as f:
        json.dump(all_qa, f, indent=4)

    metadata_path = OUTPUT_ROOT / "metadata_index.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(all_metadata, f, indent=4)

    errors = validate_dataset(all_qa, all_metadata)

    print("\n========== DENSITY EXPERIMENT SUMMARY ==========")
    print(f"Experiment: {cfg['experiment_name']}")
    print(f"Images per group: {images_per_group}")
    print(f"Total images: {len(all_metadata)}")
    print(f"Total questions: {len(all_qa)}")
    print(f"Validation errors: {len(errors)}")

    counts = {}
    for item in all_qa:
        key = (item["object_count_condition"], item["category"])
        counts[key] = counts.get(key, 0) + 1
    for object_count in cfg["object_counts"]:
        print(f"\nObjects per image: {object_count}")
        for category in ("counting", "ocr", "color_recognition", "shape_recognition", "spatial_reasoning"):
            print(f"  {category}: {counts.get((object_count, category), 0)}")

    if errors:
        print("\nVALIDATION ERRORS:")
        for error in errors[:50]:
            print(" -", error)
        if len(errors) > 50:
            print(f" ... and {len(errors) - 50} more")
    else:
        print("\nAll generated QA answers passed the independent metadata checks.")

    print(f"\nImages and metadata: {OUTPUT_ROOT}")
    print(f"QA dataset: {qa_path}")
    print("================================================")

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
