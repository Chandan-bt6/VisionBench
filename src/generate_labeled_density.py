
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = Path(__file__).resolve().parents[1]

LABELS = "ABCDEFGH"
OBJECT_COUNTS = (3, 5, 8)


def load_font(size=18):
    try:
        return ImageFont.truetype("arialbd.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_object(draw, obj):
    x1, y1, x2, y2 = obj["bbox"]
    bbox = (x1, y1, x2, y2)
    color = obj["color"]
    shape = obj["type"]

    if shape == "circle":
        draw.ellipse(bbox, fill=color)
    elif shape == "square":
        draw.rectangle(bbox, fill=color)
    elif shape == "triangle":
        size = obj["size"]
        x, y = obj["position"].values()
        draw.polygon([
            (x + size / 2, y),
            (x, y + size),
            (x + size, y + size)
        ], fill=color)
    elif shape == "pentagon":
        size = obj["size"]
        x, y = obj["position"].values()
        draw.polygon([
            (x + size / 2, y),
            (x + size, y + size * 0.4),
            (x + size * 0.8, y + size),
            (x + size * 0.2, y + size),
            (x, y + size * 0.4)
        ], fill=color)
    else:
        raise ValueError(f"Unknown shape: {shape}")


def draw_label(draw, obj, label, font):
    cx = obj["center"]["x"]
    cy = obj["center"]["y"]

    box = draw.textbbox((0, 0), label, font=font)
    text_width = box[2] - box[0]
    text_height = box[3] - box[1]

    position = (
        cx - text_width / 2,
        cy - text_height / 2 - box[1]
    )

    draw.text(
        position,
        label,
        fill="white",
        font=font,
        stroke_width=1,
        stroke_fill="black"
    )


def generate_labeled_image(metadata_path, output_root):
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    object_count = metadata["object_count_condition"]

    if object_count > len(LABELS):
        raise ValueError(f"Not enough labels for {object_count} objects.")

    width = metadata["image_size"]["width"]
    height = metadata["image_size"]["height"]

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = load_font()

    labeled_objects = []

    for obj in metadata["objects"]:
        object_id = obj["object_id"]

        if not 1 <= object_id <= len(LABELS):
            raise ValueError(f"Invalid object ID: {object_id}")

        label = LABELS[object_id - 1]

        draw_object(draw, obj)
        draw_label(draw, obj, label, font)

        updated_obj = dict(obj)
        updated_obj["label"] = label
        labeled_objects.append(updated_obj)

    overlay = metadata.get("text_overlay")
    if overlay:
        draw.text((10, 10), overlay, fill="black")

    output_metadata = dict(metadata)
    output_metadata["objects"] = labeled_objects
    output_metadata["labeling"] = "visible_letter_labels"

    replicate = metadata["replicate_index"]
    image_name = f"image_{object_count}_{replicate:02d}_labeled.png"
    metadata_name = f"metadata_{object_count}_{replicate:02d}_labeled.json"

    group_dir = output_root / f"objects_{object_count}"
    image_dir = group_dir / "images"
    metadata_dir = group_dir / "metadata"

    image_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    image.save(image_dir / image_name)

    output_metadata["image_file"] = image_name

    with (metadata_dir / metadata_name).open("w", encoding="utf-8") as f:
        json.dump(output_metadata, f, indent=4)

    return image_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="density",
        choices=["density", "density_full"],
        help="Source experiment directory"
    )
    parser.add_argument(
        "--output",
        default="labeled_density",
        choices=["labeled_density", "labeled_density_full"],
        help="Output experiment directory"
    )
    parser.add_argument(
        "--images-per-group",
        type=int,
        default=10
    )
    args = parser.parse_args()

    if args.images_per_group < 1:
        raise ValueError("images-per-group must be at least 1")

    source_root = PROJECT_DIR / "data" / "experiments" / args.source
    output_root = PROJECT_DIR / "data" / "experiments" / args.output

    generated = 0

    for object_count in OBJECT_COUNTS:
        for replicate in range(1, args.images_per_group + 1):
            metadata_path = (
                source_root
                / f"objects_{object_count}"
                / "metadata"
                / f"metadata_{object_count}_{replicate:02d}.json"
            )

            if not metadata_path.exists():
                raise FileNotFoundError(
                    f"Metadata not found: {metadata_path}"
                )

            generate_labeled_image(metadata_path, output_root)
            generated += 1

    print("\nLabeled image generation complete.")
    print(f"Source: {source_root}")
    print(f"Output: {output_root}")
    print(f"Total labeled images: {generated}")


if __name__ == "__main__":
    main()
