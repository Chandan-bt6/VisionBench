
import json
import random
import os
from PIL import Image, ImageDraw, ImageFont

# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_PATH = os.path.join(
    BASE_DIR, "..", "config", "gen_config.json"
)

OUTPUT_IMAGES = os.path.join(
    BASE_DIR, "..", "data", "images"
)

OUTPUT_METADATA = os.path.join(
    BASE_DIR, "..", "data", "metadata"
)

IMAGE_WIDTH = 500
IMAGE_HEIGHT = 500

MARGIN = 50
MAX_PLACEMENT_ATTEMPTS = 100
MIN_GAP = 8

# Base seed makes the complete dataset reproducible.
BASE_SEED = 42


# ---------------- LOAD CONFIG ----------------

def load_config():
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


# ---------------- CHECK OVERLAP ----------------

def check_overlap(new_bbox, existing_objects):
    """
    Checks whether a new object overlaps
    with previously generated objects.
    """

    x1, y1, x2, y2 = new_bbox

    for obj in existing_objects:
        ox1, oy1, ox2, oy2 = obj["bbox"]

        # Include a small gap between objects.
        if not (
            x2 + MIN_GAP <= ox1 or
            x1 >= ox2 + MIN_GAP or
            y2 + MIN_GAP <= oy1 or
            y1 >= oy2 + MIN_GAP
        ):
            return True

    return False


# ---------------- GENERATE OBJECT ----------------

def generate_object(draw, obj_id, obj_type, color, rng, existing_objects):

    for attempt in range(MAX_PLACEMENT_ATTEMPTS):

        size = rng.randint(30, 80)

        # Keep the complete object inside the image.
        x = rng.randint(
            MARGIN,
            IMAGE_WIDTH - MARGIN - size
        )

        y = rng.randint(
            MARGIN,
            IMAGE_HEIGHT - MARGIN - size
        )

        bbox = [x, y, x + size, y + size]

        if check_overlap(bbox, existing_objects):
            continue

        # Draw the selected shape.
        if obj_type == "circle":
            draw.ellipse(bbox, fill=color)

        elif obj_type == "square":
            draw.rectangle(bbox, fill=color)

        elif obj_type == "triangle":
            points = [
                (x + size / 2, y),
                (x, y + size),
                (x + size, y + size)
            ]
            draw.polygon(points, fill=color)

        elif obj_type == "pentagon":
            points = [
                (x + size / 2, y),
                (x + size, y + size * 0.4),
                (x + size * 0.8, y + size),
                (x + size * 0.2, y + size),
                (x, y + size * 0.4)
            ]
            draw.polygon(points, fill=color)

        else:
            raise ValueError(f"Unsupported object type: {obj_type}")

        # Store complete object information.
        object_metadata = {
            "object_id": obj_id,
            "type": obj_type,
            "color": color,
            "position": {
                "x": x,
                "y": y
            },
            "size": size,
            "bbox": bbox,
            "center": {
                "x": x + size / 2,
                "y": y + size / 2
            }
        }

        return object_metadata

    raise RuntimeError(
        f"Could not place object {obj_id} without overlap. "
        "Reduce object count or object size."
    )


# ---------------- GENERATE IMAGE ----------------

def generate_synthetic_image(config, index):

    # Each image gets its own deterministic random generator.
    image_seed = BASE_SEED + index
    rng = random.Random(image_seed)

    img = Image.new(
        "RGB",
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(img)

    metadata = {
        "image_id": index,
        "image_file": f"image_{index}.png",
        "image_size": {
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT
        },
        "random_seed": image_seed,
        "objects": [],
        "text_overlay": None
    }

    # Generate random number of objects.
    num_objects = rng.randint(
        *config["objects"]["count_range"]
    )

    # Generate objects one by one.
    for i in range(num_objects):

        obj_type = rng.choice(
            config["objects"]["types"]
        )

        color = rng.choice(
            config["objects"]["colors"]
        )

        obj_metadata = generate_object(
            draw=draw,
            obj_id=i + 1,
            obj_type=obj_type,
            color=color,
            rng=rng,
            existing_objects=metadata["objects"]
        )

        metadata["objects"].append(obj_metadata)

    # Add text overlay.
    if config["text_overlays"]["enabled"]:

        text = rng.choice(
            config["text_overlays"]["options"]
        )

        font = ImageFont.load_default()

        draw.text(
            (10, 10),
            text,
            fill="black",
            font=font
        )

        metadata["text_overlay"] = text

    # Save image.
    image_path = os.path.join(
        OUTPUT_IMAGES,
        f"image_{index}.png"
    )

    img.save(image_path)

    # Save metadata.
    metadata_path = os.path.join(
        OUTPUT_METADATA,
        f"metadata_{index}.json"
    )

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(
        f"Generated image_{index}.png | "
        f"Objects: {num_objects} | "
        f"Seed: {image_seed}"
    )


# ---------------- MAIN ----------------

def main():

    config = load_config()

    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_METADATA, exist_ok=True)

    num_images = config["num_images"]

    for i in range(num_images):
        generate_synthetic_image(config, i)

    print("\nDataset generation completed successfully!")


if __name__ == "__main__":
    main()
