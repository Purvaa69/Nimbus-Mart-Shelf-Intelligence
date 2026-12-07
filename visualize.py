
"""Visualize detected products and missing shelf facings."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from shelf.detector import detect


def visualize(image_path):

    image_path = Path(image_path)

    detections = detect(image_path)

    image = Image.open(image_path).convert("RGB")

    width, height = image.size

    # Add space for the summary header
    canvas = Image.new(
        "RGB", (width, height + 65), "white"
    )

    canvas.paste(image, (0, 65))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    product_count = 0
    gap_count = 0

    for detection in detections:

        label = detection["label"]
        score = detection["score"]

        if score < 0.5:
            continue

        x1, y1, x2, y2 = detection["box"]

        y1 += 65
        y2 += 65

        if label == "gap":
            colour = "#DC2626"
            gap_count += 1
            text = f"GAP {score:.0%}"
        else:
            colour = "#16A34A"
            product_count += 1
            text = f"{label} {score:.0%}"

        # Draw bounding box
        draw.rectangle(
            (x1, y1, x2, y2),
            outline=colour,
            width=3
        )

        # Draw label background
        text_width = draw.textlength(
            text, font=font
        )

        label_y = max(65, y1 - 15)

        draw.rectangle(
            (
                x1,
                label_y,
                x1 + text_width + 6,
                label_y + 15
            ),
            fill=colour
        )

        draw.text(
            (x1 + 3, label_y + 1),
            text,
            fill="white",
            font=font
        )

    # Summary header
    draw.rectangle(
        (0, 0, width, 64),
        fill="#172554"
    )

    draw.text(
        (15, 10),
        "NIMBUS MART | SHELF INTELLIGENCE",
        fill="white",
        font=font
    )

    draw.text(
        (15, 30),
        f"Products: {product_count} | Gaps: {gap_count}",
        fill="white",
        font=font
    )

    draw.text(
        (15, 47),
        "Green: Product | Red: Missing facing",
        fill="#CBD5E1",
        font=font
    )

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_path = (
        output_dir / f"detected_{image_path.stem}.png"
    )

    canvas.save(output_path)

    print(f"Products detected: {product_count}")
    print(f"Gaps detected: {gap_count}")
    print(f"Output saved to: {output_path}")

    canvas.show()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Visualize shelf detections"
    )

    parser.add_argument(
        "image",
        help="Path to the shelf photograph"
    )

    args = parser.parse_args()

    visualize(args.image)
