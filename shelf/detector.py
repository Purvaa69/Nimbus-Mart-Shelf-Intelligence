
"""Classical computer vision for supermarket shelf detection."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


CLASSES = [
    "Biscuits", "Cereal", "Juice",
    "Soap", "Noodles", "Tea", "gap"
]

# Approximate product dimensions and packaging colours
PRODUCTS = {
    "Biscuits": (72, 46, (235, 130, 40)),
    "Cereal": (56, 84, (240, 200, 40)),
    "Juice": (34, 78, (60, 160, 80)),
    "Soap": (46, 32, (110, 170, 225)),
    "Noodles": (60, 58, (200, 40, 45)),
    "Tea": (46, 66, (85, 40, 120)),
}


def runs(mask):
    """Return start and end positions of continuous True regions."""
    padded = np.pad(mask.astype(int), (1, 1))
    changes = np.diff(padded)

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return list(zip(starts, ends))


def normalize_colour(rgb):
    """Reduce the effect of lighting on colour comparison."""
    rgb = np.asarray(rgb, dtype=float)
    total = rgb.sum(axis=-1, keepdims=True)
    return rgb / np.maximum(total, 1)


def find_shelves(image):
    """Locate horizontal shelf boards."""
    board_colour = np.median(image[:5], axis=0)

    difference = np.mean(
        np.abs(image - board_colour[None, :, :]),
        axis=2
    )

    board_rows = np.mean(difference < 22, axis=1) > 0.70

    boards = [
        (int(a), int(b))
        for a, b in runs(board_rows)
        if b - a >= 5
    ]

    shelves = []

    for i in range(len(boards) - 1):
        top = boards[i][1]
        bottom = boards[i + 1][0]

        if 80 <= bottom - top <= 160:
            shelves.append((top, bottom))

    return shelves


def classify_product(crop, width, height):
    """Classify a product using colour and dimensions."""
    pixels = normalize_colour(crop.reshape(-1, 3))

    best_label = None
    best_cost = float("inf")

    for label, (w, h, colour) in PRODUCTS.items():

        reference = normalize_colour(colour)

        distances = np.linalg.norm(
            pixels - reference,
            axis=1
        )

        colour_cost = np.quantile(distances, 0.30)

        size_cost = (
            abs(width - w) / w
            + abs(height - h) / h
        )

        cost = colour_cost * 4 + size_cost

        if cost < best_cost:
            best_cost = cost
            best_label = label

    return best_label


def find_products(image, top, bottom):
    """Separate products from the shelf background."""
    region = image[top:bottom]

    if len(region) < 20:
        return []

    background = np.median(region[5:12], axis=0)

    difference = np.linalg.norm(
        region - background[None, :, :],
        axis=2
    )

    mask = difference > 35

    # Ignore the shelf shadow and price-tag area
    mask[:12] = False
    mask[-7:] = False

    occupied = mask.sum(axis=0) >= 12

    products = []

    for x1, x2 in runs(occupied):

        width = int(x2 - x1)

        if not 25 <= width <= 82:
            continue

        columns = mask[:, x1:x2]

        rows = np.where(
            columns.sum(axis=1) >= width * 0.30
        )[0]

        if len(rows) == 0:
            continue

        y1 = int(top + rows[0])
        height = bottom - y1

        if height < 24:
            continue

        crop = image[y1:bottom - 7, x1:x2]

        if crop.size == 0:
            continue

        label = classify_product(crop, width, height)

        products.append({
            "label": label,
            "box": [
                int(x1), y1, int(x2), int(bottom)
            ],
            "score": 0.90
        })

    return products


def find_gaps(products, bottom, image_width):
    """Estimate missing facings using empty horizontal spaces."""
    if not products:
        return []

    products = sorted(
        products, key=lambda p: p["box"][0]
    )

    gaps = []

    # Estimate normal spacing between neighbouring packs
    spaces = [
        b["box"][0] - a["box"][2]
        for a, b in zip(products, products[1:])
        if 2 <= b["box"][0] - a["box"][2] <= 18
    ]

    spacing = float(np.median(spaces)) if spaces else 7.0

    def add_gaps(start, end, label):

        width, height, _ = PRODUCTS[label]
        available = end - start

        count = int(round(
            (available - spacing) / (width + spacing)
        ))

        if count <= 0:
            return

        step = available / count

        for i in range(count):

            centre = start + (i + 0.5) * step

            x1 = max(0, int(round(centre - width / 2)))
            x2 = min(image_width, x1 + width)

            gaps.append({
                "label": "gap",
                "box": [
                    x1,
                    int(bottom - height),
                    x2,
                    int(bottom)
                ],
                "score": 0.80
            })

    # Missing products at the left edge
    first = products[0]
    add_gaps(0, first["box"][0], first["label"])

    # Missing products between visible products
    for left, right in zip(products, products[1:]):

        start = left["box"][2]
        end = right["box"][0]

        if end - start >= 28:

            candidates = [left["label"], right["label"]]

            def fit_error(label):
                width = PRODUCTS[label][0]
                n = max(1, round(
                    (end - start - spacing)
                    / (width + spacing)
                ))

                expected = n * width + (n + 1) * spacing

                return abs((end - start) - expected)

            label = min(candidates, key=fit_error)
            add_gaps(start, end, label)

    # Missing products at the right edge
    last = products[-1]

    add_gaps(
        last["box"][2],
        image_width,
        last["label"]
    )

    return gaps



def detect(image_path: str | Path) -> list[dict]:
    """Detect products and empty facings in a shelf photo."""

    with Image.open(image_path) as photo:
        photo = photo.convert("RGB")
        image = np.asarray(photo, dtype=np.float32)

    detections = []

    for top, bottom in find_shelves(image):

        products = find_products(image, top, bottom)

        gaps = find_gaps(
            products, bottom, image.shape[1]
        )

        detections.extend(products)
        detections.extend(gaps)

    return detections
