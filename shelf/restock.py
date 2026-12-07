
"""Part B: Generate a restocking list from detected shelf gaps."""

from __future__ import annotations


def restock(
    detections_by_image: dict[str, list[dict]],
    planogram: dict[str, dict]
) -> list[str]:

    result = []

    for image_name, layout in planogram.items():

        detections = detections_by_image.get(image_name, [])
        location = layout["location"]

        # Keep only confident gap detections
        gaps = [
            d for d in detections
            if d["label"] == "gap" and d["score"] >= 0.5
        ]

        # Process shelves from top to bottom
        for shelf in sorted(layout["shelves"],
                            key=lambda s: s["shelf"]):

            shelf_number = shelf["shelf"]

            # Process sections from left to right
            for section in sorted(shelf["sections"],
                                  key=lambda s: s["x1"]):

                count = 0

                for gap in gaps:
                    x1, y1, x2, y2 = gap["box"]

                    # Calculate centre of bounding box
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2

                    # Check whether gap belongs to this section
                    if (
                        shelf["y1"] <= cy < shelf["y2"]
                        and section["x1"] <= cx < section["x2"]
                    ):
                        count += 1

                if count > 0:
                    product = section["product"]
                    gap_word = "gap" if count == 1 else "gaps"

                    result.append(
                        f"{location}, shelf {shelf_number}: "
                        f"{count} {gap_word}, restock {product}"
                    )

    return result
