
"""Evaluate the detector with median-filter preprocessing."""

from unittest.mock import patch
from pathlib import Path
from PIL import Image, ImageFilter

import evaluate


original_convert = Image.Image.convert


def filtered_convert(image, *args, **kwargs):

    converted = original_convert(
        image, *args, **kwargs
    )

    return converted.filter(
        ImageFilter.MedianFilter(size=3)
    )


if __name__ == "__main__":

    print("Evaluating with median filtering")

    with patch(
        "PIL.Image.Image.convert",
        new=filtered_convert
    ):
        evaluate.main()

    report = Path("restock_report.txt")

    if report.exists():
        report.replace("filtered_restock_report.txt")
