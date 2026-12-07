
"""Evaluate shelf detection on 50 held-out validation images."""

import json
import time
from pathlib import Path

import numpy as np

from shelf.detector import detect, CLASSES
from shelf.restock import restock


DATA = Path("data/shelves")


def iou(box1, box2):
    """Calculate Intersection over Union."""

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) * max(0, y2 - y1)
    )

    area1 = (
        (box1[2] - box1[0]) *
        (box1[3] - box1[1])
    )

    area2 = (
        (box2[2] - box2[0]) *
        (box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def average_precision(predictions, labels, class_name):
    """Calculate AP for one class at IoU 0.5."""

    ground_truth = {
        name: [
            d["box"] for d in boxes
            if d["label"] == class_name
        ]
        for name, boxes in labels.items()
    }

    total_objects = sum(
        len(boxes) for boxes in ground_truth.values()
    )

    if total_objects == 0:
        return None

    candidates = []

    for name, detections in predictions.items():
        for d in detections:
            if d["label"] == class_name:
                candidates.append(
                    (name, d["box"], d["score"])
                )

    candidates.sort(
        key=lambda d: d[2], reverse=True
    )

    matched = {
        name: set() for name in ground_truth
    }

    tp = []
    fp = []

    for name, box, score in candidates:

        best_iou = 0
        best_index = -1

        for index, actual in enumerate(
            ground_truth[name]
        ):
            if index in matched[name]:
                continue

            overlap = iou(box, actual)

            if overlap > best_iou:
                best_iou = overlap
                best_index = index

        if best_iou >= 0.5:
            matched[name].add(best_index)
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)

    tp = np.cumsum(tp)
    fp = np.cumsum(fp)

    recall = tp / total_objects

    precision = tp / np.maximum(tp + fp, 1)

    recall = np.concatenate(([0], recall, [1]))
    precision = np.concatenate(
        ([0], precision, [0])
    )

    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(
            precision[i], precision[i + 1]
        )

    ap = np.sum(
        np.diff(recall) * precision[1:]
    )

    return float(ap)


def count_gaps(boxes, shelf):
    """Count confident gaps belonging to one shelf."""

    return sum(
        1 for d in boxes
        if d["label"] == "gap"
        and d.get("score", 1) >= 0.5
        and shelf["y1"]
        <= (d["box"][1] + d["box"][3]) / 2
        < shelf["y2"]
    )


def main():

    labels = json.loads(
        (DATA / "labels.json").read_text()
    )

    planogram = json.loads(
        (DATA / "planogram.json").read_text()
    )

    # Last 50 images are the validation set.
    names = sorted(labels)[250:300]

    if len(names) != 50:
        raise ValueError("Expected 50 validation images.")

    validation_labels = {
        name: labels[name] for name in names
    }

    validation_plan = {
        name: planogram[name] for name in names
    }

    predictions = {}

    start = time.perf_counter()

    for index, name in enumerate(names, 1):

        predictions[name] = detect(
            DATA / "images" / name
        )

        print(f"Processed {index}/50: {name}")

    elapsed = time.perf_counter() - start

    print("\n--- Average Precision per class ---")

    ap_scores = []

    for class_name in CLASSES:

        ap = average_precision(
            predictions,
            validation_labels,
            class_name
        )

        if ap is not None:
            ap_scores.append(ap)
            print(f"{class_name}: {ap:.4f}")

    mean_ap = np.mean(ap_scores)

    correct_shelves = 0
    total_shelves = 0

    for name in names:

        for shelf in planogram[name]["shelves"]:

            predicted = count_gaps(
                predictions[name], shelf
            )

            actual = count_gaps(
                labels[name], shelf
            )

            total_shelves += 1

            if predicted == actual:
                correct_shelves += 1

    gap_accuracy = (
        correct_shelves / total_shelves * 100
    )

    print("\n========== FINAL RESULTS ==========")
    print(f"Validation images: {len(names)}")
    print(f"mAP@0.5: {mean_ap:.4f}")
    print(f"Gap count accuracy: {gap_accuracy:.2f}%")
    print(f"Correct shelves: {correct_shelves}/{total_shelves}")
    print(f"Total detection time: {elapsed:.2f} seconds")
    print(f"Average time per photo: {elapsed / len(names):.4f} seconds")

    report = restock(
        predictions, validation_plan
    )

    print("\n--- Sample Restocking Report ---")

    for line in report[:10]:
        print(line)

    Path("restock_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nReport saved to restock_report.txt")


if __name__ == "__main__":
    main()
