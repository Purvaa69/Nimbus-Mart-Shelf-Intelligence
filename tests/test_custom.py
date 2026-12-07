
"""Additional edge-case tests for shelf restocking."""

from shelf.restock import restock


PLANOGRAM = {
    "test.jpg": {
        "location": "Aisle 1, bay 1",
        "shelves": [
            {
                "shelf": 1,
                "y1": 0,
                "y2": 100,
                "sections": [
                    {
                        "x1": 0,
                        "x2": 100,
                        "product": "Biscuits"
                    },
                    {
                        "x1": 100,
                        "x2": 200,
                        "product": "Tea"
                    }
                ]
            }
        ]
    }
}


def detection(box, label="gap", score=0.9):
    return {
        "label": label,
        "box": box,
        "score": score
    }


def test_no_gaps():
    assert restock(
        {"test.jpg": []}, PLANOGRAM
    ) == []


def test_single_gap():
    detections = {
        "test.jpg": [
            detection([20, 20, 60, 80])
        ]
    }

    assert restock(detections, PLANOGRAM) == [
        "Aisle 1, bay 1, shelf 1: 1 gap, restock Biscuits"
    ]


def test_multiple_gaps():
    detections = {
        "test.jpg": [
            detection([10, 20, 40, 80]),
            detection([50, 20, 80, 80])
        ]
    }

    assert restock(detections, PLANOGRAM) == [
        "Aisle 1, bay 1, shelf 1: 2 gaps, restock Biscuits"
    ]


def test_low_confidence_gap():
    detections = {
        "test.jpg": [
            detection([20, 20, 60, 80], score=0.3)
        ]
    }

    assert restock(detections, PLANOGRAM) == []


def test_product_is_not_gap():
    detections = {
        "test.jpg": [
            detection(
                [20, 20, 60, 80],
                label="Biscuits"
            )
        ]
    }

    assert restock(detections, PLANOGRAM) == []


def test_missing_image():
    assert restock({}, PLANOGRAM) == []


def test_gap_outside_shelf():
    detections = {
        "test.jpg": [
            detection([20, 120, 60, 180])
        ]
    }

    assert restock(detections, PLANOGRAM) == []


def test_section_boundary():
    detections = {
        "test.jpg": [
            detection([80, 20, 120, 80], score=0.5)
        ]
    }

    assert restock(detections, PLANOGRAM) == [
        "Aisle 1, bay 1, shelf 1: 1 gap, restock Tea"
    ]
