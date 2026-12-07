
### Project overview

Nimbus Mart Shelf Intelligence is a lightweight computer vision solution for detecting supermarket products, identifying empty shelf facings and automatically generating restocking recommendations.

The system uses classical computer vision with NumPy and Pillow and runs entirely offline on a CPU.

### Features

- Automatic shelf identification
- Detection of six product categories
- Missing product facing detection
- Bounding box generation
- Automated restocking recommendations
- Annotated image visualization
- Performance evaluation using mAP@0.5
- Automated testing using pytest

### Technologies used

- Python
- NumPy
- Pillow
- Pytest
- Git and GitHub

### System workflow

Shelf photograph → Shelf detection → Product segmentation → Product classification → Gap detection → Planogram mapping → Restocking report

### How to run

**1. Create a virtual environment**

```bash
python -m venv venv
```

**2. Activate the virtual environment (Windows PowerShell)**

```powershell
.\venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

**4. Generate the dataset**

```bash
python data/generate.py --me your.email@example.com
```

Use the email address associated with the assignment invitation.

**5. Run automated tests**

```bash
python -m pytest -v
```

**6. Evaluate the final detector**

```bash
python evaluate.py
```

This evaluates 50 validation photographs and generates `restock_report.txt`.

**7. Reproduce the median-filtering experiment**

```bash
python evaluate_filtered.py
```

This evaluates the filtered variant and generates `filtered_restock_report.txt`.

**8. Visualize detections**

```bash
python visualize.py data/shelves/images/shelf_0251.jpg
```

Green bounding boxes represent products, while red bounding boxes represent missing facings. Annotated images are saved in the `outputs` directory.

### Project structure

```text
├── data/
│   └── generate.py
├── shelf/
│   ├── __init__.py
│   ├── detector.py
│   └── restock.py
├── tests/
│   ├── test_sample.py
│   └── test_custom.py
├── evaluate.py
├── evaluate_filtered.py
├── visualize.py
├── requirements.txt
├── RESEARCH.md
├── README.md
└── .gitignore
```

### Performance results

| Metric | Result |
| --- | --- |
| Validation photographs | 50 |
| mAP@0.5 | 98.61% |
| Gap detection AP | 91.11% |
| Gap count accuracy | 95.24% |
| Correctly counted shelves | 160/168 |
| Total detection time | 6.11 seconds |
| Average time per photograph | 0.1221 seconds |
| Automated tests | 11/11 passed |
| Processing time reduction | Approximately 63.5% |
| GPU required | No |

These results were measured locally on the generated validation dataset.

### Challenges faced

- Identifying shelf boundaries under varying lighting conditions.
- Distinguishing products using packaging colours and dimensions.
- Estimating consecutive missing product facings.
- Assigning gaps to the correct planogram sections.
- Balancing detection performance and processing time.

### Future improvements

- Improve consecutive and boundary gap detection.
- Evaluate the solution on real supermarket photographs.
- Handle occlusion and perspective distortion.
- Introduce adaptive confidence scoring.
- Investigate deep learning-based detection for complex environments.

### Limitations

The detector relies on consistent product packaging and structured shelf layouts. Its confidence scores are heuristic rather than calibrated probabilities. The measured validation performance may not generalize to real supermarket photographs.

### AI usage disclosure

I used ChatGPT as an AI-assisted development tool throughout this assignment. It assisted with research planning, algorithm selection, drafting the detection and restocking implementations, debugging, evaluation scripts, custom test cases, visualization and documentation.

I generated the dataset locally, executed the code, ran the automated tests, reproduced both experiments, inspected the visualization outputs and verified the reported performance measurements.

The reported results are obtained from actual local executions rather than AI-generated performance estimates.
