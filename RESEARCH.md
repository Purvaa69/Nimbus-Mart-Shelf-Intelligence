# Research note

## 1. The question

Which computer vision approach can accurately and efficiently detect products and missing facings in Nimbus Mart's shelf photographs?

## 2. What I compared

| Parameter | Option A: CV with median filtering | Option B: CV without median filtering |
| --- | --- | --- |
| How it works | Noise reduction followed by colour segmentation, product classification and spatial gap detection. | Direct colour segmentation, product classification and spatial gap detection. |
| Where it ran | Local CPU | Local CPU |
| Images used to train or tune | No training; sample images inspected | Same detection parameters |
| Images kept aside to check | 50 | 50 |
| Time to train or tune | Not recorded; no training | Not recorded; no training |
| mAP@0.5 | 0.9861 | 0.9861 |
| Gap count right, per shelf (%) | 95.24% | 95.24% |
| Time per photo | 0.3349 seconds | 0.1221 seconds |
| Licence | BSD-3-Clause and HPND | BSD-3-Clause and HPND |

## 3. What I chose and why

I selected classical computer vision without median filtering. Both variants achieved identical measured accuracy, but removing median filtering reduced total processing time by approximately 63.5%, resulting in a 2.74x speedup. The solution requires no GPU or neural network training. NumPy and Pillow have permissive licences, allowing Nimbus Mart to use them commercially subject to their licence conditions.

## 4. mAP in my own words

IoU measures the overlap between predicted and actual bounding boxes. An IoU of 0.5 means the intersection covers at least half of their union area. Precision measures how many predictions are correct, while recall measures how many actual objects are detected. Average Precision summarizes precision and recall for each class, and mAP averages AP across all classes.

## 5. One number that shows it works

The final detector achieved mAP@0.5 of 0.9861 on 50 validation photographs, correctly counted gaps on 160 out of 168 shelves (95.24%), and processed each photograph in approximately 0.1221 seconds on a CPU. All 11 automated tests passed.

## 6. What would change on real store photos

Synthetic photographs contain consistent packaging and structured shelf layouts. Real photographs may contain reflections, occlusions, perspective distortion and varying lighting. I would collect annotated real-world images and investigate more robust segmentation and fine-tuned object detection models such as YOLO.

The current comparison is an ablation study of two preprocessing variants, not two independent detection algorithms. Further evaluation on an independent test dataset would be useful.

## 7. Sources

- NumPy: https://numpy.org/doc/
- Pillow: https://pillow.readthedocs.io/en/stable/
- Median filtering: https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html
- Object detection metrics: https://docs.ultralytics.com/guides/yolo-performance-metrics/
- YOLO research paper: https://arxiv.org/abs/1506.02640
