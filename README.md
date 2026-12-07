# Fingers Count Detection: YOLOv8 Hand Signs for an Elder-Care Robot

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/mohamedaelkhateb05/fingers-counter-vision-model)
[![Dataset](https://img.shields.io/badge/Dataset-5%2C216%20images-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.42-111F68)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/MohamedElkhateb05/Fingers_Count_Detection)](https://github.com/MohamedElkhateb05/Fingers_Count_Detection)

Six-class hand-sign detection (`0`–`5` raised fingers) from a webcam stream, trained on a 5,216-image Roboflow export and exported to **NCNN** and **ONNX** for edge deployment on a **Raspberry Pi 4**.

This is the vision module of the **Elder Helper** mobile robot. A user shows a number on their fingers, the model localizes the hand and reads the count, and a 20-frame temporal filter translates that gesture into a stable robot navigation command.

- **Notebook:** [kaggle.com/code/mohamedaelkhateb05/fingers-counter-vision-model](https://www.kaggle.com/code/mohamedaelkhateb05/fingers-counter-vision-model)
- **Dataset:** [kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8](https://www.kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8)

---

## Results

Trained with **YOLOv8n** (`320 × 320` input) for 100 epochs (best checkpoint at **epoch 37**) on **2× Tesla T4** GPUs (20 min 35 sec total runtime on Kaggle).

### Overall Detection Metrics

| Split | Images | Boxes | mAP@50 | mAP@50-95 | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| **Validation** | 351 | 359 | 0.981 | 0.788 | 0.974 | 0.956 |
| **Test (held out)** | 352 | 359 | **0.975** | **0.767** | **0.973** | **0.972** |

### Per-Class Test Performance (Confidence ≥ 0.25)

| Sign | Gesture | Precision | Recall | F1 | Test Images |
| --- | --- | --- | --- | --- | --- |
| **0** | Closed fist | 1.00 | 1.00 | 1.00 | 54 |
| **1** | One finger | 0.97 | 0.99 | 0.98 | 67 |
| **2** | Two fingers | 0.98 | 0.95 | 0.96 | 57 |
| **3** | Three fingers | 0.98 | 0.98 | 0.98 | 58 |
| **4** | Four fingers | 0.98 | 0.98 | 0.98 | 49 |
| **5** | Open hand | 0.97 | 0.98 | 0.98 | 62 |

- **Gesture Classification Rate:** Out of 347 test images containing a labeled sign, **347 were detected** (0 missed detections) with **97.98% top-1 sign accuracy** (only 7 misclassified frames).

### Training Curves Summary (`results.csv`)

| Metric | Last Epoch (100) | Best Epoch (37) |
| --- | --- | --- |
| **mAP@50** | 0.9829 | **0.9842** |
| **mAP@50-95** | 0.7825 | **0.7867** |
| **Precision** | 0.9747 | **0.9795** |
| **Recall** | 0.9588 | **0.9691** |

| Training & Validation Curves | Overfitting & Generalization Gap |
| :---: | :---: |
| ![Training Curves](results/fig7_training_curves.png) | ![Overfit Detector](results/fig7b_overfit_detector.png) |

| Per-Class Precision, Recall & mAP | Normalized Confusion Matrix |
| :---: | :---: |
| ![Per-Class Metrics](results/fig8_per_class_metrics.png) | ![Confusion Matrix](results/fig9_confusion_matrix.png) |

---

## Error & Confidence Analysis

Evaluating highest-confidence detections, failure cases, and confidence score calibration across the held-out test set:

| Highest-Confidence Detections | Failure Cases & Low-Confidence Detections |
| :---: | :---: |
| ![Best Predictions](results/fig10a_best_predictions.png) | ![Worst Predictions](results/fig10b_worst_predictions.png) |

![Confidence Analysis](results/fig10c_confidence_analysis.png)

*(Additional Ultralytics training plots—`BoxF1_curve.png`, `BoxPR_curve.png`, and validation batch grids—are archived in [`results/yolo_logs/`](results/yolo_logs/).)*

---

## Classes and Robot Commands

| ID | Gesture | Destination in `pi_inference.py` | Alternative Robot Mode Mapping |
| --- | --- | --- | --- |
| **0** | Closed fist | Home position / Bed | Emergency Stop |
| **1** | One finger | Bathroom | Mode 1 |
| **2** | Two fingers | Kitchen | Mode 2 |
| **3** | Three fingers | Front door | Mode 3 |
| **4** | Four fingers | Living room | Mode 4 |
| **5** | Open hand | Second floor ladder | Start Mission |

To adapt the pipeline to a different command set, update the `SIGN_TO_LOCATION` dictionary inside `pi_inference.py`.

---

## Dataset & Training Workflow

The dataset was iteratively built, cleaned, and versioned in **Roboflow** across multiple revisions (`Fingers Counting-04`, 5,216 webcam images at `640 × 480` resized to `640 × 640`, 6 classes) to establish a reliable accuracy benchmark. 

Once the Roboflow baseline accuracy was validated, the dataset was exported to **Kaggle** ([Fingers_Count_detection_YoloV8](https://www.kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8)) to train a custom **YOLOv8n** model (`320 × 320` input) capable of matching Roboflow's detection accuracy while allowing full control over flip-safe augmentations and **NCNN** weight export for standalone local execution on a **Raspberry Pi 4 Model B**—eliminating cloud latency and internet dependency.

| Metric | Value |
| --- | --- |
| **Images read by loader** | 4,138 |
| **Valid image–label pairs** | 3,515 (2,812 Train / 351 Val / 352 Test) |
| **Total bounding boxes** | 3,592 (1.02 boxes/image avg) |
| **Background images (empty labels)** | 623 |
| **Class imbalance ratio (max / min)** | 1.35 |

**Boxes per class:** `0` = 599 · `1` = 681 · `2` = 583 · `3` = 601 · `4` = 503 · `5` = 625.  
**Data leakage check:** Perceptual/file hash verification confirmed **0 duplicate images** shared across train, validation, and test splits.

| Class Balance | Bounding Box Geometry & Heatmap |
| :---: | :---: |
| ![Class Distribution](results/fig1_class_distribution.png) | ![BBox Analysis](results/fig2_bbox_analysis.png) |

| Image Quality Diagnostics | Ground-Truth Annotation Audit |
| :---: | :---: |
| ![Image Quality](results/fig3_image_quality.png) | ![Annotation Check](results/fig4_annotation_check.png) |

| Stratified 80/10/10 Split | Indoor Augmentation Previews |
| :---: | :---: |
| ![Split Distribution](results/fig5_split_distribution.png) | ![Augmentation](results/fig6_augmentation.png) |

---

## Training Setup & Pipeline

The notebook executes end-to-end in 13 reproducible stages:
1. **Environment & GPU check** → 2. **Dataset pairing & validation** → 3. **Exploratory data analysis** → 4. **Annotation audit** → 5. **Stratified 80/10/10 split & hash deduplication** → 6. **Domain-specific augmentation** → 7. **YAML generation** → 8. **Multi-GPU YOLOv8n training** → 9. **Learning curve extraction** → 10. **Val/Test evaluation** → 11. **Error & confidence analysis** → 12. **ONNX & NCNN export + latency benchmark** → 13. **`pi_inference.py` generation**.

## How the pipeline runs

```mermaid
flowchart LR
    subgraph Training["1. Dataset & Training (Roboflow → Kaggle)"]
        A[Roboflow Dataset<br/>5,216 images · 6 classes] --> B[Validation & EDA<br/>Hash deduplication]
        B --> C[Stratified 80/10/10 Split<br/>Flip-safe indoor augs]
        C --> D[YOLOv8n Training<br/>320×320 · 2× T4 GPUs]
        D --> E[Export Weights<br/>best.pt · best.onnx · NCNN]
    end

    subgraph Runtime["2. Real-Time Inference (Raspberry Pi 4 Model B)"]
        E --> F[USB Webcam Stream]
        F --> G[NCNN Inference<br/>conf >= 0.45]
        G -->|Class 0-5| H{Held for<br/>20 frames?}
        H -->|No| F
        H -->|Yes ~1.5s| I[Publish Robot<br/>Destination Command]
    end
```

| Hyperparameter | Value |
| --- | --- |
| **Architecture** | YOLOv8n (`3,157,200` parameters) |
| **Input Resolution** | `320 × 320` |
| **Batch Size** | `64` (across 2× T4 GPUs) |
| **Epochs / Early Stopping** | `100` epochs (`patience = 20`, best at epoch 37) |
| **Optimizer & LR** | `AdamW` (`lr0 = 0.001`, `lrf = 0.005`, `weight_decay = 0.0005`, `warmup = 5` epochs) |
| **Precision & Seed** | AMP Mixed Precision · Seed `42` |

**Augmentation Design:** Horizontal and vertical flips are **explicitly disabled** (`fliplr = 0.0`, `flipud = 0.0`), and multi-image mixing (`mosaic`, `mixup`, `copy_paste`) is turned off so single-hand sign semantics remain intact. Geometric and photometric robustness is achieved using rotation (`±20°`), translation (`0.15`), scaling (`0.4`), shear (`5°`), HSV lighting shifts (for dim rooms and warm indoor lamps), and random erasing (simulating rings and partial occlusion).

---

## Export & Local Raspberry Pi 4 Deployment

- **NCNN (`weights/best_ncnn_model/`):** ARM-optimized inference graph (`.param` + `.bin`) exported specifically for low-latency CPU execution on the **Raspberry Pi 4 Model B**.
- **ONNX (`weights/best.onnx`, 11.6 MB):** Cross-platform desktop verification.
- **Temporal Stability (`pi_inference.py`):** Runs completely offline on the Pi 4 webcam stream, filtering detections at `conf >= 0.45` and requiring a sign to hold steady across **20 consecutive frames (~1.5 s)** before publishing a navigation command so transient hand movements do not trigger false moves.

```bash
pip install ultralytics opencv-python
python pi_inference.py --model ./weights/best_ncnn_model --camera 0
```

## 📁 Repository Structure

```text
Fingers_Count_Detection/
├── fingers_counter_vision_model.ipynb   # Full Kaggle training, EDA & evaluation notebook
├── pi_inference.py                      # Real-time inference script for Raspberry Pi / edge deployment
├── data.yaml                            # YOLOv8 dataset class & split configuration
├── results/
│   ├── fig1_class_distribution.png      # Dataset class balance across 0–5 fingers
│   ├── fig2_bbox_analysis.png           # Bounding box aspect ratios & spatial distribution
│   ├── fig3_image_quality.png           # Resolution, brightness, and sharpness diagnostics
│   ├── fig4_annotation_check.png        # Ground-truth bounding box visual verification
│   ├── fig5_split_distribution.png      # Train / Validation / Test split breakdown
│   ├── fig6_augmentation.png            # Flip-free geometric & HSV augmentation previews
│   ├── fig7_training_curves.png         # Loss & mAP progression across epochs
│   ├── fig7b_overfit_detector.png       # Train vs. validation generalization gap analysis
│   ├── fig8_per_class_metrics.png       # Per-class Precision, Recall, and mAP@50
│   ├── fig9_confusion_matrix.png        # Normalized multi-class confusion matrix
│   ├── fig10a_best_predictions.png      # Highest-confidence validation detections
│   ├── fig10b_worst_predictions.png     # Failure cases & low-confidence detections
│   ├── fig10c_confidence_analysis.png   # Confidence score threshold distribution
│   └── yolo_logs/                       # Raw Ultralytics outputs (results.csv, PR/F1 curves, batches)
└── weights/
    ├── best.pt                          # Best PyTorch checkpoint
    ├── best.onnx                        # Exported ONNX model
    └── best_ncnn_model/                 # Exported NCNN model (.param, .bin, metadata.yaml)
```

## Run it

**On Kaggle.** Open the [notebook](https://www.kaggle.com/code/mohamedaelkhateb05/fingers-counter-vision-model), use Copy & Edit, attach the [dataset](https://www.kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8), set the accelerator to GPU T4 x2, then Run All. A full run takes about 20 minutes.

**Locally.** The notebook expects Kaggle paths (`/kaggle/input`, `/kaggle/working`). Download the dataset and the `.ipynb`, then change `ROBOFLOW_ROOT` and `WORK_DIR` in the first code cell to point at your local folders. Everything after that runs unchanged.

## Notes and limitations

- Validation and test both come from the same capture session. A second session, a different room, or a different webcam is the honest test of how far these numbers travel.
- Each image holds about one hand, so the model is trained and evaluated on single-sign frames. Two hands in frame is untested.
- The class registry in the notebook keeps a seventh `null` slot for safety, but the trained model has 6 classes and the Pi script drops anything outside 0 to 5.
- Class accuracy in the report takes the highest confidence box per image. It is a read of the gesture, not a per-box mAP.
## License and credits

MIT, see [LICENSE](LICENSE).

Dataset built with Roboflow and published on Kaggle. Vision module for the Elder Helper mobile robot project.
