# Fingers Count Detection: YOLOv8 Hand Signs for an Elder-Care Robot

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/mohamedaelkhateb05/fingers-counter-vision-model)
[![Dataset](https://img.shields.io/badge/Dataset-5%2C216%20images-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.42-111F68)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/MohamedElkhateb05/Fingers_Count_Detection_Dateset)](https://github.com/MohamedElkhateb05/Fingers_Count_Detection_Dateset)

Six-class hand-sign detection from a webcam stream, trained on a 5,216-image Roboflow export and exported to NCNN for a Raspberry Pi 4.

This is the vision module of the **Elder Helper** mobile robot. A person shows a number on their fingers, the model finds the hand and reads the count, and that count becomes a command for the robot.

- **Notebook:** [kaggle.com/code/mohamedaelkhateb05/fingers-counter-vision-model](https://www.kaggle.com/code/mohamedaelkhateb05/fingers-counter-vision-model)
- **Dataset:** [kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8](https://www.kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8)

## Results

YOLOv8n, 320 px input, 100 epochs (best at epoch 37) on 2x Tesla T4. The 20 minute 35 second version on Kaggle reproduces everything below.

| Split | Images | Boxes | mAP@50 | mAP@50-95 | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Validation | 351 | 359 | 0.981 | 0.788 | 0.974 | 0.956 |
| Test (held out) | 352 | 359 | **0.975** | **0.767** | 0.973 | 0.972 |

Per-class results on the test split, one box per image at confidence 0.25:

| Sign | Gesture | Precision | Recall | F1 | Test images |
| --- | --- | --- | --- | --- | --- |
| 0 | Fist | 1.00 | 1.00 | 1.00 | 54 |
| 1 | One finger | 0.97 | 0.99 | 0.98 | 67 |
| 2 | Two fingers | 0.98 | 0.95 | 0.96 | 57 |
| 3 | Three fingers | 0.98 | 0.98 | 0.98 | 58 |
| 4 | Four fingers | 0.98 | 0.98 | 0.98 | 49 |
| 5 | Open hand | 0.97 | 0.98 | 0.98 | 62 |

347 test images with a labelled sign, 347 detected, 0 missed, class accuracy 97.98%. Seven images out of 347 were read as the wrong sign.

Training curves, from `results.csv`:

| Metric | Last epoch | Best epoch |
| --- | --- | --- |
| mAP@50 | 0.9829 | 0.9842 |
| mAP@50-95 | 0.7825 | 0.7867 |
| Precision | 0.9747 | 0.9795 |
| Recall | 0.9588 | 0.9691 |

## Classes and commands

| ID | Gesture | Destination used in `pi_inference.py` |
| --- | --- | --- |
| 0 | Closed fist | Home position / Bed |
| 1 | One finger | Bathroom |
| 2 | Two fingers | Kitchen |
| 3 | Three fingers | Front door |
| 4 | Four fingers | Living room |
| 5 | Open hand | Second floor ladder |

The dataset card maps the same six gestures to robot commands instead (fist = emergency stop, one to four fingers = mode select, open hand = start mission). The Pi script in the notebook publishes a room destination; swap the `SIGN_TO_LOCATION` dictionary for the command set your robot expects.

## Pipeline

The notebook runs end to end in 13 parts:

1. **Environment and GPU check.** Reports the PyTorch and CUDA build, GPU count and memory, then finds the dataset and reads the class list from `data.yaml`.
2. **Dataset validation.** Pairs every image with its label file, counts annotations, flags missing labels, corrupt images and empty label files.
3. **Exploratory data analysis.** Class distribution, box width and height histograms, box centre heatmap, boxes per image.
4. **Annotation quality audit.** Draws Roboflow boxes over samples of every class and checks for invalid coordinates.
5. **Stratified 80/10/10 split** at image level, then a hash check for duplicates across splits.
6. **Augmentation strategy** built for an indoor elder-care setting.
7. **YAML configuration** written for the split.
8. **Training** of YOLOv8n on both T4 GPUs.
9. **Training curves** read back from `results.csv`.
10. **Evaluation** on validation and test: mAP, precision, recall, per-class AP, confusion matrix.
11. **Error analysis.** Highest and lowest confidence predictions, including the mistakes.
12. **Export** to ONNX for desktop and NCNN for the Pi, with a speed benchmark.
13. **Raspberry Pi inference script**, written out as `pi_inference.py`.

## Dataset

Roboflow export "Fingers Counting-04", uploaded to Kaggle as [Fingers_Count_detection_YoloV8](https://www.kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8). 5,216 images captured with a USB webcam at 640x480 and stretched to 640x640, YOLO text labels with normalised boxes, 6 classes.

What the notebook measures on the export it loads:

| Item | Value |
| --- | --- |
| Images read by the loader | 4,138 |
| Valid image and label pairs | 3,515 |
| Bounding boxes | 3,592 |
| Background images (empty label files) | 623 |
| Average boxes per image | 1.02 |
| Imbalance ratio (largest class / smallest) | 1.35 |

Boxes per class: 0 = 599, 1 = 681, 2 = 583, 3 = 601, 4 = 503, 5 = 625.

The split is stratified at image level by dominant class: 2,812 train, 351 validation, 352 test. The hash check found zero images shared between splits.

## Training setup

| Setting | Value |
| --- | --- |
| Model | YOLOv8n, 3,157,200 parameters |
| Input size | 320 x 320 |
| Batch size | 64 across 2 GPUs |
| Epochs | 100, early stopping patience 20 |
| Optimizer | AdamW, lr0 0.001, lrf 0.005, weight decay 0.0005 |
| Warmup | 5 epochs |
| Precision | AMP mixed precision |
| Seed | 42 |

Augmentation is chosen around one rule: **no horizontal or vertical flips.** A mirrored hand changes which sign it is, so flipping would train the model on wrong labels. Everything else targets a home environment: rotation up to 20 degrees, translation 0.15, scale 0.4, shear 5, HSV shift for dim rooms and warm lamps, and random erasing for rings and partial occlusion. Mosaic, mixup and copy-paste are off, since they would mix two signs into one image.

## Export and deployment

- **ONNX** (`best.onnx`, 11.6 MB) for desktop testing.
- **NCNN** (`best_ncnn_model/`) for the Raspberry Pi 4 CPU.
- **`pi_inference.py`** runs a camera loop, gates on confidence 0.45, and holds a sign for 20 frames (about 1.5 seconds) before it publishes a destination, so a hand passing through frame does not trigger a move.

```bash
pip install ultralytics opencv-python
python pi_inference.py --model ./best_ncnn_model --camera 0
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
│   ├── fig6_augmentation.png            # Mosaic & geometric augmentation previews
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


## Run it

**On Kaggle.** Open the [notebook](https://www.kaggle.com/code/mohamedaelkhateb05/fingers-counter-vision-model), use Copy & Edit, attach the [dataset](https://www.kaggle.com/datasets/mohamedaelkhateb05/fingers-count-detection-yolov8), set the accelerator to GPU T4 x2, then Run All. A full run takes about 20 minutes.

**Locally.** The notebook expects Kaggle paths (`/kaggle/input`, `/kaggle/working`). Download the dataset and the `.ipynb`, then change `ROBOFLOW_ROOT` and `WORK_DIR` in the first code cell to point at your local folders. Everything after that runs unchanged.

## Notes and limitations

- The image loader globs `*.jpg`, `*.png` and `*.jpeg` in lowercase only, so 1,078 files with an uppercase `.JPG` extension were skipped (5,216 in the export, 4,138 loaded). Adding `*.JPG` to the glob is a one line fix and would use the full export.
- Validation and test both come from the same capture session. A second session, a different room, or a different webcam is the honest test of how far these numbers travel.
- Each image holds about one hand, so the model is trained and evaluated on single-sign frames. Two hands in frame is untested.
- The class registry in the notebook keeps a seventh `null` slot for safety, but the trained model has 6 classes and the Pi script drops anything outside 0 to 5.
- Class accuracy in the report takes the highest confidence box per image. It is a read of the gesture, not a per-box mAP.

## License and credits

MIT, see [LICENSE](LICENSE).

Dataset built with Roboflow and published on Kaggle. Vision module for the Elder Helper mobile robot project.


