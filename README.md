# 🖐️ Fingers Count & Hand Sign Detection (YOLOv8)

End-to-end computer vision pipeline built with **Ultralytics YOLOv8n** to detect and count raised fingers (`0`–`5`) in real time, complete with exploratory dataset diagnostics, training/overfitting analysis, and multi-format edge deployment exports (**PyTorch**, **ONNX**, and **NCNN** for Raspberry Pi)[cite: 12, 14, 15, 16].

---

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
