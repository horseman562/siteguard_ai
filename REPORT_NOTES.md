# SiteGuard AI — CSC583 Group Project Report Notes
> Copy-paste into Google Docs, then apply heading styles, bold, tables etc.

---

## 1. INTRODUCTION

### Problem Statement
Workplace safety violations are a leading cause of injuries in construction and manufacturing environments. Manual inspection of PPE compliance is slow, inconsistent, and costly. SiteGuard AI addresses this by automating PPE compliance detection using a Convolutional Neural Network (CNN) that classifies workers into 5 safety categories from a single image.

### Objectives
- Build a CNN-based image classifier from scratch (no transfer learning) capable of detecting PPE compliance
- Achieve classification across 5 distinct PPE classes
- Deploy the model in a real-time graphical user interface (GUI) for practical use
- Evaluate and fine-tune the model using standard performance metrics

### Motivation
Construction sites are high-risk environments where non-compliance with PPE requirements can result in serious injury or death. An automated AI-based system can provide continuous, real-time monitoring without human fatigue or error.

### Dataset Description
- **Source:** SH17 Dataset — Kaggle (mugheesahmad/sh17-dataset-for-ppe-detection)
- **Original dataset:** 8,099 annotated images, 75,994 object instances, 17 PPE classes in YOLO format
- **How we used it:** Custom Python script parsed YOLO bounding box annotations to assign each image a dominant PPE class, then cropped images to the person bounding box for training

| Class | Train | Test | Total |
|-------|-------|------|-------|
| Hardhat | 97 | 24 | 121 |
| No-Hardhat | 200 | 50 | 250 |
| No-PPE | 200 | 50 | 250 |
| No-Safety-Vest | 72 | 18 | 90 |
| Safety-Vest | 80 | 20 | 100 |
| **Total** | **649** | **162** | **811** |

---

## 2. METHODOLOGY

### Convolutional Neural Network Architecture
The model is a custom Sequential CNN built entirely from scratch using Keras. No pre-trained weights were used.

| Layer | Details |
|-------|---------|
| Conv Block 1 | Conv2D(32, 3×3, same) + BatchNormalization + ReLU + MaxPooling(2×2) |
| Conv Block 2 | Conv2D(64, 3×3, same) + BatchNormalization + ReLU + MaxPooling(2×2) |
| Conv Block 3 | Conv2D(128, 3×3, same) + BatchNormalization + ReLU + MaxPooling(2×2) |
| Conv Block 4 | Conv2D(256, 3×3, same) + BatchNormalization + ReLU + MaxPooling(2×2) |
| Pooling | GlobalAveragePooling2D |
| Dense | Dense(128, ReLU) + Dropout(0.4) |
| Output | Dense(5, Softmax) |

- **Total parameters:** 423,877
- **Activation functions:** ReLU (all hidden layers), Softmax (output layer)
- **Optimizer:** Adam (default learning rate 0.001)
- **Loss function:** Categorical Crossentropy
- **Input size:** 224 × 224 × 3 (RGB)

**Why BatchNormalization?** Normalises layer inputs during training, stabilises gradients, and allows higher learning rates — especially useful for small datasets.

**Why GlobalAveragePooling2D instead of Flatten?** Reduces parameters significantly (avoids a 25M+ parameter bottleneck), reducing overfitting on our small dataset.

### Data Preprocessing & Augmentation
All images resized to 224×224. Pixel values normalised to [0, 1] (rescale = 1/255).

Training augmentation applied to reduce overfitting:

| Technique | Value |
|-----------|-------|
| Rotation | ±20° |
| Width shift | 20% |
| Height shift | 20% |
| Horizontal flip | Enabled |
| Zoom | 20% |
| Shear | 10% |
| Brightness range | [0.7, 1.3] |

Test set: rescale only (no augmentation — simulates real inference).

**Class imbalance handling:** `sklearn.utils.class_weight.compute_class_weight('balanced')` was applied during training. This assigns higher loss penalty to minority classes (No-Safety-Vest: 72 images, Hardhat: 97 images) so the model does not ignore rare classes.

### Model Training
| Parameter | Value |
|-----------|-------|
| Batch size | 16 |
| Epochs | 50 |
| Validation strategy | Held-out test set (162 images) |

**Callbacks used:**
- `ReduceLROnPlateau` — monitors val_accuracy, reduces learning rate by 50% if no improvement for 6 consecutive epochs (minimum LR = 1×10⁻⁶)
- `ModelCheckpoint` — automatically saves the best model weights based on highest val_accuracy achieved during training

---

## 3. IMPLEMENTATION

### Code Structure
```
siteguard_ai/
├── dataset/
│   ├── train/              (5 class folders, 649 images total)
│   └── test/               (5 class folders, 162 images total)
├── models/
│   ├── ppe_cnn_model.h5    (saved best model weights)
│   └── training_history.pkl
├── results/
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   ├── training_history.png
│   └── loss_history.png
├── src/
│   ├── train_scratch.py    (model building & training)
│   ├── evaluate.py         (metrics & visualisation)
│   ├── predict.py          (CLI single-image inference)
│   ├── gui.py              (Tkinter GUI application)
│   └── experiments.py      (hyperparameter comparison)
└── download_dataset.py     (SH17 dataset download & sorting pipeline)
```

### Libraries Used
| Library | Version | Purpose |
|---------|---------|---------|
| TensorFlow / Keras | 2.21.0 | CNN model building, training, inference |
| Pillow (PIL) | latest | Image loading, bounding box cropping |
| NumPy | latest | Array and numerical operations |
| Matplotlib | latest | Training history plots, confusion matrix heatmap |
| scikit-learn | latest | Class weights, classification report, confusion matrix |
| kaggle | latest | Automated dataset download via Kaggle API |
| tkinter | built-in | Graphical user interface |
| pickle | built-in | Saving and loading training history |

### Implementation Details

**`dominant_target_class()` in download_dataset.py**
Custom function that parses YOLO annotation files (bounding box coordinates + class IDs) and assigns each image to one of 5 classes using co-occurrence rules:
- Helmet (ID 14) dominant + vest present → **Hardhat**
- Helmet dominant + no vest → **No-Safety-Vest**
- Vest (ID 12) dominant → **Safety-Vest**
- Person (ID 0) dominant + no helmet + no vest → **No-PPE**
- Person dominant + no helmet + head visible → **No-Hardhat**

**`crop_and_save()` in download_dataset.py**
Converts YOLO normalised bounding box coordinates to pixel coordinates, adds 20% padding around the detected person, and saves the cropped image as JPEG. This ensures all training images show person-level crops — consistent with real inference input.

**`build_cnn()` in train_scratch.py**
Constructs the 4-block Sequential CNN using Keras layers. Architecture choices (GlobalAveragePooling, BatchNorm, Dropout) were selected specifically to reduce overfitting on the small dataset.

**`experiments.py`**
Runs 3 configurations automatically and compares results side by side. Used to discover that batch_size=16 dramatically outperforms batch_size=32.

---

## 4. RESULTS

### Experiment Comparison (experiments.py)
Three configurations were tested systematically to identify optimal hyperparameters:

| Config | Epochs | Dropout | Batch Size | Val Accuracy |
|--------|--------|---------|------------|-------------|
| A | 20 | 0.3 | 32 | ~20% |
| B | 30 | 0.5 | 32 | ~28% |
| C | 30 | 0.5 | **16** | ~50% |

**Key finding:** Batch size 16 dramatically outperforms batch size 32. Smaller batches introduce more gradient noise, which acts as implicit regularisation on small datasets — the model generalises better despite seeing noisier gradient updates.

### Training Progress (Multiple Runs)
| Run | Key Change | Best Val Accuracy |
|-----|-----------|-------------------|
| Run 1 (old dataset) | Baseline, 3 conv blocks | 54% |
| Run 2 (SH17, item crops) | SH17 dataset, fixed splits | 36% |
| Run 3 (SH17, item crops) | Improved class logic | 48% |
| **Run 4 (final)** | **4 conv blocks, val_accuracy LR monitor** | **60.49%** |

### Final Model Performance — Overall Accuracy: 60.49%
*(3× better than random chance baseline of 20% for 5 classes)*

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Hardhat | 0.71 | 0.50 | 0.59 | 24 |
| No-Hardhat | 0.65 | 0.84 | **0.73** | 50 |
| No-PPE | 0.69 | 0.48 | 0.56 | 50 |
| No-Safety-Vest | 0.40 | 0.56 | 0.47 | 18 |
| Safety-Vest | 0.50 | 0.50 | 0.50 | 20 |
| **Weighted Avg** | **0.62** | **0.60** | **0.60** | 162 |

*(Insert confusion_matrix.png here)*
*(Insert training_history.png here)*
*(Insert loss_history.png here)*

### Analysis
- **No-Hardhat** is the strongest class (F1 = 0.73) — has the most training images (200) and is visually distinct from other classes
- **No-Safety-Vest** is the weakest class (F1 = 0.47) — only 72 training images, visually similar to No-PPE (both show a person without a vest)
- **No-PPE** shows high precision (0.69) but low recall (0.48) — the model is conservative, sometimes predicting No-Safety-Vest for images that are actually No-PPE
- Training and validation accuracy are within 5% of each other, indicating the model is not severely overfitting despite the small dataset
- The biggest single improvement was switching `ReduceLROnPlateau` to monitor `val_accuracy` instead of `val_loss` — the LR was previously being reduced even while accuracy was still improving

---

## 5. CONCLUSION

### Summary
SiteGuard AI successfully demonstrates a custom CNN-based PPE compliance classifier trained entirely from scratch. The system classifies construction workers into 5 categories (Hardhat, No-Hardhat, Safety-Vest, No-Safety-Vest, No-PPE) and provides real-time predictions through a desktop GUI application. The final model achieved 60.49% overall accuracy — 3× above the random chance baseline of 20% — without any pre-trained weights or transfer learning.

### Limitations
1. **Small training dataset** — Only 649 training images (average ~130 per class). The SH17 dataset contains inherently few examples matching our classification rules for minority classes (Hardhat: 121 total, No-Safety-Vest: 90 total)
2. **Domain shift** — The model performs best on industrial site photos similar to SH17 training data. Studio photos with white backgrounds, unusual camera angles (side/back view), and non-standard helmet colours (orange) reduce accuracy
3. **No object detection preprocessing** — The classifier receives the full image without first locating the worker. Real production systems use a detection model (e.g., YOLO) to crop the person region before classifying
4. **CPU-only training** — TensorFlow on native Windows 10 does not support GPU acceleration (GTX 1060 unused), making each training run approximately 50 minutes
5. **No transfer learning** — Assignment constraints required training from scratch. Pre-trained models (ResNet, EfficientNet) would achieve 85%+ accuracy on this task

### Future Recommendations
1. **Integrate YOLO detection** — Use the SH17 dataset's pre-trained YOLOv9 model to automatically detect and crop workers before classification, dramatically improving real-world performance
2. **Expand and diversify dataset** — Collect more images including different helmet colours, camera angles, lighting conditions, and environments (train depots, electrical rooms, warehouses)
3. **Transfer learning** — Use MobileNetV2 or EfficientNetB0 as a feature extractor to achieve production-grade accuracy while keeping training time manageable
4. **Real-time video inference** — Extend the system to process CCTV video streams frame by frame for continuous site monitoring
5. **Alert system** — Add automated notifications (email/SMS) triggered when PPE violations are detected

---

## GRADING CHECKLIST
| Criteria | Weight | What We Cover |
|----------|--------|--------------|
| Program Correctness | 20% | Working GUI, 60.49% accuracy, correct real-world predictions |
| Knowledge | 20% | CNN architecture fully explained, all design choices justified |
| Experiments | 20% | 3 configs in experiments.py + 4 training runs documented with analysis |
| Creativity | 10% | YOLO annotation parsing pipeline, automatic dataset download & cropping |
| GUI Design | 10% | Tkinter app with image upload, real-time prediction, confidence display |
| Report Writing | 10% | All sections covered with tables, metrics, and analysis |
| Video Presentation | 10% | To be recorded — show GUI demo, dataset, confusion matrix |
