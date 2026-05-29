# SiteGuard AI — PPE Compliance Detection System

A desktop application that classifies construction worker images into 5 PPE compliance
categories using a custom Convolutional Neural Network (CNN) built from scratch with
TensorFlow/Keras. Built for CSC583 Group Project (March 2026).

---

## Project Description & Objectives

Construction sites require workers to wear Personal Protective Equipment (PPE) —
primarily hardhats and high-visibility safety vests — to prevent injuries. Manual
inspection is time-consuming and error-prone. SiteGuard AI automates this process
by classifying worker images into 5 compliance categories in real time via a desktop GUI.

**Objectives:**
- Build a custom CNN classifier for 5 PPE compliance classes
- Apply data augmentation to improve generalisation on a small dataset
- Evaluate model performance with standard classification metrics
- Provide a user-friendly GUI for on-site image analysis

---

## 5 Classification Classes

| Class | Description |
|---|---|
| Hardhat | Worker is wearing a hardhat (compliant) |
| No-Hardhat | Worker is missing a hardhat (violation) |
| Safety-Vest | Worker is wearing a safety vest (compliant) |
| No-Safety-Vest | Worker is missing a safety vest (violation) |
| No-PPE | Worker is missing both hardhat and vest (critical violation) |

---

## Dataset

**Source:** [Construction Site Safety Image Dataset — Kaggle (Roboflow)](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)

| Split | Images per class | Total |
|---|---|---|
| Train | 35 | 175 |
| Test | 15 | 75 |
| **Total** | **50** | **250** |

See `dataset/README.txt` for full download and folder setup instructions.

---

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.9–3.10. Tested on Windows (CPU only — no GPU/CUDA required).

---

## Usage

### 1. Train the model
```bash
python src/train_scratch.py
```
Trains the custom CNN for 30 epochs and saves:
- `models/ppe_cnn_model.h5` — trained model weights
- `models/training_history.pkl` — epoch-by-epoch accuracy and loss

### 2. Evaluate the model
```bash
python src/evaluate.py
```
Generates and saves to `results/`:
- `confusion_matrix.png`
- `training_history.png`
- `loss_history.png`
- `classification_report.txt`

### 3. Run hyperparameter experiments
```bash
python src/experiments.py
```
Trains 3 configurations and saves to `results/experiments/`:
- Per-config: confusion matrix, training curves, classification report, model weights
- `comparison.png` — side-by-side bar chart of all configs
- `val_accuracy_overlay.png` — validation accuracy per epoch for all configs

### 4. Predict a single image (CLI)
```bash
python src/predict.py path/to/image.jpg
```

### 5. Launch the desktop GUI
```bash
python src/gui.py
```

---

## Project Structure

```
siteguard_ai/
├── dataset/
│   ├── train/
│   │   ├── Hardhat/           (35 images)
│   │   ├── No-Hardhat/        (35 images)
│   │   ├── Safety-Vest/       (35 images)
│   │   ├── No-Safety-Vest/    (35 images)
│   │   └── No-PPE/            (35 images)
│   ├── test/
│   │   ├── Hardhat/           (15 images)
│   │   ├── No-Hardhat/        (15 images)
│   │   ├── Safety-Vest/       (15 images)
│   │   ├── No-Safety-Vest/    (15 images)
│   │   └── No-PPE/            (15 images)
│   └── README.txt             ← dataset setup instructions
├── models/
│   ├── ppe_cnn_model.h5       ← saved after training
│   └── training_history.pkl   ← saved after training
├── results/
│   ├── confusion_matrix.png
│   ├── training_history.png
│   ├── loss_history.png
│   ├── classification_report.txt
│   └── experiments/
│       ├── Config_A/
│       ├── Config_B/
│       ├── Config_C/
│       ├── comparison.png
│       └── val_accuracy_overlay.png
├── src/
│   ├── train_scratch.py       ← custom CNN training (main submission)
│   ├── evaluate.py            ← metrics and plots
│   ├── predict.py             ← CLI single-image inference
│   ├── gui.py                 ← Tkinter desktop GUI
│   └── experiments.py         ← hyperparameter experiment runner
├── requirements.txt
└── README.md
```

---

## Libraries Used

| Library | Purpose |
|---|---|
| TensorFlow / Keras | CNN model building, training, and inference |
| NumPy | Array operations and numerical computation |
| Pandas | Data handling for results tables |
| Matplotlib | Training curves and embedded GUI chart |
| Seaborn | Confusion matrix heatmap styling |
| scikit-learn | Classification report, confusion matrix, accuracy score |
| Pillow (PIL) | Image loading and display in Tkinter GUI |
| OpenCV | Additional image processing utilities |
| Tkinter (built-in) | Desktop GUI framework |

---

## CNN Architecture

Custom Sequential CNN built from scratch — no pretrained weights used.

```
Input: 224 × 224 × 3 (RGB image, normalised to [0, 1])
│
├── Conv2D(32, 3×3, ReLU, same padding)
├── MaxPooling2D(2×2)
│
├── Conv2D(64, 3×3, ReLU, same padding)
├── MaxPooling2D(2×2)
│
├── Conv2D(128, 3×3, ReLU, same padding)
├── MaxPooling2D(2×2)
│
├── Flatten
├── Dense(256, ReLU)
├── Dropout(0.5)
└── Dense(5, Softmax)   ← 5 PPE classes
```

**Training configuration (main submission):**
- Optimizer: Adam
- Loss: Categorical Cross-Entropy
- Batch size: 32
- Epochs: 30
- Dropout: 0.5

**Data augmentation (applied to training set only):**
- Rotation: ±20°
- Width/height shift: 20%
- Horizontal flip: enabled
- Zoom: 20%
- Rescale: ÷255 (normalisation)

---

## Experiment Configurations

Three configurations are tested in `experiments.py` to justify the final hyperparameter choices:

| Config | Epochs | Dropout | Batch Size |
|---|---|---|---|
| A | 20 | 0.3 | 32 |
| B | 30 | 0.5 | 32 |
| C | 30 | 0.5 | 16 |

Results are saved to `results/experiments/` including a comparison chart.
