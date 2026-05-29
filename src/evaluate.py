"""
SiteGuard AI - Evaluation Script
Loads the trained model, evaluates on the test set, and saves all metrics/plots to results/.
Run: python src/evaluate.py
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DIR     = os.path.join(BASE_DIR, 'dataset', 'test')
MODEL_PATH   = os.path.join(BASE_DIR, 'models', 'ppe_cnn_model.h5')
HISTORY_PATH = os.path.join(BASE_DIR, 'models', 'training_history.pkl')
RESULTS_DIR  = os.path.join(BASE_DIR, 'results')

IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
CLASS_NAMES = ['Hardhat', 'No-Hardhat', 'No-PPE', 'No-Safety-Vest', 'Safety-Vest']


def load_test_generator():
    """Load test images with rescaling only (no augmentation for evaluation)."""
    datagen = ImageDataGenerator(rescale=1.0 / 255)
    generator = datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False,
    )
    return generator


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Generate and save a seaborn confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
    )
    plt.title('Confusion Matrix — SiteGuard AI', fontsize=13, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'Saved -> {save_path}')


def plot_training_history(history, results_dir):
    """Plot and save accuracy and loss curves from the training history dict."""
    epochs = range(1, len(history['accuracy']) + 1)

    # Accuracy curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['accuracy'],     label='Train Accuracy', marker='o', ms=3)
    plt.plot(epochs, history['val_accuracy'], label='Val Accuracy',   marker='s', ms=3)
    plt.title('Training vs Validation Accuracy', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    acc_path = os.path.join(results_dir, 'training_history.png')
    plt.savefig(acc_path, dpi=150)
    plt.close()
    print(f'Saved -> {acc_path}')

    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['loss'],     label='Train Loss', marker='o', ms=3)
    plt.plot(epochs, history['val_loss'], label='Val Loss',   marker='s', ms=3)
    plt.title('Training vs Validation Loss', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    loss_path = os.path.join(results_dir, 'loss_history.png')
    plt.savefig(loss_path, dpi=150)
    plt.close()
    print(f'Saved -> {loss_path}')


def evaluate():
    """Run full evaluation: load model, predict on test set, save all outputs."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        print(f'[ERROR] Model not found: {MODEL_PATH}')
        print('Run train_scratch.py first to train the model.')
        return

    print('Loading model...')
    model = keras.models.load_model(MODEL_PATH)

    test_gen = load_test_generator()
    y_true   = test_gen.classes

    print('Running predictions on test set...')
    predictions = model.predict(test_gen, verbose=1)
    y_pred      = np.argmax(predictions, axis=1)

    # Overall accuracy
    accuracy = float(np.sum(y_true == y_pred)) / len(y_true)

    # Classification report
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print('\n-- Classification Report ------------------------------------------')
    print(report)
    print(f'Overall Accuracy: {accuracy:.4f}  ({accuracy * 100:.2f}%)')

    # Save classification report as text
    report_path = os.path.join(RESULTS_DIR, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write('SiteGuard AI — Classification Report\n')
        f.write('=' * 50 + '\n\n')
        f.write(report)
        f.write(f'\nOverall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n')
    print(f'Saved -> {report_path}')

    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred,
                          os.path.join(RESULTS_DIR, 'confusion_matrix.png'))

    # Training history plots
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, 'rb') as f:
            history = pickle.load(f)
        plot_training_history(history, RESULTS_DIR)
    else:
        print(f'[WARN] History file not found at {HISTORY_PATH} — skipping history plots.')

    print('\nEvaluation complete. All outputs saved to results/')


if __name__ == '__main__':
    evaluate()
