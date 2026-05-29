"""
SiteGuard AI - Hyperparameter Experiments Script
Trains and evaluates 3 CNN configurations, saves per-run results, and
generates a side-by-side comparison chart saved to results/experiments/comparison.png.
Run: python src/experiments.py
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, 'dataset', 'train')
TEST_DIR  = os.path.join(BASE_DIR, 'dataset', 'test')
EXP_DIR   = os.path.join(BASE_DIR, 'results', 'experiments')

IMG_SIZE    = (224, 224)
NUM_CLASSES = 5
CLASS_NAMES = ['Hardhat', 'No-Hardhat', 'No-PPE', 'No-Safety-Vest', 'Safety-Vest']

# ── Experiment configurations ──────────────────────────────────────────────────
CONFIGS = [
    {
        'name':       'Config_A',
        'label':      'A: epochs=20, dropout=0.3, batch=32',
        'epochs':     20,
        'dropout':    0.3,
        'batch_size': 32,
    },
    {
        'name':       'Config_B',
        'label':      'B: epochs=30, dropout=0.5, batch=32',
        'epochs':     30,
        'dropout':    0.5,
        'batch_size': 32,
    },
    {
        'name':       'Config_C',
        'label':      'C: epochs=30, dropout=0.5, batch=16',
        'epochs':     30,
        'dropout':    0.5,
        'batch_size': 16,
    },
]


def build_cnn(dropout_rate):
    """Build the same CNN architecture used in train_scratch.py with a given dropout rate."""
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), padding='same', input_shape=(224, 224, 3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2, 2),

        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(NUM_CLASSES, activation='softmax'),
    ])
    return model


def make_generators(batch_size):
    """Create augmented train generator and non-augmented test generator."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
    )
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE,
        batch_size=batch_size, class_mode='categorical',
    )
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE,
        batch_size=batch_size, class_mode='categorical', shuffle=False,
    )
    return train_gen, test_gen


def run_experiment(config):
    """
    Train and evaluate one configuration.
    Saves: model (.h5), confusion matrix, training curves, classification report.
    Returns a summary dict for comparison.
    """
    name    = config['name']
    run_dir = os.path.join(EXP_DIR, name)
    os.makedirs(run_dir, exist_ok=True)

    print(f'\n{"=" * 65}')
    print(f'  Running {name}: {config["label"]}')
    print(f'{"=" * 65}')

    train_gen, test_gen = make_generators(config['batch_size'])

    model = build_cnn(config['dropout'])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    lr_scheduler = ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1
    )

    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes,
    )
    class_weight_dict = dict(enumerate(class_weights))

    history = model.fit(
        train_gen,
        epochs=config['epochs'],
        validation_data=test_gen,
        callbacks=[lr_scheduler],
        class_weight=class_weight_dict,
        verbose=1,
    )

    # Save model weights
    model.save(os.path.join(run_dir, f'{name}_model.h5'))

    # Evaluate on test set
    y_true = test_gen.classes
    preds  = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    acc    = accuracy_score(y_true, y_pred)

    # Classification report → text file
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    report_path = os.path.join(run_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(f'{name} — {config["label"]}\n')
        f.write('=' * 50 + '\n\n')
        f.write(report)
        f.write(f'\nTest Accuracy: {acc:.4f} ({acc * 100:.2f}%)\n')
    print(f'\n{report}')
    print(f'Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)')

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'Confusion Matrix — {name}', fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()

    # Training curves (accuracy + loss side by side)
    ep_range = range(1, config['epochs'] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(ep_range, history.history['accuracy'],     label='Train', marker='o', ms=3)
    axes[0].plot(ep_range, history.history['val_accuracy'], label='Val',   marker='s', ms=3)
    axes[0].set_title('Accuracy'); axes[0].set_xlabel('Epoch'); axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(ep_range, history.history['loss'],     label='Train', marker='o', ms=3)
    axes[1].plot(ep_range, history.history['val_loss'], label='Val',   marker='s', ms=3)
    axes[1].set_title('Loss'); axes[1].set_xlabel('Epoch'); axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.suptitle(f'{name} Training Curves — {config["label"]}', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'training_curves.png'), dpi=150)
    plt.close()

    print(f'Results saved to {run_dir}')

    return {
        'name':       name,
        'label':      config['label'],
        'epochs':     config['epochs'],
        'dropout':    config['dropout'],
        'batch_size': config['batch_size'],
        'test_acc':   acc,
        'best_val_acc':  max(history.history['val_accuracy']),
        'best_val_loss': min(history.history['val_loss']),
        'history':    history.history,
    }


def save_comparison(results):
    """
    Generate a 3-panel bar chart comparing test accuracy, best val accuracy,
    and best val loss across all configurations. Also prints a summary table.
    """
    names     = [r['name']         for r in results]
    test_acc  = [r['test_acc'] * 100       for r in results]
    val_acc   = [r['best_val_acc'] * 100   for r in results]
    val_loss  = [r['best_val_loss']        for r in results]

    x     = np.arange(len(names))
    w     = 0.5
    blues = ['#1a237e', '#1565c0', '#42a5f5']
    grns  = ['#1b5e20', '#2e7d32', '#66bb6a']
    reds  = ['#b71c1c', '#c62828', '#ef5350']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('SiteGuard AI — Experiment Configuration Comparison',
                 fontsize=14, fontweight='bold', y=1.01)

    def _bar(ax, vals, colors, title, ylabel, ylim=None, fmt='.1f', suffix=''):
        bars = ax.bar(x, vals, w, color=colors, edgecolor='white')
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (ylim[1] * 0.01 if ylim else max(vals) * 0.01),
                    f'{val:{fmt}}{suffix}',
                    ha='center', fontsize=10, fontweight='bold')

    _bar(axes[0], test_acc,  blues, 'Test Accuracy',          'Accuracy (%)', (0, 110), suffix='%')
    _bar(axes[1], val_acc,   grns,  'Best Validation Accuracy','Accuracy (%)', (0, 110), suffix='%')
    _bar(axes[2], val_loss,  reds,  'Best Validation Loss',    'Loss',          fmt='.4f')

    plt.tight_layout()
    comp_path = os.path.join(EXP_DIR, 'comparison.png')
    plt.savefig(comp_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nComparison chart saved -> {comp_path}')

    # Also save epoch-by-epoch val_accuracy overlay for all configs
    plt.figure(figsize=(10, 5))
    colors_line = ['#1a237e', '#2e7d32', '#b71c1c']
    for r, col in zip(results, colors_line):
        ep = range(1, len(r['history']['val_accuracy']) + 1)
        plt.plot(ep, [v * 100 for v in r['history']['val_accuracy']],
                 label=r['label'], color=col, marker='o', ms=3)
    plt.title('Validation Accuracy per Epoch — All Configs', fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.legend(fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EXP_DIR, 'val_accuracy_overlay.png'), dpi=150)
    plt.close()

    # Print summary table
    print('\n-- Experiment Summary -----------------------------------------------')
    hdr = f'{"Config":<12} {"Epochs":>6} {"Dropout":>8} {"Batch":>6} {"Test Acc":>10} {"Val Acc":>10} {"Val Loss":>10}'
    print(hdr)
    print('-' * len(hdr))
    for r in results:
        print(
            f'{r["name"]:<12} {r["epochs"]:>6} {r["dropout"]:>8.1f} '
            f'{r["batch_size"]:>6} {r["test_acc"] * 100:>9.2f}% '
            f'{r["best_val_acc"] * 100:>9.2f}% {r["best_val_loss"]:>10.4f}'
        )

    best = max(results, key=lambda r: r['test_acc'])
    print(f'\nBest config: {best["name"]}  ({best["label"]})')
    print(f'             Test Accuracy = {best["test_acc"] * 100:.2f}%')


def run_all():
    """Run all experiment configurations sequentially and generate comparison outputs."""
    os.makedirs(EXP_DIR, exist_ok=True)
    results = []
    for config in CONFIGS:
        result = run_experiment(config)
        results.append(result)
    save_comparison(results)
    print('\nAll experiments complete. Check results/experiments/')


if __name__ == '__main__':
    run_all()
