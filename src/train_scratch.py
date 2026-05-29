"""
SiteGuard AI - Custom CNN Training Script
Trains a 5-class PPE compliance classifier from scratch using Keras Sequential API.
Run: python src/train_scratch.py
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR   = os.path.join(BASE_DIR, 'dataset', 'train')
TEST_DIR    = os.path.join(BASE_DIR, 'dataset', 'test')
MODEL_DIR   = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

MODEL_PATH   = os.path.join(MODEL_DIR, 'ppe_cnn_model.h5')
HISTORY_PATH = os.path.join(MODEL_DIR, 'training_history.pkl')

# ── Constants ──────────────────────────────────────────────────────────────────
IMG_SIZE    = (224, 224)
NUM_CLASSES = 5
# Alphabetical order — matches Keras flow_from_directory auto-labelling
CLASS_NAMES = ['Hardhat', 'No-Hardhat', 'No-PPE', 'No-Safety-Vest', 'Safety-Vest']

# ── Hyperparameters ────────────────────────────────────────────────────────────
BATCH_SIZE = 16
EPOCHS     = 50
DROPOUT    = 0.4


def build_cnn(dropout_rate=DROPOUT):
    """Build the custom CNN architecture from scratch using Keras Sequential API."""
    model = keras.Sequential([
        # Conv block 1 — low-level feature detection (edges, textures)
        layers.Conv2D(32, (3, 3), padding='same', input_shape=(224, 224, 3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2, 2),

        # Conv block 2 — mid-level features (shapes, patterns)
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2, 2),

        # Conv block 3 — high-level features (object parts)
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2, 2),

        # Conv block 4 — fine-grained PPE discrimination
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2, 2),

        # Classifier head — GlobalAveragePooling reduces params; small Dense limits overfitting
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(NUM_CLASSES, activation='softmax'),
    ], name='SiteGuard_CNN')
    return model


def make_generators(batch_size=BATCH_SIZE):
    """
    Create ImageDataGenerators for training (with augmentation) and testing (rescale only).
    Augmentation reduces overfitting on the small dataset (35 images/class).
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.1,
        brightness_range=[0.7, 1.3],
    )
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
    )
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False,
    )
    return train_generator, test_generator


def train(epochs=EPOCHS, dropout=DROPOUT, batch_size=BATCH_SIZE,
          model_path=MODEL_PATH, history_path=HISTORY_PATH):
    """
    Full training pipeline: build model, compile, train, save model and history.
    Returns the Keras History object.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_gen, test_gen = make_generators(batch_size)

    model = build_cnn(dropout)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    model.summary()

    print(f'\nTraining with: epochs={epochs}, dropout={dropout}, batch_size={batch_size}')
    print(f'Classes detected: {list(train_gen.class_indices.keys())}\n')

    lr_scheduler = ReduceLROnPlateau(
        monitor='val_accuracy', factor=0.5, patience=6, min_lr=1e-6, verbose=1, mode='max'
    )
    checkpoint = ModelCheckpoint(
        model_path, monitor='val_accuracy', save_best_only=True, verbose=1
    )

    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes,
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f'Class weights: {class_weight_dict}')

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=test_gen,
        callbacks=[lr_scheduler, checkpoint],
        class_weight=class_weight_dict,
    )

    # ModelCheckpoint already saved best model during training
    print(f'\nBest model saved -> {model_path}')

    with open(history_path, 'wb') as f:
        pickle.dump(history.history, f)
    print(f'History saved    -> {history_path}')

    best_val_acc  = max(history.history['val_accuracy'])
    final_val_acc = history.history['val_accuracy'][-1]
    print(f'\nBest  validation accuracy: {best_val_acc:.4f}  ({best_val_acc*100:.2f}%)')
    print(f'Final validation accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)')

    return history


if __name__ == '__main__':
    history = train()
    print('\nTraining complete. Run evaluate.py to generate metrics and plots.')
