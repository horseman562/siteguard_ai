"""
SiteGuard AI - CLI Prediction Script
Classifies a single image using the trained CNN model.
Usage: python src/predict.py <image_path>
"""

import os
import sys
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image as keras_image

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, 'models', 'ppe_cnn_model.h5')
IMG_SIZE    = (224, 224)
CLASS_NAMES = ['Hardhat', 'No-Hardhat', 'No-PPE', 'No-Safety-Vest', 'Safety-Vest']
COMPLIANT   = {'Hardhat', 'Safety-Vest'}


def load_and_preprocess(img_path):
    """Load image from disk, resize to 224x224, and normalize pixel values to [0, 1]."""
    img = keras_image.load_img(img_path, target_size=IMG_SIZE)
    arr = keras_image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)  # add batch dimension


def predict(img_path):
    """Run inference on a single image and print the result to stdout."""
    if not os.path.exists(img_path):
        print(f'[ERROR] File not found: {img_path}')
        sys.exit(1)

    if not os.path.exists(MODEL_PATH):
        print(f'[ERROR] Model not found: {MODEL_PATH}')
        print('Run train_scratch.py first to train the model.')
        sys.exit(1)

    print(f'Loading model from {MODEL_PATH}...')
    model = keras.models.load_model(MODEL_PATH)

    print(f'Analysing: {img_path}')
    arr   = load_and_preprocess(img_path)
    probs = model.predict(arr, verbose=0)[0]

    pred_idx   = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx]) * 100
    status     = 'COMPLIANT' if pred_class in COMPLIANT else 'VIOLATION'

    print('\n' + '=' * 45)
    print(f'  Image     : {os.path.basename(img_path)}')
    print(f'  Class     : {pred_class}')
    print(f'  Status    : {status}')
    print(f'  Confidence: {confidence:.2f}%')
    print('=' * 45)
    print('\n  All class probabilities:')
    for name, prob in zip(CLASS_NAMES, probs):
        bar   = '#' * int(prob * 25)
        mark  = '[OK]' if name in COMPLIANT else '    '
        print(f'  {mark} {name:<18} {prob * 100:5.2f}%  {bar}')
    print()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: python src/predict.py <image_path>')
        sys.exit(1)
    predict(sys.argv[1])
