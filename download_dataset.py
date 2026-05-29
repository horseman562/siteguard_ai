"""
SiteGuard AI - Automatic Dataset Downloader
Downloads the SH17 PPE dataset (YOLO format, 8099 images, 17 classes),
parses label files to determine dominant PPE class per image, crops each
image to the dominant object's bounding box, and copies into train/test.
Run from the siteguard_ai/ directory: python download_dataset.py
"""

import os
import sys
import shutil
import random
import pathlib
from collections import Counter

from PIL import Image

# ── Constants ──────────────────────────────────────────────────────────────────
KAGGLE_DATASET  = 'mugheesahmad/sh17-dataset-for-ppe-detection'
TRAIN_PER_CLASS = 200
TEST_PER_CLASS  = 50
SEED            = 42
IMAGE_EXTS      = {'.jpg', '.jpeg', '.png', '.bmp'}
MIN_BBOX_AREA   = 0.01   # bbox must cover >= 1% of image area
CROP_PADDING    = 0.20   # 20% padding around bbox when cropping

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR  = os.path.join(BASE_DIR, 'dataset')
DOWNLOAD_DIR = os.path.join(BASE_DIR, '_kaggle_raw')

# SH17 YOLO class IDs (17 classes):
# 0:Person  1:Head  2:Face  3:Glasses  4:Face-mask-medical  5:Face-guard
# 6:Ear  7:Earmuffs  8:Hands  9:Gloves  10:Foot  11:Shoes
# 12:Safety-vest  13:Tools  14:Helmet  15:Medical-suit  16:Safety-suit
#
# Mapping to our 5 classes:
TARGET_CLASS_IDS = {
    14: 'Hardhat',        # Helmet (dominant + vest present → Hardhat; no vest → No-Safety-Vest)
    1:  'No-Hardhat',     # Head (visible without helmet)
    12: 'Safety-Vest',    # Safety-vest
    0:  'No-PPE',         # Generic person (no specific PPE dominant)
}
SAFETY_VEST_ID = 12


# ── Credentials & download ─────────────────────────────────────────────────────

def check_kaggle_credentials():
    kaggle_json = os.path.join(pathlib.Path.home(), '.kaggle', 'kaggle.json')
    if not os.path.exists(kaggle_json):
        print('[ERROR] kaggle.json not found.')
        print(f'        Expected location: {kaggle_json}')
        sys.exit(1)
    print(f'[OK] Kaggle credentials found: {kaggle_json}')


def download_dataset():
    try:
        import kaggle  # noqa
    except ImportError:
        print('[ERROR] kaggle package not installed. Run: pip install kaggle')
        sys.exit(1)

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f'\nDownloading: {KAGGLE_DATASET}')
    print(f'Into       : {DOWNLOAD_DIR}\n')

    import kaggle as kg
    kg.api.authenticate()
    kg.api.dataset_download_files(KAGGLE_DATASET, path=DOWNLOAD_DIR, unzip=True, quiet=False)
    print('\nDownload complete.')


# ── YOLO label parsing ─────────────────────────────────────────────────────────

def parse_label_file(label_path):
    """
    Parse a YOLO label file.
    Returns (counts, max_area, best_box, all_class_ids_in_file).
    """
    counts    = Counter()
    max_area  = {}
    best_box  = {}
    all_ids   = set()

    if not os.path.exists(label_path):
        return counts, max_area, best_box, all_ids

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(parts[0])
                cx, cy = float(parts[1]), float(parts[2])
                bw, bh = float(parts[3]), float(parts[4])
                area   = bw * bh
            except ValueError:
                continue
            all_ids.add(cls_id)
            if cls_id in TARGET_CLASS_IDS:
                counts[cls_id] += 1
                if area > max_area.get(cls_id, 0):
                    max_area[cls_id] = area
                    best_box[cls_id] = (cx, cy, bw, bh)
            # Also track Person for No-Safety-Vest logic
            if cls_id == 0:
                counts[0] += 1
                if area > max_area.get(0, 0):
                    max_area[0] = area
                    best_box[0] = (cx, cy, bw, bh)

    return counts, max_area, best_box, all_ids


def dominant_target_class(label_path):
    """
    Returns (class_name, best_bbox) or None.

    Class rules (SH17 dataset):
    - Hardhat       : Helmet (14) dominant AND vest present (fully compliant top+body)
    - No-Safety-Vest: Helmet (14) dominant AND vest absent (head ok, body missing)
                      OR Person (0) dominant + Helmet present + vest absent
    - Safety-Vest   : Safety-vest (12) dominant (vest is the most prominent PPE)
    - No-Hardhat    : Person (0) dominant, Head (1) visible, Helmet absent
    - No-PPE        : Person (0) dominant, neither Helmet nor Safety-vest present
    """
    counts, max_area, best_box, all_ids = parse_label_file(label_path)

    if not counts:
        return None

    best_id    = counts.most_common(1)[0][0]
    has_helmet = 14 in all_ids
    has_vest   = 12 in all_ids
    has_head   = 1  in all_ids

    # Always crop to person bbox for inference consistency — fall back to PPE item if absent
    person_box = best_box.get(0)

    # Helmet-dominant images: split by vest presence
    if best_id == 14 and max_area.get(14, 0) >= MIN_BBOX_AREA:
        crop = person_box if person_box else best_box[14]
        if has_vest:
            return 'Hardhat', crop          # helmet + vest = compliant
        else:
            return 'No-Safety-Vest', crop   # helmet but no vest

    # Safety-Vest: vest is dominant (helmet may or may not be present)
    if best_id == 12 and max_area.get(12, 0) >= MIN_BBOX_AREA:
        crop = person_box if person_box else best_box[12]
        return 'Safety-Vest', crop

    # Person-dominant images — classify by presence/absence of PPE annotations
    if best_id == 0 and max_area.get(0, 0) >= MIN_BBOX_AREA:
        if not has_helmet and not has_vest:
            return 'No-PPE', best_box[0]
        if not has_helmet and has_head:
            return 'No-Hardhat', best_box[0]
        if has_helmet and not has_vest:
            return 'No-Safety-Vest', best_box[0]

    return None


# ── Find image/label folders ───────────────────────────────────────────────────

def find_image_label_pairs():
    """
    Walk DOWNLOAD_DIR looking for images/ and labels/ sibling folders.
    Returns list of (img_path, label_path) pairs.
    """
    pairs = []
    for root, dirs, files in os.walk(DOWNLOAD_DIR):
        if os.path.basename(root) == 'images':
            label_root = os.path.join(os.path.dirname(root), 'labels')
            for fname in files:
                if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS:
                    continue
                img_path   = os.path.join(root, fname)
                label_path = os.path.join(label_root, os.path.splitext(fname)[0] + '.txt')
                pairs.append((img_path, label_path))
    return pairs


def collect_all_images():
    """
    Scan all image/label pairs, determine dominant class per image.
    Returns { class_name -> [(img_path, bbox), ...] }
    """
    all_classes = list(TARGET_CLASS_IDS.values()) + ['No-Safety-Vest']
    by_class = {name: [] for name in all_classes}

    pairs = find_image_label_pairs()
    print(f'\n  Scanning {len(pairs)} images...')

    for img_path, label_path in pairs:
        result = dominant_target_class(label_path)
        if result:
            cls_name, bbox = result
            by_class[cls_name].append((img_path, bbox))

    return by_class


# ── Bounding-box crop ──────────────────────────────────────────────────────────

def crop_and_save(src_path, bbox, dst_path):
    """Crop image to YOLO bbox + padding and save as JPEG."""
    try:
        img = Image.open(src_path).convert('RGB')
        iw, ih = img.size

        cx, cy, bw, bh = bbox
        x1 = (cx - bw / 2) * iw
        y1 = (cy - bh / 2) * ih
        x2 = (cx + bw / 2) * iw
        y2 = (cy + bh / 2) * ih

        pad_x = (x2 - x1) * CROP_PADDING
        pad_y = (y2 - y1) * CROP_PADDING
        x1 = max(0,  x1 - pad_x)
        y1 = max(0,  y1 - pad_y)
        x2 = min(iw, x2 + pad_x)
        y2 = min(ih, y2 + pad_y)

        cropped = img.crop((int(x1), int(y1), int(x2), int(y2)))
        cropped.save(dst_path, 'JPEG', quality=95)
    except Exception:
        shutil.copy2(src_path, dst_path)


# ── Sort & split ───────────────────────────────────────────────────────────────

def sort_and_split():
    random.seed(SEED)
    print('\nParsing YOLO labels and collecting images...')
    by_class = collect_all_images()

    print('\n  Available images per class before split:')
    for cls, imgs in by_class.items():
        print(f'    {cls:<20} {len(imgs)} images')

    summary = []
    needed  = TRAIN_PER_CLASS + TEST_PER_CLASS

    for cls_name, images in by_class.items():
        print(f'\n-- {cls_name} -------------------------')
        if not images:
            print('   [WARN] No images found. Skipping.')
            summary.append((cls_name, 0, 0, 'NOT FOUND'))
            continue

        random.shuffle(images)

        if len(images) < needed:
            print(f'   [WARN] Only {len(images)} available, need {needed}. Using 80/20 split.')
            n_test  = max(int(len(images) * 0.20), 1)
            n_train = len(images) - n_test
        else:
            n_train = TRAIN_PER_CLASS
            n_test  = TEST_PER_CLASS

        train_imgs = images[:n_train]
        test_imgs  = images[n_train:n_train + n_test]

        train_dst = os.path.join(DATASET_DIR, 'train', cls_name)
        test_dst  = os.path.join(DATASET_DIR, 'test',  cls_name)
        os.makedirs(train_dst, exist_ok=True)
        os.makedirs(test_dst,  exist_ok=True)

        for i, (src, bbox) in enumerate(train_imgs, 1):
            dst = os.path.join(train_dst, f'{cls_name}_{i:03d}.jpg')
            crop_and_save(src, bbox, dst)
        print(f'   Train: {n_train} cropped images -> {train_dst}')

        for i, (src, bbox) in enumerate(test_imgs, 1):
            dst = os.path.join(test_dst, f'{cls_name}_{i:03d}.jpg')
            crop_and_save(src, bbox, dst)
        print(f'   Test : {n_test} cropped images -> {test_dst}')

        summary.append((cls_name, n_train, n_test, 'OK'))

    return summary


# ── Summary & cleanup ──────────────────────────────────────────────────────────

def print_summary(summary):
    print('\n' + '=' * 57)
    print('  DATASET SORT COMPLETE - Final Image Counts')
    print('=' * 57)
    print(f'  {"Class":<20} {"Train":>6} {"Test":>6} {"Total":>7}  Status')
    print('  ' + '-' * 52)
    all_ok = True
    for cls_name, n_train, n_test, status in summary:
        flag = '' if status == 'OK' else '  <- PROBLEM'
        if status != 'OK':
            all_ok = False
        print(f'  {cls_name:<20} {n_train:>6} {n_test:>6} {n_train+n_test:>7}  {status}{flag}')
    gt = sum(r[1] for r in summary)
    ge = sum(r[2] for r in summary)
    print('  ' + '-' * 52)
    print(f'  {"TOTAL":<20} {gt:>6} {ge:>6} {gt+ge:>7}')
    print('=' * 57)
    if all_ok:
        print('\n  All classes sorted and cropped successfully.')
        print('  Next step: python src/train_scratch.py')
    else:
        print('\n  [WARN] Some classes had issues - check above.')


def cleanup_raw():
    if os.path.exists(DOWNLOAD_DIR):
        print(f'\nCleaning up: {DOWNLOAD_DIR}')
        shutil.rmtree(DOWNLOAD_DIR)
        print('Done.')


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    print('=' * 57)
    print('  SiteGuard AI - Dataset Downloader (SH17)')
    print('=' * 57)
    check_kaggle_credentials()
    download_dataset()
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    summary = sort_and_split()
    print_summary(summary)
    cleanup_raw()


if __name__ == '__main__':
    main()
