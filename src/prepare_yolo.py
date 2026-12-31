"""Build a YOLO dataset from the existing data. Run from the project root:
    python src/yolo/prepare_yolo.py
Reads data/raw and data/processed, writes only data/yolo and yolo_dataset.zip.
"""
import hashlib
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image

RAW = Path("data/raw/kaggle")
EXTRA = Path("data/raw/extra/FMD_DATASET")
CROPS = Path("data/processed/train")
OUT = Path("data/yolo")
YUNET = "models/face_detection_yunet_2023mar.onnx"
CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]  # IDs 0, 1, 2
PARENT = {"mask_weared_incorrect": "incorrect_mask", "with_mask": "with_mask"}
counts = Counter()


def yolo_line(label, box, width, height):
    x1, y1 = max(box[0], 0), max(box[1], 0)
    x2, y2 = min(box[2], width), min(box[3], height)
    if x2 <= x1 or y2 <= y1:
        return None
    return (f"{CLASSES.index(label)} {(x1 + x2) / 2 / width:.6f} "
            f"{(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} "
            f"{(y2 - y1) / height:.6f}")


def write_labels(split, stem, items, width, height):
    lines = []
    for label, box in items:
        line = yolo_line(label, box, width, height)
        if line:
            lines.append(line)
            counts[(split, label)] += 1
        else:
            print("Skipped invalid box in", stem)
    (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")


def add_kaggle():
    # Same order, seed and ratios as prepare_data.py, so the splits match the baseline
    seen = set()
    groups = {"mask_weared_incorrect": [], "without_mask": [], "with_mask": []}
    for image_path in sorted((RAW / "images").iterdir()):
        fingerprint = hashlib.md5(image_path.read_bytes()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        xml = ET.parse(RAW / "annotations" / f"{image_path.stem}.xml")
        items = [(o.find("name").text,
                  [int(o.find("bndbox").find(k).text)
                   for k in ("xmin", "ymin", "xmax", "ymax")])
                 for o in xml.getroot().findall("object")]
        for name in groups:
            if any(label == name for label, _ in items):
                groups[name].append((image_path, items))
                break

    random.seed(42)
    for group in groups.values():
        random.shuffle(group)
        train_end, val_end = int(len(group) * 0.70), int(len(group) * 0.85)
        for i, (image_path, items) in enumerate(group):
            split = "train" if i < train_end else "val" if i < val_end else "test"
            shutil.copy(image_path, OUT / "images" / split / image_path.name)
            with Image.open(image_path) as image:
                width, height = image.size
            write_labels(split, image_path.stem, items, width, height)


def add_extra():
    # The same extra photos the baseline trained on; YuNet supplies the box. Train only.
    targets = [(label, t) for label in PARENT for t in sorted((CROPS / label).glob("extra_*"))]
    if not targets:
        print("WARNING: no extra_* files in data/processed/train, so no extra images added")
        return
    detector = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.6)
    for label, target in targets:
        _, sub, name = target.name.split("_", 2)
        image = cv2.imread(str(EXTRA / PARENT[label] / sub / name))
        if image is None:
            print("Missing original:", target.name)
            continue
        scale = 320 / max(image.shape[:2])
        small = cv2.resize(image, None, fx=scale, fy=scale)
        detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = detector.detect(small)
        if faces is None:
            continue
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4] / scale
        stem = target.stem
        cv2.imwrite(str(OUT / "images/train" / f"{stem}.jpg"), image)
        write_labels("train", stem, [(label, (x, y, x + w, y + h))],
                     image.shape[1], image.shape[0])


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. Rename or delete it first.")
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
    add_kaggle()
    add_extra()
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (OUT / "data.yaml").write_text(
        f"path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    for split in ("train", "val", "test"):
        print(split, {n: counts[(split, n)] for n in CLASSES})
    print("Created", shutil.make_archive("yolo_dataset", "zip", OUT))
