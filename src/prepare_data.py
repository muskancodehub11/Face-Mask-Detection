import hashlib
import random
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image

RAW = Path("data/raw/kaggle")
OUT = Path("data/processed")

seen = set()
groups = {"mask_weared_incorrect": [], "without_mask": [], "with_mask": []}

for image_path in sorted((RAW / "images").iterdir()):
    fingerprint = hashlib.md5(image_path.read_bytes()).hexdigest()
    if fingerprint in seen:
        continue
    seen.add(fingerprint)

    xml_path = RAW / "annotations" / (image_path.stem + ".xml")
    objects = ET.parse(xml_path).getroot().findall("object")
    labels = [obj.find("name").text for obj in objects]

    for name in groups:
        if name in labels:
            groups[name].append((image_path, objects))
            break

random.seed(42)
counts = Counter()

for items in groups.values():
    random.shuffle(items)
    train_end = int(len(items) * 0.70)
    val_end = int(len(items) * 0.85)

    for i, (image_path, objects) in enumerate(items):
        if i < train_end:
            split = "train"
        elif i < val_end:
            split = "val"
        else:
            split = "test"

        image = Image.open(image_path).convert("RGB")
        for n, obj in enumerate(objects):
            label = obj.find("name").text
            box = obj.find("bndbox")
            corners = [int(box.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]

            folder = OUT / split / label
            folder.mkdir(parents=True, exist_ok=True)
            image.crop(corners).save(folder / f"{image_path.stem}_{n}.png")
            counts[(split, label)] += 1

for key in sorted(counts):
    print(key, counts[key])
