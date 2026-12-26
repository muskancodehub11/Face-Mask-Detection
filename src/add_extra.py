import random
import shutil
from pathlib import Path

SOURCE = Path("data/raw/extra/FMD_DATASET")
TRAIN = Path("data/processed/train")

plan = [
    ("incorrect_mask/mc", "mask_weared_incorrect", 300),
    ("incorrect_mask/mmc", "mask_weared_incorrect", 300),
    ("with_mask/simple", "with_mask", 300),
    ("with_mask/complex", "with_mask", 300),
]

random.seed(42)

for folder, label, amount in plan:
    source = SOURCE / folder
    files = sorted(p for p in source.iterdir() if p.is_file())
    for path in random.sample(files, amount):
        shutil.copy(path, TRAIN / label / f"extra_{source.name}_{path.name}")

for class_folder in sorted(TRAIN.iterdir()):
    print(class_folder.name, len(list(class_folder.iterdir())))
