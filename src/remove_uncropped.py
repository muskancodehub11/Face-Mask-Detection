import filecmp
from pathlib import Path

SOURCE = Path("data/raw/extra/FMD_DATASET")
TRAIN = Path("data/processed/train")
PARENT = {"mask_weared_incorrect": "incorrect_mask", "with_mask": "with_mask"}

removed = 0
for label, parent in PARENT.items():
    for target in list((TRAIN / label).glob("extra_*")):
        _, sub, name = target.name.split("_", 2)
        if filecmp.cmp(target, SOURCE / parent / sub / name, shallow=False):
            target.unlink()
            removed += 1

print("Removed:", removed)
for folder in sorted(TRAIN.iterdir()):
    print(folder.name, len(list(folder.iterdir())))
