import hashlib
from pathlib import Path
from PIL import Image

files = sorted(Path("data/raw/kaggle/images").iterdir())
seen = {}
corrupted = 0
duplicates = 0

for path in files:
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception:
        print("Corrupted:", path.name)
        corrupted += 1
        continue

    fingerprint = hashlib.md5(path.read_bytes()).hexdigest()
    if fingerprint in seen:
        print("Duplicate:", path.name, "=", seen[fingerprint])
        duplicates += 1
    else:
        seen[fingerprint] = path.name

print("Checked:", len(files))
print("Corrupted:", corrupted)
print("Duplicates:", duplicates)
