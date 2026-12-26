from pathlib import Path
import cv2

SOURCE = Path("data/raw/extra/FMD_DATASET")
TRAIN = Path("data/processed/train")
PARENT = {"mask_weared_incorrect": "incorrect_mask", "with_mask": "with_mask"}

detector = cv2.FaceDetectorYN.create(
    "models/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
cropped = 0
missed = 0

for label, parent in PARENT.items():
    for target in (TRAIN / label).glob("extra_*"):
        _, sub, name = target.name.split("_", 2)
        image = cv2.imread(str(SOURCE / parent / sub / name))
        scale = 320 / max(image.shape[:2])
        small = cv2.resize(image, None, fx=scale, fy=scale)
        detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = detector.detect(small)

        if faces is None:
            missed += 1
            continue

        face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = (face[:4] / scale).astype(int)
        crop = image[max(y, 0):y + h, max(x, 0):x + w]
        cv2.imwrite(str(target), crop)
        cropped += 1

print("Cropped:", cropped)
print("No face found:", missed)
