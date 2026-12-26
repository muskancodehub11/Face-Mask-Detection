# Real-Time Face Mask Detection

Finds faces in a photo or webcam feed and labels each as **Mask**, **No mask**
or **Incorrect** (worn incorrectly).

## How it works

Image or frame → YuNet face detector → face crop → MobileNetV2 → label and confidence

## Setup

Developed on Windows with Python 3.13. Run all commands from the project folder.

```powershell
py -3.13 -m pip install -r requirements.txt
```

These two files must be in `models/`:

- `face_detection_yunet_2023mar.onnx` (face detector, from OpenCV)
- `mobilenetv2_best.pth` (trained classifier)

## Run

Dashboard:

```powershell
py -3.13 -m streamlit run app\app.py --theme.base dark
```

Webcam window (press `q` to quit):

```powershell
py -3.13 src\webcam.py
```

## Data

| Dataset | Use | Licence |
|---|---|---|
| [Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) (andrewmvd) | Training, validation and testing | CC0 1.0 |
| [Face Mask Dataset](https://www.kaggle.com/datasets/shiekhburhan/face-mask-dataset) (shiekhburhan) | Extra training images only | CC0: Public Domain |

Five exact duplicate photos were skipped. The original data was split by photo
(about 70/15/15), so faces from one photo stay in one set. Extra images were
cropped with YuNet.

| Set | Mask | No mask | Incorrect |
|---|---|---|---|
| Training | 2,909 | 537 | 681 |
| Validation | 482 | 104 | 20 |
| Test | 365 | 75 | 18 |

## Training

Training ran in Google Colab (`notebooks/train_mobilenetv2.ipynb`) using
transfer learning, augmentation and class weights.

| Model | Validation macro-F1 | Size | CPU time per face (Colab) |
|---|---|---|---|
| MobileNetV2 (chosen) | 0.893 | 9.2 MB | 39.2 ms |
| ResNet18 | 0.917 | 44.8 MB | 56.7 ms |

ResNet18 scored slightly higher. MobileNetV2 was chosen because it is smaller
and faster.

## Test results (MobileNetV2)

Accuracy: **95.0%**. Macro-F1: **0.788**.

| Class | Precision | Recall | F1 | Faces |
|---|---|---|---|---|
| Mask | 0.986 | 0.967 | 0.976 | 365 |
| No mask | 0.852 | 1.000 | 0.920 | 75 |
| Incorrect | 0.583 | 0.389 | 0.467 | 18 |

![Confusion matrix](reports/figures/confusion_matrix.png)

## Limitations

- Only 7 of 18 incorrectly worn masks in the test set were detected.
- There are few real "incorrect" examples, and the test set for that class is small.
- Test results use the dataset's face boxes, so they do not include faces
  that YuNet misses.

## Future work

- Collect more real photos of incorrectly worn masks.
- Evaluate detection and classification together.
- Compare with a small YOLO model.
