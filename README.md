# Real-Time Face Mask Detection

Computer vision system that detects faces in images, videos, snapshots, and live webcam feeds and classifies each face into three categories: **Mask**, **No mask**, or **Incorrect** (improperly worn).

Implements and compares **two complete detection/classification pipelines** in a single Streamlit dashboard (`app/app_yolo.py`), with all three trained/pretrained model assets included in `models/`.

---

## Features

- Dual-model switching directly in the Streamlit UI: **YOLO11n** and **YuNet + MobileNetV2**
- Supports **image upload**, **video upload**, **camera snapshot**, and **live webcam** (`src/webcam.py`)
- Interactive controls for detection confidence, IoU threshold, and image size
- Displays total face count, per-face confidence scores, and inference latency
- Downloadable annotated output image
- Complete data preparation, YOLO conversion, training, and evaluation scripts

---

## Technologies

- **Deep Learning & Detection:** PyTorch, torchvision (`MobileNetV2`), Ultralytics (`YOLO11n`), OpenCV DNN (`YuNet` ONNX)
- **Computer Vision & Imaging:** OpenCV (`opencv-python`), Pillow, NumPy
- **Web Interface:** Streamlit
- **Utilities & Training:** PyYAML, Google Colab T4 GPU (`notebooks/train_mobilenetv2.ipynb`)

---

## Architecture

| Pipeline | Flow | Included Model Asset(s) |
| --- | --- | --- |
| **YOLO11n (single-stage)** | Image/Frame → `YOLO11n` (`agnostic_nms=True`) → boxes + classes + confidences | `models/yolo/best.pt` (5.24 MB) |
| **YuNet + MobileNetV2 (two-stage)** | Image/Frame → `YuNet` face detector → face crop (224×224) → `MobileNetV2` classifier → class + confidence | `models/face_detection_yunet_2023mar.onnx` (227 KB) + `models/mobilenetv2_best.pth` (8.73 MB) |

---

## Folder Structure

```text
Face-Mask-Detection/
├── app/
│   ├── app.py                              # Original Streamlit UI (YuNet + MobileNetV2)
│   └── app_yolo.py                         # Main Streamlit UI (YOLO11n + YuNet + MobileNetV2)
├── models/
│   ├── mobilenetv2_best.pth                # Trained MobileNetV2 classifier checkpoint (8.73 MB)
│   ├── face_detection_yunet_2023mar.onnx   # OpenCV YuNet face detector (227 KB)
│   └── yolo/
│       └── best.pt                         # Trained YOLO11n detector weights (5.24 MB)
├── notebooks/
│   └── train_mobilenetv2.ipynb             # MobileNetV2 training & ResNet18 comparison notebook
├── reports/
│   └── figures/
│       ├── dashboard_output.png            # Verified Streamlit output on crowd photo
│       └── confusion_matrix.png            # MobileNetV2 test-set confusion matrix
├── src/
│   ├── add_extra.py                        # Adds extra dataset images
│   ├── check_images.py                     # Validates dataset image integrity
│   ├── count_classes.py                    # Prints per-class sample counts
│   ├── crop_extra.py                       # Crops faces from extra images using YuNet
│   ├── prepare_data.py                     # Builds photo-level train/val/test splits
│   ├── prepare_yolo.py                     # Converts annotations to YOLO format
│   ├── remove_uncropped.py                 # Cleans up uncropped extra images
│   ├── train.py                            # Fine-tunes YOLO11n
│   └── webcam.py                           # Local OpenCV webcam inference script
├── requirements.txt
└── .gitignore
```

---

## Installation

Developed on Windows with **Python 3.13**. Run commands from the repository root:

```bash
git clone https://github.com/muskancodehub11/Face-Mask-Detection.git
cd Face-Mask-Detection

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

> `ultralytics` and `pyyaml` are included in `requirements.txt` because `app/app_yolo.py`, `src/train.py`, and `src/prepare_yolo.py` import them directly. All three model files are already tracked in `models/`.

---

## Execution Commands

```bash
# Main Streamlit dashboard (YOLO11n + YuNet + MobileNetV2)
streamlit run app/app_yolo.py --theme.base dark

# Original Streamlit dashboard (YuNet + MobileNetV2 only)
streamlit run app/app.py --theme.base dark

# Local OpenCV webcam demo (press 'q' to quit)
python src/webcam.py

# Fine-tune YOLO11n (Colab / GPU environment)
python src/train.py --data /content/yolo
```

---

## Workflow

1. Combine the primary **andrewmvd Face Mask Detection** dataset (CC0 1.0) with extra training images from **shiekhburhan Face Mask Dataset** (CC0).
2. Skip exact duplicate images (5 skipped) and split the primary dataset **by photo** (~70 / 15 / 15) so faces from the same photo never leak across splits.
3. Crop extra training faces with **YuNet** for MobileNetV2 classifier training.
4. Train **MobileNetV2** (transfer learning, augmentation, class weights) in `notebooks/train_mobilenetv2.ipynb` and benchmark against ResNet18.
5. Fine-tune **YOLO11n** (`src/train.py`, Colab T4, up to 100 epochs, early-stopping patience 20, `imgsz=640`, `batch=16`, `seed=42`).
6. Serve both pipelines interactively in `app/app_yolo.py` with downloadable annotated outputs.

---

## Actual Results

### Dataset Split (MobileNetV2 Classifier)

| Split | Mask | No mask | Incorrect |
| --- | ---: | ---: | ---: |
| **Training** | 2,909 | 537 | 681 |
| **Validation** | 482 | 104 | 20 |
| **Test** | 365 | 75 | 18 |

### Backbone Selection (Validation, Google Colab)

| Model | Val Macro-F1 | Model Size | CPU Time / Face |
| --- | ---: | ---: | ---: |
| **MobileNetV2 (selected)** | `0.893` | `9.2 MB` | `39.2 ms` |
| ResNet18 | `0.917` | `44.8 MB` | `56.7 ms` |

MobileNetV2 was selected over ResNet18 because it is **~4.9× smaller** and faster on CPU while remaining competitive on macro-F1.

### MobileNetV2 Test-Set Evaluation

- **Accuracy:** `95.0%`
- **Macro-F1:** `0.788`

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| **Mask** | `0.986` | `0.967` | `0.976` | 365 |
| **No mask** | `0.852` | `1.000` | `0.920` | 75 |
| **Incorrect** | `0.583` | `0.389` | `0.467` | 18 |

![MobileNetV2 Confusion Matrix](reports/figures/confusion_matrix.png)

### Verified Dashboard Output (YOLO11n)

Crowd photo inference showing **22 detected faces** (20 Mask, 1 No mask, 1 Incorrect):

![YOLO Dashboard Output](reports/figures/dashboard_output.png)

> Note: Quantitative YOLO11n test-set metrics (precision, recall, mAP50, mAP50-95) are not yet committed to this repository and are intentionally left unreported rather than estimated.

---

## Limitations

- The **Incorrect** class is severely underrepresented in validation (20) and test (18) sets; MobileNetV2 detected only **7 of 18** incorrectly worn masks on the test split.
- MobileNetV2 test metrics use ground-truth dataset face boxes, so they do not account for faces missed by YuNet during end-to-end inference.
- Small or distant faces in crowded scenes may receive lower detection confidence.
- YOLO11n formal test-split mAP metrics have not yet been logged into `reports/`.

---

## Future Improvements

- Collect and label more real-world examples of **incorrectly worn masks** to boost minority-class recall.
- Record and commit formal **YOLO11n** test metrics (precision, recall, mAP50, mAP50-95) and compare both pipelines end to end on identical test photos.
- Add automated unit/smoke tests for model loading and inference shapes.
- Export optimized ONNX/INT8 quantized variants for faster edge CPU inference.

---

## Author

**Muskan Pal** — [@muskancodehub11](https://github.com/muskancodehub11)
