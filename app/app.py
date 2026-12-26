import io
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "mobilenetv2_best.pth"
DETECTOR_PATH = ROOT / "models" / "face_detection_yunet_2023mar.onnx"

# class name: (label shown, RGB colour)
STYLES = {
    "with_mask": ("Mask", (22, 163, 74)),
    "mask_weared_incorrect": ("Incorrect", (217, 119, 6)),
    "without_mask": ("No mask", (220, 38, 38)),
}
PREPARE = T.Compose([
    T.Resize((224, 224)), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.set_page_config(page_title="Face Mask Monitor", page_icon="😷", layout="wide")


@st.cache_resource
def load_models():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = models.mobilenet_v2()
    model.classifier[1] = torch.nn.Linear(model.last_channel, 3)
    model.load_state_dict(ckpt["model"])
    model.eval()
    detector = cv2.FaceDetectorYN.create(str(DETECTOR_PATH), "", (320, 320), 0.6)
    return model, ckpt["classes"], detector


def analyse(rgb, confidence, show_labels):
    """Take an RGB array, return the marked image, face results and time in ms."""
    start = time.perf_counter()
    model, classes, detector = load_models()
    output = rgb.copy()
    height, width = rgb.shape[:2]

    scale = min(1.0, 960 / max(height, width))
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
    detector.setScoreThreshold(confidence)
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)

    results = []
    thick = max(2, width // 400)
    for face in (faces if faces is not None else []):
        x, y, w, h = (face[:4] / scale).astype(int)
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, width), min(y + h, height)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = Image.fromarray(rgb[y1:y2, x1:x2])
        with torch.no_grad():
            probs = model(PREPARE(crop).unsqueeze(0)).softmax(1)[0]
        score, index = probs.max(0)
        key = classes[index]
        text, color = STYLES[key]
        results.append((key, float(score)))

        cv2.rectangle(output, (x1, y1), (x2, y2), color, thick)
        if show_labels:
            label = f"{len(results)}. {text} {score:.0%}"
            size = max(0.5, width / 1400)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, 2)
            top = max(y1 - th - 10, 0)
            cv2.rectangle(output, (x1, top), (x1 + tw + 8, top + th + 10), color, -1)
            cv2.putText(output, label, (x1 + 4, top + th + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2)

    return output, results, (time.perf_counter() - start) * 1000


def show_summary(box, results, ms):
    with box.container():
        columns = st.columns(3)
        for column, (key, (text, _)) in zip(columns, STYLES.items()):
            column.metric(text, sum(k == key for k, _ in results))
        st.caption(f"{len(results)} face(s) checked in {ms:.0f} ms")
        if not results:
            st.info("No face found. Face the camera in good light, or lower the slider.")
        for number, (key, score) in enumerate(results, 1):
            text = STYLES[key][0]
            st.progress(score, text=f"Face {number}: {text}, {score:.0%}")


st.title("Face Mask Monitor")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Input", ["Upload photo", "Snapshot", "Live webcam"])
    confidence = st.slider("Face detection confidence", 0.3, 0.9, 0.6, 0.05)
    mirror = st.checkbox("Mirror camera", value=True)
    show_labels = st.checkbox("Show labels", value=True)
    st.caption("Incorrectly worn masks are often missed. "
               "Test recall for that class was 39%.")

view, panel = st.columns([2, 1])
summary = panel.empty()

if mode == "Live webcam":
    with view:
        running = st.toggle("Camera on")
        screen = st.empty()
    if running:
        camera = cv2.VideoCapture(0)
        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    view.error("Could not read the camera. Close other apps using it.")
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                output, results, ms = analyse(rgb, confidence, show_labels)
                screen.image(output)
                show_summary(summary, results, ms)
        finally:
            camera.release()
    else:
        screen.info("Turn the camera on to start live detection.")
else:
    with view:
        if mode == "Upload photo":
            source = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
        else:
            source = st.camera_input("Take a photo")
    if source:
        image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
        if mode == "Snapshot" and mirror:
            image = ImageOps.mirror(image)
        output, results, ms = analyse(np.array(image), confidence, show_labels)
        buffer = io.BytesIO()
        Image.fromarray(output).save(buffer, format="PNG")
        with view:
            st.image(output)
            st.download_button("Download result", buffer.getvalue(),
                               "mask_result.png", "image/png")
        show_summary(summary, results, ms)
