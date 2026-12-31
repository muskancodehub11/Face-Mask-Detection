import io
import os
import tempfile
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
YOLO_PATH = ROOT / "models" / "yolo" / "best.pt"
YOLO_NAME, BASE_NAME = "YOLO", "YuNet + MobileNetV2"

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


@st.cache_resource
def load_yolo(modified):
    from ultralytics import YOLO
    return YOLO(str(YOLO_PATH))


def detect_yolo(rgb, confidence, iou, image_size):
    """Return (box, class name, score) for every face YOLO finds."""
    model = load_yolo(YOLO_PATH.stat().st_mtime)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # agnostic_nms keeps one box per face, even when two classes overlap
    boxes = model.predict(bgr, conf=confidence, iou=iou, imgsz=image_size,
                          agnostic_nms=True, verbose=False)[0].boxes
    return [(box.astype(int), model.names[int(c)], float(p)) for box, c, p in
            zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(),
                boxes.conf.cpu().numpy())]


def detect_baseline(rgb, confidence):
    """Find faces with YuNet, then classify each one with MobileNetV2."""
    model, classes, detector = load_models()
    height, width = rgb.shape[:2]

    scale = min(1.0, 960 / max(height, width))
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
    detector.setScoreThreshold(confidence)
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)

    found = []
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
        found.append(((x1, y1, x2, y2), classes[index], float(score)))
    return found


def analyse(rgb):
    """Take an RGB array, return the marked image, face results and time in ms."""
    start = time.perf_counter()
    if engine == YOLO_NAME:
        found = detect_yolo(rgb, confidence, iou, image_size)
    else:
        found = detect_baseline(rgb, confidence)

    output = rgb.copy()
    width = rgb.shape[1]
    thick = max(2, width // 400)
    size = max(0.5, width / 1400)
    results = []
    for (x1, y1, x2, y2), key, score in found:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        text, color = STYLES[key]
        results.append((key, score))

        cv2.rectangle(output, (x1, y1), (x2, y2), color, thick)
        if show_labels:
            label = f"{len(results)}. {text} {score:.0%}"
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
        st.caption(f"{len(results)} face(s) checked in {ms:.0f} ms "
                   f"({1000 / max(ms, 1):.1f} FPS)")
        if not results:
            st.info("No face found. Face the camera in good light, "
                    "or lower the confidence.")
        for number, (key, score) in enumerate(results, 1):
            st.progress(score, text=f"Face {number}: {STYLES[key][0]}, {score:.0%}")


def run_webcam(view, summary):
    with view:
        running = st.toggle("Camera on")
        screen = st.empty()
    if not running:
        screen.info("Turn the camera on to start live detection.")
        return

    with screen, st.spinner("Loading model and opening camera..."):
        # load the model and run it once, so the first live frame is not delayed
        analyse(np.zeros((480, 640, 3), dtype=np.uint8))
        # DirectShow usually opens much faster than the default on Windows
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        camera = cv2.VideoCapture(0, backend)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                view.error("Could not read the camera. Close other apps using it.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            output, results, ms = analyse(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            screen.image(output)
            show_summary(summary, results, ms)
    finally:
        camera.release()


def run_video(view, summary):
    with view:
        video = st.file_uploader("Choose a video", type=["mp4", "avi", "mov"])
        screen = st.empty()
    if not video:
        return

    key = (video.file_id, engine, confidence, show_labels, iou, image_size)
    if view.button("Process video"):
        with tempfile.TemporaryDirectory() as folder:
            source_path = Path(folder) / ("input" + Path(video.name).suffix)
            source_path.write_bytes(video.getvalue())
            target_path = Path(folder) / "result.mp4"
            reader = cv2.VideoCapture(str(source_path))
            fps = reader.get(cv2.CAP_PROP_FPS) or 25
            writer = None
            try:
                while True:
                    ok, frame = reader.read()
                    if not ok:
                        break
                    output, results, ms = analyse(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(target_path), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps, (frame.shape[1], frame.shape[0]))
                    writer.write(cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
                    screen.image(output)
                    show_summary(summary, results, ms)
            finally:
                # release both files before the temporary folder is deleted
                reader.release()
                if writer is not None:
                    writer.release()
            if writer is None:
                view.error("Could not read this video. Try an MP4 file.")
            else:
                st.session_state.video = (key, target_path.read_bytes())

    saved = st.session_state.get("video")
    if saved and saved[0] == key:
        view.download_button("Download result video", saved[1],
                             "mask_result.mp4", "video/mp4")


def run_photo(view, summary):
    with view:
        if mode == "Upload photo":
            source = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
        else:
            source = st.camera_input("Take a photo")
    if not source:
        return

    try:
        image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except OSError:
        st.error("This file is not a readable image.")
        return
    if mode == "Snapshot" and mirror:
        image = ImageOps.mirror(image)

    output, results, ms = analyse(np.array(image))
    buffer = io.BytesIO()
    Image.fromarray(output).save(buffer, format="PNG")
    with view:
        st.image(output)
        st.download_button("Download result", buffer.getvalue(),
                           "mask_result.png", "image/png")
    show_summary(summary, results, ms)


st.title("Face Mask Monitor")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Input", ["Upload photo", "Upload video", "Snapshot", "Live webcam"])
    engine = st.radio("Model", [YOLO_NAME, BASE_NAME])
    iou, image_size = None, None
    if engine == YOLO_NAME:
        confidence = st.slider("Detection confidence", 0.1, 0.9, 0.35, 0.05)
        iou = st.slider("IoU threshold (overlap removal)", 0.2, 0.9, 0.5, 0.05)
        image_size = st.select_slider("Image size (smaller is faster)",
                                      options=[320, 416, 512, 640], value=640)
    else:
        confidence = st.slider("Face detection confidence", 0.3, 0.9, 0.6, 0.05)
    mirror = st.checkbox("Mirror camera", value=True)
    show_labels = st.checkbox("Show labels", value=True)
    if engine == BASE_NAME:
        st.caption("Incorrectly worn masks are often missed. "
                   "Test recall for that class was 39%.")

if engine == YOLO_NAME and not YOLO_PATH.is_file():
    st.error("YOLO weights not found. Put best.pt in models/yolo/, "
             "or choose the other model in the sidebar.")
    st.stop()

view, panel = st.columns([2, 1])
summary = panel.empty()

if mode == "Live webcam":
    run_webcam(view, summary)
elif mode == "Upload video":
    run_video(view, summary)
else:
    run_photo(view, summary)
