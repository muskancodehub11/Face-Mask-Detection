import cv2
import torch
from PIL import Image
from torchvision import models, transforms as T

ckpt = torch.load("models/mobilenetv2_best.pth", map_location="cpu")
model = models.mobilenet_v2()
model.classifier[1] = torch.nn.Linear(model.last_channel, 3)
model.load_state_dict(ckpt["model"])
model.eval()

prepare = T.Compose([T.Resize((224, 224)), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
styles = {"with_mask": ("Mask", (0, 200, 0)),
          "without_mask": ("No mask", (0, 0, 255)),
          "mask_weared_incorrect": ("Incorrect", (0, 165, 255))}

detector = cv2.FaceDetectorYN.create(
    "models/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
camera = cv2.VideoCapture(0)

while True:
    ok, frame = camera.read()
    if not ok:
        print("Could not read from the camera")
        break

    detector.setInputSize((frame.shape[1], frame.shape[0]))
    _, faces = detector.detect(frame)

    for face in (faces if faces is not None else []):
        x, y, w, h = face[:4].astype(int)
        x1, y1 = max(x, 0), max(y, 0)
        crop = frame[y1:y + h, x1:x + w]
        if crop.size == 0:
            continue
        rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            probs = model(prepare(rgb).unsqueeze(0)).softmax(1)[0]
        score, index = probs.max(0)
        text, color = styles[ckpt["classes"][index]]
        cv2.rectangle(frame, (x1, y1), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{text} {score:.0%}", (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Face Mask Detection (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
