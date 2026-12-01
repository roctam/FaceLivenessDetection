
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from collections import deque
from config import CAMERA_URL

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    "best_model.pth", map_location=device
)

model = models.mobilenet_v3_small(weights=None)

model.classifier[-1] = nn.Linear(
    model.classifier[-1].in_features, 2
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_MSMF)

if not cap.isOpened():
    raise RuntimeError("Camera unavailable")

threshold = 0.5
history = deque(maxlen=5)
previous_box = None

real_index = checkpoint["class_to_idx"]["real"]

print("LIVE FACE LIVENESS DETECTION STARTED")
print("Press Q to exit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(
        gray, 1.1, 5, minSize=(80, 80)
    )

    if len(faces):

        x, y, w, h = max(
            faces, key=lambda f: f[2] * f[3]
        )

        if previous_box is not None:
            px, py, pw, ph = previous_box
            if abs(x-px) + abs(y-py) > w * 0.5:
                history.clear()

        previous_box = (x, y, w, h)

        pad = int(max(w, h) * 0.15)

        crop = frame[
            max(0, y-pad):min(frame.shape[0], y+h+pad),
            max(0, x-pad):min(frame.shape[1], x+w+pad)
        ]

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        image = transform(
            Image.fromarray(rgb)
        ).unsqueeze(0).to(device)

        with torch.no_grad():

            output = model(image)

            probability = torch.softmax(
                output, dim=1
            )[0, real_index].item()

        history.append(probability)

        score = sum(history) / len(history)

        if score >= threshold:
            label = "REAL"
            color = (0, 255, 0)
            confidence = score
        else:
            label = "FAKE"
            color = (0, 0, 255)
            confidence = 1 - score

        cv2.rectangle(
            frame, (x, y), (x+w, y+h),
            color, 3
        )

        cv2.putText(
            frame,
            f"{label} {confidence*100:.1f}%",
            (x, max(30, y-15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, color, 2
        )

    else:

        history.clear()
        previous_box = None

        cv2.putText(
            frame, "NO FACE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )

    cv2.imshow("Face Liveness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
