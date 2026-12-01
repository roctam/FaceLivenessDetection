
import cv2
import os
import time
import argparse
from config import CAMERA_URL

parser = argparse.ArgumentParser()

parser.add_argument("--split", required=True,
                    choices=["train", "val", "test"])

parser.add_argument("--person", required=True)

parser.add_argument("--kind", required=True,
                    choices=["real", "print", "screen", "video"])

parser.add_argument("--count", type=int, default=50)

args = parser.parse_args()

label = "real" if args.kind == "real" else "fake"

folder = os.path.join("dataset", args.split, label)
os.makedirs(folder, exist_ok=True)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_MSMF)

if not cap.isOpened():
    raise RuntimeError("Camera unavailable")

count = 0
last_saved = 0
recording = False

while count < args.count:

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

        pad = int(max(w, h) * 0.15)

        crop = frame[
            max(0, y-pad):min(frame.shape[0], y+h+pad),
            max(0, x-pad):min(frame.shape[1], x+w+pad)
        ]

        if recording and time.time() - last_saved >= 0.7:

            filename = (
                f"{args.person}_{args.kind}_"
                f"{time.time_ns()}.jpg"
            )

            if cv2.imwrite(
                os.path.join(folder, filename), crop
            ):
                count += 1
                last_saved = time.time()

        cv2.rectangle(
            frame, (x, y), (x+w, y+h),
            (0, 255, 0), 2
        )

    status = "RECORDING" if recording else "Press S"

    cv2.putText(
        frame,
        f"{status} | {count}/{args.count}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.imshow("Dataset Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        recording = not recording

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print(f"Saved {count} images to {folder}")
