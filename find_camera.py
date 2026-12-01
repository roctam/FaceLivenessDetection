import cv2

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_MSMF)

    if cap.isOpened():
        ret, frame = cap.read()

        if ret:
            print(f"Camera {i} available")

            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                cv2.imshow(f"Camera {i}", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    cv2.destroyAllWindows()