"""Show live hand detections from the trained YOLO model. Press Q to quit."""

from pathlib import Path
import cv2
from ultralytics import YOLO
import tensorflow as tf


MODEL_PATH = (Path(__file__).resolve().parent / "runs/detect/hand_detection_fast/weights/best.pt")
CAMERA = 0
CONFIDENCE = 0.5
PADDING = 0.15
CLASS_NAMES = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # Training order; excludes J and Z.

CLASSIFICATION_MODEL_PATH = Path(__file__).resolve().parent / "baseline_cnn.keras"
CLASSIFICATION_MODEL = tf.keras.models.load_model(CLASSIFICATION_MODEL_PATH, compile=False)


def main():
    model = YOLO(str(MODEL_PATH))
    camera = cv2.VideoCapture(CAMERA)
    window = "Hand detection - press Q to quit"
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {CAMERA}. Check camera permissions.")
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            result = model.predict(source=frame, imgsz=416, conf=CONFIDENCE, verbose=False,)[0]
            display = frame.copy()
            height, width = frame.shape[:2]

            for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy():
                pad_x = (x2 - x1) * PADDING
                pad_y = (y2 - y1) * PADDING
                left = max(0, min(width, int(x1 - pad_x)))
                top = max(0, min(height, int(y1 - pad_y)))
                right = max(0, min(width, int(x2 + pad_x)))
                bottom = max(0, min(height, int(y2 + pad_y)))
                if right <= left or bottom <= top:
                    continue

                hand = frame[top:bottom, left:right]
                hand_rgb = cv2.cvtColor(hand, cv2.COLOR_BGR2RGB)
                hand_input = tf.image.resize(hand_rgb, (128, 128))
                # The classifier's Rescaling layer handles division by 255.
                batch = tf.expand_dims(hand_input, axis=0)
                probabilities = CLASSIFICATION_MODEL(batch, training=False).numpy()[0]
                class_id = int(probabilities.argmax())
                label = f"{CLASS_NAMES[class_id]} {probabilities[class_id]:.0%}"

                cv2.rectangle(display, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(
                    display, label, (left, max(25, top - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                )

            cv2.imshow(window, display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
