"""Show live hand detections from the trained YOLO model. Press Q to quit."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent
        / "runs/detect/hand_detection_fast-4/weights/best.pt",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--device", default=None, help="For example: mps or cpu")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(args.model))
    camera = cv2.VideoCapture(args.camera)
    window = "Hand detection - press Q to quit"
    try:
        if not camera.isOpened():
            raise RuntimeError(
                f"Could not open camera {args.camera}. Check camera permissions "
                "and whether another app is using it, or try --camera 1."
            )
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            result = model.predict(
                source=frame,
                imgsz=416,
                conf=args.conf,
                device=args.device,
                verbose=False,
            )[0]
            # plot() draws the predicted boxes, labels, and confidence scores.
            cv2.imshow(window, result.plot())
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
