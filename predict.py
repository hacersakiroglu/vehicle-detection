"""Run a trained YOLOv8 vehicle detection model on an image, folder, video or webcam."""

import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 vehicle detection inference")
    parser.add_argument("--weights", default="weights/best.pt", help="Path to trained weights")
    parser.add_argument("--source", required=True, help="Image, folder, video path, or 0 for webcam")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--show", action="store_true", help="Display results in a window")
    return parser.parse_args()


def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    model = YOLO(args.weights)
    # stream=True processes one frame at a time, so long videos do not fill up memory
    count = 0
    for _ in model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        show=args.show,
        save=True,
        stream=True,
        project="runs",
        name="predict",
        exist_ok=True,
    ):
        count += 1
    print(f"Done. Processed {count} frame(s)/image(s). Outputs saved in runs/predict/")


if __name__ == "__main__":
    main()
