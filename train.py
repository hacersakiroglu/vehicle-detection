"""Train a YOLOv8 object detection model on a Roboflow-exported dataset."""

import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 vehicle detector")
    parser.add_argument("--data", default="data.yaml", help="Path to dataset yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model (yolov8n/s/m...)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu for CPU")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs",
        name="train",
    )
    metrics = model.val()
    print("mAP@0.5:", metrics.box.map50)
    print("mAP@0.5:0.95:", metrics.box.map)


if __name__ == "__main__":
    main()
