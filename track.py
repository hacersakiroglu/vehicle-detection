"""Run YOLOv8 detection with ByteTrack tracking on a video."""

import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 vehicle tracking")
    parser.add_argument("--weights", default="weights/best.pt")
    parser.add_argument("--source", required=True, help="Video path or 0 for webcam")
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    model.track(
        source=source,
        tracker="bytetrack.yaml",
        conf=args.conf,
        save=True,
        project="runs",
        name="track",
        exist_ok=True,
    )
    print("Done. Output saved in runs/track/")


if __name__ == "__main__":
    main()
