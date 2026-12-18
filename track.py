"""Run YOLOv8 detection with ByteTrack tracking on a video."""

import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 vehicle tracking")
    parser.add_argument("--weights", default="weights/best.pt", help="Path to trained weights")
    parser.add_argument("--source", required=True, help="Video path or 0 for webcam")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--show", action="store_true", help="Display results in a window")
    return parser.parse_args()


def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)

    # Count unique track IDs per class (a track that changes class may be counted twice)
    seen = {}
    for r in model.track(
        source=source,
        tracker="bytetrack.yaml",
        conf=args.conf,
        imgsz=args.imgsz,
        show=args.show,
        save=True,
        stream=True,
        project="runs",
        name="track",
        exist_ok=True,
    ):
        if r.boxes.id is None:
            continue
        for track_id, cls in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
            seen.setdefault(r.names[cls], set()).add(track_id)

    print("Done. Output saved in runs/track/")
    print("Unique vehicles per class:")
    for name, ids in sorted(seen.items()):
        print(f"  {name}: {len(ids)}")
    print("Total:", sum(len(v) for v in seen.values()))


if __name__ == "__main__":
    main()
