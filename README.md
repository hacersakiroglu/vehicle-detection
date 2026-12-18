# YOLOv8-Based Vehicle Detection

A multi-class vehicle detection project built with a custom-trained YOLOv8 model. The dataset was collected and manually annotated with Roboflow, models were trained on a GPU (Google Colab, Tesla T4) with Ultralytics, and the results were evaluated on a held-out test set and on recorded video footage.

## Overview

- **Task:** Object detection (+ ByteTrack object tracking on video)
- **Classes (5):** Ambulance, Bus, Car, Motorcycle, Truck
- **Models compared:** YOLOv8n and YOLOv8s (50 epochs, 640 px)
- **Dataset:** 627 manually annotated images, split into 439 train / 125 validation / 63 test
- **Training hardware:** Tesla T4 GPU (~5-6 minutes per model)

## Results (test set: 63 images, 129 instances)

| Model   | Params | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Video speed* |
|---------|--------|---------|--------------|-----------|--------|--------------|
| YOLOv8n | 3.0 M  | 77.9%   | 55.6%        | 80.6%     | 70.2%  | ~34 FPS      |
| YOLOv8s | 11.1 M | 81.3%   | 58.9%        | 88.6%     | 73.6%  | ~34 FPS      |

\*Measured on a T4 GPU over a 550-frame video (preprocess + inference + postprocess).

Note: both models were evaluated on the same test split with Ultralytics 8.4.14 (CPU, Apple M4). Video speed was measured separately on the Colab T4 GPU.

### Per-class results, YOLOv8s (test set)

| Class      | Precision | Recall | mAP@0.5 |
|------------|-----------|--------|---------|
| Ambulance  | 0.870     | 1.000  | 0.995   |
| Bus        | 0.838     | 0.737  | 0.794   |
| Car        | 0.823     | 0.613  | 0.703   |
| Motorcycle | 1.000     | 0.532  | 0.684   |
| Truck      | 0.901     | 0.800  | 0.888   |

### Observations

- Ambulance is detected almost perfectly, but it has only 9 test instances, so that number is optimistic.
- **Car** and **Motorcycle** have the lowest recall. Cars are the most frequent class and appear in many sizes, angles and occlusions; motorcycles are small and have few examples.
- The test set is small (63 images), so the metrics have high variance. More data, especially for Car/Motorcycle/Truck, is the clearest next step.
- Validation scores were lower than test scores (YOLOv8s: 62.5% mAP@0.5 on validation), which shows how much the numbers depend on which images land in each split.

### Figures

![Example detection](images/example-detections.png)

![Training curves (validation set)](results/results.png)
*Curves show per-epoch validation metrics; the tables above report the held-out test set.*

![Confusion matrix, YOLOv8s (test set)](results/confusion_matrix.png)

## Project Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── train.py          # Training script (Ultralytics)
├── predict.py        # Inference on image / video / webcam
├── track.py          # Detection + ByteTrack tracking on video
├── notebooks/        # Colab notebooks (training and evaluation)
├── images/           # Example detection output
├── weights/
│   └── best.pt       # Trained weights
└── results/          # Curves, confusion matrix, sample outputs
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# Detection on a video, image, folder, or webcam (0)
python predict.py --weights weights/best.pt --source path/to/video.mp4

# Detection + tracking
python track.py --weights weights/best.pt --source path/to/video.mp4
```

Outputs are saved under `runs/`.

### Training

The dataset is hosted on Roboflow. Export it in **YOLOv8 format** (your own API key, never commit it) and put `data.yaml` in the project root:

```bash
python train.py --data data.yaml --model yolov8s.pt --epochs 50 --imgsz 640
```

## What I Learned

- Collecting frames and annotating a multi-class dataset with Roboflow
- Training and comparing YOLOv8 model sizes on GPU
- Reading precision / recall / mAP, per-class metrics, and spotting overfitting vs. underfitting
- Running Python-based inference and tracking with Ultralytics on real video

## Tech Stack

Python, YOLOv8 (Ultralytics), OpenCV, NumPy, Roboflow, Google Colab, Git

## Author

**Hacer Şakiroğlu** - [GitHub](https://github.com/hacersakiroglu)
