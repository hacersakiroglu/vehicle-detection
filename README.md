# Vehicle Detection

Object detection models that find vehicles in photos, trained and evaluated on Roboflow. This is a learning project in computer vision: building a dataset, training, and reading the evaluation results honestly.

## Experiments

| Dataset | Images | Classes | Model | mAP@50 (test set) |
|---|---|---|---|---|
| car.detection | 316 | Car, Bus, Ambulance, Truck | Roboflow 3.0 Object Detection (Fast) | 81.9% |
| vehicle-multiclass | 627 | Ambulance, Bus, Car, Motorcycle, Truck | Roboflow 3.0 Object Detection (Fast) | 59.5% |
| vehicle-multiclass | 627 | Ambulance, Bus, Car, Motorcycle, Truck | Roboflow 3.0 Object Detection (Accurate) | 59.2% |

The two datasets are different (316 and 627 images, different class sets), so the scores are not directly comparable. In both, some classes have very few examples.

## Data

Images were collected from publicly available web sources. I annotated all bounding boxes myself in Roboflow. The dataset is not redistributed in this repository.

## Results

Metrics for `vehicle-multiclass 2` (5 classes, Accurate model) on the test set:

![Metrics](images/metrics.png)

Precision is high (89.6%) but recall is lower (52.4%): when the model detects a vehicle it is usually right, but it misses about half of the vehicles. The class imbalance below is a likely reason.

![Performance by class](images/performance-by-class.png)

Example detection on a photo I took:

![Example detection](images/example-detections.png)

## Limitations

- **Class imbalance.** Car has far more test examples than Ambulance, Bus, Motorcycle or Truck, so scores for the rare classes are less reliable and the overall mAP is pulled down by them.
- **Small dataset.** A few hundred images per dataset, collected from the web, so the models may not transfer to other cameras or conditions.
- **Occlusion.** Partly hidden vehicles can be missed, for example the truck behind the car in the example above.

## Next steps

- Add more images for the rare classes.
- Compare against a YOLO model trained on the same data.
- Run the model on video.

## Tools

Roboflow (annotation, training, evaluation).
