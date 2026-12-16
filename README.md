
# Hybrid Shape, Colour and Centre Detection

A real-time computer vision system that combines YOLOv8
and OpenCV to detect geometric shapes, identify their
dominant colours, and calculate their centre coordinates
using a live webcam feed.

The project is being developed as a computer vision
module for smart glasses, with the objective of recognising
the visible geometric shapes of everyday objects.

## Features

- Real-time object detection using a custom-trained YOLOv8 model.
- Foreground segmentation using the GrabCut algorithm.
- Geometric shape classification using contour analysis.
- Recognition of squares, rectangles, circles, triangles,
  ellipses and other trained shape categories.
- Improved classification of rectangular objects using
  geometric properties.
- Dominant colour detection using HSV colour space.
- Contour-based centroid calculation using image moments.
- Real-time bounding boxes, contours and object labels.
- YOLO-based fallback when contour extraction fails.
- Support for multiple object detections.

## Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- Roboflow

## Methodology

The system combines deep learning with traditional
computer vision techniques.

1. Capture real-time frames from the webcam.
2. Detect objects using the custom-trained YOLOv8 model.
3. Extract the Region of Interest (ROI) from each detection.
4. Apply GrabCut to separate foreground from background.
5. Extract the object's contour.
6. Analyse geometric properties such as:
   - Number of vertices
   - Aspect ratio
   - Circularity
   - Rotated bounding rectangle
   - Contour extent
   - Ellipse fitting
7. Refine square and rectangle predictions using OpenCV.
8. Identify the dominant colour using HSV thresholding.
9. Calculate the object's centroid using image moments.
10. Display the final results on the webcam feed.

## Process Flow

```mermaid
flowchart TD
    A[Webcam Input] --> B[YOLOv8 Detection]
    B --> C[Region of Interest]
    C --> D[GrabCut Segmentation]
    D --> E{Contour Extracted?}
    E -->|Yes| F[Geometric Shape Analysis]
    E -->|No| G[Original YOLO Prediction]
    F --> H[Shape Refinement]
    H --> I[Colour and Centre Detection]
    G --> I
    I --> J[Display Results]
```

## Project Structure

```text
shapedetection/
├── detect.py          # Main detection program
├── shape.py           # Geometric shape classification
├── segmentation.py    # GrabCut contour extraction
├── train.py           # YOLOv8 training script
├── best.pt            # Trained model weights
├── data.yaml          # Dataset configuration
├── requirements.txt   # Python dependencies
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ummeabiha0201/shapedetection.git
cd shapedetection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

Ensure that the trained model weights, `best.pt`, are
present in the project directory.

```bash
python detect.py
```

Press `Q` to exit the application.

## Output Indicators

| Indicator | Description |
|---|---|
| Green bounding box | YOLO-based classification |
| Cyan bounding box | OpenCV-assisted classification |
| Blue contour | Extracted object boundary |
| Red dot | Calculated object centre |
| Object label | Shape, colour and detection source |

## Dataset

The YOLOv8 model was trained using the Geometric Shape
Recognition dataset available on Roboflow Universe.

Dataset:
[Geometric Shape Recognition](https://universe.roboflow.com/prutengiz/geometric-shape-recognition)

## Model Training

The initial model was trained using the following
configuration:

| Parameter | Value |
|---|---|
| Base model | YOLOv8n |
| Epochs | 10 |
| Image size | 320 × 320 |
| Batch size | 16 |
| Framework | Ultralytics |

To retrain the model, download the dataset in YOLOv8
format and configure the dataset paths in `data.yaml`
and `train.py`.

```bash
python train.py
```

## Advantages of the Hybrid Approach

YOLO provides learned object localisation and shape
predictions, while OpenCV provides mathematical
analysis of the detected object's geometry.

Combining these approaches allows the system to refine
certain incorrect shape predictions without relying
entirely on a neural network.

Contour-based colour and centre detection also reduce
dependence on the rectangular bounding box when
segmentation succeeds.

## Current Limitations

- Detection accuracy depends on the training dataset.
- Partially occluded objects may produce incorrect contours.
- GrabCut may struggle to separate handheld objects
  from the user's hand.
- Complex backgrounds and poor lighting can affect
  segmentation and colour recognition.
- Perspective distortion can affect geometric classification.
- Objects missed by YOLO cannot currently be recovered
  by the OpenCV pipeline.
- Processing speed depends on available hardware.

## Future Improvements

- Expand the dataset with real-world everyday objects.
- Improve recognition of handheld rectangular objects.
- Implement Hough Line Transform for edge verification.
- Introduce perspective correction.
- Improve segmentation of partially occluded objects.
- Implement object tracking and temporal smoothing.
- Optimise inference speed for embedded devices.
- Integrate the detection system into smart glasses.

## Applications

- Smart glasses
- Assistive vision systems
- Robotics and automation
- Object sorting
- Human-computer interaction
- Real-time environmental perception

## Project Status

Under active development.

The current implementation combines custom-trained
YOLOv8 detection with OpenCV-based geometric analysis.
Further improvements are focused on real-world object
recognition, segmentation accuracy and real-time performance.
