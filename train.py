
from ultralytics import YOLO
from pathlib import Path

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")

    model.train(
        data="Geometric Shape Recognition.v1i.yolov8/data.yaml",
        epochs=10,
        imgsz=320,
        batch=16,
        name="shape_detection_new"
    )
