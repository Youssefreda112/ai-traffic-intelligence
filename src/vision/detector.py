# Vehicle detector wrapper using YOLOv8
from dataclasses import dataclass
import os
from ultralytics import YOLO


# Data container representing a single detected vehicle in a frame
@dataclass
class Detection:
    bbox: list
    confidence: float
    class_id: int
    class_name: str

    # Calculates and returns the center coordinate of the bounding box
    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    # Returns the width of the bounding box
    @property
    def width(self):
        return int(self.bbox[2] - self.bbox[0])

    # Returns the height of the bounding box
    @property
    def height(self):
        return int(self.bbox[3] - self.bbox[1])


# Runs YOLOv8 inference and filters for vehicle classes
class VehicleDetector:

    # Supported vehicle classes mapped from COCO dataset
    VEHICLE_CLASSES = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    # Loads YOLO model weights and sets detection confidence threshold
    def __init__(self, model_name="yolov8n.pt", conf_threshold=0.35, device=None):
        self.conf_threshold = conf_threshold
        self.device = device

        # Check if weights exist in data/models folder or use default name
        model_path = os.path.join("data", "models", model_name)
        if os.path.isfile(model_path):
            self.model = YOLO(model_path)
        else:
            self.model = YOLO(model_name)

    # Detects vehicles in a single frame and returns a list of Detection objects
    def detect(self, frame):
        target_classes = list(self.VEHICLE_CLASSES.keys())

        # Run inference filtering only for target vehicle class IDs
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            classes=target_classes,
            device=self.device,
            verbose=False,
        )

        detections = []
        if not results:
            return detections

        first_result = results[0]
        if first_result.boxes is None:
            return detections

        # Extract coordinates, confidence score, and class label for each detection
        for box in first_result.boxes:
            coords = box.xyxy[0].cpu().numpy().astype(int).tolist()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = self.VEHICLE_CLASSES.get(cls_id, "vehicle")

            detections.append(
                Detection(
                    bbox=coords,
                    confidence=round(conf, 2),
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )

        return detections

    # Returns a dictionary of detectable vehicle class IDs and names
    def get_supported_classes(self):
        return self.VEHICLE_CLASSES.copy()
