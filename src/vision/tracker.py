# Object tracker using IoU association and trajectory management

# Data container for a tracked vehicle across frames
class TrackedVehicle:

    # Initializes tracked vehicle properties
    def __init__(self, track_id, bbox, confidence, class_id, class_name, trajectory=None):
        self.track_id = track_id
        self.bbox = bbox
        self.confidence = confidence
        self.class_id = class_id
        self.class_name = class_name
        self.trajectory = trajectory if trajectory is not None else []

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

    # Enables dictionary-style key access for backward compatibility
    def __getitem__(self, item):
        if item == "id":
            return self.track_id
        return getattr(self, item)

    # Enables dictionary-style get method with default fallback
    def get(self, item, default=None):
        if item == "id":
            return self.track_id
        return getattr(self, item, default)


# Associates detections across frames and maintains vehicle motion paths
class VehicleTracker:

    # Initializes tracker thresholds and tracking storage
    def __init__(self, iou_threshold=0.3, max_age=15, max_trajectory_len=30):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.max_trajectory_len = max_trajectory_len
        self.next_id = 1
        self.tracks = {}

    # Calculates Intersection over Union between two bounding boxes
    def _calculate_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    # Extracts standardized box, confidence, and class info from detection input
    def _extract_detection_info(self, detection):
        if hasattr(detection, "bbox"):
            bbox = list(detection.bbox)
            conf = float(detection.confidence)
            cls_id = int(detection.class_id)
            cls_name = str(detection.class_name)
        elif isinstance(detection, (list, tuple)):
            bbox = [int(detection[0]), int(detection[1]), int(detection[2]), int(detection[3])]
            conf = float(detection[4]) if len(detection) > 4 else 1.0
            cls_name = str(detection[5]) if len(detection) > 5 else "car"
            cls_id = 2
        else:
            bbox = list(detection["bbox"])
            conf = float(detection.get("confidence", 1.0))
            cls_id = int(detection.get("class_id", 0))
            cls_name = str(detection.get("class_name", "vehicle"))
        return bbox, conf, cls_id, cls_name

    # Matches detections to existing tracks and returns active tracked vehicles
    def update(self, detections):
        matched_tracks = set()
        matched_detections = set()
        tracked_vehicles = []

        # Find best matching active track for each detection using IoU
        for det_idx, det in enumerate(detections):
            bbox, conf, cls_id, cls_name = self._extract_detection_info(det)
            best_iou = 0.0
            best_track_id = None

            for track_id, track in self.tracks.items():
                if track_id in matched_tracks:
                    continue
                score = self._calculate_iou(bbox, track["bbox"])
                if score > best_iou:
                    best_iou = score
                    best_track_id = track_id

            if best_iou >= self.iou_threshold and best_track_id is not None:
                matched_tracks.add(best_track_id)
                matched_detections.add(det_idx)
                track = self.tracks[best_track_id]
                track["bbox"] = bbox
                track["confidence"] = conf
                track["class_id"] = cls_id
                track["class_name"] = cls_name
                track["age"] = 0
                center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))
                track["trajectory"].append(center)
                if len(track["trajectory"]) > self.max_trajectory_len:
                    track["trajectory"].pop(0)

        # Create new tracks for detections that did not match existing ones
        for det_idx, det in enumerate(detections):
            if det_idx in matched_detections:
                continue
            bbox, conf, cls_id, cls_name = self._extract_detection_info(det)
            center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))
            new_id = self.next_id
            self.next_id += 1

            self.tracks[new_id] = {
                "bbox": bbox,
                "confidence": conf,
                "class_id": cls_id,
                "class_name": cls_name,
                "age": 0,
                "trajectory": [center],
            }
            matched_tracks.add(new_id)

        # Age and remove tracks that were not detected in current frame
        dead_tracks = []
        for track_id, track in self.tracks.items():
            if track_id not in matched_tracks:
                track["age"] += 1
                if track["age"] > self.max_age:
                    dead_tracks.append(track_id)

        for dead_id in dead_tracks:
            del self.tracks[dead_id]

        # Build list of active tracked vehicle objects for the current frame
        for track_id, track in self.tracks.items():
            if track["age"] == 0:
                tracked_vehicles.append(
                    TrackedVehicle(
                        track_id=track_id,
                        bbox=track["bbox"],
                        confidence=track["confidence"],
                        class_id=track["class_id"],
                        class_name=track["class_name"],
                        trajectory=list(track["trajectory"]),
                    )
                )

        return tracked_vehicles

    # Resets tracker state and track IDs
    def reset(self):
        self.next_id = 1
        self.tracks = {}


# Backward compatibility alias
Tracker = VehicleTracker
