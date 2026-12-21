# Visual overlay renderer for traffic bounding boxes, trails, lines, and HUD
import cv2
import numpy as np


# Renders visual annotations on traffic video frames
class TrafficVisualizer:

    # Default color palette mapped by vehicle class in BGR format
    DEFAULT_COLORS = {
        "car": (0, 200, 100),
        "motorcycle": (0, 220, 255),
        "bus": (255, 140, 0),
        "truck": (0, 120, 255),
    }

    # Initializes visualizer settings, line coordinate, and color mappings
    def __init__(self, line_y=None, class_colors=None):
        self.line_y = line_y
        self.colors = class_colors if class_colors is not None else self.DEFAULT_COLORS
        self.line_color = (0, 0, 255)
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    # Returns the assigned BGR color for a given vehicle class name
    def _get_color(self, class_name):
        return self.colors.get(class_name.lower(), (200, 200, 200))

    # Draws a vehicle bounding box, center point, and identification label
    def draw_vehicle(self, frame, vehicle):
        x1, y1, x2, y2 = vehicle.bbox
        color = self._get_color(vehicle.class_name)

        # Draw main vehicle bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw centroid marker
        cx, cy = vehicle.center
        cv2.circle(frame, (cx, cy), 4, color, -1)

        # Format label with track ID, class name, and confidence score
        label = f"#{vehicle.track_id} {vehicle.class_name.title()} {vehicle.confidence:.2f}"
        (label_w, label_h), baseline = cv2.getTextSize(label, self.font, 0.5, 1)

        # Draw background badge for text readability
        badge_y1 = max(0, y1 - label_h - 8)
        badge_y2 = y1
        cv2.rectangle(frame, (x1, badge_y1), (x1 + label_w + 8, badge_y2), color, -1)
        cv2.putText(
            frame, label, (x1 + 4, y1 - 4), self.font, 0.5, (0, 0, 0), 1, cv2.LINE_AA
        )

    # Draws motion trajectory path showing past center points
    def draw_trajectory(self, frame, trajectory, color):
        if len(trajectory) < 2:
            return

        # Connect successive trajectory points with fading line segments
        for i in range(1, len(trajectory)):
            pt1 = trajectory[i - 1]
            pt2 = trajectory[i]
            thickness = max(1, int(i / len(trajectory) * 3))
            cv2.line(frame, pt1, pt2, color, thickness)

    # Draws virtual horizontal counting line across the frame with direction labels
    def draw_counting_line(self, frame, line_y=None):
        target_y = line_y if line_y is not None else self.line_y
        if target_y is None:
            return

        h, w = frame.shape[:2]
        # Draw main reference counting line
        cv2.line(frame, (0, target_y), (w, target_y), self.line_color, 2)

        # Add directional helper text labels
        cv2.putText(
            frame, "COUNTING LINE", (15, target_y - 8), self.font, 0.55, self.line_color, 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, "v IN (Down)", (w - 140, target_y + 20), self.font, 0.45, (0, 255, 0), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, "^ OUT (Up)", (w - 140, target_y - 12), self.font, 0.45, (0, 165, 255), 1, cv2.LINE_AA
        )

    # Draws semi-transparent heads-up display badge with traffic metrics
    def draw_hud(self, frame, counts, active_count):
        h, w = frame.shape[:2]
        hud_w, hud_h = 320, 110

        # Create semi-transparent overlay rectangle
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + hud_w, 10 + hud_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Draw border outline around HUD panel
        cv2.rectangle(frame, (10, 10), (10 + hud_w, 10 + hud_h), (80, 80, 80), 1)

        # Title and active vehicle indicator
        cv2.putText(frame, "TRAFFIC INTELLIGENCE", (20, 32), self.font, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Active on Road: {active_count}", (20, 52), self.font, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        # Directional passed totals
        in_c = counts.get("in_count", 0)
        out_c = counts.get("out_count", 0)
        total_c = counts.get("total_count", 0)
        stats_text = f"Total: {total_c}  |  IN: {in_c}  |  OUT: {out_c}"
        cv2.putText(frame, stats_text, (20, 75), self.font, 0.48, (0, 255, 0), 1, cv2.LINE_AA)

        # Class breakdown summary row
        class_counts = counts.get("class_counts", {})
        breakdown = f"C:{class_counts.get('car', 0)}  M:{class_counts.get('motorcycle', 0)}  B:{class_counts.get('bus', 0)}  T:{class_counts.get('truck', 0)}"
        cv2.putText(frame, breakdown, (20, 98), self.font, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

    # Renders all visual components onto the frame and returns the annotated frame
    def render(self, frame, tracked_vehicles, counts, line_y=None):
        annotated = frame.copy()

        # 1. Draw virtual counting line
        self.draw_counting_line(annotated, line_y)

        # 2. Draw trajectories and bounding boxes for each active vehicle
        for vehicle in tracked_vehicles:
            color = self._get_color(vehicle.class_name)
            self.draw_trajectory(annotated, vehicle.trajectory, color)
            self.draw_vehicle(annotated, vehicle)

        # 3. Draw top HUD metrics panel
        self.draw_hud(annotated, counts, active_count=len(tracked_vehicles))

        return annotated
