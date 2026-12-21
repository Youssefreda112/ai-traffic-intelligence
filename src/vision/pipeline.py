# High-level pipeline connecting detection, tracking, counting, and visualization
try:
    from src.utils.video_utils import VideoReader, VideoWriter
except ModuleNotFoundError:
    from utils.video_utils import VideoReader, VideoWriter

from .detector import VehicleDetector
from .tracker import VehicleTracker
from .counter import VehicleCounter
from .visualizer import TrafficVisualizer


# Orchestrates the end-to-end computer vision and deep learning workflow
class TrafficVisionPipeline:

    # Initializes detection, tracking, counting, and rendering components
    def __init__(self, model_name="yolov8n.pt", conf_threshold=0.35, line_y=None, line_y_ratio=0.55):
        self.line_y = line_y
        self.line_y_ratio = line_y_ratio
        self.detector = VehicleDetector(model_name=model_name, conf_threshold=conf_threshold)
        self.tracker = VehicleTracker()
        self.counter = VehicleCounter(line_y=line_y if line_y is not None else 0)
        self.visualizer = TrafficVisualizer(line_y=line_y)
        self._line_initialized = line_y is not None

    # Dynamically configures counting line based on input frame height if not hardcoded
    def _ensure_line_y(self, frame_height):
        if not self._line_initialized:
            self.line_y = int(frame_height * self.line_y_ratio)
            self.counter.line_y = self.line_y
            self.visualizer.line_y = self.line_y
            self._line_initialized = True

    # Processes a single video frame through detection, tracking, counting, and rendering
    def process_frame(self, frame):
        h, w = frame.shape[:2]
        self._ensure_line_y(h)

        # 1. Detect vehicles in frame
        detections = self.detector.detect(frame)

        # 2. Associate detections with persistent track IDs
        tracked_vehicles = self.tracker.update(detections)

        # 3. Check for virtual line crossing events
        counts = self.counter.update(tracked_vehicles)

        # 4. Render visual annotations and HUD on top of the frame
        annotated_frame = self.visualizer.render(
            frame=frame,
            tracked_vehicles=tracked_vehicles,
            counts=counts,
            line_y=self.line_y,
        )

        return {
            "annotated_frame": annotated_frame,
            "tracked_vehicles": tracked_vehicles,
            "counts": counts,
            "active_count": len(tracked_vehicles),
        }

    # Processes an entire video file and generates an annotated output video
    def process_video(self, input_video_path, output_video_path=None, progress_callback=None):
        telemetry_log = []
        final_counts = {}

        with VideoReader(input_video_path) as reader:
            metadata = reader.metadata
            self._ensure_line_y(metadata.height)

            # Optional video writer context if destination path is specified
            writer = None
            if output_video_path:
                writer = VideoWriter(output_video_path, metadata)
                writer.__enter__()

            try:
                for frame_idx, frame in reader:
                    # Run single-frame perception pipeline
                    step_result = self.process_frame(frame)
                    annotated_frame = step_result["annotated_frame"]
                    counts = step_result["counts"]
                    final_counts = counts

                    # Save annotated frame to output video file
                    if writer is not None:
                        writer.write(annotated_frame)

                    # Record telemetry snapshot for downstream analytics
                    telemetry_log.append({
                        "frame_idx": frame_idx,
                        "active_count": step_result["active_count"],
                        "in_count": counts["in_count"],
                        "out_count": counts["out_count"],
                        "total_count": counts["total_count"],
                        "class_counts": counts["class_counts"].copy(),
                    })

                    # Trigger external progress callback if provided
                    if progress_callback:
                        progress_callback(frame_idx + 1, metadata.total_frames)

            finally:
                if writer is not None:
                    writer.__exit__(None, None, None)

        return {
            "input_path": input_video_path,
            "output_path": output_video_path,
            "total_frames_processed": len(telemetry_log),
            "final_counts": final_counts,
            "telemetry_log": telemetry_log,
        }

    # Resets tracker and counter memory
    def reset(self):
        self.tracker.reset()
        self.counter.reset()
