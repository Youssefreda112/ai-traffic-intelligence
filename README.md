# AI Traffic Intelligence

An intelligent traffic analysis system that combines **computer vision** (YOLOv8 vehicle detection, IoU-based multi-object tracking and virtual line counting) with a **machine learning analytics layer** (feature extraction, congestion-level classification and adaptive traffic-signal recommendations).

![Sample annotated frame](docs/sample_output.jpg)

*Example output produced by `run.py`: tracked vehicles with IDs, class labels and confidence, motion trails, the virtual counting line (red) and a live HUD with active / IN / OUT counts.*

## Features

- **Vehicle detection** — YOLOv8n detects `car`, `motorcycle`, `bus` and `truck` in every frame (confidence threshold 0.35).
- **Multi-object tracking** — assigns a persistent ID to each vehicle using IoU association between frames and keeps a short centre trajectory per track.
- **Directional line counting** — counts vehicles crossing a virtual horizontal line (downward = IN, upward = OUT) with a per-class breakdown. Each track is counted once.
- **Annotated video output** — bounding boxes, track IDs, confidence, trajectories, the counting line and a heads-up display with live metrics are drawn on every frame and written to an MP4 file.
- **Analytics layer** — extracts traffic features (vehicle counts per class, IN/OUT counts, density), classifies congestion as `LOW` / `MEDIUM` / `HIGH` with a scikit-learn `RandomForestClassifier`, and maps it to a signal-timing recommendation.
- **CLI runner** — processes a video with live terminal progress, optional preview window and a frame limit for quick tests.

## Project structure

```text
ai-traffic-intelligence/
├── run.py                              # CLI runner: video → detection → tracking → counting → annotated MP4
├── app.py                              # Streamlit dashboard entry point (placeholder — not implemented yet)
├── requirements.txt                    # Python dependencies
├── AI_Traffic_Intelligence_System.docx # Project design document
├── data/
│   ├── raw_videos/                     # Input videos (add your own — videos are not tracked)
│   ├── processed_videos/               # Annotated output videos
│   └── models/                         # Pretrained weights (yolov8n.pt)
├── docs/
│   └── sample_output.jpg               # Example annotated frame
└── src/
    ├── pipeline.py                     # Combined pipeline: tracker → counter → features → model → recommender
    ├── vision/                         # Layer 1: Computer Vision & Object Tracking
    │   ├── detector.py                 # VehicleDetector — YOLOv8 inference wrapper
    │   ├── tracker.py                  # VehicleTracker / Tracker — IoU association and trajectories
    │   ├── counter.py                  # VehicleCounter / Counter — line-crossing logic (IN / OUT)
    │   ├── visualizer.py               # TrafficVisualizer — boxes, trails, counting line, HUD
    │   └── pipeline.py                 # TrafficVisionPipeline — orchestrates detection → tracking → counting → rendering
    ├── analysis/                       # Layer 2: Machine Learning & Analytics
    │   ├── feature_extractor.py        # FeatureExtractor — builds the feature vector from tracked vehicles and counts
    │   ├── model.py                    # TrafficModel — Random Forest classifier with a rule-based fallback
    │   └── recommender.py              # TrafficRecommender — maps LOW / MEDIUM / HIGH to signal-timing advice
    └── utils/                          # Shared helpers
        └── video_utils.py              # VideoReader, VideoWriter (codec fallback), resize_frame
```

## How it works

1. **Detection** — `VehicleDetector` runs YOLOv8 on each frame and keeps only vehicle classes (`car`, `motorcycle`, `bus`, `truck`).
2. **Tracking** — `VehicleTracker` matches detections to existing tracks by IoU (threshold 0.3, a track is dropped after 15 missed frames) and stores each track's centre trajectory.
3. **Counting** — `VehicleCounter` watches each track's centre cross the horizontal counting line (default: 55% of frame height). Crossing downward increments `IN`, upward increments `OUT`, and counts are broken down by vehicle class.
4. **Rendering** — `TrafficVisualizer` draws boxes, labels, trajectories, the counting line and the HUD on top of the frame.
5. **Analytics** — `src/pipeline.py` (`TrafficPipeline`) feeds tracked vehicles and counts into `FeatureExtractor` → `TrafficModel` → `TrafficRecommender` to produce a congestion level and a recommendation such as *"Increase green-light duration moderately."*

## Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Youssefreda112/ai-traffic-intelligence.git
   cd ai-traffic-intelligence
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # Linux / macOS
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

Model weights are not stored in the repository: if `data/models/yolov8n.pt` is missing, Ultralytics downloads `yolov8n.pt` automatically on first run.

## Usage

### Vision pipeline (CLI)

```bash
python run.py --source "data/raw_videos/your_video.mp4" --output data/processed_videos/output.mp4
```

| Option | Default | Description |
| --- | --- | --- |
| `--source` | `data/raw_videos/Test Video.mp4` | Path to the input traffic video. |
| `--output` | `data/processed_videos/output.mp4` | Path of the annotated output video. |
| `--show` | off | Show a live preview window while processing (press `Q` to stop). |
| `--limit` | all frames | Process only the first N frames (useful for quick tests). |
| `--line-ratio` | `0.55` | Vertical position of the counting line as a ratio of frame height (0.0–1.0). |

The terminal shows live progress (active vehicles, IN / OUT / total counts, FPS) and finishes with a summary that includes the class breakdown.

### Analytics pipeline

`src/pipeline.py` combines tracking, counting, feature extraction, congestion classification and signal recommendations:

```bash
python src/pipeline.py
```

Running it directly executes a small demo with dummy detections. `TrafficModel` wraps a `RandomForestClassifier` with `train`, `save`, `load` and `predict` methods. **Until a model is trained**, `predict` falls back to simple thresholds on the number of active vehicles (`< 10` → LOW, `10–20` → MEDIUM, `> 20` → HIGH).

## Project status

- [x] YOLOv8 vehicle detection
- [x] IoU-based tracking with trajectories
- [x] Virtual line counting (IN / OUT + per-class breakdown)
- [x] Annotated video output and HUD
- [x] CLI runner with progress, live preview and frame limit
- [x] Feature extraction, recommender and `TrafficModel` (Random Forest + rule-based fallback)
- [ ] Labeled training dataset and training script for the Random Forest classifier
- [ ] Streamlit dashboard (`app.py` is still a placeholder)
