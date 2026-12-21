# AI Traffic Intelligence

An end-to-end intelligent traffic analysis and adaptive signal recommendation system that combines **computer vision** (YOLO vehicle detection + multi-object tracking) with **machine learning** (a Random Forest classifier that estimates congestion level) and a **Streamlit dashboard**.

> **Project status — work in progress.** This repository currently contains the project design document, the dependency list, the CLI runner (`run.py`) and the Streamlit entry point (`app.py`). The implementation package (`src/vision`, `src/analytics`, `src/utils`) and the dashboard code are still being added, so `run.py` will not run until those modules are uploaded. See [Project status](#project-status).

## How it works

The system is organised in three layers:

| Layer | What it does | Where |
| --- | --- | --- |
| 1. Computer vision & tracking | Detects vehicles in each video frame with YOLO, tracks them across frames (ByteTrack / SORT) and counts vehicles that cross a virtual line. | `src/vision/` |
| 2. ML & analytics | Turns counts and class distributions into traffic features, classifies the congestion level with a scikit-learn classifier (Random Forest / Decision Tree) and maps LOW / MEDIUM / HIGH to adaptive signal recommendations. | `src/analytics/` |
| 3. Interface | A CLI runner for processing traffic videos with live progress and a Streamlit dashboard for interactive analysis. | `run.py`, `app.py` |

### Repository contents

| Path | Description |
| --- | --- |
| `run.py` | Command-line runner: processes a traffic video through the vision pipeline, draws the counting line and writes an annotated output video. |
| `app.py` | Streamlit dashboard entry point (currently a placeholder while the UI is being built). |
| `requirements.txt` | Python dependencies (Ultralytics YOLO, OpenCV, FilterPy, scikit-learn, Streamlit, ...). |
| `AI_Traffic_Intelligence_System.docx` | Project design document. |

### Planned project structure

```text
ai-traffic-intelligence/
├── data/
│   ├── raw_videos/              # Input traffic videos
│   ├── processed_videos/        # Annotated video outputs
│   └── models/                  # Pretrained weights (e.g., yolov8n.pt, rf_classifier.pkl)
├── src/
│   ├── vision/                  # Layer 1: Computer Vision & Object Tracking
│   │   ├── detector.py          # YOLO inference wrapper (detects vehicles, bounding boxes)
│   │   ├── tracker.py           # Object tracking (ByteTrack/SORT ID management)
│   │   └── counter.py           # Line/Region crossing math & frame overlay drawing
│   ├── analytics/               # Layer 2: Machine Learning & Feature Extraction
│   │   ├── feature_extractor.py # Aggregates counts, class distributions, density stats
│   │   ├── model.py             # Scikit-Learn classifier (Random Forest/Decision Tree)
│   │   └── recommender.py       # Logic mapping LOW/MEDIUM/HIGH to signal recommendations
│   └── utils/                   # Shared Helper Functions
│       └── video_utils.py       # Frame loading, resize utilities, OpenCV video writers
├── app.py                       # Layer 3: Streamlit Interactive UI Application
├── run.py                       # CLI runner for processing traffic videos
├── requirements.txt
└── README.md
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Youssefreda112/ai-traffic-intelligence.git
   cd ai-traffic-intelligence
   ```

2. **Set up a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### CLI runner

```bash
python run.py --source "data/raw_videos/Test Video.mp4" --output data/processed_videos/output.mp4
```

| Option | Default | Description |
| --- | --- | --- |
| `--source` | `data/raw_videos/Test Video.mp4` | Path to the input traffic video. |
| `--output` | `data/processed_videos/output.mp4` | Path of the annotated output video. |
| `--show` | off | Show a live preview window while processing (press `Q` to stop). |
| `--limit` | all frames | Process only the first N frames (useful for quick tests). |
| `--line-ratio` | `0.55` | Vertical position of the counting line as a ratio of frame height (0.0–1.0). |

### Streamlit dashboard

```bash
streamlit run app.py
```

> Available once the dashboard code is added to `app.py`.

## Project status

- [x] System design and architecture
- [x] Dependencies and CLI entry point
- [ ] `src/vision` — YOLO detector, tracker and line counter
- [ ] `src/analytics` — feature extraction, Random Forest classifier and signal recommender
- [ ] `src/utils` — video reading/writing helpers
- [ ] Streamlit dashboard (`app.py`)
