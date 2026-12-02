# 🏀 AI Basketball Pose & Shot Analyzer (ROS 2)

A modular ROS 2 computer vision and machine learning system designed to evaluate and improve basketball shooting mechanics. The pipeline tracks the player's pose in real time, evaluates the kinetic chain timing, classifies shot form with a trained ML model, and streams the annotated video feed over HTTP.

---

## 📐 System Architecture

The system is structured as a decoupled ROS 2 node graph communicating over standard topics, supporting both **Inference** and **Data Gathering** modes.

```text
           ┌──────────────────────────────────┐
           │        video_source_node         │
           │       OpenCV VideoCapture        │
           └────────────────┬─────────────────┘
                            │ /camera/image_raw
                            ▼
           ┌──────────────────────────────────┐  /pose/image_annotated
  ┌───────►│       pose_estimator_node        │────────────────────┐
  │        │     MediaPipe PoseLandmarker     │                    │
  │        └────────────────┬─────────────────┘                    ▼
  │ /shot/verdict           │ /shot/features          ┌──────────────────────────┐
  │                         │ (calculate_angle &      │     web_viewer_node      │
  │                         │  Kinetic Chain)         │ MJPEG HTTP Server :8080  │
  │                         ▼                         └────────────┬─────────────┘
  │        ┌──────────────────────────────────┐                    │
  │        │       shot_classifier_node       │                    ▼
  │        └───────┬──────────────────────┬───┘       ┌──────────────────────────┐
  │    gather_data │          gather_data │           │     Browser Preview      │
  │        = false │               = true │           │  http://localhost:8080   │
  │                ▼                      ▼           └──────────────────────────┘
  │    ┌────────────────────────┐  ┌──────────────┐
  │    │ RandomForestClassifier │  │  Append to   │
  │    │       model.pkl        │  │ dataset.csv  │
  │    └───────────┬────────────┘  └──────┬───────┘
  └────────────────┴──────────────────────┘
```

---

## 🛠 Technologies Used

### 🤖 Robotics & Streaming
* **ROS 2 (`rclpy`, `launch`, `colcon`):** Distributed node architecture separating video ingestion, pose estimation, ML classification, and web visualization.
* **MJPEG HTTP Stream (`ThreadingHTTPServer`):** Real-time browser preview on port `8080` without requiring an X11 display server.

### 👁️ Computer Vision & Biomechanics
* **MediaPipe Tasks (`PoseLandmarker`):** Real-time 3D body landmark detection using `pose_landmarker_lite.task`.
* **OpenCV (`cv2`):** Frame decoding, skeleton and joint overlay rendering, HUD metrics (Verdict, Dip, Release, Kinetic Chain), and JPEG encoding.
* **NumPy:** 3D vector angle calculations with zero-vector protection and cosine clipping (`biomechanics.py`).

### 🧠 Machine Learning & Data Science
* **Scikit-learn (`RandomForestClassifier`):** Binary shot classification (`Good angles` / `Bad angles`) trained from collected `dip` and `release` features.
* **Pandas & Joblib:** Dataset loading/validation and `.pkl` model serialization.

### 🐳 Containerization & Code Quality
* **Multi-stage Docker (`Dockerfile`, `docker-compose.yml`):** Separate `base`, `builder`, `dev` (with `pytest`), and lean `runtime` targets with pinned dependencies (`requirements.txt`, `requirements-dev.txt`).
* **Typing (`typing` & `py.typed`):** Static type annotations across all modules.
* **Pytest:** Automated unit tests for 3D angle edge cases, kinetic chain timing, CSV dataset recording, and model training (`test_biomechanics.py`, `test_nodes.py`, `test_train_model.py`).

---

## 📂 Project Structure

```text
ros_bb/
├── src/
│   └── ballistics/
│       ├── ballistics/
│       │   ├── __init__.py
│       │   ├── biomechanics.py          # 3D joint angle calculation with edge-case guards
│       │   ├── pose_estimator_node.py   # MediaPipe pose tracking, kinetic chain, HUD overlay
│       │   ├── py.typed                 # PEP 561 typing marker
│       │   ├── shot_classifier_node.py  # ML inference & CSV data gathering node
│       │   ├── train_model.py           # CLI trainer for RandomForestClassifier
│       │   ├── videosource.py           # Video file publisher (/camera/image_raw)
│       │   └── web_viewer_node.py       # MJPEG HTTP stream server (:8080)
│       ├── launch/
│       │   └── ballistics.launch.py     # Launch file with configurable arguments
│       ├── resource/
│       │   └── ballistics
│       ├── test/
│       │   ├── test_biomechanics.py     # Angle & edge-case unit tests
│       │   ├── test_nodes.py            # Kinetic chain & CSV recording tests
│       │   ├── test_train_model.py      # Model training & validation tests
│       │   ├── test_copyright.py
│       │   ├── test_flake8.py
│       │   ├── test_mypy.py
│       │   ├── test_pep257.py
│       │   └── test_xmllint.py
│       ├── package.xml
│       ├── setup.cfg
│       └── setup.py
├── .dockerignore
├── dame.mp4                             # Sample input video
├── docker-compose.yml                   # Compose setup for quick startup
├── docker-entrypoint.sh                 # Sources ROS 2 & workspace environment
├── Dockerfile                           # Multi-stage build (base, builder, dev, runtime)
├── model.pkl                            # Pre-trained RandomForest model
├── pose_landmarker_lite.task            # MediaPipe PoseLandmarker model
├── requirements-dev.txt                 # Development & test dependencies
└── requirements.txt                     # Pinned runtime Python dependencies
```

---

## 🚀 Getting Started

### 1. Quick Start with Docker (Inference)
Build and run the lean `runtime` image — the full ROS 2 pipeline starts automatically:

```bash
docker build -t ballistics .
docker run --rm -p 8080:8080 ballistics
```

Open your browser at **http://localhost:8080** to view the live annotated stream.

*(Alternatively, start the stack with `docker compose up`.)*

### 2. Data Gathering Mode (Recording to CSV)
Launch the pipeline with `gather_data:=true` to append labeled shots (`dip,release,is_good`) to `dataset.csv` instead of running inference:

```bash
docker run --rm -p 8080:8080 -v "$(pwd):/ros2_ws/out" ballistics \
  ros2 launch ballistics ballistics.launch.py \
  gather_data:=true \
  is_good_shot:=true \
  dataset_path:=/ros2_ws/out/dataset.csv
```

### 3. Model Training
Train a new `RandomForestClassifier` from a collected CSV dataset and save `model.pkl`:

```bash
docker run --rm -v "$(pwd):/ros2_ws/out" ballistics \
  ros2 run ballistics train_model \
  --dataset /ros2_ws/out/dataset.csv \
  --output /ros2_ws/out/model.pkl
```

The command prints test **Accuracy**, **Confusion Matrix**, and **Classification Report** before saving the model.

### 4. Running Unit Tests (`dev` target)
Build and run the `dev` stage to execute the `pytest` suite:

```bash
docker build --target dev -t ballistics:dev .
docker run --rm ballistics:dev
```
