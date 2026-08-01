# TwinTrack: Closed-Loop Sim2Real & Real2Sim Digital Twin Pipeline

A high-performance Python framework for closed-loop **Sim2Real** and **Real2Sim** digital twin state tracking, dynamic physics sync, vision detection, and adaptive state fusion.

---

## 🌟 Key Features

- **Closed-Loop Synchronization**: Seamless bidirectional transfer between physical vision observations and PyBullet simulation physics models.
- **Adaptive EKF Fusion**: Extended Kalman Filter combined with confidence-driven adaptive fusion to handle visual occlusions and noisy sensors.
- **Multi-Scenario Support**: Modules for single object trajectory tracking, multi-object dynamic scenes, and contact manipulation.
- **Side-by-Side Visualization**: Built-in OpenCV renderer for real-time comparative video overlay (Real Camera vs. Digital Twin state).
- **Evaluation Engine**: Automated reporting module tracking error metrics, jitter, state delay, and occlusion recovery times.

---

## 📁 Repository Structure

```text
├── digital_twin_pipeline.py     # Main end-to-end execution script
├── requirements.txt             # Python dependencies
├── .gitignore                   # Workspace Git ignore configuration
└── twintrack/                   # Core Package Architecture
    ├── physics/                 # PyBullet engine wrapper & coordinate transformations
    ├── vision/                  # Object detection & visual feature extraction
    ├── fusion/                  # EKF state estimation & adaptive fusion controllers
    ├── scenarios/               # Simulation dynamic scenario builders
    ├── visualization/           # Real-time side-by-side rendering & HUD displays
    └── evaluation/              # Metrics calculation & report generation
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Pipeline
```bash
python digital_twin_pipeline.py
```

---

## 📋 Requirements
- Python 3.8+
- OpenCV (`opencv-python`)
- PyBullet (`pybullet`)
- NumPy & SciPy
- Matplotlib
