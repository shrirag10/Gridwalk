# 🚶 GRIDWALK — AMR Mission Planner v5.0

**Theta\* Any-Angle Path Planning for Industrial AMR Navigation**

GRIDWALK is a desktop application for planning Autonomous Mobile Robot (AMR) missions on factory floor maps. It processes lidar/SLAM-generated maps, allows interactive waypoint placement, and computes smooth any-angle paths using the **Theta\*** algorithm.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-green?logo=opencv)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Theta\* Path Planning** | Any-angle pathfinding producing smoother, shorter paths than grid-based A\* |
| **Lidar Map Support** | Handles noisy JPEG lidar/SLAM maps with Otsu thresholding and automatic exterior masking |
| **Factory Interior Detection** | Flood-fill-based exterior masking ensures paths stay inside factory walls |
| **Interactive Waypoints** | Click-to-place waypoints with real-time validation against obstacles |
| **Bézier Smoothing** | Path corners are smoothed with Bézier curves for realistic robot motion |
| **Edge Classification** | Segments classified as Straight, Bézier, or Pivot for motion controller integration |
| **DXF Import** | Convert AutoCAD DXF floor plans to raster maps |
| **Robot Simulation** | Animate the planned mission with configurable speed and loop modes |
| **Metric Export** | Export paths in both pixel and real-world metric coordinates |

## 🏗️ Architecture

```
amr_planner/
├── config.py          # Pipeline configuration & state
├── models.py          # Data models (Position, Pose, Location, Edge)
├── enums.py           # Pipeline stages, mission modes, edge types
├── utils.py           # Shared utilities
├── converters/
│   ├── dxf_converter.py    # DXF → raster image conversion
│   └── image_cleaner.py    # JPEG noise removal, Otsu threshold
├── planning/
│   └── path_planner.py     # Theta* planner, occupancy grid, safety zones
├── simulation/
│   └── simulator.py        # Robot mission animation
└── ui/
    ├── gui.py              # Main Tkinter application
    └── waypoint_placer.py  # Interactive waypoint management
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Tkinter (usually included with Python)

### Installation

```bash
git clone https://github.com/shrirag10/GRIDWALK.git
cd GRIDWALK
pip install -r requirements.txt
```

### Run

```bash
python3 main.py
```

### Usage

1. **Load a map** — Click *File → Open Image* and select a lidar map (`.jpg`, `.png`)
2. **Place waypoints** — Click on the map to add navigation waypoints
3. **Plan mission** — Click *Plan Mission* to compute Theta\* paths
4. **Simulate** — Run the robot simulation to visualize the planned route

## 🧠 How It Works

### Image Processing Pipeline

```
Raw Lidar JPEG → Gaussian Blur → Otsu Threshold → Morphological Cleanup → Exterior Masking → Binary Occupancy Map
```

- **Otsu's method** automatically finds the optimal threshold, replacing the fixed threshold that failed on noisy JPEGs
- **Exterior masking** dilates walls to create a solid factory footprint, then flood-fills from borders to identify and exclude the exterior region

### Theta\* Path Planning

Unlike A\*, Theta\* checks **line-of-sight** between non-adjacent nodes, allowing paths at any angle:

```
A* Path (grid-locked):          Theta* Path (any-angle):
  ┌──┐                            .
  │  └──┐                          ╲
  │     └──┐                        ╲
  │        └──● Goal                 ● Goal
```

This produces shorter, smoother paths that are more suitable for real robot navigation.

## 📋 Requirements

```
numpy>=1.21.0
opencv-python>=4.5.0
matplotlib>=3.4.0
Pillow>=8.3.0
ezdxf>=0.17.0
```

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
