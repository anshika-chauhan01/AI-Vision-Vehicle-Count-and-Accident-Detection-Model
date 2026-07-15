# AI Vehicle Count and Accident Detection Vision Model

A comprehensive toolkit for video-based object detection, tracking, and accident detection using YOLO models and Deep SORT algorithm.

## Features

- Real-time object detection with YOLOv7 Tiny and YOLOv8
- Multi-object tracking using Deep SORT
- Accident detection capabilities
- Speed estimation for tracked objects
- Modular architecture for easy extension

## Prerequisites

- Python 3.10 or higher (tested with 3.12)
- pip package manager
- CUDA-compatible GPU (optional, recommended for faster inference)

## Setup Instructions

### 1. Clone or Download the Repository

Ensure you have the project files in your local directory.

### 2. Create a Virtual Environment

It's recommended to use a virtual environment to manage dependencies.

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
# source venv/bin/activate
```

### 3. Install Dependencies

All required packages are listed in `requirements.txt`. Install them using pip:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** The `requirements.txt` file has been updated to include all necessary dependencies:
- numpy, matplotlib, pandas
- opencv-python, pillow
- torch, torchvision
- ultralytics (for YOLOv8)
- pygame, scipy, scikit-learn, easydict

### 4. Download Pre-trained Models

Model weights are not included in the repository due to size constraints. Download them manually:

**YOLOv7 Tiny:**
```bash
# Download from official YOLOv7 repository
curl -L https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt -o yolov7tiny/model_data/yolov7_tiny_weights.pth
```

**YOLOv8 (for accident detection):**
```bash
# Download pre-trained YOLOv8 small model
curl -L https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt -o Vision_Based_Accident_Detection/yolov8s.pt
# If you have a custom trained model, place your best.pt here instead
```

**Deep SORT:**
- The Deep SORT model weights are included in the `deep_sort/deep_sort/deep/checkpoint/` directory (if available) or will be downloaded automatically on first run.

Ensure all model files are in their correct directories before running the application.

## Project Structure

```
AIVehicleCountandAccidentDetectionSystem/
├── main.py                    # Main entry point for tracking
├── mainapp.py                 # Application interface
├── speed.py                   # Speed estimation utilities
├── tracker.py                 # Object tracking logic
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore rules
├── deep_sort/                 # Deep SORT implementation
│   ├── deep_sort/
│   └── configs/
├── Vision_Based_Accident_Detection/  # Accident detection module
│   ├── accident_detection.py
│   ├── best.pt / best.onnx    # YOLOv8 model weights
│   └── data/                  # Dataset (if available)
├── yolov7tiny/                # YOLOv7 Tiny implementation
│   ├── yolo.py
│   ├── nets/
│   └── utils/
└── video/                     # Sample videos and outputs
```

## Usage

### Running Object Tracking

```bash
python mainapp.py
```

Or for specific video:

```bash
python main.py --source path/to/input/video.mp4 --output path/to/output/video.mp4
```

### Accident Detection

```bash
python Vision_Based_Accident_Detection/accident_detection.py
```

### Training Custom Models

Refer to the respective modules:
- For Deep SORT: `deep_sort/deep_sort/deep/train.py`
- For YOLO models: Check ultralytics documentation or YOLOv7 training scripts

## Configuration

- Deep SORT config: `deep_sort/configs/deep_sort.yaml`
- YOLOv8 data config: `Vision_Based_Accident_Detection/data.yaml`

## Troubleshooting

- **Import errors:** Ensure all dependencies are installed via `pip install -r requirements.txt`
- **CUDA issues:** If GPU is not available, models will run on CPU (slower)
- **Model not found:** Verify model weight files are in correct directories
- **Video processing:** Ensure input videos are in supported formats (MP4, AVI, etc.)

## Contributing

1. Fork the repository 
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

[Add license information if applicable]

## Contact

[Add contact information or issue tracker link]

