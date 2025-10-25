# Deteksi Api-Api YOLOv10

## Requirements

```bash
opencv-python
ultralytics
numpy
```

## Malas mengingat

1. Clone this repository:
```bash
git clone [your-repo-url]
cd yolov10-firedetection
```

2. Install required packages:
```bash
pip install -r requires.txt
```

3. Make sure you have the `fire.pt` model file in the project root directory.

## Usage

Run the main program:
```bash
python main.py
```

### Controls:
- 'w' - Switch to Webcam
- 'e' - Switch to ESP32-CAM
- 'q' - Quit

## Configuration
Parameter diajust di `main.py`:

```python
CONF_THRESHOLD = 0.25      # Detection confidence threshold
HIGH_CONF_THRESHOLD = 0.45 # High confidence threshold
MIN_FIRE_AREA = 20        # Minimum fire area in pixels
MAX_FIRE_AREA = 100000    # Maximum fire area in pixels
```

## ESP32-CAM Setup

1. Make sure your ESP32-CAM is configured and accessible
2. Update the ESP32-CAM URL in `main.py`:
```python
ESP32_URLS = [
    "http://your-esp32-ip/",
    "http://backup-esp32-ip/stream"
]
```
