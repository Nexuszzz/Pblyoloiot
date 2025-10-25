import cv2
import urllib.request
import numpy as np
import time
from ultralytics import YOLO
import os

# Configuration
USE_WEBCAM = True  # Default to webcam for initial testing
ESP32_URLS = [
    "http://10.67.85.108/",  # Primary ESP32-CAM URL
    "http://172.16.4.131/stream"  # Backup ESP32-CAM URL
]
CURRENT_ESP32_URL = ESP32_URLS[0]  # Using the primary URL

# Detection parameters
CONF_THRESHOLD = 0.25  # Lowered threshold to detect smaller fires
HIGH_CONF_THRESHOLD = 0.45  # Lowered threshold for high confidence
SATURATION_BOOST = 2.0  # Increased color enhancement
BRIGHTNESS_BOOST = 1.5  # Increased brightness boost
MIN_FIRE_AREA = 20  # Reduced minimum area for small fires (like lighter flames)
MAX_FIRE_AREA = 100000  # Maximum area for fire detection
FIRE_COLOR_BOOST = True  # Enable fire color enhancement

# Key controls
KEY_WEBCAM = ord('w')  # Press 'w' to switch to webcam
KEY_ESP32 = ord('e')   # Press 'e' to switch to ESP32-CAM
KEY_QUIT = ord('q')    # Press 'q' to quit

# Load YOLO model for fire detection
model = YOLO(f"{os.getcwd()}/fire.pt")

def enhance_fire_visibility(frame):
    """Enhance the visibility of fire in the frame"""
    if not FIRE_COLOR_BOOST:
        return frame
        
    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define fire color ranges (red, orange, and yellow hues)
    lower_red1 = np.array([0, 30, 50])    # Expanded red range
    upper_red1 = np.array([20, 255, 255])  # Include more orange
    lower_red2 = np.array([160, 30, 50])   # Expanded red range
    upper_red2 = np.array([180, 255, 255]) # Include brighter reds
    
    # Create masks for fire colors
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    fire_mask = cv2.bitwise_or(mask1, mask2)
    
    # Enhance saturation and brightness in fire regions
    hsv_enhanced = hsv.copy()
    hsv_enhanced[:,:,1] = cv2.multiply(hsv[:,:,1], SATURATION_BOOST)  # Increase saturation
    hsv_enhanced[:,:,2] = cv2.multiply(hsv[:,:,2], BRIGHTNESS_BOOST)  # Increase value/brightness
    
    # Apply enhancement only to fire-colored regions
    hsv_enhanced = cv2.bitwise_and(hsv_enhanced, hsv_enhanced, mask=fire_mask)
    hsv = cv2.bitwise_and(hsv, hsv, mask=~fire_mask)
    hsv = cv2.add(hsv, hsv_enhanced)
    
    # Convert back to BGR
    enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return enhanced

def verify_fire_detection(frame, box):
    """Additional verification for fire detection"""
    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
    area = (x2 - x1) * (y2 - y1)
    
    # Check if detection area is within reasonable bounds
    if area < MIN_FIRE_AREA or area > MAX_FIRE_AREA:
        return False
        
    # Extract the region of interest
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False
        
    # Convert to HSV for color analysis
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Define fire color ranges
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    
    # Calculate percentage of fire-colored pixels
    mask1 = cv2.inRange(hsv_roi, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)
    fire_mask = cv2.bitwise_or(mask1, mask2)
    
    # Add morphological operations to reduce noise
    kernel = np.ones((3,3), np.uint8)
    fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)
    
    fire_pixel_ratio = np.count_nonzero(fire_mask) / fire_mask.size
    
    return fire_pixel_ratio > 0.1  # Reduced threshold to 10% for small flames

def process_frame(frame):
    """Process a frame with YOLO model and draw detections"""
    if frame is not None:
        # Make a copy for enhancement
        display_frame = frame.copy()
        
        # Enhance frame to make fire more visible
        enhanced_frame = enhance_fire_visibility(frame)
        
        # Fire detection with configured confidence threshold
        results = model(enhanced_frame, conf=CONF_THRESHOLD)
        
        # Process all detections
        fire_detected = False
        for result in results:
            boxes = result.boxes
            for box in boxes:
                confidence = float(box.conf[0])
                
                # Additional verification for fire
                if verify_fire_detection(frame, box):
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    label = model.names[int(box.cls[0])]
                    fire_detected = True
                    
                    # Color based on confidence
                    if confidence > HIGH_CONF_THRESHOLD:
                        color = (0, 0, 255)  # Red for high confidence
                        thickness = 3
                    else:
                        color = (0, 165, 255)  # Orange for lower confidence
                        thickness = 2
                
                    # Draw detection box
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)
                    
                    # Add confidence text
                    confidence_text = f"{label} {confidence:.2f}"
                    cv2.putText(
                        display_frame,
                        confidence_text,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        color,
                        2,
                    )
                    
                    # Calculate and display fire area
                    area = (x2 - x1) * (y2 - y1)
                    area_text = f"Area: {area}px"
                    cv2.putText(
                        display_frame,
                        area_text,
                        (x1, y2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )
        
        # Add status overlay
        if fire_detected:
            status_text = "FIRE DETECTED!"
            status_color = (0, 0, 255)
        else:
            status_text = "No Fire Detected"
            status_color = (0, 255, 0)
            
        cv2.putText(
            display_frame,
            status_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            status_color,
            2,
        )
        
    return display_frame

def stream_video():
    """Stream video from webcam or ESP32-CAM with dynamic switching"""
    global USE_WEBCAM
    cap = None
    last_source = None
    bytes_stream = b""
    frame = None
    
    print("\nFire Detection Controls:")
    print("------------------------")
    print("'w' - Switch to Webcam")
    print("'e' - Switch to ESP32-CAM")
    print("'q' - Quit")
    print("------------------------\n")
    
    try:
        while True:
            try:
                # Check if source has changed
                current_source = "webcam" if USE_WEBCAM else "esp32"
                if last_source != current_source:
                    if cap is not None:
                        cap.release()
                        cap = None
                    bytes_stream = b""
                    last_source = current_source
                    
                    if USE_WEBCAM:
                        print("Switching to Webcam")
                        cap = cv2.VideoCapture(0)
                        if not cap.isOpened():
                            print("Error: Could not open webcam")
                            USE_WEBCAM = False
                            continue
                    else:
                        print(f"Switching to ESP32-CAM ({CURRENT_ESP32_URL})")
                
                # Get frame from current source
                if USE_WEBCAM:
                    if cap is None or not cap.isOpened():
                        print("Webcam not available")
                        USE_WEBCAM = False
                        continue
                        
                    ret, frame = cap.read()
                    if not ret:
                        print("Error: Could not read from webcam")
                        USE_WEBCAM = False
                        continue
                else:
                    try:
                        with urllib.request.urlopen(CURRENT_ESP32_URL) as stream:
                            bytes_stream += stream.read(1024)
                            a = bytes_stream.find(b"\xff\xd8")  # Start of JPEG
                            b = bytes_stream.find(b"\xff\xd9")  # End of JPEG

                            if a != -1 and b != -1:
                                jpg = bytes_stream[a : b + 2]
                                bytes_stream = bytes_stream[b + 2 :]
                                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            else:
                                continue
                    except urllib.error.HTTPError as e:
                        print(f"HTTP Error: {e.code} - {e.reason}")
                        time.sleep(1)
                        continue
                    except Exception as e:
                        print(f"Error reading from ESP32-CAM: {e}")
                        time.sleep(1)
                        continue
                
                # Process and display frame
                if frame is not None:
                    frame = process_frame(frame)
                    cv2.imshow("Fire Detection", frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == KEY_QUIT:  # 'q' to quit
                    break
                elif key == KEY_WEBCAM:  # 'w' to switch to webcam
                    USE_WEBCAM = True
                elif key == KEY_ESP32:  # 'e' to switch to ESP32-CAM
                    USE_WEBCAM = False
                    
            except Exception as e:
                print(f"Error: {e}")
                time.sleep(1)
                
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    stream_video()