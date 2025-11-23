from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
import sys

app = Flask(__name__)

# Print OpenCV version for debugging
print(f"OpenCV Version: {cv2.__version__}")
print(f"Python Version: {sys.version}")

# Load color database
def load_colors():
    """Load common color names and their RGB values"""
    colors = {
        'Red': (255, 0, 0), 'Green': (0, 255, 0), 'Blue': (0, 0, 255),
        'Yellow': (255, 255, 0), 'Cyan': (0, 255, 255), 'Magenta': (255, 0, 255),
        'White': (255, 255, 255), 'Black': (0, 0, 0), 'Gray': (128, 128, 128),
        'Orange': (255, 165, 0), 'Purple': (128, 0, 128), 'Pink': (255, 192, 203),
        'Brown': (165, 42, 42), 'Lime': (0, 255, 0), 'Navy': (0, 0, 128),
        'Teal': (0, 128, 128), 'Olive': (128, 128, 0), 'Maroon': (128, 0, 0),
        'Aqua': (0, 255, 255), 'Silver': (192, 192, 192), 'Gold': (255, 215, 0),
        'Indigo': (75, 0, 130), 'Violet': (238, 130, 238), 'Coral': (255, 127, 80),
        'Salmon': (250, 128, 114), 'Khaki': (240, 230, 140), 'Crimson': (220, 20, 60)
    }
    return colors

def get_color_name(rgb):
    """Find the closest color name for given RGB values"""
    colors = load_colors()
    min_distance = float('inf')
    closest_color = 'Unknown'
    
    r, g, b = rgb
    for name, (cr, cg, cb) in colors.items():
        distance = np.sqrt((r - cr)**2 + (g - cg)**2 + (b - cb)**2)
        if distance < min_distance:
            min_distance = distance
            closest_color = name
    
    return closest_color

camera = None
# Variables for object tracking
prev_frame = None
object_detected = False
tracking_box = None

def test_camera_availability():
    """Test which camera indices are available"""
    available_cameras = []
    for i in range(5):
        test_cap = cv2.VideoCapture(i)
        if test_cap.isOpened():
            ret, frame = test_cap.read()
            if ret and frame is not None:
                available_cameras.append(i)
                print(f"✓ Camera {i} is available and working")
            test_cap.release()
    
    if not available_cameras:
        print("✗ No cameras detected!")
    return available_cameras

def get_camera():
    global camera
    if camera is None:
        print("\n=== Camera Initialization ===")
        available = test_camera_availability()
        
        if not available:
            print("ERROR: No working cameras found!")
            print("Please check:")
            print("1. Camera is connected")
            print("2. Camera permissions are granted")
            print("3. No other app is using the camera")
            return None
        
        # Try to open the first available camera
        camera_index = available[0]
        print(f"\nAttempting to open camera {camera_index}...")
        
        camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # Use DirectShow on Windows
        
        if not camera.isOpened():
            print(f"Failed with CAP_DSHOW, trying default...")
            camera = cv2.VideoCapture(camera_index)
        
        if camera.isOpened():
            # Set camera properties
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Test read
            ret, test_frame = camera.read()
            if ret and test_frame is not None:
                print(f"✓ Camera {camera_index} opened successfully!")
                print(f"✓ Frame size: {test_frame.shape}")
                return camera
            else:
                print("✗ Camera opened but cannot read frames")
                camera.release()
                camera = None
                return None
        else:
            print(f"✗ Could not open camera {camera_index}")
            camera = None
            return None
    
    return camera

def detect_moving_object(frame, prev_frame):
    """Detect moving objects using frame difference"""
    if prev_frame is None:
        return None
    
    # Convert frames to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    gray_prev = cv2.GaussianBlur(gray_prev, (21, 21), 0)
    
    # Calculate difference
    frame_diff = cv2.absdiff(gray_prev, gray)
    
    # Apply threshold
    _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
    
    # Dilate to fill gaps
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=3)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Find largest contour (most significant movement)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # Only consider significant movements
        if area > 800:
            x, y, w, h = cv2.boundingRect(largest_contour)
            return (x, y, w, h)
    
    return None

def generate_frames():
    """Generate frames from webcam with color detection"""
    global prev_frame, object_detected, tracking_box
    cam = get_camera()
    
    if cam is None:
        print("\n✗ ERROR: Camera not available. Cannot generate frames.")
        # Generate an error frame
        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_frame, "Camera Not Available", (100, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(error_frame, "Check terminal for details", (100, 250), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        ret, buffer = cv2.imencode('.jpg', error_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        return
    
    frame_count = 0
    while True:
        success, frame = cam.read()
        if not success or frame is None:
            print(f"✗ ERROR: Failed to read frame {frame_count}")
            break
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"✓ Successfully processed {frame_count} frames")
        
        height, width = frame.shape[:2]
        
        # Detect moving object
        moving_box = detect_moving_object(frame, prev_frame)
        
        # Update tracking box
        if moving_box is not None:
            tracking_box = moving_box
            object_detected = True
        
        # Use tracking box if object detected, otherwise use center
        if object_detected and tracking_box is not None:
            x, y, w, h = tracking_box
            
            # Calculate center of detected object
            center_x = x + w // 2
            center_y = y + h // 2
            
            # Size based on object size but with limits
            box_size = min(max(min(w, h) // 2, 40), 80)
            
            # Green box follows the object center
            box_x1 = max(0, center_x - box_size)
            box_y1 = max(0, center_y - box_size)
            box_x2 = min(width, center_x + box_size)
            box_y2 = min(height, center_y + box_size)
            
            # Draw moving object bounding box (purple)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
        else:
            # Use center of frame when no object detected
            center_x, center_y = width // 2, height // 2
            box_size = 50
            box_x1 = center_x - box_size
            box_y1 = center_y - box_size
            box_x2 = center_x + box_size
            box_y2 = center_y + box_size
        
        # Draw color detection rectangle (green - follows object)
        cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), (0, 255, 0), 3)
        
        # Extract region for color detection
        color_region = frame[box_y1:box_y2, box_x1:box_x2]
        
        if color_region.size > 0:
            # Calculate average color
            avg_color = np.mean(color_region, axis=(0, 1))
            b, g, r = map(int, avg_color)
            
            # Get color name
            color_name = get_color_name((r, g, b))
            
            # Create compact info panel at top-left
            panel_width = 240
            panel_height = 120
            
            # Semi-transparent background
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (10 + panel_width, 10 + panel_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Border
            cv2.rectangle(frame, (10, 10), (10 + panel_width, 10 + panel_height), (100, 200, 255), 2)
            
            # Title
            cv2.putText(frame, "COLOR DETECTOR", (18, 28), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 200, 255), 1)
            
            # Color info
            cv2.putText(frame, f"RGB: ({r},{g},{b})", (18, 48), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
            
            hex_color = f"#{r:02x}{g:02x}{b:02x}".upper()
            cv2.putText(frame, f"HEX: {hex_color}", (18, 68),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
            
            # Mode indicator (smaller)
            mode_text = "Tracking" if object_detected else "Center"
            cv2.putText(frame, f"Mode: {mode_text}", (18, 88),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 255, 100), 1)
            
            # Color swatch
            cv2.rectangle(frame, (18, 95), (85, 115), (b, g, r), -1)
            cv2.rectangle(frame, (18, 95), (85, 115), (255, 255, 255), 1)
            
            # Show color name only when object is detected
            if object_detected and moving_box is not None:
                # Calculate text size for centered display
                text = color_name
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.0
                thickness = 2
                text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                
                # Position at bottom center
                text_x = (width - text_size[0]) // 2
                text_y = height - 30
                
                # Draw background for text
                padding = 15
                bg_x1 = text_x - padding
                bg_y1 = text_y - text_size[1] - padding
                bg_x2 = text_x + text_size[0] + padding
                bg_y2 = text_y + padding
                
                # Semi-transparent background
                overlay = frame.copy()
                cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
                
                # Glowing border
                cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 255, 0), 2)
                
                # Draw color name with shadow
                cv2.putText(frame, text, (text_x + 2, text_y + 2), font, font_scale, (0, 0, 0), thickness + 1)
                cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness)
        
        # Store current frame for next iteration
        prev_frame = frame.copy()
        
        # Reset tracking after some time if no movement
        if object_detected:
            if moving_box is None:
                object_detected = False
                tracking_box = None
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    """Render home page"""
    return render_template('index.html')

@app.route('/detector')
def detector():
    """Render color detector page"""
    return render_template('detector.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/contact', methods=['POST'])
def contact():
    """Handle contact form submission"""
    data = request.get_json()
    # Here you would typically send an email or save to database
    return jsonify({'status': 'success', 'message': 'Message received!'})

@app.route('/camera_test')
def camera_test():
    """Test camera availability and details"""
    print("\n=== Camera Test Requested ===")
    available = test_camera_availability()
    
    results = {
        'available_cameras': available,
        'total_found': len(available),
        'opencv_version': cv2.__version__,
        'python_version': sys.version
    }
    
    if available:
        # Test first camera
        test_cap = cv2.VideoCapture(available[0])
        if test_cap.isOpened():
            ret, frame = test_cap.read()
            if ret and frame is not None:
                results['test_result'] = 'SUCCESS'
                results['frame_shape'] = frame.shape
                results['message'] = f'Camera {available[0]} is working perfectly!'
            else:
                results['test_result'] = 'FAIL'
                results['message'] = 'Camera opens but cannot read frames'
            test_cap.release()
        else:
            results['test_result'] = 'FAIL'
            results['message'] = 'Cannot open camera'
    else:
        results['test_result'] = 'NO_CAMERA'
        results['message'] = 'No cameras detected'
    
    print(f"Test results: {results}")
    return jsonify(results)

@app.route('/restart_camera')
def restart_camera():
    """Restart the camera"""
    global camera
    if camera is not None:
        camera.release()
        camera = None
        print("Camera released")
    return jsonify({'status': 'Camera restarted. Refresh the detector page.'})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Flask Color Detector App Starting...")
    print("="*50)
    test_camera_availability()
    print("\nStarting Flask server...")
    print("Visit: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, threaded=True, use_reloader=False)