import cv2
import numpy as np
import base64
from flask import Flask, render_template, request, jsonify, Response
import threading
import time
from datetime import datetime
import os
import tempfile
import json

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

class AircraftDetector:
    def __init__(self):
        self.aircraft_cascade = None
        self.detection_active = False
        self.current_frame = None
        self.detection_results = []
        self.processed_video_path = None
        
        # Initialize aircraft detection model
        # Note: You would need to train or obtain a pre-trained model for aircraft detection
        # For this example, we'll use a general object detection approach
        self.initialize_detector()
    
    def initialize_detector(self):
        """Initialize the aircraft detection model"""
        try:
            # Load a pre-trained cascade classifier for aircraft (if available)
            # You might need to train your own or use a YOLO model
            cascade_path = 'models/aircraft_cascade.xml'
            if os.path.exists(cascade_path):
                self.aircraft_cascade = cv2.CascadeClassifier(cascade_path)
            else:
                print("Aircraft cascade classifier not found. Using alternative detection method.")
                # We'll implement a basic shape-based detection as fallback
                self.aircraft_cascade = None
        except Exception as e:
            print(f"Error initializing detector: {e}")
            self.aircraft_cascade = None
    
    def detect_aircraft_shapes(self, frame):
        """Basic aircraft detection using shape analysis"""
        detections = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Filter contours by area and aspect ratio
            area = cv2.contourArea(contour)
            if area > 1000:  # Minimum area threshold
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                # Aircraft typically have high aspect ratios
                if 2.0 < aspect_ratio < 6.0:
                    detections.append({
                        'x': int(x),
                        'y': int(y),
                        'width': int(w),
                        'height': int(h),
                        'confidence': min(area / 10000, 1.0),
                        'type': 'aircraft_shape'
                    })
        
        return detections
    
    def detect_aircraft_cascade(self, frame):
        """Detect aircraft using cascade classifier"""
        detections = []
        
        if self.aircraft_cascade is None:
            return detections
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect aircraft
        aircraft = self.aircraft_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        for (x, y, w, h) in aircraft:
            detections.append({
                'x': int(x),
                'y': int(y),
                'width': int(w),
                'height': int(h),
                'confidence': 0.8,
                'type': 'aircraft_cascade'
            })
        
        return detections
    
    def process_frame(self, frame):
        """Process a single frame for aircraft detection"""
        detections = []
        
        # Try cascade classifier first
        if self.aircraft_cascade is not None:
            detections.extend(self.detect_aircraft_cascade(frame))
        
        # Use shape-based detection as fallback or supplement
        detections.extend(self.detect_aircraft_shapes(frame))
        
        # Draw bounding boxes
        for detection in detections:
            x, y, w, h = detection['x'], detection['y'], detection['width'], detection['height']
            confidence = detection['confidence']
            
            # Choose color based on detection type
            color = (0, 255, 0) if detection['type'] == 'aircraft_cascade' else (255, 0, 0)
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Add label
            label = f"Aircraft: {confidence:.2f}"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Store current frame and results
        self.current_frame = frame
        self.detection_results = detections
        
        return frame, detections

# Initialize detector
detector = AircraftDetector()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload and detection"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image file'}), 400
        
        # Process image
        processed_image, detections = detector.process_frame(image.copy())
        
        # Convert processed image to base64
        _, buffer = cv2.imencode('.jpg', processed_image)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': f"data:image/jpeg;base64,{image_base64}",
            'detections': detections,
            'count': len(detections)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/upload_video', methods=['POST'])
def upload_video():
    """Handle video upload and detection"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if file is a video
        allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({'error': 'Invalid video file format'}), 400
        
        # Save uploaded video to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            file.save(temp_file.name)
            temp_video_path = temp_file.name
        
        try:
            # Process video
            results = process_video(temp_video_path)
            return jsonify(results)
        finally:
            # Clean up temporary file
            if os.path.exists(temp_video_path):
                os.unlink(temp_video_path)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def process_video(video_path):
    """Process video file for aircraft detection"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise Exception("Could not open video file")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Process every nth frame to reduce processing time
    frame_skip = max(1, fps // 2)  # Process 2 frames per second
    
    # Create output video writer for processed video
    output_path = tempfile.mktemp(suffix='.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    all_detections = []
    processed_frames = []
    frame_count = 0
    detection_summary = {
        'total_detections': 0,
        'frames_with_detections': 0,
        'max_detections_per_frame': 0,
        'detection_timeline': []
    }
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame for detection
        processed_frame, detections = detector.process_frame(frame.copy())
        
        # Write processed frame to output video
        out.write(processed_frame)
        
        # Process every nth frame
        if frame_count % frame_skip == 0:
            timestamp = frame_count / fps
            
            if detections:
                detection_summary['frames_with_detections'] += 1
                detection_summary['total_detections'] += len(detections)
                detection_summary['max_detections_per_frame'] = max(
                    detection_summary['max_detections_per_frame'], 
                    len(detections)
                )
                
                # Store frame with detections
                _, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                frame_base64 = base64.b64encode(buffer).decode('utf-8')
                
                frame_data = {
                    'timestamp': round(timestamp, 2),
                    'frame_number': frame_count,
                    'detections': detections,
                    'detection_count': len(detections),
                    'image': f"data:image/jpeg;base64,{frame_base64}"
                }
                
                processed_frames.append(frame_data)
                detection_summary['detection_timeline'].append({
                    'timestamp': round(timestamp, 2),
                    'count': len(detections)
                })
        
        frame_count += 1
    
    cap.release()
    out.release()
    
    # Store the processed video path
    detector.processed_video_path = output_path
    
    # Limit stored frames to prevent memory issues
    if len(processed_frames) > 20:
        # Keep frames with most detections
        processed_frames.sort(key=lambda x: x['detection_count'], reverse=True)
        processed_frames = processed_frames[:20]
        processed_frames.sort(key=lambda x: x['timestamp'])
    
    return {
        'success': True,
        'video_info': {
            'duration': round(duration, 2),
            'fps': fps,
            'total_frames': total_frames,
            'processed_frames': len(processed_frames)
        },
        'detection_summary': detection_summary,
        'frames_with_detections': processed_frames,
        'processed_video_available': True
    }
@app.route('/webcam')
def webcam():
    return render_template('webcam.html')

def generate_frames():
    """Generate video frames for webcam stream"""
    camera = cv2.VideoCapture(0)  # Use default camera
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        # Process frame for aircraft detection
        processed_frame, detections = detector.process_frame(frame)
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/detection_data')
def detection_data():
    """Get current detection data"""
    return jsonify({
        'detections': detector.detection_results,
        'count': len(detector.detection_results),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/processed_video')
def processed_video():
    """Serve the processed video file"""
    if detector.processed_video_path and os.path.exists(detector.processed_video_path):
        def generate():
            with open(detector.processed_video_path, 'rb') as f:
                data = f.read(1024)
                while data:
                    yield data
                    data = f.read(1024)
        
        return Response(generate(), mimetype='video/mp4')
    else:
        return jsonify({'error': 'Processed video not available'}), 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
