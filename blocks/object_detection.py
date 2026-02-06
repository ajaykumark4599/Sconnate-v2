import cv2
import numpy as np
import os

def run(input_path, output_dir, params=None):
    """
    Experiment 12: YOLO Object Detection (Inference)
    Objective: Perform real-time object detection
    """

    img = cv2.imread(input_path)
    if img is None:
        return {
            "status": "error",
            "message": "Input image not found"
        }

    os.makedirs(output_dir, exist_ok=True)

    # YOLO model files
    weights_path = "models/yolov3.weights"
    config_path = "models/yolov3.cfg"
    classes_path = "models/coco.names"

    # Check if YOLO models are available
    yolo_available = (
        os.path.exists(weights_path) and 
        os.path.exists(config_path) and 
        os.path.exists(classes_path)
    )

    if yolo_available:
        # Use YOLO for object detection
        try:
            # Load YOLO
            net = cv2.dnn.readNet(weights_path, config_path)
            with open(classes_path, "r") as f:
                classes = [line.strip() for line in f.readlines()]

            height, width, channels = img.shape

            # Prepare the image for YOLO
            blob = cv2.dnn.blobFromImage(img, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
            net.setInput(blob)
            layer_names = net.getLayerNames()
            output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]

            # Run inference
            outs = net.forward(output_layers)

            # Process detections
            class_ids = []
            confidences = []
            boxes = []

            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    
                    if confidence > 0.5:  # Confidence threshold
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)

                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)

                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            # Apply non-maximum suppression
            indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

            # Draw bounding boxes
            colors = np.random.uniform(0, 255, size=(len(classes), 3))

            detected_objects = []
            for i in range(len(boxes)):
                if i in indexes:
                    x, y, w, h = boxes[i]
                    label = str(classes[class_ids[i]])
                    confidence = confidences[i]
                    color = colors[class_ids[i]]

                    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(
                        img,
                        f"{label} {round(confidence, 2)}",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2
                    )
                    
                    detected_objects.append({
                        "label": label,
                        "confidence": float(confidence),
                        "bbox": [x, y, w, h]
                    })

            output_path = os.path.join(output_dir, "yolo_object_detection.jpg")
            cv2.imwrite(output_path, img)

            return {
                "status": "success",
                "experiment": "Exp 12 - YOLO Object Detection (Inference)",
                "learning_outcome": "Real-time perception is critical for UAV safety",
                "detection_method": "YOLO v3",
                "objects_detected": len(indexes),
                "detected_objects": detected_objects,
                "output": output_path
            }

        except Exception as e:
            # Fallback to OpenCV method if YOLO fails
            yolo_available = False
            print(f"YOLO detection failed: {e}. Falling back to OpenCV method.")

    if not yolo_available:
        # Fallback: Use OpenCV-based object detection
        # Convert to grayscale for edge detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blur, 50, 150)
        
        # Find contours (potential objects)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area to find significant objects
        min_area = 1000  # Minimum area to consider as an object
        significant_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        
        # Draw bounding boxes around detected objects
        detected_objects = []
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        
        for i, contour in enumerate(significant_contours):
            x, y, w, h = cv2.boundingRect(contour)
            color = colors[i % len(colors)]
            
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                img,
                f"Object {i+1}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )
            
            detected_objects.append({
                "label": f"Object {i+1}",
                "confidence": 0.8,  # Default confidence for fallback method
                "bbox": [x, y, w, h],
                "area": int(cv2.contourArea(contour))
            })

        output_path = os.path.join(output_dir, "opencv_object_detection.jpg")
        cv2.imwrite(output_path, img)

        return {
            "status": "success",
            "experiment": "Exp 12 - YOLO Object Detection (Inference)",
            "learning_outcome": "Real-time perception is critical for UAV safety",
            "detection_method": "OpenCV Edge Detection (Fallback)",
            "objects_detected": len(significant_contours),
            "detected_objects": detected_objects,
            "output": output_path,
            "note": "YOLO models not available - using OpenCV fallback method"
        }
