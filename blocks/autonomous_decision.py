import cv2
import numpy as np
import os
import json
from datetime import datetime

def run(input_path, output_dir, params=None):
    """
    Experiment 15: Vision-Based Autonomous Decision Pipeline
    Objective: Build a complete perception-decision loop
    """

    img = cv2.imread(input_path)
    if img is None:
        return {
            "status": "error",
            "message": "Input image not found"
        }

    os.makedirs(output_dir, exist_ok=True)

    # Initialize decision pipeline
    decision_data = {
        "timestamp": datetime.now().isoformat(),
        "input_image": input_path,
        "perception_results": {},
        "decision": {},
        "recommendations": []
    }

    # ----------------------------------
    # 1. Perception Stage
    # ----------------------------------
    
    # a) Edge Detection for obstacle detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = cv2.countNonZero(edges) / gray.size
    
    decision_data["perception_results"]["edge_detection"] = {
        "edge_density": float(edge_density),
        "obstacle_risk": "high" if edge_density > 0.15 else "medium" if edge_density > 0.08 else "low"
    }

    # b) Color Analysis for landing zone assessment
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Analyze green areas (potential vegetation)
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = cv2.countNonZero(green_mask) / hsv.size

    # Analyze flat surfaces (low texture)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    laplacian = cv2.Laplacian(gray_blur, cv2.CV_64F)
    texture_score = np.var(laplacian)
    flat_surface = texture_score < 100

    decision_data["perception_results"]["environment_analysis"] = {
        "green_vegetation_ratio": float(green_ratio),
        "surface_texture_score": float(texture_score),
        "flat_surface_available": bool(flat_surface),
        "landing_suitability": "good" if green_ratio < 0.3 and flat_surface else "caution" if green_ratio < 0.6 else "poor"
    }

    # c) Object Detection simulation (using simple shape detection)
    # Find contours as potential obstacles
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_contours = [c for c in contours if cv2.contourArea(c) > 1000]
    
    decision_data["perception_results"]["obstacle_detection"] = {
        "large_objects_count": len(large_contours),
        "obstacle_density": len(large_contours) / (img.shape[0] * img.shape[1]) * 10000
    }

    # ----------------------------------
    # 2. Decision Stage
    # ----------------------------------
    
    # Analyze flight safety
    obstacle_risk = decision_data["perception_results"]["edge_detection"]["obstacle_risk"]
    landing_suitability = decision_data["perception_results"]["environment_analysis"]["landing_suitability"]
    obstacle_count = decision_data["perception_results"]["obstacle_detection"]["large_objects_count"]

    # Decision logic
    if obstacle_risk == "high" or obstacle_count > 5:
        flight_decision = "STOP - High obstacle risk"
        action = "hover_and_assess"
    elif landing_suitability == "poor":
        flight_decision = "CONTINUE - Poor landing zone"
        action = "search_alternate_landing"
    elif landing_suitability == "good" and obstacle_risk == "low":
        flight_decision = "PROCEED - Safe to land"
        action = "prepare_landing"
    else:
        flight_decision = "ASSESS - Moderate risk"
        action = "cautionary_approach"

    decision_data["decision"] = {
        "flight_decision": flight_decision,
        "recommended_action": action,
        "confidence_level": "high" if obstacle_risk == "low" and landing_suitability == "good" else "medium" if obstacle_risk == "medium" else "low"
    }

    # ----------------------------------
    # 3. Generate Recommendations
    # ----------------------------------
    
    if action == "hover_and_assess":
        decision_data["recommendations"].append("Scan surrounding area for alternative paths")
        decision_data["recommendations"].append("Increase altitude for better perspective")
    elif action == "search_alternate_landing":
        decision_data["recommendations"].append("Search for flat, obstacle-free areas")
        decision_data["recommendations"].append("Consider nearby clear zones")
    elif action == "prepare_landing":
        decision_data["recommendations"].append("Begin descent sequence")
        decision_data["recommendations"].append("Monitor for moving obstacles")
    else:
        decision_data["recommendations"].append("Proceed with caution")
        decision_data["recommendations"].append("Maintain obstacle awareness")

    # ----------------------------------
    # 4. Visualization
    # ----------------------------------
    
    # Create visualization of the decision pipeline
    vis_img = img.copy()
    
    # Draw obstacle contours
    cv2.drawContours(vis_img, large_contours, -1, (0, 0, 255), 2)
    
    # Add decision text
    cv2.putText(
        vis_img,
        f"Decision: {flight_decision}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )
    
    cv2.putText(
        vis_img,
        f"Action: {action.replace('_', ' ').title()}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )
    
    cv2.putText(
        vis_img,
        f"Confidence: {decision_data['decision']['confidence_level']}",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Save visualization
    output_path = os.path.join(output_dir, "autonomous_decision_pipeline.jpg")
    cv2.imwrite(output_path, vis_img)

    # Save decision data as JSON
    json_path = os.path.join(output_dir, "decision_pipeline_results.json")
    with open(json_path, 'w') as f:
        json.dump(decision_data, f, indent=2)

    return {
        "status": "success",
        "experiment": "Exp 15 - Vision-Based Autonomous Decision Pipeline",
        "learning_outcome": "End-to-end vision pipeline mirrors real UAV systems",
        "decision": decision_data["decision"],
        "perception_summary": {
            "obstacle_risk": obstacle_risk,
            "landing_suitability": landing_suitability,
            "large_objects": obstacle_count
        },
        "output": {
            "visualization": output_path,
            "decision_data": json_path
        }
    }