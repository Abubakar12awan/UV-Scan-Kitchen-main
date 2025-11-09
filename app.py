#Till 24 June 2025
import gradio as gr
import numpy as np
from PIL import Image
import cv2
import os
import uuid
import shutil
import glob
import json
from extract_frames import video_to_keyframes
from apply_mask import apply_mask_and_crop
from run_gmm import run_complete_gmm_workflow_with_cropped_input
from compose_video import compose_final_video
from GMM import GMM
from homography import check_camera_compatibility_full_frame, FullFrameHomographyCalibration


# Ensure folders exist
for path in [
    "video_outputs/extracted_frames",
    "video_outputs/masked_frames",
    "video_outputs/output_image_heatmap",
    "video_inputs",
    "assets",
    "models",
    "temp_training"
]:
    os.makedirs(path, exist_ok=True)
def get_mask_corners(mask_path):
    """Extract 4 corner points from binary mask (actual table corners)"""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    
    # Get the largest contour (assuming it's the table)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Method 1: Try polygon approximation
    epsilon = 0.02 * cv2.arcLength(largest_contour, True)
    approx = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    # If we don't get exactly 4 points, try different epsilon values
    if len(approx) != 4:
        for eps_factor in [0.01, 0.03, 0.04, 0.05]:
            epsilon = eps_factor * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            if len(approx) == 4:
                break
    
    # Method 2: If still not 4 points, use corner detection based on geometry
    if len(approx) != 4:
        contour_points = largest_contour.reshape(-1, 2)
        
        # Find corner points using geometric approach
        corners = []
        
        # Find top-left: minimum x+y
        top_left_idx = np.argmin(contour_points[:, 0] + contour_points[:, 1])
        corners.append(contour_points[top_left_idx])
        
        # Find top-right: maximum x-y  
        top_right_idx = np.argmax(contour_points[:, 0] - contour_points[:, 1])
        corners.append(contour_points[top_right_idx])
        
        # Find bottom-right: maximum x+y
        bottom_right_idx = np.argmax(contour_points[:, 0] + contour_points[:, 1])
        corners.append(contour_points[bottom_right_idx])
        
        # Find bottom-left: minimum x-y
        bottom_left_idx = np.argmin(contour_points[:, 0] - contour_points[:, 1])
        corners.append(contour_points[bottom_left_idx])
        
        corners = np.array(corners, dtype=np.float32)
    else:
        # Convert approximated polygon to corners
        corners = approx.reshape(-1, 2).astype(np.float32)
    
    # Ensure we have 4 corners
    if len(corners) != 4:
        print(f"Warning: Could not extract exactly 4 corners from mask, got {len(corners)} points")
        return None
    
    # Sort corners in clockwise order starting from top-left
    # Calculate centroid
    center = np.mean(corners, axis=0)
    
    # Calculate angles from center to each corner  
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    
    # Find top-left corner (minimum x+y)
    sum_coords = corners[:, 0] + corners[:, 1] 
    top_left_idx = np.argmin(sum_coords)
    
    # Sort other corners relative to top-left
    top_left = corners[top_left_idx]
    other_corners = np.delete(corners, top_left_idx, axis=0)
    
    # Calculate angles from top-left to other corners
    other_angles = np.arctan2(other_corners[:, 1] - top_left[1], 
                             other_corners[:, 0] - top_left[0])
    
    # Sort by angle to get clockwise order
    sorted_indices = np.argsort(other_angles)
    
    # Arrange in clockwise order: top-left, top-right, bottom-right, bottom-left
    ordered_corners = [top_left]
    for idx in sorted_indices:
        ordered_corners.append(other_corners[idx])
    
    return np.array(ordered_corners, dtype=np.float32)


def process_video(video_file, selected_camera,alpha_start, alpha_end, progress=gr.Progress()):
    base_dir = "video_outputs"
    extracted_dir = os.path.join(base_dir, "extracted_frames")
    masked_dir = os.path.join(base_dir, "masked_frames")
    heatmap_dir = os.path.join(base_dir, "output_image_heatmap")

    # Load selected camera's mask and model
    mask_path = os.path.join("models", selected_camera, "mask.png")
    model_path = os.path.join("models", selected_camera, "gmm_model.joblib")
    size_info_path = os.path.join("models", selected_camera, "size_info.json")

    if not os.path.exists(mask_path):
        raise gr.Error(f"❌ Mask not found at '{mask_path}'")
    if not os.path.exists(model_path):
        raise gr.Error(f"❌ GMM model not found at '{model_path}'")

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise gr.Error("❌ Failed to load mask.")
    
    # Load target size info
    target_size = None
    if os.path.exists(size_info_path):
        try:
            with open(size_info_path, 'r') as f:
                size_data = json.load(f)
                target_size = tuple(size_data["target_size"]) if size_data["target_size"] else None
            print(f"🎯 Using target size: {target_size}")
        except Exception as e:
            print(f"⚠️ Could not load size info: {e}")

    # Cleanup previous results
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    for folder in [extracted_dir, masked_dir, heatmap_dir]:
        for f in os.listdir(folder):
            file_path = os.path.join(folder, f)
            if os.path.isfile(file_path) and f.lower().endswith(image_extensions):
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(f"⚠️ Failed to delete {file_path}: {e}")

    progress(0, desc="Starting video processing...")
    
    progress(0.2, desc="Extracting keyframes...")
    video_to_keyframes(video_file, extracted_dir)

    valid_frames = [f for f in sorted(os.listdir(extracted_dir)) if f.lower().endswith(image_extensions)]
    if not valid_frames:
        raise gr.Error("❌ No valid keyframes extracted from video.")

    first_frame_path = os.path.join(extracted_dir, valid_frames[0])
    first_frame = cv2.imread(first_frame_path)
    if first_frame is None:
        raise gr.Error("❌ Failed to read first extracted keyframe.")

    # Resize mask to match frame
    if mask.shape != first_frame.shape[:2]:
        mask = cv2.resize(mask, (first_frame.shape[1], first_frame.shape[0]))

    coords = cv2.findNonZero(mask)
    if coords is None:
        raise gr.Error("❌ No table region detected in the mask.")

    progress(0.4, desc="Applying mask and cropping...")
    apply_mask_and_crop_consistent(extracted_dir, mask, masked_dir, target_size)

    progress(0.65, desc="Running GMM inference with transparency...")
    
    # Create mask for inference (same size as cropped images)
    inference_mask = None
    if target_size is not None:
        # Create a mask that matches the cropped size
        coords = cv2.findNonZero(mask)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            cropped_mask = mask[y:y+h, x:x+w]
            inference_mask = cv2.resize(cropped_mask, target_size)
        else:
            inference_mask = cv2.resize(mask, target_size)
    else:
        coords = cv2.findNonZero(mask)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            inference_mask = mask[y:y+h, x:x+w]
    
    # Save temporary mask for inference
    temp_mask_path = os.path.join(base_dir, "temp_inference_mask.png")
    if inference_mask is not None:
        cv2.imwrite(temp_mask_path, inference_mask)
    
    # Run inference with mask
    # run_gmm_inference(masked_dir, heatmap_dir, model_path=model_path, mask_path=temp_mask_path, alpha_start=alpha_start, alpha_end=alpha_end)
    f_size = len(os.listdir(extracted_dir))
    result , summaryheatmap = run_complete_gmm_workflow_with_cropped_input(extracted_dir, masked_dir, heatmap_dir, 
                                               mask_path, model_path=model_path,
                                               alpha_start=alpha_start, alpha_end=alpha_end, 
                                               background_method='mode', sample_size=f_size, gmm_threshold=0.000000002)
    
    # Clean up temporary mask
    if os.path.exists(temp_mask_path):
        os.remove(temp_mask_path)

    progress(0.85, desc="Composing final resluts...")
    input_filename = os.path.basename(video_file)
    name_without_ext, _ = os.path.splitext(input_filename)
    output_filename = 'output_image_heatmap/activity_summary_with_scale.png'
    result_path = os.path.join(base_dir, output_filename)
    heatmap_scale_path="assets/heatmap_scale.png"
    # Updated compose_final_video call to handle transparency
    # compose_final_video(mask_path, heatmap_dir, extracted_dir, result_path, heatmap_scale_path)

    # Cleanup intermediate files
    for folder in [extracted_dir, masked_dir]:
        for f in os.listdir(folder):
            file_path = os.path.join(folder, f)
            if os.path.isfile(file_path) and f.lower().endswith(image_extensions):
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(f"⚠️ Failed to delete {file_path}: {e}")
    
    progress(1.0, desc="Done ✅")
    return "✅ Heatmap result generated successfully!", result_path, result_path



def extract_first_frame_homo(video_path, save_path=None):
    """Extract first frame from video and optionally save as PNG"""
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    cap.release()
    
    if not success:
        return None
    
    # Optionally save the first frame as PNG
    if save_path:
        cv2.imwrite(save_path, frame)
        print(f"First frame saved as: {save_path}")
    
    return frame

def calculate_distances(points1, points2):
    """Calculate distances between corresponding points"""
    if points1 is None or points2 is None:
        return None, None
    
    distances = []
    for i in range(len(points1)):
        dist = np.sqrt((points1[i][0] - points2[i][0])**2 + (points1[i][1] - points2[i][1])**2)
        distances.append(dist)
        print(f"Point {i+1}: ({points1[i][0]:.1f}, {points1[i][1]:.1f}) -> ({points2[i][0]:.1f}, {points2[i][1]:.1f}), Distance: {dist:.2f}")
    
    avg_distance = np.mean(distances)
    print(f"Average displacement: {avg_distance:.2f} pixels")
    return distances, avg_distance
def transform_points(points, homography_matrix):
    """Transform points using homography matrix"""
    if points is None or homography_matrix is None:
        return None
    
    H = np.array(homography_matrix)
    print(f"Points before multiplication : {points}")
    # Convert points to homogeneous coordinates
    points_homogeneous = np.column_stack([points, np.ones(len(points))])
    
    # Apply homography transformation (H transforms from model to input video)
    transformed_homogeneous = H @ points_homogeneous.T
    
    # Convert back to 2D coordinates
    transformed_points = transformed_homogeneous[:2] / transformed_homogeneous[2]
    transformed_points = transformed_points.T
    print(f"Points after multiplication : {transformed_points}")
    return transformed_points.astype(np.int32)

def check_camera_quality(video_input, selected_model, displacement_threshold=30):
    """
    Check camera quality based on displacement threshold
    Returns: (is_quality_ok, avg_displacement, message)
    """
    if not video_input or not selected_model:
        return False, None, "❌ Please upload a video and select a model."
    
    try:
        # 1. Get homography matrix
        result = check_camera_compatibility_full_frame(video_input, selected_model)
        
        if 'error' in result:
            return False, None, f"❌ Error getting homography: {result['error']}"
        
        homography_matrix = result['homography_matrix']
        if homography_matrix is None:
            return False, None, "❌ Your input should be camera view relevent."
        
        # 2. Get mask corners from selected model
        mask_path = os.path.join("models", selected_model, "mask.png")
        model_corners = get_mask_corners(mask_path)
        
        if model_corners is None:
            return False, None, "❌ Could not extract corners from model mask."
        
        # 3. Transform model corners to input video coordinates
        predicted_corners = transform_points(model_corners, homography_matrix)
        
        if predicted_corners is None:
            return False, None, "❌ Could not transform corner points."

        # 4. Calculate displacement
        print("\n--- Calibration Check ---")
        distances, avg_distance = calculate_distances(model_corners, predicted_corners)
        
        if avg_distance is None:
            return False, None, "❌ Could not calculate displacement."
        
        print(f"Average displacement: {avg_distance:.2f} pixels")
        print(f"Displacement threshold: {displacement_threshold} pixels")
        
        # 5. Check quality based on threshold
        is_quality_ok = avg_distance <= displacement_threshold
        
        if is_quality_ok:
            message = f"✅ **Calibration passed!**"
            # message = f"✅ **Calibration passed! Average displacement of table corner poinst : {avg_distance} and threshold ({displacement_threshold})**"
            print("✅ Camera Calibration: GOOD - Proceeding to heatmap generation")
        else:
            message = f"❌ **Calibration failed!** \n\n 🔧 **Recommendation:** Re-Calibrate the Camera."
            # message = f"❌ **Calibration failed!** \n🔧 **Recommendation:** Re-Calibrate the Camera. Average displacement of table corner poinst : {avg_distance} and threshold ({displacement_threshold})"
            print("❌ Camera Calibration: POOR - Heatmap generation not recommended")
        
        print("=" * 50)
        
        return is_quality_ok, avg_distance, message
        
    except Exception as e:
        return False, None, f"❌ Error during quality check: {str(e)}"

def draw_table_prediction(frame, corners):
    """Draw predicted table corners on frame"""
    if corners is None or len(corners) != 4:
        return frame
    
    # Create a copy to draw on
    result_frame = frame.copy()
    
    # Draw corners as circles
    for i, corner in enumerate(corners):
        cv2.circle(result_frame, tuple(corner), 8, (0, 255, 0), -1)
        cv2.putText(result_frame, f"{i+1}", tuple(corner + 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Draw connecting lines to form table outline
    cv2.polylines(result_frame, [corners], True, (0, 255, 0), 3)
    
    # Add title
    cv2.putText(result_frame, "Predicted Table Location", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return result_frame
def predict_table_location(video_input, selected_model):
    """Main function to predict table location (for visualization purposes)"""
    if not video_input or not selected_model:
        return None, "❌ Please upload a video and select a model.", None
    
    try:
        # 1. Get homography matrix
        result = check_camera_compatibility_full_frame(video_input, selected_model)
        
        if 'error' in result:
            return None, f"❌ Error getting homography: {result['error']}", None
        
        homography_matrix = result['homography_matrix']
        if homography_matrix is None:
            return None, "❌ Could not compute homography matrix.", None
        
        # 2. Get mask corners from selected model
        mask_path = os.path.join("models", selected_model, "mask.png")
        model_corners = get_mask_corners(mask_path)
        
        if model_corners is None:
            return None, "❌ Could not extract corners from model mask.", None
        
        # 3. Extract first frame from input video and save it
        input_frame_path = os.path.join("prediction_outputs", "input_first_frame.png")
        input_frame = extract_first_frame_homo(video_input, input_frame_path)
        if input_frame is None:
            return None, "❌ Could not extract first frame from video.", None
        
        # 4. Transform model corners to input video coordinates
        predicted_corners = transform_points(model_corners, homography_matrix)
        
        if predicted_corners is None:
            return None, "❌ Could not transform corner points.", None

        # 5. Calculate and print distances
        print("\n--- Point Displacement Analysis ---")
        distances, avg_distance = calculate_distances(model_corners, predicted_corners)
        print(f"Points displacement summary: {distances}")
        print("=" * 50)
        
        # 6. Draw prediction on input frame
        result_frame = draw_table_prediction(input_frame, predicted_corners)
        
        # 7. Save result
        output_path = os.path.join("prediction_outputs", "table_prediction.png")
        cv2.imwrite(output_path, result_frame)
        
        # Convert to RGB for display
        result_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
        
        return result_rgb, f"✅ Table prediction completed! Predicted corners: {predicted_corners.tolist()}", output_path
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}", None

# Modified process_video_with_quality_check function
def process_video_with_quality_check(video_file, selected_camera, sensitivity_level, displacement_threshold=30, progress=gr.Progress()):
    """Process video with quality check before heatmap generation"""
    
    # Step 1: Check camera quality first
    progress(0.05, desc="Checking camera quality...")
    is_quality_ok, avg_displacement, quality_message = check_camera_quality(
        video_file, selected_camera, displacement_threshold
    )
    
    if not is_quality_ok:
        # Return quality check failure message (align with your process_video return format)
        return quality_message, None
    
    # Step 2: If quality check passed, proceed with heatmap generation
    progress(0.1, desc="Quality check passed! Starting heatmap generation...")
    alpha_start, alpha_end = map_sensitivity_to_alpha(sensitivity_level)
    
    try:
        # Call your existing process_video function
        status, result_path, download_path = process_video(video_file, selected_camera, alpha_start, alpha_end, progress)
        
        # Combine quality check message with processing result
        final_message = f"{quality_message}\n\n{status}"
        
        return final_message, download_path
        
    except Exception as e:
        error_message = f"{quality_message}\n\n❌ Error during heatmap generation: {str(e)}"
        return error_message, None

def initiate_model_training():
    """Provide guidance for training a new model"""
    guidance = """
    ## 🎓 New Model Training Required
    
    ### 📝 **Next Steps:**
    1. **Prepare Training Data:** Record videos from your current camera position
    2. **Annotation:** You'll need to annotate the table region in your videos
    3. **Training:** Use the model training interface to create a new camera-specific model
    
    ### 📊 **Requirements:**
    - Multiple videos (recommended: 10-20 minutes total)
    - Various lighting conditions
    - Different table occupancy scenarios
    - Consistent camera position
    
    ### ⏱️ **Expected Time:**
    - Data preparation: 30-60 minutes
    - Training: 2-4 hours (depending on hardware)
    
    **Would you like to proceed with creating a new model for your camera setup?**
    """
    return guidance

def get_thumbnail(image_path, size=(160, 90)):
    """Resize image to a fixed thumbnail size"""
    try:
        with Image.open(image_path) as img:
            img.thumbnail(size)
            thumb_path = image_path.replace("first_frame.png", "thumb.png")
            img.save(thumb_path)
            return thumb_path
    except Exception as e:
        print(f"Error resizing image {image_path}: {e}")
        return image_path  # fallback to original
def get_first_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    cap.release()
    if success:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame)
    return None
def get_next_camera_id():
    base_path = "models"
    os.makedirs(base_path, exist_ok=True)
    existing = [d for d in os.listdir(base_path)
                if os.path.isdir(os.path.join(base_path, d)) and d.startswith("cam")]
    nums = [int(d[3:]) for d in existing if d[3:].isdigit()]
    next_num = max(nums) + 1 if nums else 1
    return f"cam{next_num}"

def extract_first_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    cap.release()
    if not success:
        raise RuntimeError("❌ Failed to extract first frame.")
    return frame

def generate_binary_mask(image, points):
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    if len(points) >= 3:
        pts = np.array(points, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
    return mask

def video_to_masked_keyframes(video_path, output_dir, mask, target_size=None):
    """Extract keyframes with transparent background for training"""
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("❌ Could not open video file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    if duration < 5 or duration > 15:
        cap.release()
        raise ValueError("❌ Video must be between 5 and 15 seconds.")

    frame_idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if mask.shape[:2] != frame.shape[:2]:
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        else:
            mask_resized = mask

        # Find bounding box and crop both frame and mask
        coords = cv2.findNonZero(mask_resized)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            cropped_frame = frame[y:y+h, x:x+w]
            cropped_mask = mask_resized[y:y+h, x:x+w]
            
            # Resize both if target size specified
            if target_size is not None:
                cropped_frame = cv2.resize(cropped_frame, target_size)
                cropped_mask = cv2.resize(cropped_mask, target_size)
        else:
            cropped_frame = frame
            cropped_mask = mask_resized
            if target_size is not None:
                cropped_frame = cv2.resize(cropped_frame, target_size)
                cropped_mask = cv2.resize(cropped_mask, target_size)
        
        # Create RGBA image
        h, w = cropped_frame.shape[:2]
        rgba_frame = np.zeros((h, w, 4), dtype=np.uint8)
        rgba_frame[:, :, :3] = cropped_frame
        rgba_frame[:, :, 3] = cropped_mask
        
        # Save as PNG for transparency support
        path = os.path.join(output_dir, f"b{str(saved).zfill(5)}.png")
        cv2.imwrite(path, rgba_frame)
        saved += 1
        frame_idx += 1
    cap.release()
    print(f"✅ Saved {saved} masked frames with transparency to {output_dir}")
    
def apply_mask_and_crop_consistent(input_dir, mask, output_dir, target_size=None):
    """Apply mask and crop with consistent sizing for inference - with transparent background"""
    os.makedirs(output_dir, exist_ok=True)
    
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    input_files = [f for f in sorted(os.listdir(input_dir)) if f.lower().endswith(image_extensions)]
    
    processed_count = 0
    for filename in input_files:
        input_path = os.path.join(input_dir, filename)
        # Change output to PNG to support transparency
        name_without_ext = os.path.splitext(filename)[0]
        output_path = os.path.join(output_dir, f"{name_without_ext}.png")
        
        # Load image
        img = cv2.imread(input_path)
        if img is None:
            continue
            
        # Resize mask to match image if needed
        if mask.shape[:2] != img.shape[:2]:
            mask_resized = cv2.resize(mask, (img.shape[1], img.shape[0]))
        else:
            mask_resized = mask
        
        # Find bounding box and crop both image and mask
        coords = cv2.findNonZero(mask_resized)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            cropped_img = img[y:y+h, x:x+w]
            cropped_mask = mask_resized[y:y+h, x:x+w]
            
            # Resize both image and mask if target size specified
            if target_size is not None:
                cropped_img = cv2.resize(cropped_img, target_size)
                cropped_mask = cv2.resize(cropped_mask, target_size)
        else:
            cropped_img = img
            cropped_mask = mask_resized
            if target_size is not None:
                cropped_img = cv2.resize(cropped_img, target_size)
                cropped_mask = cv2.resize(cropped_mask, target_size)
        
        # Create RGBA image (RGB + Alpha channel)
        h, w = cropped_img.shape[:2]
        rgba_img = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Copy RGB channels
        rgba_img[:, :, :3] = cropped_img
        
        # Set alpha channel: 255 where mask is white, 0 where mask is black
        rgba_img[:, :, 3] = cropped_mask
        
        # Save as PNG to preserve transparency
        cv2.imwrite(output_path, rgba_img)
        processed_count += 1
        
        if processed_count % 50 == 0:
            print(f"Processed {processed_count}/{len(input_files)} images...")
    
    print(f"✅ Saved {processed_count} cropped images with transparency to: {output_dir}")


def train_from_video(video_path, click_points, model_save_path):
    print("📥 Extracting first frame...")
    first_frame = extract_first_frame(video_path)

    print("🧠 Generating binary mask...")
    mask = generate_binary_mask(first_frame, click_points)
    
    # Calculate target size from mask bounding box
    coords = cv2.findNonZero(mask)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        target_size = (w, h)
        print(f"🎯 Target training size: {target_size}")
    else:
        target_size = None
        print("⚠️ No mask region found, using original size")

    print("🎞️ Extracting and masking frames...")
    temp_dir = os.path.join("temp_training", uuid.uuid4().hex, "bmp_frames")
    video_to_masked_keyframes(video_path, temp_dir, mask, target_size)

    print("🤖 Training GMM model...")
    train_files = sorted(glob.glob(os.path.join(temp_dir, "*.png")))
    gmm = GMM(data_dir=temp_dir, train_num=len(train_files))
    gmm.train()

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    gmm.save_model(model_save_path)
    cv2.imwrite(os.path.join(os.path.dirname(model_save_path), "mask.png"), mask)
    cv2.imwrite(os.path.join(os.path.dirname(model_save_path), "first_frame.png"), first_frame)
    
    # Save target size info for inference
    import json
    size_info_path = os.path.join(os.path.dirname(model_save_path), "size_info.json")
    with open(size_info_path, 'w') as f:
        json.dump({"target_size": target_size}, f)
    print(f"💾 Saved size info: {target_size}")

    uuid_folder = os.path.dirname(temp_dir)  # temp_training/<uuid>
    if os.path.exists(uuid_folder):
        try:
            shutil.rmtree(uuid_folder)
            print(f"🧹 Deleted temporary folder: {uuid_folder}")
        except Exception as e:
            print(f"⚠️ Failed to delete temporary folder {uuid_folder}: {e}")
    else:
        print(f"⚠️ Temporary folder not found: {uuid_folder}")
        
    print(f"✅ Training complete. Model saved at {model_save_path}")
#-------------------------------------------------------------------------------------------------

def get_available_views():
    """Get list of available camera models with their thumbnail images"""
    cameras = []
    models_dir = "models"
    
    if not os.path.exists(models_dir):
        print(f"⚠️ Models directory '{models_dir}' does not exist")
        return cameras
        
    for name in os.listdir(models_dir):
        cam_path = os.path.join(models_dir, name)
        if os.path.isdir(cam_path) and name.startswith("cam"):
            first_frame_path = os.path.join(cam_path, "first_frame.png")
            if os.path.exists(first_frame_path):
                thumb_path = get_thumbnail(first_frame_path)  # ← use resized image
                cameras.append({
                    "name": name,
                    "image_path": thumb_path
                })
                print(f"✅ Found camera: {name}")
            else:
                print(f"⚠️ Camera {name} missing first_frame.png")
    
    print(f"📷 Total cameras found: {len(cameras)}")
    return cameras


def load_camera_gallery():
    """Load camera images for gallery display"""
    cameras = get_available_views()
    gallery_data = []
    
    for cam in cameras:
        # Gallery format: (image_path, caption)
        gallery_data.append((cam["image_path"], cam["name"]))
    
    print(f"📋 Gallery data: {gallery_data}")
    return gallery_data

def select_camera(evt: gr.SelectData):
    """Handle camera selection from gallery"""
    cameras = get_available_views()
    if evt.index < len(cameras):
        selected = cameras[evt.index]["name"]
        print(f"🎯 Selected camera: {selected}")
        return selected, selected, gr.update(visible=True)
    return "", "", gr.update(visible=False)

def renumber_camera_folders():
    """Ensure continuous cam numbering like cam1, cam2, ..."""
    models_dir = "models"
    camera_dirs = sorted(
        [d for d in os.listdir(models_dir) if d.startswith("cam")],
        key=lambda x: int(x.replace("cam", ""))
    )

    for i, old_name in enumerate(camera_dirs, start=1):
        new_name = f"cam{i}"
        if old_name != new_name:
            os.rename(
                os.path.join(models_dir, old_name),
                os.path.join(models_dir, new_name)
            )
            print(f"🔄 Renamed {old_name} ➝ {new_name}")

def delete_camera_model(camera_name):
    """Delete a camera model and its folder"""
    cam_path = os.path.join("models", camera_name)
    if os.path.exists(cam_path):
        shutil.rmtree(cam_path)
        renumber_camera_folders()
        print(f"🗑️ Deleted camera model: {camera_name}")
        return f"✅ Deleted {camera_name} successfully!"
    return f"❌ Camera {camera_name} not found!"



def get_camera_data():
    """Return camera data for gallery and dropdown"""
    views = get_available_views()
    choices = [view["name"] for view in views]
    gallery_data = [(view["image_path"], view["name"]) for view in views]
    return choices, gallery_data

def handle_delete_camera(camera_name):
    """Handle camera deletion and return updated UI state"""
    if not camera_name:
        return "No camera selected to delete.", "", gr.update(visible=False), [], []
    
    try:
        # Your existing deletion logic here
        delete_camera_model(camera_name)  # Uncomment and implement this function
        
        # After deletion, refresh the camera data
        choices, gallery_data = get_camera_data()
        
        return (
            f"✅ Camera '{camera_name}' deleted successfully!",
            "",  # Clear selected camera
            gr.update(visible=False),  # Hide delete button
            gallery_data,  # Updated gallery
            gr.update(choices=choices, value=None)  # Updated dropdown
        )
    except Exception as e:
        return f"❌ Error deleting camera: {str(e)}", camera_name, gr.update(visible=True), [], []

    # Also modify the process_video function call to handle the new input:
def map_sensitivity_to_alpha(sensitivity_level):
    """Map sensitivity level to alpha values"""
    mapping = {
        "High": (0.005, 0.0005),    # Highly sensitive
        "Medium": (0.01, 0.0005),   # Medium sensitivity  
        "Low": (0.09, 0.0005)       # Low sensitivity
    }
    return mapping.get(sensitivity_level, (0.01, 0.0005))
    
#-------------------------------------------------------------------------------------------------
def step_1_extract(video_path):
    if video_path is None:
        raise gr.Error("❌ Please upload a video file first.")
    
    temp_dir = "temp_training"
    os.makedirs(temp_dir, exist_ok=True)
    new_path = os.path.join(temp_dir, f"{uuid.uuid4().hex}.mp4")
    shutil.copy(video_path, new_path)
    frame = extract_first_frame(new_path)
    return new_path, frame, "✅ First frame extracted. Now click 4 points to define the table region."

def step_2_train(video_path, input_image, click_data):
    # Validate inputs
    if video_path is None:
        raise gr.Error("❌ No video file found. Please start over.")
    
    if input_image is None:
        raise gr.Error("❌ No image found. Please extract the first frame again.")
    
    if not click_data or not isinstance(click_data, list):
        raise gr.Error("❌ No points selected. Please click exactly 4 points to define the table region.")
    
    # Process click data to get points
    points = []
    try:
        for point in click_data:
            if point and isinstance(point, dict) and 'x' in point and 'y' in point:
                points.append((point['x'], point['y']))
    except Exception as e:
        raise gr.Error(f"❌ Error processing click points: {str(e)}")
    
    if len(points) < 4:
        raise gr.Error(f"❌ Please click exactly 4 points to define the table region. Currently have {len(points)} points.")
    
    try:
        # Get next camera ID
        camera_id = get_next_camera_id()
        cam_dir = os.path.join("models", camera_id)
        model_save_path = os.path.join(cam_dir, "gmm_model.joblib")
        
        # Use the train_from_video function
        train_from_video(video_path, points[:4], model_save_path)
        
        # Cleanup temp video file
        if os.path.exists(video_path):
            os.remove(video_path)
        views = get_available_views()
        gallery_data = [(view["image_path"], view["name"]) for view in views]
        
        return f"✅ Training complete! Model and mask saved under `{camera_id}`", gallery_data

    except Exception as e:
        error_msg = f"❌ Training failed: {str(e)}"
        print(error_msg)  # For debugging

        # Clean up temp video file if error occurs
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
        except:
            pass
            
        views = get_available_views()
        gallery_data = [(view["image_path"], view["name"]) for view in views]
        
        raise gr.Error(error_msg)

def perform_quality_check_only(video_file, selected_camera, displacement_threshold=30):
    """Perform only quality check and return message for display"""
    is_quality_ok, avg_displacement, quality_message = check_camera_quality(
        video_file, selected_camera, displacement_threshold
    )
    return quality_message, gr.update(visible=True)

def reset_all():
    # Clean up video_outputs folder
    video_outputs_dir = "video_outputs"
    if os.path.exists(video_outputs_dir):
        for filename in os.listdir(video_outputs_dir):
            file_path = os.path.join(video_outputs_dir, filename)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    print(f"🗑️ Deleted: {file_path}")
                elif os.path.isdir(file_path):
                    # Clean subdirectories (extracted_frames, masked_frames, output_heatmap)
                    for subfile in os.listdir(file_path):
                        subfile_path = os.path.join(file_path, subfile)
                        if os.path.isfile(subfile_path):
                            os.remove(subfile_path)
                            print(f"🗑️ Deleted: {subfile_path}")
            except Exception as e:
                print(f"⚠️ Failed to delete {file_path}: {e}")
    
    return (
        None,         # video_input
        "",           # status_text
        None,         # download_btn
        "",           # selected_camera
        gr.update(visible=False),  # delete_camera_btn
        "Upload a video to get started.",  # train_status_text
        None,         # train_video_input
        [],           # click_data_store
        gr.update(visible=False),  # image_display
        gr.update(visible=False),  # train_btn
        gr.update(visible=False)   # clear_btn
    )
def create_camera_cards():
    """Return a list of UI blocks (Image + Button) for each camera"""
    views = get_available_views()
    cards = []

    for cam in views:
        with gr.Column(scale=1, min_width=150) as cam_card:
            gr.Image(value=cam["image_path"], label=cam["name"], show_label=True, interactive=False)
            gr.Button(
                value=f"Select {cam['name']}",
                elem_id=f"select_{cam['name']}",
                scale=1
            ).click(
                fn=lambda name=cam["name"]: (name, name, gr.update(visible=True)),
                outputs=[selected_camera, camera_state, delete_camera_btn]
            )
        cards.append(cam_card)

    return cards

# UI
with gr.Blocks(theme=gr.themes.Monochrome(), title="UV Scan - Table Heatmap", css="""
        .orange-radio label {
            color: #ff8c00 !important;
            font-weight: bold;
        }
        .orange-radio input[type="radio"]:checked + label {
            background-color: #ff8c00 !important;
            color: white !important;
            border-radius: 5px;
            padding: 5px 10px;
        }
        """) as demo:
    gr.Markdown("## 🎥 UV Scan – Table Heatmap Generator", elem_classes="panel")
    gr.Markdown("""
    ### 📝 Instructions  
    1. **Upload a video** from your camera.  
    2. **Choose your camera view** from the list.  
    3. Click **Generate Heatmap** to start.
    
    👉 The system will check if your video matches the camera setup before showing the results.
    """)


    with gr.Row(elem_classes="panel"):
        video_input = gr.Video(
            label="📤 Upload or Choose a Sample Video",
            format="mp4",
            value=None,
            sources=["upload"],
            interactive=True
        )
        # Check if video_inputs directory exists before listing files
        sample_videos = []
        if os.path.exists("video_inputs"):
            sample_videos = [
                os.path.join("video_inputs", f)
                for f in sorted(os.listdir("video_inputs"))
                if f.endswith(".mp4")
            ][:3]
        
        if sample_videos:
            examples = gr.Examples(
                examples=sample_videos,
                inputs=video_input,
                label="🧪 Sample Videos"
            )

    # ✅ Professional Camera Selection UI
    with gr.Row():
        with gr.Column(scale=1,elem_classes="panel"):
            with gr.Row():
                gr.Markdown("### 📷 Available Camera Views")
                delete_camera_btn = gr.Button(
                    "🗑️ Delete Selected", 
                    size="sm", 
                    variant="secondary", 
                    visible=False,
                    scale=0,
                    min_width=120
                )
            
            gr.Markdown("*Click on a camera image to select it*")
            
            # Create camera gallery for displaying available cameras (half size)
            camera_gallery = gr.Gallery(
                label="Available Cameras",
                show_label=False,
                elem_id="camera_gallery",
                columns=4,
                rows=2,
                height=300,
                object_fit="contain"
            )
            
            selected_camera = gr.Textbox(label="🎯 Selected Camera", interactive=False, visible=True)
            camera_state = gr.State("")
    
        
        with gr.Column(scale=1,elem_classes="panel"):
            alpha_start_slider = gr.Radio(
                choices=["High", "Medium", "Low"],
                value="Medium",
                label="🎯 Touch Sensitivity Level",
                interactive=True,
                elem_classes="orange-radio"
            )
    with gr.Column(elem_classes="panel"):
        gr.Markdown("### 🔍 Calibration Check")
        quality_status = gr.Markdown("", visible=False)

    with gr.Row(elem_classes="panel"):
        generate_btn = gr.Button("🔥 Generate Heatmap", variant="primary")
        reset_btn = gr.Button("Reset")
        download_btn = gr.File(label="⬇️ Download Results")

    with gr.Row(elem_classes="panel"):
        status_text = gr.Markdown("")

    # 🔄 First frame processing on video upload
    def on_video_upload(video_file):
        if video_file:
            return get_first_frame(video_file)
        return None

    video_input.change(fn=on_video_upload, inputs=video_input, outputs=None)

    # Modified generate button click - removed calibration, added quality check
    generate_btn.click(
        fn=perform_quality_check_only,
        inputs=[video_input, camera_state],
        outputs=[quality_status]  # First updates content, second makes it visible
    ).then(
        fn=process_video_with_quality_check,
        inputs=[video_input, camera_state, alpha_start_slider],
        outputs=[status_text, download_btn]
    )

    # 🗑️ Delete selected camera model
    delete_camera_btn.click(
        fn=handle_delete_camera,
        inputs=[camera_state],
        outputs=[status_text, selected_camera, delete_camera_btn, camera_gallery]
    )

    # Handle camera selection from gallery
    def on_gallery_select(evt: gr.SelectData):
        # Get camera name from the selected index
        views = get_available_views()
        if evt.index < len(views):
            camera_name = views[evt.index]["name"]
            return camera_name, camera_name, gr.update(visible=True)
        return "", "", gr.update(visible=False)
    
    camera_gallery.select(
        fn=on_gallery_select,
        outputs=[selected_camera, camera_state, delete_camera_btn]
    )

    # Load camera data on startup
    def load_cameras():
        views = get_available_views()
        gallery_data = [(view["image_path"], view["name"]) for view in views]
        return gallery_data
    
    # ✅ On load: load camera data
    demo.load(
        fn=load_cameras,
        inputs=[],
        outputs=[camera_gallery],
    )

#---------------------------------------------------------------------------------------------------------------------------------
    gr.HTML("<hr style='border: 1px solid #ccc; margin: 20px 0;'>")
    gr.Markdown("## 🎓 Train Model for New Camera View")
    gr.Markdown("""
    ### 📝 Instructions for Training a New Camera View  
    1. **Upload a video** showing the table from a new camera angle. Make sure the table is **empty**.  
    2. Click **Use First Frame**.  
    3. The first video frame will appear below. **Click on the 4 corners** of the table.  
    4. Click **Train Model** to start training. *(You can scroll up to see the progress)*  
    5. Once done, **refresh the page** to see your new model added at the top. You can then use it to generate a heatmap for this camera view.
    """)

    video_state = gr.State()
    click_data_store = gr.State([])

    with gr.Row():
        train_video_input = gr.Video(label="📥 Upload 5–15 sec Video")
        submit_btn = gr.Button("▶️ Use First Frame")

    image_display = gr.Image(
        label="🖼️ Click 4 points to define table region (click in order)",
        type="numpy",
        interactive=True,
        visible=False
    )
    
    # Training status bar positioned just above the train button
    train_status_text = gr.Textbox(label="📢 Status", interactive=False, value="Upload a video to get started.")
    
    with gr.Row():
        train_btn = gr.Button("🔥 Train GMM", visible=False)
        clear_btn = gr.Button("🔄 Clear Points", visible=False)

    # Initialize camera_gallery (moved up since it's now defined earlier)
    # camera_gallery is now defined above in the camera selection section

    def handle_image_click(evt: gr.SelectData):
        return {"x": evt.index[0], "y": evt.index[1]}

    def collect_clicks(current_clicks, new_click):
        if not isinstance(current_clicks, list):
            current_clicks = []
        
        if new_click and isinstance(new_click, dict):
            current_clicks.append(new_click)
            if len(current_clicks) > 4:
                current_clicks = current_clicks[-4:]
        
        return current_clicks, f"📍 Points selected: {len(current_clicks)}/4"

    def clear_points():
        return [], "📍 Points selected: 0/4"

    # Extract first frame from video
    submit_btn.click(
        fn=lambda: "⏳ Uploading and extracting first frame...",
        inputs=[],
        outputs=train_status_text
    ).then(
        fn=step_1_extract,
        inputs=train_video_input,
        outputs=[video_state, image_display, train_status_text]
    ).then(
        fn=lambda: [gr.update(visible=True), gr.update(visible=True), gr.update(visible=True)],
        outputs=[image_display, train_btn, clear_btn]
    )

    # Handle image clicks with proper data flow
    click_output = gr.JSON(visible=False)
    
    image_display.select(
        fn=handle_image_click,
        outputs=click_output
    ).then(
        fn=collect_clicks,
        inputs=[click_data_store, click_output],
        outputs=[click_data_store, train_status_text]
    )

    # Clear points button
    clear_btn.click(
        fn=clear_points,
        outputs=[click_data_store, train_status_text]
    )

    # Reset button - fixed to handle all components properly
    def reset_all_components():
        # 1. Delete all videos in 'video_outputs'
        output_dir = "video_outputs"
        if os.path.exists(output_dir):
            for f in os.listdir(output_dir):
                file_path = os.path.join(output_dir, f)
                try:
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        print(f"🗑️ Deleted output: {file_path}")
                except Exception as e:
                    print(f"❌ Error deleting file {file_path}: {e}")
    
        # 2. Reload available camera views
        views = get_available_views()
        gallery_data = [(view["image_path"], view["name"]) for view in views]
        
        # 3. Return reset state for all UI components
        return (
            None,  # video_input
            "",    # status_text
            None,  # download_btn
            "",    # selected_camera
            gr.update(visible=False),  # delete_camera_btn
            "Upload a video to get started.",  # train_status_text
            None,  # train_video_input
            [],    # click_data_store
            gr.update(visible=False),  # image_display
            gr.update(visible=False),  # train_btn
            gr.update(visible=False),  # clear_btn
            gallery_data  # camera_gallery
        )

    reset_btn.click(
        fn=reset_all_components,
        inputs=[],
        outputs=[
            video_input,
            status_text,
            download_btn,
            selected_camera,
            delete_camera_btn,
            train_status_text,
            train_video_input,
            click_data_store,
            image_display,
            train_btn,
            clear_btn,
            camera_gallery
        ]
    )

    # Train the model after drawing points
    train_btn.click(
        fn=lambda: "⏳ Starting training process...",
        inputs=[],
        outputs=train_status_text
    ).then(
        fn=step_2_train,
        inputs=[video_state, image_display, click_data_store],
        outputs=[train_status_text, camera_gallery]
    ).then(
        fn=lambda: [[], gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)],
        outputs=[click_data_store, image_display, train_btn, clear_btn]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7862, share=True)