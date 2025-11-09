import os
import cv2
import glob
import numpy as np
from GMM import GMM
import cv2

def extract_clean_background_with_gmm(input_dir, sample_size=50):
    """
    Extract a clean background frame using GMM-based background subtraction.
    
    Args:
        input_dir: Directory containing input frames (full frames)
        sample_size: Number of frames to sample for background extraction
        
    Returns:
        clean_background: Clean background image (full frame)
    """
    # Find all image files
    test_files = sorted(
        glob.glob(os.path.join(input_dir, '*.jpg')) +
        glob.glob(os.path.join(input_dir, '*.png')) +
        glob.glob(os.path.join(input_dir, '*.bmp'))
    )
    
    if not test_files:
        raise ValueError("No input images found for background extraction.")
    
    # Sample frames evenly across the video
    if len(test_files) > sample_size:
        step = len(test_files) // sample_size
        sampled_files = test_files[::step][:sample_size]
    else:
        sampled_files = test_files
    
    print(f"🔧 Extracting clean background from {len(sampled_files)} frames using GMM method...")
    
    # Initialize MOG2 background subtractor
    background_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
    
    # Process the frames to build the background model
    for i, file_path in enumerate(sampled_files):
        frame = cv2.imread(file_path)
        if frame is None:
            continue
        
        fg_mask = background_subtractor.apply(frame)
        
        # Optionally, remove shadows
        fg_mask[fg_mask == 127] = 0  # Remove shadows
        
        # Process and update clean background image
        if i == 0:
            clean_background = cv2.bitwise_and(frame, frame, mask=fg_mask)
        else:
            clean_background = cv2.addWeighted(clean_background, 0.9, frame, 0.1, 0)
    
    print(f"✅ Clean background extracted using GMM method")
    return clean_background


def extract_clean_background(input_dir, mask_path=None, method='mode', sample_size=50, gmm_threshold=0.000000002):
    """
    Extract a clean background frame from video frames using temporal statistics.
    
    Args:
        input_dir: Directory containing input frames (full frames)
        mask_path: Path to table mask (optional)
        method: 'median', 'mode', or 'mean' for background extraction
        sample_size: Number of frames to sample for background extraction
        
    Returns:
        clean_background: Clean background image (full frame)
        table_mask: Table mask (if provided)
    """
    # Find all image files
    test_files = sorted(
        glob.glob(os.path.join(input_dir, '*.jpg')) +
        glob.glob(os.path.join(input_dir, '*.png')) +
        glob.glob(os.path.join(input_dir, '*.bmp'))
    )
    
    if not test_files:
        raise ValueError("No input images found for background extraction.")
    
    # Sample frames evenly across the video
    if len(test_files) > sample_size:
        step = len(test_files) // sample_size
        sampled_files = test_files[::step][:sample_size]
    else:
        sampled_files = test_files
    
    print(f"🔧 Extracting clean background from {len(sampled_files)} frames using {method} method...")
    
    # Load first frame to get dimensions
    first_frame = cv2.imread(sampled_files[0])
    if first_frame is None:
        raise ValueError(f"Cannot read first frame: {sampled_files[0]}")
    
    h, w, c = first_frame.shape
    
    # Load table mask if provided
    table_mask = None
    if mask_path and os.path.exists(mask_path):
        table_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if table_mask.shape[:2] != (h, w):
            table_mask = cv2.resize(table_mask, (w, h))
        print(f"✅ Loaded table mask from: {mask_path}")
    
    # Collect pixel values across frames
    if method == 'median':
        frame_stack = np.zeros((len(sampled_files), h, w, c), dtype=np.uint8)
        
        for i, file_path in enumerate(sampled_files):
            frame = cv2.imread(file_path)
            if frame is not None and frame.shape == (h, w, c):
                frame_stack[i] = frame
            
            if (i + 1) % 10 == 0:
                print(f"   Loaded {i + 1}/{len(sampled_files)} frames...")
        
        clean_background = np.median(frame_stack, axis=0).astype(np.uint8)
        
    elif method == 'mode':
        frame_stack = np.zeros((len(sampled_files), h, w, c), dtype=np.uint8)
        
        for i, file_path in enumerate(sampled_files):
            frame = cv2.imread(file_path)
            if frame is not None and frame.shape == (h, w, c):
                frame_stack[i] = frame
        
        clean_background = np.zeros((h, w, c), dtype=np.uint8)
        for y in range(h):
            for x in range(w):
                for ch in range(c):
                    pixel_values = frame_stack[:, y, x, ch]
                    unique_vals, counts = np.unique(pixel_values, return_counts=True)
                    clean_background[y, x, ch] = unique_vals[np.argmax(counts)]
            
            if (y + 1) % 50 == 0:
                print(f"   Processed {y + 1}/{h} rows...")
    elif method == 'gmm':
        # Initialize GMM background subtractor
        print(f"Threshold >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>...... : {gmm_threshold}")
        fgbg = cv2.createBackgroundSubtractorMOG2(varThreshold=gmm_threshold, detectShadows=False)
        
        # Accumulate background model
        frame_stack = []
        
        for file_path in sampled_files:
            frame = cv2.imread(file_path)
            if frame is not None and frame.shape == (h, w, c):
                fgmask = fgbg.apply(frame)
                # Remove small motion objects (i.e., small contours)
                fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # Closing small holes
                
                # Mask the background
                clean_background = cv2.bitwise_and(frame, frame, mask=fgmask)
                frame_stack.append(clean_background)
            
            if (len(frame_stack)) % 10 == 0:
                print(f"   Processed {len(frame_stack)}/{len(sampled_files)} frames...")

        # Average the stacked frames to get the final clean background
        clean_background = np.mean(frame_stack, axis=0).astype(np.uint8)
        print(f"✅ Clean background extracted using GMM method")
    else:  # mean
        accumulator = np.zeros((h, w, c), dtype=np.float64)
        valid_count = 0
        
        for file_path in sampled_files:
            frame = cv2.imread(file_path)
            if frame is not None and frame.shape == (h, w, c):
                accumulator += frame.astype(np.float64)
                valid_count += 1
        
        clean_background = (accumulator / valid_count).astype(np.uint8)
    
    print(f"✅ Clean background extracted using {method} method")
    return clean_background, table_mask

def extract_table_from_clean_frame(clean_frame, table_mask):
    """
    Extract table area from clean full frame using mask.
    
    Args:
        clean_frame: Clean background frame (full frame)
        table_mask: Binary mask for table area
        
    Returns:
        clean_table: Extracted clean table area
        table_bbox: Bounding box coordinates (x, y, w, h)
    """
    if table_mask is None:
        raise ValueError("Table mask is required for extracting table area")
    
    # Find table contours
    contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No table region found in mask")
    
    # Get bounding rectangle of the largest contour (table)
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Extract table region from clean frame
    clean_table = clean_frame[y:y+h, x:x+w].copy()
    
    # Create table-specific mask for the cropped region
    table_region_mask = table_mask[y:y+h, x:x+w]
    
    # Apply mask to clean table (set non-table pixels to black or keep original)
    # Option 1: Keep original pixels
    # clean_table = clean_table  # No masking needed if you want to keep everything in bbox
    
    # Option 2: Apply mask (uncomment if you want to mask out non-table areas)
    # clean_table[table_region_mask == 0] = [0, 0, 0]
    
    print(f"✅ Extracted table region: {w}x{h} at position ({x}, {y})")
    return clean_table, (x, y, w, h)

def run_gmm_inference_on_cropped_tables(cropped_input_dir, clean_table, model_path, 
                                       alpha_start=0.01, alpha_end=0.0005):
    """
    Run GMM inference on pre-cropped table images.
    
    Args:
        cropped_input_dir: Directory containing pre-cropped table images
        clean_table: Clean extracted table background (for reference dimensions)
        model_path: Path to trained GMM model
        alpha_start: Starting alpha value for heatmap accumulation
        alpha_end: Ending alpha value for heatmap accumulation
        
    Returns:
        summary_heatmap: Accumulated heatmap for table area
        processed_table: Final processed table with heatmap overlay
    """
    # Find all cropped table image files
    test_files = sorted(
        glob.glob(os.path.join(cropped_input_dir, '*.jpg')) +
        glob.glob(os.path.join(cropped_input_dir, '*.png')) +
        glob.glob(os.path.join(cropped_input_dir, '*.bmp'))
    )
    
    if not test_files:
        raise ValueError("No cropped table images found for GMM inference.")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"GMM model not found at {model_path}")
    
    # Load GMM model
    print("🔧 Loading GMM model and processing cropped table frames...")
    gmm = GMM.load_model(model_path)
    
    # Initialize summary heatmap with clean table dimensions
    table_h, table_w = clean_table.shape[:2]
    summary_heatmap = np.zeros((table_h, table_w), dtype=np.float32)
    
    frame_heatmap = None
    
    # Process each cropped table frame
    for i, file in enumerate(test_files):
        cropped_table = cv2.imread(file)
        if cropped_table is None:
            print(f"⚠️ Warning: Skipped unreadable file {file}")
            continue
        
        # Resize cropped table to match clean table dimensions if needed
        if cropped_table.shape[:2] != (table_h, table_w):
            cropped_table = cv2.resize(cropped_table, (table_w, table_h))
        
        # Run GMM inference directly on cropped table
        _, frame_heatmap = gmm.infer(
            cropped_table, frame_heatmap,
            alpha_start=alpha_start,
            alpha_end=alpha_end,
            table_mask=None  # No mask needed since input is already cropped table
        )
        
        # Accumulate heatmap
        if frame_heatmap is not None:
            summary_heatmap += frame_heatmap
        
        if (i + 1) % 100 == 0:
            print(f"   Processed {i + 1}/{len(test_files)} cropped table frames...")
    
    # Normalize summary heatmap
    if np.max(summary_heatmap) > 0:
        summary_heatmap = summary_heatmap / np.max(summary_heatmap)
    
    # Create processed table with heatmap overlay
    processed_table = create_table_with_heatmap_overlay(clean_table, summary_heatmap)
    
    print(f"✅ GMM inference complete. Processed {len(test_files)} cropped table frames")
    return summary_heatmap, processed_table

def create_table_with_heatmap_overlay(clean_table, summary_heatmap, 
                                    blend_alpha=0.6, colormap=cv2.COLORMAP_JET,
                                    significance_threshold=0.1):
    """
    Create table visualization with heatmap overlay.
    
    Args:
        clean_table: Clean table background
        summary_heatmap: Normalized summary heatmap (0-1)
        blend_alpha: Blending factor for heatmap overlay
        colormap: OpenCV colormap for heatmap
        significance_threshold: Minimum threshold to show heatmap
        
    Returns:
        processed_table: Table with heatmap overlay
    """
    # Apply colormap to heatmap
    heatmap_colored = cv2.applyColorMap((summary_heatmap * 255).astype(np.uint8), colormap)
    
    # Create significance mask
    significant_activity = summary_heatmap > significance_threshold
    
    # Start with clean table
    result = clean_table.copy()
    
    # Blend heatmap only where there's significant activity
    if np.any(significant_activity):
        # Blend the entire image first
        blended = cv2.addWeighted(result, 1 - blend_alpha, heatmap_colored, blend_alpha, 0)
        
        # Apply only to significant regions
        result[significant_activity] = blended[significant_activity]
    
    return result

def merge_table_back_to_full_frame(clean_full_frame, processed_table, table_bbox, table_mask=None):
    """
    Merge the processed table back into the clean full frame.
    
    Args:
        clean_full_frame: Original clean full frame
        processed_table: Processed table with heatmap overlay
        table_bbox: Bounding box coordinates (x, y, w, h)
        table_mask: Optional table mask for precise placement
        
    Returns:
        final_result: Full frame with processed table merged back
    """
    result = clean_full_frame.copy()
    x, y, w, h = table_bbox
    
    # Resize processed table to match bounding box if needed
    if processed_table.shape[:2] != (h, w):
        processed_table_resized = cv2.resize(processed_table, (w, h))
    else:
        processed_table_resized = processed_table
    
    if table_mask is not None:
        # Use mask for precise placement
        table_region_mask = table_mask[y:y+h, x:x+w]
        mask_3channel = cv2.cvtColor(table_region_mask, cv2.COLOR_GRAY2BGR) / 255.0
        
        # Blend using mask
        result[y:y+h, x:x+w] = (
            result[y:y+h, x:x+w] * (1 - mask_3channel) + 
            processed_table_resized * mask_3channel
        ).astype(np.uint8)
        
        # Draw table boundary
        contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(result, [largest_contour], -1, (0, 255, 0), 2)
    else:
        # Simple bounding box replacement
        result[y:y+h, x:x+w] = processed_table_resized
        
        # Draw bounding box
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    return result

def create_heatmap_colorbar(scale_height=400, scale_width=40):
    """
    Create a full-spectrum heatmap colorbar (Red → Yellow → Green → Cyan → Blue).
    Returns a vertical color gradient in BGR format.
    """
    # Create 1-column HSV gradient from 0 (red) to 120 (blue) in hue
    hsv = np.zeros((scale_height, 1, 3), dtype=np.uint8)
    for i in range(scale_height):
        hue = int(120 * (1 - i / (scale_height - 1)))  # Hue: 0=red, 60=green, 120=blue
        hsv[i, 0] = [hue, 255, 255]

    # Convert HSV to BGR
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    bgr_flipped = np.flipud(bgr)

    # Expand to full width
    colorbar = np.repeat(bgr_flipped, scale_width, axis=1)  # Shape: (H, W, 3)
    return colorbar
    
# Corrected image processing pipeline
def create_summary_with_scale(summary_image, output_dir=None):
    """
    Add heatmap scale to the summary image (center-right position, 80% height).
    Creates a gradient scale bar and adds red/blue labels with white text.
    
    Args:
        summary_image: Final summary image
        output_dir: Output directory (not used, kept for compatibility)
        
    Returns:
        summary_with_scale: Summary image with scale overlay and labels
    """
    result = summary_image.copy()
    height, width = result.shape[:2]

    # Create gradient scale bar
    scale_height = int(height * 0.6)  # 60% of image height
    scale_width = 30  # Width of the scale bar
    
    # Create gradient from blue (low) to red (high)
    # gradient = np.zeros((scale_height, scale_width, 3), dtype=np.uint8)
    # for i in range(scale_height):
    #     # Interpolate from blue to red
    #     ratio = i / (scale_height - 1)
    #     # Blue to Red gradient (BGR format)
    #     blue_val = int(255 * (1 - ratio))
    #     red_val = int(255 * ratio)
    #     gradient[i, :] = [blue_val, 0, red_val]
    gradient = create_heatmap_colorbar(scale_height=scale_height, scale_width=scale_width)
    # Position scale bar on center-right
    scale_x_offset = width - scale_width - 50
    scale_y_offset = (height - scale_height) // 2

    
    # Place gradient scale bar on the image
    result[scale_y_offset:scale_y_offset + scale_height, 
           scale_x_offset:scale_x_offset + scale_width] = gradient
    
    # Add white border around scale bar
    cv2.rectangle(result, 
                 (scale_x_offset - 2, scale_y_offset - 2), 
                 (scale_x_offset + scale_width + 2, scale_y_offset + scale_height + 2), 
                 (255, 255, 255), 2)

    # Add red label at top with white text (separate from scale)
    label_height = 35
    label_width = 150
    
    # Position red label at top, to the left of heatmap scale
    red_label_x = scale_x_offset - label_width - 30
    red_label_y = scale_y_offset - 10
    
    # Ensure label stays within image bounds
    if red_label_x < 0:
        red_label_x = 10
    
    # Draw red background
    cv2.rectangle(result, 
                 (red_label_x, red_label_y), 
                 (red_label_x + label_width, red_label_y + label_height), 
                 (0, 0, 255), -1)  # Red color in BGR
    
    # Add white text on red label
    cv2.putText(result, "MOST ACTIVITY", 
               (red_label_x + 8, red_label_y + 22), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)  # White text
    
    # Add blue label at bottom with white text
    blue_label_x = scale_x_offset - label_width - 30
    blue_label_y = scale_y_offset + scale_height - label_height + 10
    
    # Ensure label stays within image bounds
    if blue_label_x < 0:
        blue_label_x = 10
    
    # Draw blue background
    cv2.rectangle(result, 
                 (blue_label_x, blue_label_y), 
                 (blue_label_x + label_width, blue_label_y + label_height), 
                 (255, 0, 0), -1)  # Blue color in BGR
    
    # Add white text on blue label
    cv2.putText(result, "LEAST ACTIVITY", 
               (blue_label_x + 12, blue_label_y + 22), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)  # White text

    return result
    
def run_complete_gmm_workflow_with_cropped_input(full_frame_dir, cropped_input_dir, output_dir, mask_path, model_path="gmm_model.joblib", alpha_start=0.01, alpha_end=0.0005,background_method='mode', sample_size=50, gmm_threshold=0.000000002):
    """
    Complete workflow: Extract clean full frame -> Extract table -> Apply GMM on cropped inputs -> Merge back
    
    Args:
        full_frame_dir: Directory containing full frames (for clean background extraction)
        cropped_input_dir: Directory containing pre-cropped table images (for GMM inference)
        output_dir: Output directory for results
        mask_path: Path to table mask
        model_path: Path to trained GMM model
        alpha_start: Starting alpha for GMM inference
        alpha_end: Ending alpha for GMM inference  
        background_method: Method for background extraction
        sample_size: Number of frames for background extraction
        
    Returns:
        final_result: Complete result with processed table in full frame context
        summary_heatmap: Raw heatmap data
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Extract clean full frame background from full frames
    print("🚀 Step 1: Extracting clean full frame background...")
    clean_full_frame, table_mask = extract_clean_background(
        full_frame_dir, mask_path, method=background_method, sample_size=sample_size, gmm_threshold=0.000000002)
    
    if table_mask is None:
        raise ValueError("Table mask is required for this workflow")
    
    # Save clean full frame
    clean_full_path = os.path.join(output_dir, "clean_full_frame.png")
    cv2.imwrite(clean_full_path, clean_full_frame)
    print(f"✅ Clean full frame saved to: {clean_full_path}")
    
    # Step 2: Extract table area from clean frame
    print("🚀 Step 2: Extracting table area from clean frame...")
    clean_table, table_bbox = extract_table_from_clean_frame(clean_full_frame, table_mask)
    
    # Save clean table
    clean_table_path = os.path.join(output_dir, "clean_table_extracted.png")
    cv2.imwrite(clean_table_path, clean_table)
    print(f"✅ Clean extracted table saved to: {clean_table_path}")
    
    # Step 3: Run GMM inference on pre-cropped table images
    print("🚀 Step 3: Running GMM inference on pre-cropped table images...")
    summary_heatmap, processed_table = run_gmm_inference_on_cropped_tables(
        cropped_input_dir, clean_table, model_path, alpha_start, alpha_end
    )
    
    # Save processed table
    processed_table_path = os.path.join(output_dir, "processed_table_with_heatmap.png")
    cv2.imwrite(processed_table_path, processed_table)
    print(f"✅ Processed table saved to: {processed_table_path}")
    
    # Step 4: Merge processed table back to full frame
    print("🚀 Step 4: Merging processed table back to full frame...")
    final_result = merge_table_back_to_full_frame(
        clean_full_frame, processed_table, table_bbox, table_mask
    )
    
    # Save final result
    final_result_path = os.path.join(output_dir, "final_result_full_frame.png")
    cv2.imwrite(final_result_path, final_result)
    print(f"✅ Final result saved to: {final_result_path}")
    
    # Save heatmap data
    heatmap_data_path = os.path.join(output_dir, "summary_heatmap.npy")
    np.save(heatmap_data_path, summary_heatmap)
    print(f"✅ Raw heatmap data saved to: {heatmap_data_path}")

    summary_with_scale = create_summary_with_scale(final_result, output_dir)
    
    # CORRECTED: Save the summary with scale
    final_summary_path = os.path.join(output_dir, "activity_summary_with_scale.png")
    cv2.imwrite(final_summary_path, summary_with_scale)
    print(f"✅ Final summary with scale saved to: {final_summary_path}")
    
    
    print("🎉 Complete GMM workflow with cropped input finished successfully!")
    return final_result, summary_heatmap

