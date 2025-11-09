

# import os
# import cv2
# import numpy as np
# import time

# def find_file_by_basename(folder, base_name):
#     """
#     Look for a file in `folder` with the given base name and one of the valid extensions.
#     Returns the full path if found, otherwise None.
#     """
#     for ext in ['.jpg', '.png', '.bmp']:
#         path = os.path.join(folder, base_name + ext)
#         if os.path.exists(path):
#             return path
#     return None

# def compose_final_video(mask_path, frames_folder, extracted_frames_folder, output_path, heatmap_scale_path, fps=24):
#     written_count = 0

#     # Force output to .mp4
#     if not output_path.endswith(".mp4"):
#         output_path = os.path.splitext(output_path)[0] + ".mp4"

#     # Load and validate mask
#     mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
#     if mask is None:
#         raise ValueError(f"Mask not found at {mask_path}")
#     _, binary_mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
#     height, width = binary_mask.shape
#     if width == 0 or height == 0:
#         raise ValueError(f"Invalid video dimensions: {width}x{height}")

#     # Find table contour
#     contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if not contours:
#         raise ValueError("No white area found in mask")
#     table_contour = max(contours, key=cv2.contourArea)
#     x, y, w, h = cv2.boundingRect(table_contour)

#     # Init VideoWriter for MP4 using H.264-compatible codec
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
#     if not video_writer.isOpened():
#         raise IOError("Failed to initialize VideoWriter. Check codec or file path.")

#     # Match frames by base name
#     heatmap_files = [f for f in os.listdir(frames_folder) if f.lower().endswith(('.jpg', '.png', '.bmp'))]
#     original_files = [f for f in os.listdir(extracted_frames_folder) if f.lower().endswith(('.jpg', '.png', '.bmp'))]
#     heatmap_set = set(os.path.splitext(f)[0] for f in heatmap_files)
#     original_set = set(os.path.splitext(f)[0] for f in original_files)
#     common_frame_names = sorted(heatmap_set & original_set)

#     matched_pairs = []
#     for name in common_frame_names:
#         h_path = find_file_by_basename(frames_folder, name)
#         o_path = find_file_by_basename(extracted_frames_folder, name)
#         if h_path and o_path:
#             matched_pairs.append((h_path, o_path))

#     if not matched_pairs:
#         raise ValueError("No matching frame pairs found to process.")

#     # Process and write each frame
#     for heatmap_path, original_path in matched_pairs:
#         # Load heatmap with potential transparency support
#         heatmap = cv2.imread(heatmap_path, cv2.IMREAD_UNCHANGED)
#         original = cv2.imread(original_path)

#         if heatmap is None or original is None:
#             print(f"Warning: Skipped unreadable frame pair: {heatmap_path}, {original_path}")
#             continue

#         # Handle transparency if heatmap has alpha channel
#         if len(heatmap.shape) == 3 and heatmap.shape[2] == 4:
#             # Extract RGB and alpha channels
#             heatmap_rgb = heatmap[:, :, :3]
#             alpha_channel = heatmap[:, :, 3]
            
#             # Scale heatmap if needed (keeping your original scaling logic)
#             ph, pw = heatmap_rgb.shape[:2]
#             if pw > w or ph > h:
#                 scale = min(w / pw, h / ph)
#                 heatmap_rgb = cv2.resize(heatmap_rgb, (int(pw * scale), int(ph * scale)))
#                 alpha_channel = cv2.resize(alpha_channel, (int(pw * scale), int(ph * scale)))
#                 pw, ph = heatmap_rgb.shape[1], heatmap_rgb.shape[0]
            
#             # Calculate position (keeping your original positioning logic)
#             x_offset = x + (w - pw) // 2
#             y_offset = y + (h - ph) // 2
            
#             # Start with original frame
#             result = original.copy()
            
#             # Apply transparent overlay only where alpha > 0
#             alpha_mask = alpha_channel > 0
#             if np.any(alpha_mask):
#                 # Normalize alpha to 0-1 range
#                 alpha_normalized = alpha_channel.astype(np.float32) / 255.0
                
#                 # Get the region where we'll place the heatmap
#                 target_region = result[y_offset:y_offset+ph, x_offset:x_offset+pw]
                
#                 # Apply alpha blending
#                 for c in range(3):
#                     target_region[:, :, c] = np.where(
#                         alpha_mask,
#                         (1 - alpha_normalized) * target_region[:, :, c] + alpha_normalized * heatmap_rgb[:, :, c],
#                         target_region[:, :, c]
#                     )
                
#                 # Place the blended region back
#                 result[y_offset:y_offset+ph, x_offset:x_offset+pw] = target_region
            
#         else:
#             # No transparency - use your original logic
#             ph, pw = heatmap.shape[:2]
#             if pw > w or ph > h:
#                 scale = min(w / pw, h / ph)
#                 heatmap = cv2.resize(heatmap, (int(pw * scale), int(ph * scale)))
#                 pw, ph = heatmap.shape[1], heatmap.shape[0]

#             x_offset = x + (w - pw) // 2
#             y_offset = y + (h - ph) // 2

#             result = original.copy()
#             result[y_offset:y_offset+ph, x_offset:x_offset+pw] = heatmap

#         # Draw table contour (keeping your original feature)
#         cv2.drawContours(result, [table_contour], -1, (0, 255, 0), 2)

#         if result.shape[:2] != (height, width):
#             print(f"Warning: Skipped frame due to dimension mismatch ({result.shape[1]}x{result.shape[0]})")
#             continue

#         video_writer.write(result)
#         written_count += 1

#         if written_count % 500 == 0:
#             print(f"Written {written_count} frames...")

#     video_writer.release()

#     # Allow flush time before checking size
#     time.sleep(1)
#     print(f"[Video] Final video saved to: {output_path}")
#     print(f"[Video] Total frames written: {written_count}")

#     final_size = os.path.getsize(output_path)
#     print(f"[Video] Final file size: {final_size / (1024 * 1024):.2f} MB")

#     if final_size == 0:
#         raise IOError("❌ Output video file is empty. Something went wrong during writing.")
import os
import cv2
import numpy as np
import time

def find_file_by_basename(folder, base_name):
    """
    Look for a file in `folder` with the given base name and one of the valid extensions.
    Returns the full path if found, otherwise None.
    """
    for ext in ['.jpg', '.png', '.bmp']:
        path = os.path.join(folder, base_name + ext)
        if os.path.exists(path):
            return path
    return None

def compose_final_video(mask_path, frames_folder, extracted_frames_folder, output_path, heatmap_scale_path, fps=24):
    written_count = 0

    # Force output to .mp4
    if not output_path.endswith(".mp4"):
        output_path = os.path.splitext(output_path)[0] + ".mp4"

    # Load and validate mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Mask not found at {mask_path}")
    _, binary_mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
    height, width = binary_mask.shape
    if width == 0 or height == 0:
        raise ValueError(f"Invalid video dimensions: {width}x{height}")

    # Load and prepare heatmap scale
    heatmap_scale = None
    scale_width, scale_height = 0, 0
    scale_x_offset, scale_y_offset = 0, 0
    
    if heatmap_scale_path and os.path.exists(heatmap_scale_path):
        heatmap_scale = cv2.imread(heatmap_scale_path, cv2.IMREAD_UNCHANGED)
        if heatmap_scale is not None:
            # Calculate target height (50% of video height)
            target_height = int(height * 0.75)
            
            # Get original scale dimensions
            original_scale_height, original_scale_width = heatmap_scale.shape[:2]
            
            # Calculate scale factor to achieve target height while maintaining aspect ratio
            scale_factor = target_height / original_scale_height
            scale_width = int(original_scale_width * scale_factor)
            scale_height = target_height
            
            # Resize the heatmap scale
            heatmap_scale = cv2.resize(heatmap_scale, (scale_width, scale_height))
            
            # Calculate position for center-right placement
            scale_x_offset = width - scale_width - 10  # 10 pixels margin from right edge
            scale_y_offset = (height - scale_height) // 2  # Center vertically
            
            print(f"Heatmap scale loaded and resized to {scale_width}x{scale_height}")
            print(f"Scale will be placed at position ({scale_x_offset}, {scale_y_offset})")

    # Find table contour
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No white area found in mask")
    table_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(table_contour)

    # Init VideoWriter for MP4 using H.264-compatible codec
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        raise IOError("Failed to initialize VideoWriter. Check codec or file path.")

    # Match frames by base name
    heatmap_files = [f for f in os.listdir(frames_folder) if f.lower().endswith(('.jpg', '.png', '.bmp'))]
    original_files = [f for f in os.listdir(extracted_frames_folder) if f.lower().endswith(('.jpg', '.png', '.bmp'))]
    heatmap_set = set(os.path.splitext(f)[0] for f in heatmap_files)
    original_set = set(os.path.splitext(f)[0] for f in original_files)
    common_frame_names = sorted(heatmap_set & original_set)

    matched_pairs = []
    for name in common_frame_names:
        h_path = find_file_by_basename(frames_folder, name)
        o_path = find_file_by_basename(extracted_frames_folder, name)
        if h_path and o_path:
            matched_pairs.append((h_path, o_path))

    if not matched_pairs:
        raise ValueError("No matching frame pairs found to process.")

    # Process and write each frame
    for heatmap_path, original_path in matched_pairs:
        # Load heatmap with potential transparency support
        heatmap = cv2.imread(heatmap_path, cv2.IMREAD_UNCHANGED)
        original = cv2.imread(original_path)

        if heatmap is None or original is None:
            print(f"Warning: Skipped unreadable frame pair: {heatmap_path}, {original_path}")
            continue

        # Handle transparency if heatmap has alpha channel
        if len(heatmap.shape) == 3 and heatmap.shape[2] == 4:
            # Extract RGB and alpha channels
            heatmap_rgb = heatmap[:, :, :3]
            alpha_channel = heatmap[:, :, 3]
            
            # Scale heatmap if needed (keeping your original scaling logic)
            ph, pw = heatmap_rgb.shape[:2]
            if pw > w or ph > h:
                scale = min(w / pw, h / ph)
                heatmap_rgb = cv2.resize(heatmap_rgb, (int(pw * scale), int(ph * scale)))
                alpha_channel = cv2.resize(alpha_channel, (int(pw * scale), int(ph * scale)))
                pw, ph = heatmap_rgb.shape[1], heatmap_rgb.shape[0]
            
            # Calculate position (keeping your original positioning logic)
            x_offset = x + (w - pw) // 2
            y_offset = y + (h - ph) // 2
            
            # Start with original frame
            result = original.copy()
            
            # Apply transparent overlay only where alpha > 0
            alpha_mask = alpha_channel > 0
            if np.any(alpha_mask):
                # Normalize alpha to 0-1 range
                alpha_normalized = alpha_channel.astype(np.float32) / 255.0
                
                # Get the region where we'll place the heatmap
                target_region = result[y_offset:y_offset+ph, x_offset:x_offset+pw]
                
                # Apply alpha blending
                for c in range(3):
                    target_region[:, :, c] = np.where(
                        alpha_mask,
                        (1 - alpha_normalized) * target_region[:, :, c] + alpha_normalized * heatmap_rgb[:, :, c],
                        target_region[:, :, c]
                    )
                
                # Place the blended region back
                result[y_offset:y_offset+ph, x_offset:x_offset+pw] = target_region
            
        else:
            # No transparency - use your original logic
            ph, pw = heatmap.shape[:2]
            if pw > w or ph > h:
                scale = min(w / pw, h / ph)
                heatmap = cv2.resize(heatmap, (int(pw * scale), int(ph * scale)))
                pw, ph = heatmap.shape[1], heatmap.shape[0]

            x_offset = x + (w - pw) // 2
            y_offset = y + (h - ph) // 2

            result = original.copy()
            result[y_offset:y_offset+ph, x_offset:x_offset+pw] = heatmap

        # Draw table contour (keeping your original feature)
        cv2.drawContours(result, [table_contour], -1, (0, 255, 0), 2)

        # Add heatmap scale overlay at center-right
        if heatmap_scale is not None:
            # Ensure the scale fits within the frame boundaries
            end_x = min(scale_x_offset + scale_width, width)
            end_y = min(scale_y_offset + scale_height, height)
            actual_scale_width = end_x - scale_x_offset
            actual_scale_height = end_y - scale_y_offset
            
            if actual_scale_width > 0 and actual_scale_height > 0:
                # Get the portion of the scale that fits
                scale_portion = heatmap_scale[:actual_scale_height, :actual_scale_width]
                
                # Handle transparency for heatmap scale
                if len(scale_portion.shape) == 3 and scale_portion.shape[2] == 4:
                    # Scale has alpha channel
                    scale_rgb = scale_portion[:, :, :3]
                    scale_alpha = scale_portion[:, :, 3]
                    scale_alpha_normalized = scale_alpha.astype(np.float32) / 255.0
                    
                    # Get target region
                    target_region = result[scale_y_offset:end_y, scale_x_offset:end_x]
                    
                    # Apply alpha blending
                    for c in range(3):
                        target_region[:, :, c] = (
                            (1 - scale_alpha_normalized) * target_region[:, :, c] + 
                            scale_alpha_normalized * scale_rgb[:, :, c]
                        )
                    
                    result[scale_y_offset:end_y, scale_x_offset:end_x] = target_region
                else:
                    # No alpha channel, direct overlay
                    result[scale_y_offset:end_y, scale_x_offset:end_x] = scale_portion

        if result.shape[:2] != (height, width):
            print(f"Warning: Skipped frame due to dimension mismatch ({result.shape[1]}x{result.shape[0]})")
            continue

        video_writer.write(result)
        written_count += 1

        if written_count % 500 == 0:
            print(f"Written {written_count} frames...")

    video_writer.release()

    # Allow flush time before checking size
    time.sleep(1)
    print(f"[Video] Final video saved to: {output_path}")
    print(f"[Video] Total frames written: {written_count}")

    final_size = os.path.getsize(output_path)
    print(f"[Video] Final file size: {final_size / (1024 * 1024):.2f} MB")

    if final_size == 0:
        raise IOError("❌ Output video file is empty. Something went wrong during writing.")