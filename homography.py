import cv2
import numpy as np
from sklearn.metrics import mean_squared_error
import json
import os
import matplotlib.pyplot as plt

class FullFrameHomographyCalibration:
    def __init__(self, similarity_threshold=0.5, homography_threshold=20.0):
        """
        Full frame camera calibration using SIFT features and optional table corners
        """
        self.similarity_threshold = similarity_threshold
        self.homography_threshold = homography_threshold
        self.sift = cv2.SIFT_create(nfeatures=3000)
        

    
    def extract_full_frame_features(self, image):
        """
        Extract features from full frame
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for better feature detection
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Detect keypoints and descriptors
        keypoints, descriptors = self.sift.detectAndCompute(enhanced, None)
        
        return keypoints, descriptors
    
    def find_homography_sift_based(self, current_frame, reference_frame):
        """
        Find homography between full frames using SIFT features
        """
        # Extract features from both frames
        kp1, desc1 = self.extract_full_frame_features(current_frame)
        kp2, desc2 = self.extract_full_frame_features(reference_frame)
        
        if desc1 is None or desc2 is None or len(desc1) < 10 or len(desc2) < 10:
            return None, 0, []
        
        # Match features
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=100)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        try:
            matches = flann.knnMatch(desc1, desc2, k=2)
            
            # Apply ratio test
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)
            
            if len(good_matches) < 15:
                return None, 0, []
            
            # Extract matched points
            dst_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            src_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            # Find homography
            homography, mask = cv2.findHomography(
                src_pts, dst_pts,
                cv2.RANSAC,
                ransacReprojThreshold=self.homography_threshold,
                maxIters=3000,
                confidence=0.99
            )
            
            if homography is not None:
                inliers = np.sum(mask)
                inlier_ratio = inliers / len(good_matches)
                
                # Get inlier matches for visualization
                inlier_matches = []
                for i, match in enumerate(good_matches):
                    if mask[i]:
                        inlier_matches.append(match)
                
                return homography, inlier_ratio, (kp1, kp2, inlier_matches)
 
        except Exception as e:
            print(f"Error in SIFT homography calculation: {e}")
            
        return None, 0, []
    

    
    def create_sift_match_visualization(self, current_frame, reference_frame, match_data, save_path="sift_matches.png"):
        """
        Create visualization showing SIFT feature matches
        """
        if not match_data or len(match_data) < 3:
            print("❌ No match data available for visualization")
            return None
        
        kp1, kp2, matches = match_data
        
        # Draw matches
        match_img = cv2.drawMatches(
            current_frame, kp1,
            reference_frame, kp2,
            matches, None,
            matchColor=(0, 255, 0),
            singlePointColor=(255, 0, 0),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        
        # Add title
        cv2.putText(match_img, f"SIFT Feature Matches ({len(matches)} inliers)", 
                   (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(match_img, "Current Frame", (20, match_img.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(match_img, "Reference Frame", (current_frame.shape[1] + 20, match_img.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Save the visualization
        cv2.imwrite(save_path, match_img)
        print(f"📸 SIFT match visualization saved to: {save_path}")
        
        return match_img
        
    def print_homography_matrix(self, homography):
        """Pretty print the homography matrix"""
        if homography is None:
            print("No homography matrix available")
            return
        
        print("\nHomography Matrix (3x3):")
        print("H = [")
        for row in homography:
            print("  [", end="")
            for i, val in enumerate(row):
                print(f"{val:10.6f}", end="")
                if i < 2:
                    print(", ", end="")
            print("]")
        print("]")
    
    def get_homography_matrix_only(self, current_frame, reference_frame):
        """
        Get only the homography matrix as a 2D array
        """
        try:
            homography, inlier_ratio, *_ = self.find_homography_sift_based(
                current_frame, reference_frame)
            
            if homography is not None and inlier_ratio > 0.3:
                # Return as 2D list for easy serialization
                return homography.tolist() if hasattr(homography, 'tolist') else homography
            else:
                return None
                
        except Exception as e:
            print(f"Error getting homography matrix: {e}")
            return None
    
    
    def evaluate_full_frame_compatibility(self, current_frame, reference_frame):
        """
        Evaluate camera compatibility using SIFT features only
        """
        result = {
            'is_compatible': False,
            'homography': None,
            'inlier_ratio': 0.0,
            'recommendation': 'train_new_model',
            'confidence': 0.0,
            'method_used': 'SIFT'
        }
        
        try:
            print("🔍 Computing SIFT-based homography...")
            
            # SIFT-based homography computation
            homography, inlier_ratio, match_data = self.find_homography_sift_based(
                current_frame, reference_frame)
            
            if homography is not None and inlier_ratio > 0.3:
                print(f"✅ SIFT homography found - Inlier ratio: {inlier_ratio:.3f}")
                
                result.update({
                    'is_compatible': True,
                    'homography': homography,
                    'inlier_ratio': inlier_ratio,
                    'recommendation': 'apply_homography',
                    'confidence': inlier_ratio,
                    'method_used': 'SIFT'
                })
                
                # Create SIFT match visualization
                self.create_sift_match_visualization(
                    current_frame, reference_frame, match_data, "sift_feature_matches.png")
                
                return result
            
            print("❌ SIFT method failed - no reliable homography found")
            result.update({
                'recommendation': 'train_new_model',
                'confidence': 0.8,
                'method_used': 'SIFT'
            })
                
        except Exception as e:
            print(f"Error in compatibility evaluation: {e}")
            result.update({
                'recommendation': 'technical_error',
                'confidence': 0.5,
                'method_used': 'error'
            })
            
        return result
def check_camera_compatibility_full_frame(video_path, selected_camera):
        """
        Check camera compatibility using SIFT features only
        Returns results with homography matrix as 2D array
        """
        # Initialize calibration system
        calibrator = FullFrameHomographyCalibration(
            similarity_threshold=0.5,
            homography_threshold=20.0
        )
        
        # Load reference data
        reference_frame_path = os.path.join("models", selected_camera, "first_frame.png")
        
        if not os.path.exists(reference_frame_path):
            return {
                'error': f"Reference frame not found for {selected_camera}",
                'recommendation': 'train_new_model',
                'homography_matrix': None
            }
        
        # Load reference frame
        reference_frame = cv2.imread(reference_frame_path)
        
        # Extract first frame from input video
        cap = cv2.VideoCapture(video_path)
        ret, current_frame = cap.read()
        cap.release()
        
        if not ret:
            return {
                'error': "Failed to extract frame from video",
                'recommendation': 'check_video_file',
                'homography_matrix': None
            }
        
        print(f"🎥 Loaded frames - Reference: {reference_frame.shape}, Current: {current_frame.shape}")
        
        # Evaluate compatibility using SIFT only
        result = calibrator.evaluate_full_frame_compatibility(current_frame, reference_frame)
        
        # Convert homography to 2D list if it exists
        homography_2d = None
        if result['homography'] is not None:
            homography_2d = result['homography'].tolist() if hasattr(result['homography'], 'tolist') else result['homography']
            
            # Print homography matrix if found
            print(f"\n🎯 Method used: {result['method_used']}")
            calibrator.print_homography_matrix(result['homography'])
        
        # Add homography matrix to result
        result['homography_matrix'] = homography_2d
        
        return result
# def check_camera_compatibility_full_frame(video_path, selected_camera):
#     """
#     Check camera compatibility using SIFT features only
#     """
#     # Initialize calibration system
#     calibrator = FullFrameHomographyCalibration(
#         similarity_threshold=0.5,
#         homography_threshold=20.0
#     )
    
#     # Load reference data
#     reference_frame_path = os.path.join("models", selected_camera, "first_frame.png")
    
#     if not os.path.exists(reference_frame_path):
#         return {
#             'error': f"Reference frame not found for {selected_camera}",
#             'recommendation': 'train_new_model'
#         }
    
#     # Load reference frame
#     reference_frame = cv2.imread(reference_frame_path)
    
#     # Extract first frame from input video
#     cap = cv2.VideoCapture(video_path)
#     ret, current_frame = cap.read()
#     cap.release()
    
#     if not ret:
#         return {
#             'error': "Failed to extract frame from video",
#             'recommendation': 'check_video_file'
#         }
    
#     print(f"🎥 Loaded frames - Reference: {reference_frame.shape}, Current: {current_frame.shape}")
    
#     # Evaluate compatibility using SIFT only
#     result = calibrator.evaluate_full_frame_compatibility(current_frame, reference_frame)
    
#     # Print homography matrix if found
#     if result['homography'] is not None:
#         print(f"\n🎯 Method used: {result['method_used']}")
#         calibrator.print_homography_matrix(result['homography'])
    
#     return result

# import cv2
# import numpy as np
# from sklearn.metrics import mean_squared_error
# import json
# import os
# import matplotlib.pyplot as plt

# class FullFrameHomographyCalibration:
#     def __init__(self, similarity_threshold=0.5, homography_threshold=20.0):
#         """
#         Full frame camera calibration using table corners
#         """
#         self.similarity_threshold = similarity_threshold
#         self.homography_threshold = homography_threshold
#         self.sift = cv2.SIFT_create(nfeatures=3000)
        
#     def get_table_corners_from_mask(self, mask):
#         """
#         Extract 4 table corners from mask
#         """
#         # Find contours
#         contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
#         # Find the largest contour (should be the table)
#         largest_contour = max(contours, key=cv2.contourArea)
        
#         # Approximate to quadrilateral
#         epsilon = 0.02 * cv2.arcLength(largest_contour, True)
#         approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        
#         # If not exactly 4 points, use bounding rectangle
#         if len(approx) != 4:
#             x, y, w, h = cv2.boundingRect(largest_contour)
#             corners = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.float32)
#         else:
#             corners = approx.reshape(-1, 2).astype(np.float32)
        
#         # Sort corners: top-left, top-right, bottom-right, bottom-left
#         corners = self.sort_corners(corners)
#         return corners
    
#     def sort_corners(self, corners):
#         """
#         Sort corners in clockwise order starting from top-left
#         """
#         # Calculate centroid
#         centroid = np.mean(corners, axis=0)
        
#         # Sort by angle from centroid
#         def angle_from_centroid(point):
#             return np.arctan2(point[1] - centroid[1], point[0] - centroid[0])
        
#         # Sort corners by angle
#         sorted_corners = sorted(corners, key=angle_from_centroid)
        
#         # Ensure we start from top-left
#         # Find the corner with minimum sum (top-left usually has smallest x+y)
#         sums = [pt[0] + pt[1] for pt in sorted_corners]
#         min_idx = np.argmin(sums)
        
#         # Reorder to start from top-left
#         ordered_corners = sorted_corners[min_idx:] + sorted_corners[:min_idx]
        
#         return np.array(ordered_corners, dtype=np.float32)
    
#     def extract_full_frame_features(self, image):
#         """
#         Extract features from full frame
#         """
#         gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
#         # Apply CLAHE for better feature detection
#         clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
#         enhanced = clahe.apply(gray)
        
#         # Detect keypoints and descriptors
#         keypoints, descriptors = self.sift.detectAndCompute(enhanced, None)
        
#         return keypoints, descriptors
    
#     def find_homography_full_frame(self, current_frame, reference_frame):
#         """
#         Find homography between full frames
#         """
#         # Extract features from both frames
#         kp1, desc1 = self.extract_full_frame_features(current_frame)
#         kp2, desc2 = self.extract_full_frame_features(reference_frame)
        
#         if desc1 is None or desc2 is None or len(desc1) < 10 or len(desc2) < 10:
#             return None, 0
        
#         # Match features
#         FLANN_INDEX_KDTREE = 1
#         index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
#         search_params = dict(checks=100)
#         flann = cv2.FlannBasedMatcher(index_params, search_params)
        
#         try:
#             matches = flann.knnMatch(desc1, desc2, k=2)
            
#             # Apply ratio test
#             good_matches = []
#             for match_pair in matches:
#                 if len(match_pair) == 2:
#                     m, n = match_pair
#                     if m.distance < 0.75 * n.distance:
#                         good_matches.append(m)
            
#             if len(good_matches) < 15:
#                 return None, 0
            
#             # Extract matched points
#             src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
#             dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
#             # Find homography
#             homography, mask = cv2.findHomography(
#                 src_pts, dst_pts,
#                 cv2.RANSAC,
#                 ransacReprojThreshold=self.homography_threshold,
#                 maxIters=3000,
#                 confidence=0.99
#             )
            
#             if homography is not None:
#                 inliers = np.sum(mask)
#                 inlier_ratio = inliers / len(good_matches)
#                 return homography, inlier_ratio
 
#         except Exception as e:
#             print(f"Error in homography calculation: {e}")
            
#         return None, 0
    
#     def create_table_corner_visualization(self, reference_frame, current_frame, reference_corners, 
#                                         transformed_corners, homography, save_path="table_corners_comparison.png"):
#         """
#         Create side-by-side visualization showing table corners and their connections
#         """
#         # Create copies for drawing
#         ref_vis = reference_frame.copy()
#         curr_vis = current_frame.copy()
        
#         # Define colors for corners (clockwise from top-left)
#         colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0)]  # Red, Green, Blue, Yellow
#         corner_labels = ['TL', 'TR', 'BR', 'BL']
        
#         # Draw corners and labels on reference frame
#         for i, (corner, color, label) in enumerate(zip(reference_corners, colors, corner_labels)):
#             pt = tuple(corner.astype(int))
#             cv2.circle(ref_vis, pt, 10, color, -1)
#             cv2.circle(ref_vis, pt, 12, (255, 255, 255), 2)
#             cv2.putText(ref_vis, label, (pt[0]-10, pt[1]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
#         # Draw table outline on reference frame
#         ref_corners_int = reference_corners.astype(int)
#         cv2.polylines(ref_vis, [ref_corners_int], True, (255, 255, 255), 3)
        
#         # Draw transformed corners on current frame
#         for i, (corner, color, label) in enumerate(zip(transformed_corners, colors, corner_labels)):
#             pt = tuple(corner.astype(int))
#             cv2.circle(curr_vis, pt, 10, color, -1)
#             cv2.circle(curr_vis, pt, 12, (255, 255, 255), 2)
#             cv2.putText(curr_vis, label, (pt[0]-10, pt[1]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
#         # Draw table outline on current frame
#         curr_corners_int = transformed_corners.astype(int)
#         cv2.polylines(curr_vis, [curr_corners_int], True, (255, 255, 255), 3)
        
#         # Create side-by-side visualization
#         h1, w1 = ref_vis.shape[:2]
#         h2, w2 = curr_vis.shape[:2]
        
#         # Make heights equal by padding
#         max_height = max(h1, h2)
#         if h1 < max_height:
#             padding = max_height - h1
#             ref_vis = np.pad(ref_vis, ((0, padding), (0, 0), (0, 0)), mode='constant', constant_values=0)
#         if h2 < max_height:
#             padding = max_height - h2
#             curr_vis = np.pad(curr_vis, ((0, padding), (0, 0), (0, 0)), mode='constant', constant_values=0)
        
#         # Combine images
#         combined = np.hstack([ref_vis, curr_vis])
        
#         # Draw connecting lines between corresponding corners
#         for i, (ref_pt, curr_pt, color) in enumerate(zip(reference_corners, transformed_corners, colors)):
#             start_pt = tuple(ref_pt.astype(int))
#             end_pt = tuple((curr_pt + [w1, 0]).astype(int))  # Shift for right image
#             cv2.line(combined, start_pt, end_pt, color, 2)
        
#         # Add title and info
#         cv2.putText(combined, "Reference Frame", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#         cv2.putText(combined, "Current Frame", (w1 + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
#         # Save the visualization
#         cv2.imwrite(save_path, combined)
#         print(f"📸 Table corner visualization saved to: {save_path}")
        
#         return combined
#     def print_homography_matrix(self, homography):
#         """Pretty print the homography matrix"""
#         if homography is None:
#             print("No homography matrix available")
#             return
        
#         print("\nHomography Matrix (3x3):")
#         print("H = [")
#         for row in homography:
#             print("  [", end="")
#             for i, val in enumerate(row):
#                 print(f"{val:10.6f}", end="")
#                 if i < 2:
#                     print(", ", end="")
#             print("]")
#         print("]")

#     def evaluate_full_frame_compatibility(self, current_frame, reference_frame, mask):
#         """
#         Evaluate camera compatibility using full frames and table corners
#         """
#         result = {
#             'is_compatible': False,
#             'homography': None,
#             'table_corners_ref': None,
#             'table_corners_transformed': None,
#             'inlier_ratio': 0.0,
#             'recommendation': 'train_new_model',
#             'confidence': 0.0
#         }
        
#         try:
#             # Get table corners from mask
#             table_corners = self.get_table_corners_from_mask(mask)
#             print(f'Table points : {table_corners}\n')
#             result['table_corners_ref'] = table_corners
            
#             print(f"🔍 Extracted table corners from mask: {len(table_corners)} corners")
            
#             # Find homography between full frames
#             homography, inlier_ratio = self.find_homography_full_frame(current_frame, reference_frame)
            
#             if homography is not None and inlier_ratio > 0.3:
#                 # Transform table corners using homography
                
#                 print(f'Table points : {average_table_shift}\n')
#                 corners_homogeneous = np.hstack([table_corners, np.ones((4, 1))])
#                 transformed_corners_h = homography @ corners_homogeneous.T
#                 transformed_corners = (transformed_corners_h[:2] / transformed_corners_h[2]).T
                
#                 result['homography'] = homography
#                 result['table_corners_transformed'] = transformed_corners
#                 result['inlier_ratio'] = inlier_ratio
#                 result['is_compatible'] = True
#                 result['recommendation'] = 'apply_homography'
#                 result['confidence'] = inlier_ratio
                
                
#                 print(f"✅ Homography found - Inlier ratio: {inlier_ratio:.3f}")
                
#                 # Create visualization
#                 self.create_table_corner_visualization(
#                     reference_frame, current_frame, 
#                     table_corners, transformed_corners, 
#                     homography, "table_alignment_visualization.png"
#                 )
                
#             else:
                
#                 result['recommendation'] = 'train_new_model'
#                 result['confidence'] = 0.8
#                 print("❌ No reliable homography found")
                
#         except Exception as e:
#             print(f"Error in full frame compatibility evaluation: {e}")
#             result['recommendation'] = 'technical_error'
#             result['confidence'] = 0.5
            
#         return result

# def check_camera_compatibility_full_frame(video_path, selected_camera):
#     """
#     Check camera compatibility using full frames
#     """
#     # Initialize calibration system
#     calibrator = FullFrameHomographyCalibration(
#         similarity_threshold=0.5,
#         homography_threshold=20.0
#     )
    
#     # Load reference data
#     reference_frame_path = os.path.join("models", selected_camera, "first_frame.png")
#     mask_path = os.path.join("models", selected_camera, "mask.png")
    
#     if not os.path.exists(reference_frame_path) or not os.path.exists(mask_path):
#         return {
#             'error': f"Reference data not found for {selected_camera}",
#             'recommendation': 'train_new_model'
#         }
    
#     # Load reference frame and mask
#     reference_frame = cv2.imread(reference_frame_path)
#     mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
#     # Extract first frame from input video
#     cap = cv2.VideoCapture(video_path)
#     ret, current_frame = cap.read()
#     cap.release()
    
#     if not ret:
#         return {
#             'error': "Failed to extract frame from video",
#             'recommendation': 'check_video_file'
#         }
    
#     print(f"🎥 Loaded frames - Reference: {reference_frame.shape}, Current: {current_frame.shape}")
    
#     # Evaluate compatibility
#     result = calibrator.evaluate_full_frame_compatibility(current_frame, reference_frame, mask)
#     # Inside your code after computing the homography
#     if result['homography'] is not None:
#         calibrator.print_homography_matrix(result['homography'])
#     return result
