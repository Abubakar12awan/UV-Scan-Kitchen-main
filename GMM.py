import numpy as np
import cv2 as cv
import os
from numpy.linalg import norm, inv
from scipy.stats import multivariate_normal as mv_norm
import joblib  # or import pickle
import os
import torch
from torch.distributions import MultivariateNormal
import torch.nn.functional as F
init_weight = [0.7, 0.11, 0.1, 0.09]
init_u = np.zeros(3)
# initial Covariance matrix
init_sigma = 225*np.eye(3)
init_alpha = 0.05

class GMM():
    def __init__(self, data_dir, train_num, alpha=init_alpha):
        self.data_dir = data_dir
        self.train_num = train_num
        self.alpha = alpha
        self.img_shape = None

        self.weight = None
        self.mu = None
        self.sigma = None
        self.K = None
        self.B = None

    def check(self, pixel, mu, sigma):
        '''
        Check whether a pixel matches a Gaussian distribution.
        Matching means the Mahalanobis distance is less than 2.5.
        '''
        # Convert to torch tensors on same device
        if isinstance(mu, np.ndarray):
            mu = torch.from_numpy(mu).float()
        if isinstance(sigma, np.ndarray):
            sigma = torch.from_numpy(sigma).float()
        if isinstance(pixel, np.ndarray):
            pixel = torch.from_numpy(pixel).float()
        
        # Ensure all are on the same device
        device = mu.device
        pixel = pixel.to(device)
        sigma = sigma.to(device)

        # Compute Mahalanobis distance
        delta = pixel - mu
        sigma_inv = torch.linalg.inv(sigma)
        d_squared = delta @ sigma_inv @ delta
        d = torch.sqrt(d_squared + 1e-5)

        return d.item() < 0.1
        
    def rgba_to_rgb_for_processing(image_path):
        img = cv.imread(image_path, cv.IMREAD_UNCHANGED)
        
        if img.shape[2] == 4:  # RGBA
            # Create white background
            rgb_img = np.ones((img.shape[0], img.shape[1], 3), dtype=np.uint8) * 255
            
            # Alpha blending: blend with white background
            alpha = img[:, :, 3:4] / 255.0
            rgb_img = rgb_img * (1 - alpha) + img[:, :, :3] * alpha
            
            return rgb_img.astype(np.uint8)
        else:
            return img

    
    def train(self, K=4):
        '''
        train model with GPU acceleration
        '''
        self.K = K
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        file_list = []
        for i in range(self.train_num):
            file_name = os.path.join(self.data_dir, 'b%05d' % i + '.png')
            file_list.append(file_name)

        # Initialize with first image
        img_init = cv.imread(file_list[0])
        img_shape = img_shape = img_init.shape
        self.img_shape = img_shape
        height, width, channels = img_shape
        
        # Initialize model parameters on GPU
        self.weight = torch.full((height, width, K), 1.0/K, 
                            dtype=torch.float32, device=device)
        self.mu = torch.zeros(height, width, K, 3, 
                        dtype=torch.float32, device=device)
        self.sigma = torch.zeros(height, width, K, 3, 3, 
                            dtype=torch.float32, device=device)
        self.B = torch.ones((height, width), 
                        dtype=torch.int32, device=device)
        
        # Initialize mu with first image values
        img_tensor = torch.from_numpy(img_init).float().to(device)
        for k in range(K):
            self.mu[:, :, k, :] = img_tensor
        
        # Initialize sigma with identity matrix * 225
        self.sigma[:] = torch.eye(3, device=device) * 225
        
        # Training loop
        for file in file_list:
            print('training:{}'.format(file))
            img = cv.imread(file)
            img_tensor = torch.from_numpy(img).float().to(device)  # (H,W,3)
            
            # Check matches for all pixels
            matches = torch.full((height, width), -1, dtype=torch.long, device=device)
            
            for k in range(K):
                # Calculate Mahalanobis distance for each distribution
                delta = img_tensor.unsqueeze(2) - self.mu  # (H,W,K,3)
                sigma_inv = torch.linalg.inv(self.sigma)  # (H,W,K,3,3)
                
                # Compute (x-μ)T Σ^-1 (x-μ)
                temp = torch.einsum('hwki,hwkij->hwkj', delta, sigma_inv)
                mahalanobis = torch.sqrt(torch.einsum('hwki,hwki->hwk', temp, delta))
                
                # Update matches where distance < 2.5 and not already matched
                match_mask = (mahalanobis[:,:,k] < 2.5) & (matches == -1)
                matches[match_mask] = k
            
            # Process matched pixels
            for k in range(K):
                # Get mask for current distribution matches
                mask = matches == k
                if mask.any():
                    # Get matched pixels
                    matched_pixels = img_tensor[mask]  # (N,3)
                    matched_mu = self.mu[:,:,k,:][mask]  # (N,3)
                    matched_sigma = self.sigma[:,:,k,:,:][mask]  # (N,3,3)
                    
                    try:
                        # Create multivariate normal distribution
                        mvn = MultivariateNormal(matched_mu, 
                                            covariance_matrix=matched_sigma)
                        
                        # Calculate rho
                        rho = self.alpha * torch.exp(mvn.log_prob(matched_pixels))
                        
                        # Update weights
                        self.weight[:,:,k][mask] = (1 - self.alpha) * self.weight[:,:,k][mask] + self.alpha
                        
                        # Update mu
                        delta = matched_pixels - matched_mu
                        self.mu[:,:,k,:][mask] += rho.unsqueeze(1) * delta
                        
                        # Update sigma
                        delta_outer = torch.einsum('bi,bj->bij', delta, delta)
                        sigma_update = rho.unsqueeze(1).unsqueeze(2) * (delta_outer - matched_sigma)
                        self.sigma[:,:,k,:,:][mask] += sigma_update
                        
                    except RuntimeError as e:
                        print(f"Error updating distribution {k}: {e}")
                        continue
            
            # Process non-matched pixels
            non_matched = matches == -1
            if non_matched.any():
                # Find least probable distribution for each non-matched pixel
                weight_non_matched = self.weight[non_matched]  # shape: (N, K)
                min_weight_idx = torch.argmin(weight_non_matched, dim=1)  # shape: (N,)
                
                # Create flat indices of non-matched pixels
                non_matched_indices = non_matched.nonzero(as_tuple=False)  # shape: (N, 2)

                for k in range(K):
                    # Find positions where min_weight_idx == k
                    k_mask = (min_weight_idx == k)
                    if k_mask.any():
                        selected_indices = non_matched_indices[k_mask]  # shape: (M, 2)
                        y_idx = selected_indices[:, 0]
                        x_idx = selected_indices[:, 1]
                        
                        # Update mu and sigma
                        self.mu[y_idx, x_idx, k, :] = img_tensor[y_idx, x_idx]
                        self.sigma[y_idx, x_idx, k, :, :] = torch.eye(3, device=device) * 225
            
            # Convert to numpy for reordering and debug prints
            weight_np = self.weight.cpu().numpy()
            mu_np = self.mu.cpu().numpy()
            sigma_np = self.sigma.cpu().numpy()
            B_np = self.B.cpu().numpy()
            
            print('img:{}'.format(img[100][100]))
            print('weight:{}'.format(weight_np[100][100]))
        
        # Update numpy arrays for reorder
        self.weight = weight_np
        self.mu = mu_np
        self.sigma = sigma_np
        self.B = B_np
        
        self.reorder()
        for i in range(self.K):
            print('u:{}'.format(self.mu[100][100][i]))
        
        # Move back to GPU for next iteration
        self.weight = torch.from_numpy(self.weight).to(device)
        self.mu = torch.from_numpy(self.mu).to(device)
        self.sigma = torch.from_numpy(self.sigma).to(device)
        self.B = torch.from_numpy(self.B).to(device)

    def save_model(self, file_path):
        """
        Save the trained model to a file
        """
        # Only make directories if there is a directory in the path
        dir_name = os.path.dirname(file_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        joblib.dump({
            'weight': self.weight,
            'mu': self.mu,
            'sigma': self.sigma,
            'K': self.K,
            'B': self.B,
            'img_shape': self.img_shape,
            'alpha': self.alpha,
            'data_dir': self.data_dir,
            'train_num': self.train_num
        }, file_path)

        print(f"Model saved to {file_path}")

    @classmethod
    def load_model(cls, file_path):
        """
        Load a trained model from file
        """
        data = joblib.load(file_path)
        
        # Create new instance
        gmm = cls(data['data_dir'], data['train_num'], data['alpha'])
        
        # Restore all attributes
        gmm.weight = data['weight']
        gmm.mu = data['mu']
        gmm.sigma = data['sigma']
        gmm.K = data['K']
        gmm.B = data['B']
        gmm.img_shape = data['img_shape']
        gmm.image_shape = data['img_shape']

        print(f"Model loaded from {file_path}")
        return gmm
    # @classmethod
    # def load_model(cls, file_path):
    #     """
    #     Load a trained model safely onto CPU, even if saved from GPU.
    #     """
    #     import pickle
    
    #     def cpu_load(path):
    #         with open(path, "rb") as f:
    #             unpickler = pickle._Unpickler(f)
    #             unpickler.persistent_load = lambda saved_id: torch.load(saved_id, map_location="cpu")
    #             return unpickler.load()
    
    #     # Force joblib to use pickle with CPU-mapped tensors
    #     data = cpu_load(file_path)
    
    #     # Create instance
    #     gmm = cls(data['data_dir'], data['train_num'], data['alpha'])
    
        # Assign all attributes (already CPU tensors now)
        gmm.weight = data['weight']
        gmm.mu = data['mu']
        gmm.sigma = data['sigma']
        gmm.K = data['K']
        gmm.B = data['B']
        gmm.img_shape = data['img_shape']
        gmm.image_shape = data['img_shape']
    
        print(f"✅ GMM model loaded on CPU from {file_path}")
        return gmm

    


    def reorder(self, T=0.90):
        '''
        Reorder the estimated components based on the ratio pi / the norm of standard deviation.
        The first B components are chosen as background components.
        The default threshold is 0.90.
        '''
        epsilon = 1e-6  # to prevent divide-by-zero

        for i in range(self.img_shape[0]):
            for j in range(self.img_shape[1]):
                k_weight = self.weight[i][j]
                k_norm = []

                for k in range(self.K):
                    cov = self.sigma[i][j][k]
                    try:
                        if np.all(np.linalg.eigvals(cov) >= 0):
                            stddev = np.sqrt(cov)
                            k_norm.append(norm(stddev))
                        else:
                            k_norm.append(epsilon)
                    except:
                        k_norm.append(epsilon)

                k_norm = np.array(k_norm)
                ratio = k_weight / (k_norm + epsilon)
                descending_order = np.argsort(-ratio)

                self.weight[i][j] = self.weight[i][j][descending_order]
                self.mu[i][j] = self.mu[i][j][descending_order]
                self.sigma[i][j] = self.sigma[i][j][descending_order]

                cum_weight = 0
                for index, order in enumerate(descending_order):
                    cum_weight += self.weight[i][j][index]
                    if cum_weight > T:
                        self.B[i][j] = index + 1
                        break
    from typing import Tuple, Optional
    
    def region_propfill_enhancement(self, binary_mask: np.ndarray, 
                                   dilation_kernel_size: int = 5,
                                   dilation_iterations: int = 2,
                                   erosion_iterations: int = 1,
                                   fill_threshold: int = 200,
                                   min_contour_area: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Enhance GMM binary prediction mask using dilation and region filling.
        
        Args:
            binary_mask: Binary mask from GMM detection (True for detected foreground)
            dilation_kernel_size: Size of dilation kernel (odd number)
            dilation_iterations: Number of dilation iterations to connect fragments
            erosion_iterations: Number of erosion iterations to restore original size
            fill_threshold: Threshold for flood fill operation
            min_contour_area: Minimum contour area to consider for processing
            
        Returns:
            enhanced_mask: Improved binary mask with filled regions
            debug_info: Dictionary containing intermediate results for debugging
        """
        
        # Convert boolean mask to uint8 if needed
        if binary_mask.dtype == bool:
            mask_uint8 = (binary_mask * 255).astype(np.uint8)
        else:
            mask_uint8 = binary_mask.astype(np.uint8)
        
        # Store original for comparison
        original_mask = mask_uint8.copy()
        
        # Step 1: Apply dilation to connect fragmented detections
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, 
                                          (dilation_kernel_size, dilation_kernel_size))
        
        # Dilate to connect nearby fragments
        dilated_mask = cv.dilate(mask_uint8, kernel, iterations=dilation_iterations)
        
        # Step 2: Apply flood fill to fill internal holes
        filled_mask = dilated_mask.copy()
        h, w = filled_mask.shape
        
        # Create flood fill mask (needs to be 2 pixels larger)
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)
        
        # Find contours to identify individual objects
        contours, _ = cv.findContours(dilated_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        
        # Process each contour separately
        enhanced_mask = np.zeros_like(filled_mask)
        
        for contour in contours:
            # Filter out small contours
            if cv.contourArea(contour) < min_contour_area:
                continue
                
            # Create mask for this contour
            contour_mask = np.zeros_like(filled_mask)
            cv.drawContours(contour_mask, [contour], -1, 255, -1)
            
            # Get bounding rectangle
            x, y, w_rect, h_rect = cv.boundingRect(contour)
            
            # Create region of interest
            roi = contour_mask[y:y+h_rect, x:x+w_rect].copy()
            
            if roi.size == 0:
                continue
                
            # Apply flood fill from borders to fill external areas
            roi_filled = roi.copy()
            roi_h, roi_w = roi_filled.shape
            
            # Create flood mask for ROI
            roi_flood_mask = np.zeros((roi_h + 2, roi_w + 2), np.uint8)
            
            # Flood fill from all border points to mark external areas
            border_points = []
            # Top and bottom borders
            for i in range(roi_w):
                if roi_filled[0, i] == 0:
                    border_points.append((i, 0))
                if roi_filled[roi_h-1, i] == 0:
                    border_points.append((i, roi_h-1))
            
            # Left and right borders  
            for i in range(roi_h):
                if roi_filled[i, 0] == 0:
                    border_points.append((0, i))
                if roi_filled[i, roi_w-1] == 0:
                    border_points.append((roi_w-1, i))
            
            # Apply flood fill from border points
            external_mask = np.zeros_like(roi_filled)
            for point in border_points:
                if roi_filled[point[1], point[0]] == 0:
                    cv.floodFill(external_mask, roi_flood_mask, point, 255)
            
            # Invert to get internal areas
            internal_mask = cv.bitwise_not(external_mask)
            
            # Combine with original contour
            filled_contour = cv.bitwise_or(roi, internal_mask)
            
            # Place back in full image
            enhanced_mask[y:y+h_rect, x:x+w_rect] = cv.bitwise_or(
                enhanced_mask[y:y+h_rect, x:x+w_rect], filled_contour)
        
        # Step 3: Optional erosion to restore approximate original size
        if erosion_iterations > 0:
            erosion_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, 
                                                      (dilation_kernel_size, dilation_kernel_size))
            enhanced_mask = cv.erode(enhanced_mask, erosion_kernel, iterations=erosion_iterations)
        
        # Step 4: Ensure we don't lose original detections
        # Combine with original mask to preserve all original detections
        enhanced_mask = cv.bitwise_or(enhanced_mask, original_mask)
        
        # Convert back to boolean if input was boolean
        if binary_mask.dtype == bool:
            enhanced_mask = enhanced_mask > 0
        
        # Create debug info
        debug_info = {
            'original_mask': original_mask,
            'dilated_mask': dilated_mask,
            'enhanced_mask': enhanced_mask,
            'num_contours_processed': len([c for c in contours if cv.contourArea(c) >= min_contour_area])
        }
        
        return enhanced_mask, debug_info
    
    
    def visualize_mask_enhancement(self, original_mask: np.ndarray, 
                                  enhanced_mask: np.ndarray, 
                                  debug_info: dict,
                                  window_prefix: str = "Enhancement"):
        """
        Visualize the mask enhancement process.
        
        Args:
            original_mask: Original binary mask
            enhanced_mask: Enhanced binary mask  
            debug_info: Debug information from enhancement process
            window_prefix: Prefix for window names
        """
        
        # Convert boolean masks to uint8 for display
        if original_mask.dtype == bool:
            orig_display = (original_mask * 255).astype(np.uint8)
        else:
            orig_display = original_mask.astype(np.uint8)
            
        if enhanced_mask.dtype == bool:
            enhanced_display = (enhanced_mask * 255).astype(np.uint8)
        else:
            enhanced_display = enhanced_mask.astype(np.uint8)
        
        # Show progression
        cv.imshow(f"{window_prefix} - Original Mask", orig_display)
        cv.imshow(f"{window_prefix} - Dilated Mask", debug_info['dilated_mask'])
        cv.imshow(f"{window_prefix} - Enhanced Mask", enhanced_display)
        
        # Show difference
        difference = cv.absdiff(enhanced_display, orig_display)
        cv.imshow(f"{window_prefix} - Added Regions", difference)
        
        # print(f"Processed {debug_info['num_contours_processed']} contours")
        
    def infer(self, img, heatmap=None, alpha_start=0.01, alpha_end=0.0005, table_mask=None):
        """
        Inference with proper resizing to avoid spatial distortion:
        - Preserves original aspect ratios
        - Minimizes resize operations
        - Ensures spatial consistency between input and output
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Store original dimensions
        orig_H, orig_W = img.shape[:2]
        
        # Get model's expected dimensions
        model_H, model_W = self.B.shape[:2]
        
        # Check if resizing is needed
        needs_resize = (orig_H, orig_W) != (model_H, model_W)
        
        if needs_resize:
            print(f"🔧 Resizing input from ({orig_H}, {orig_W}) to model size ({model_H}, {model_W})")
            
            # Use INTER_LINEAR for better quality, avoid INTER_NEAREST
            img_resized = cv.resize(img, (model_W, model_H), interpolation=cv.INTER_LINEAR)
            img_tensor = torch.from_numpy(img_resized).float().to(device)
            
            # Process table mask with same interpolation
            if table_mask is not None:
                print(f"🔧 Resizing table mask from {table_mask.shape} to ({model_H}, {model_W})")
                # Use INTER_NEAREST for binary masks to preserve sharp edges
                table_mask_resized = cv.resize(table_mask.astype(np.uint8), (model_W, model_H), 
                                             interpolation=cv.INTER_NEAREST)
                table_mask_tensor = torch.from_numpy(table_mask_resized > 0).bool().to(device)
            else:
                table_mask_tensor = torch.ones((model_H, model_W), dtype=torch.bool, device=device)
                
            # Resize existing heatmap if provided
            if heatmap is not None:
                if heatmap.shape != (model_H, model_W):
                    heatmap_resized = cv.resize(heatmap, (model_W, model_H), interpolation=cv.INTER_LINEAR)
                    heatmap = torch.from_numpy(heatmap_resized).float().to(device)
                else:
                    heatmap = torch.from_numpy(heatmap).float().to(device)
            else:
                heatmap = torch.zeros((model_H, model_W), dtype=torch.float32, device=device)
                
            working_H, working_W = model_H, model_W
            
        else:
            # No resizing needed
            img_tensor = torch.from_numpy(img).float().to(device)
            
            if table_mask is not None:
                table_mask_tensor = torch.from_numpy(table_mask > 0).bool().to(device)
            else:
                table_mask_tensor = torch.ones((orig_H, orig_W), dtype=torch.bool, device=device)
                
            if heatmap is not None:
                heatmap = torch.from_numpy(heatmap).float().to(device)
            else:
                heatmap = torch.zeros((orig_H, orig_W), dtype=torch.float32, device=device)
                
            working_H, working_W = orig_H, orig_W
    
        # Initialize foreground detection mask
        detection_mask = table_mask_tensor.clone()
    
        # GMM processing (unchanged)
        for k in range(self.K):
            B_mask = (self.B >= (k + 1)).to(device)
            B_mask = B_mask & table_mask_tensor
            
            mu_k = self.mu[:, :, k, :].to(device)
            sigma_k = self.sigma[:, :, k, :, :].to(device)
    
            delta = img_tensor - mu_k
            delta = delta.unsqueeze(-1)
            sigma_inv = torch.linalg.inv(sigma_k)
            temp = torch.matmul(sigma_inv, delta)
            dist_sq = torch.matmul(delta.transpose(-2, -1), temp).squeeze(-1).squeeze(-1)
            dist = torch.sqrt(dist_sq + 1e-5)
    
            match_mask = (dist < 9.0) & B_mask
            detection_mask[match_mask] = False
            img_tensor[match_mask] = mu_k[match_mask]
    
        # Foreground detection
        foreground_mask = detection_mask & (img_tensor.abs().sum(dim=-1) > 0) & table_mask_tensor
        #------------------------------------------------------------Below line was replaced with region propfill code
        # filled_mask = foreground_mask


        # === REGION PROPFILL ENHANCEMENT ===
        # Convert foreground mask to numpy for processing
        foreground_np = foreground_mask.detach().cpu().numpy()
        
        # Apply region propfill enhancement with hardcoded parameters
        enhanced_mask, debug_info = self.region_propfill_enhancement(
            foreground_np,
            dilation_kernel_size=5,      # Hardcoded: size of dilation kernel
            dilation_iterations=2,       # Hardcoded: connect nearby fragments
            erosion_iterations=1,        # Hardcoded: restore original size
            fill_threshold=200,          # Hardcoded: threshold for flood fill
            min_contour_area=100         # Hardcoded: filter small noise
        )
        
        # Convert enhanced mask back to tensor
        filled_mask = torch.from_numpy(enhanced_mask).bool().to(device)
        
        # Optional: Print enhancement statistics
        if np.any(enhanced_mask != foreground_np):
            added_pixels = np.sum(enhanced_mask) - np.sum(foreground_np)
            # print(f"🔧 Region propfill added {added_pixels} pixels to fill hollow regions")
        #---------------------------------------------------------------------------------------------------------------------------------
        # Heatmap accumulation
        pixelwise_alpha = alpha_start - (heatmap * (alpha_start - alpha_end))
        pixelwise_alpha = torch.clamp(pixelwise_alpha, min=alpha_end)
    
        heatmap = torch.where(
            filled_mask & table_mask_tensor,
            torch.clamp(heatmap + pixelwise_alpha, 0, 1),
            heatmap
        )
    
        # === CRITICAL: Proper output resizing ===
        heatmap_np = heatmap.detach().cpu().numpy()
        
        if needs_resize:
            # Resize results back to original dimensions
            # Use high-quality interpolation for final output
            result_img = cv.resize(img_tensor.detach().cpu().numpy(), (orig_W, orig_H), 
                                  interpolation=cv.INTER_LINEAR)
            
            # For heatmap, use INTER_LINEAR to preserve smooth gradients
            heatmap_np = cv.resize(heatmap_np, (orig_W, orig_H), interpolation=cv.INTER_LINEAR)
            
            # Resize table mask back for final masking
            if table_mask is not None:
                table_mask_final = cv.resize(table_mask_tensor.detach().cpu().numpy().astype(np.uint8), 
                                           (orig_W, orig_H), interpolation=cv.INTER_NEAREST) > 0
                heatmap_np = heatmap_np * table_mask_final
            
            # Use original image for blending
            result = img.copy()
        else:
            result_img = img_tensor.detach().cpu().numpy()
            result = img.copy()
            
            if table_mask is not None:
                table_mask_np = table_mask_tensor.detach().cpu().numpy()
                heatmap_np = heatmap_np * table_mask_np
    
        # Visualization with proper blending
        heatmap_viz = cv.applyColorMap((heatmap_np * 255).astype(np.uint8), cv.COLORMAP_JET)
        significant_heat = (heatmap_np > 0.1)
    
        if np.any(significant_heat):
            img_region = result[significant_heat]
            heat_region = heatmap_viz[significant_heat]
    
            if img_region.size > 0 and heat_region.size > 0:
                blended = cv.addWeighted(img_region, 0.7, heat_region, 0.3, 0)
                result[significant_heat] = blended
    
        return result, heatmap_np
    