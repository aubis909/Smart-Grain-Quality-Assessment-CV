import cv2
import numpy as np
import scipy.fftpack as fftpack
from skimage import morphology, feature, measure
from scipy import ndimage

class ImageProcessor:
    def __init__(self, target_size=(640, 640)):
        self.target_size = target_size

    def preprocess_image(self, image_path):
        """
        1. Digital Representation and Fundamental Assessment
        Reads image, checks 8-bit depth, and resamples.
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image at {image_path}")
        
        # Resolution Standardization
        img_resized = cv2.resize(img, self.target_size, interpolation=cv2.INTER_CUBIC)
        
        # Bit-depth check (Ensure uint8 for 8-bit, 256 gray levels)
        if img_resized.dtype != np.uint8:
            img_resized = img_resized.astype(np.uint8)
            
        return img_resized

    def enhance_image(self, img_bgr, invert_mask=False):
        """
        2. Image Enhancement and Preprocessing
        """
        # Point Processing: Power-law (gamma) transformation
        # using gamma = 1.2 to expand dark gray levels slightly
        gamma = 1.2
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gamma_corrected = cv2.LUT(img_bgr, table)
        
        # Contrast Stretching on Grayscale
        gray = cv2.cvtColor(gamma_corrected, cv2.COLOR_BGR2GRAY)
        min_val, max_val = float(np.min(gray)), float(np.max(gray))
        if max_val > min_val:
            stretched = ((gray.astype(float) - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        else:
            stretched = gray
            
        # Neighborhood Processing: Median filtering & Laplacian sharpening
        median_filtered = cv2.medianBlur(stretched, 5)
        laplacian = cv2.Laplacian(median_filtered, cv2.CV_64F)
        laplacian_8u = cv2.convertScaleAbs(laplacian)
        sharpened = cv2.addWeighted(median_filtered, 1.5, laplacian_8u, -0.5, 0)
        
        # Otsu's Thresholding for Kernel Isolation
        # Applying on median_filtered to avoid destructive clipping from Laplacian sharpening
        _, binary_mask = cv2.threshold(median_filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Border analysis to prevent inverted thresholding
        h, w = binary_mask.shape
        
        # Adaptive Mask Inversion based on Image Variance
        # Grains inherently contain localized texture, specular highlights, and morphological variance.
        # The background tray or plate is mostly uniform and holds near-zero variance.
        count_255 = np.count_nonzero(binary_mask == 255)
        count_0 = np.count_nonzero(binary_mask == 0)
        
        var_255 = np.var(gray[binary_mask == 255]) if count_255 > 0 else 0
        var_0 = np.var(gray[binary_mask == 0]) if count_0 > 0 else 0
        
        # If the class classified as background (0) has higher variance, it means Otsu incorrectly flagged grains as background.
        if var_0 > var_255:
            binary_mask = cv2.bitwise_not(binary_mask)
        
        # Manual Force Toggle
        if invert_mask:
            binary_mask = cv2.bitwise_not(binary_mask)
            
        intermediates = {
            "grayscale": gray,
            "gamma_corr": gamma_corrected,
            "stretched": stretched,
            "median": median_filtered,
            "laplacian": laplacian_8u,
            "sharpened": sharpened,
            "otsu_mask": binary_mask
        }
        
        return intermediates, gamma_corrected, sharpened, binary_mask

    def generate_hsv_mask(self, img_bgr, mask_otsu):
        """
        Generates HSV mask to target yellow berry (hue) and black point (value) adaptively.
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # Adaptive block size based on frame resolution (e.g. ~5% of width)
        block_size = max(int(max(hsv.shape[0], hsv.shape[1]) * 0.05), 11)
        if block_size % 2 == 0:
            block_size += 1
            
        # 1. Adaptive Black Point (Extremely localized dark spots)
        # Pixel must be at least 20 points darker than the local neighborhood.
        black_adaptive = cv2.adaptiveThreshold(v, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 20)
        # Global constraint: allow true black points but also deep crevices/brown (V < 120)
        global_black = (v < 120)
        black_mask = cv2.bitwise_and(black_adaptive, black_adaptive, mask=global_black.astype(np.uint8)*255)
        
        # 2. Adaptive Yellow Berry (Localized chalky desaturation)
        # Pixel must be at least 15 points less saturated than local neighborhood.
        yellow_adaptive = cv2.adaptiveThreshold(s, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 15)
        # Global constraint: Exclude specular glare but allow general chalkiness domains
        global_yellow = (s < 120) & (v > 100) & (v < 240)
        yellow_mask = cv2.bitwise_and(yellow_adaptive, yellow_adaptive, mask=global_yellow.astype(np.uint8)*255)
        
        combined_defect_mask = cv2.bitwise_or(yellow_mask, black_mask)
        
        # Morphological opening to destroy thin shadow lines (grain creases) and tiny specular glare pixels
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_defect_mask = cv2.morphologyEx(combined_defect_mask, cv2.MORPH_OPEN, morph_kernel)
        
        # Apply otsu mask to restrict defects explicitly to the grain foreground
        combined_defect_mask = cv2.bitwise_and(combined_defect_mask, combined_defect_mask, mask=mask_otsu)
        
        masked_img = cv2.bitwise_and(img_bgr, img_bgr, mask=combined_defect_mask)
        
        return masked_img, combined_defect_mask

    def compute_transforms(self, gray_img):
        """
        3. Image Transforms and Feature Engineering
        Computes 2D DCT and Hadamard Transform features.
        """
        # Normalize and block size
        img_float = gray_img.astype(float) / 255.0
        
        # Discrete Cosine Transform (DCT)
        dct_result = fftpack.dct(fftpack.dct(img_float.T, norm='ortho').T, norm='ortho')
        
        # Hadamard Transform (approximation via Walsh-Hadamard functions using sympy.fwht or manual matrices)
        # For simplicity, returning DCT signature (top left corner contains major low frequency energy)
        dct_features = dct_result[0:16, 0:16].flatten()
        return dct_features, dct_result

    def perform_morphology(self, binary_mask, img_gray):
        """
        4. Advanced Morphology and Segmentation
        Skeletonization, Distance Transform, Watershed, Harris Corner
        """
        # Ensure mask is boolean
        bool_mask = binary_mask > 0
        
        # 1. Very gentle opening to snap tiny 1px noise threads
        bool_mask = morphology.binary_opening(bool_mask, morphology.disk(1))
        
        # Do NOT use fill_holes or heavy closing, as these naturally bridge 
        # the small gaps in densely packed samples, merging them into one block.
        
        # Distance transform & Watershed for separation
        distance = ndimage.distance_transform_edt(bool_mask)
        
        # Dynamically determine scale based on average distance for scale invariance
        if np.count_nonzero(distance) > 0:
            avg_radius = np.mean(distance[distance > 0])
        else:
            avg_radius = 5.0
            
        dynamic_sigma = max(avg_radius * 0.2, 1.0)
        dynamic_min_dist = max(int(avg_radius * 0.7), 3)
        dynamic_min_area = max(int(3.14159 * (avg_radius * 0.5) ** 2), 20)
        
        # Apply scaled gaussian filter 
        smoothed_distance = ndimage.gaussian_filter(distance, sigma=dynamic_sigma)
        
        footprint_size = max(3, int(avg_radius * 0.2))
        footprint_size = footprint_size if footprint_size % 2 == 1 else footprint_size + 1
        
        coords = feature.peak_local_max(
            smoothed_distance, 
            min_distance=dynamic_min_dist, 
            footprint=np.ones((footprint_size, footprint_size)), 
            labels=bool_mask
        )
        mask = np.zeros(distance.shape, dtype=bool)
        mask[tuple(coords.T)] = True
        markers, _ = ndimage.label(mask)
        from skimage import segmentation
        
        # Pass watershed_line=True to separate fused grains by assigning boundary pixels a value of 0
        watershed_labels = segmentation.watershed(-distance, markers, mask=bool_mask, watershed_line=True)
        # Re-label the isolated structures
        labels = measure.label(watershed_labels)
        
        # Filter noise to ensure accurate grain counting using dynamically sized area bounds
        labels = morphology.remove_small_objects(labels, min_size=dynamic_min_area)
        
        # Skeletonization AFTER separation so each grain gets its own independent skeleton tracing
        separated_mask = labels > 0
        skeleton = morphology.skeletonize(separated_mask)
        skeleton_img = (skeleton * 255).astype(np.uint8)
        
        # Extract advanced geometric and physiological properties
        props = measure.regionprops(labels, intensity_image=img_gray)
        
        # Harris & Stephens Corner detection
        dest = cv2.cornerHarris(img_gray, 2, 3, 0.04)
        dest = cv2.dilate(dest, None)
        # Threshold for an optimal value, marking corners
        corner_mask = np.zeros_like(img_gray)
        corner_mask[dest > 0.01 * dest.max()] = 255
        
        return skeleton_img, distance, labels, props, corner_mask
