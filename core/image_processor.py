"""
Core image processing module for Holio
No UI dependencies - pure processing logic
"""
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
import numpy as np
from scipy import ndimage

class ImageProcessor:
    """Handles all image processing operations"""

    def __init__(self):
        self.defaults = {
            'brightness': 1.0,
            'contrast': 1.0,
            'sharpness': 1.0,
            'saturation': 1.0,
            'gamma': 1.0,
            'blur_radius': 0.0,
            'apply_equalize': False,
            'apply_unsharp': False,
            'unsharp_radius': 2.0,
            'unsharp_percent': 150,
            'unsharp_threshold': 3,
            'apply_edge_detection': False,
            'edge_detection_type': 'Sobel',
            'edge_detection_strength': 0.5,
            'apply_emboss': False,
            'emboss_strength': 0.5,
            'emboss_direction': 'North',
            'apply_noise_reduction': False,
            'noise_reduction_type': 'Median',
            'noise_reduction_strength': 0.5,
        }

    def process_image(self, img, **params):
        """Process image with all enhancements"""
        try:
            # Apply saturation to color image before grayscale conversion
            if params.get('saturation', 1.0) != 1.0:
                enhancer = ImageEnhance.Color(img)
                img = enhancer.enhance(params['saturation'])

            # Convert to grayscale
            gray = img.convert('L')

            # Apply basic enhancements
            gray = self._apply_basic_enhancements(gray, params)

            # Apply blur if specified
            if params.get('blur_radius', 0) > 0:
                gray = gray.filter(ImageFilter.GaussianBlur(params['blur_radius']))

            # Apply noise reduction
            if params.get('apply_noise_reduction', False) and params.get('noise_reduction_strength', 0) > 0:
                gray = self._apply_noise_reduction(gray, params)

            # Apply additional filters
            if params.get('apply_equalize', False):
                gray = ImageOps.equalize(gray)

            if params.get('apply_unsharp', False):
                gray = gray.filter(ImageFilter.UnsharpMask(
                    radius=params.get('unsharp_radius', 2.0),
                    percent=params.get('unsharp_percent', 150),
                    threshold=params.get('unsharp_threshold', 3)
                ))

            # Apply edge detection
            if params.get('apply_edge_detection', False):
                gray = self._apply_edge_detection(gray, params)

            # Apply emboss effects
            if params.get('apply_emboss', False) and params.get('emboss_strength', 0) > 0:
                gray = self._apply_emboss(gray, params)

            # Apply gamma correction
            gray = self._apply_gamma_correction(gray, params.get('gamma', 1.0))

            # Force garbage collection for memory cleanup
            import gc
            gc.collect()

            return gray
        except Exception as e:
            raise Exception(f"Error processing image: {str(e)}")

    def _apply_basic_enhancements(self, gray, params):
        """Apply brightness, contrast, sharpness"""
        enhancer = ImageEnhance.Brightness(gray)
        gray = enhancer.enhance(params.get('brightness', 1.0))

        enhancer = ImageEnhance.Contrast(gray)
        gray = enhancer.enhance(params.get('contrast', 1.0))

        enhancer = ImageEnhance.Sharpness(gray)
        gray = enhancer.enhance(params.get('sharpness', 1.0))

        return gray

    def _apply_edge_detection(self, gray, params):
        """Apply edge detection filters"""
        gray_np = np.array(gray)
        edge_type = params.get('edge_detection_type', 'Sobel')
        strength = params.get('edge_detection_strength', 0.5)

        if edge_type == 'Sobel':
            dx = ndimage.sobel(gray_np, axis=0)
            dy = ndimage.sobel(gray_np, axis=1)
            edges = np.hypot(dx, dy)
            edges = (edges / edges.max() * 255).astype(np.uint8)
        elif edge_type == 'Laplacian':
            edges = ndimage.laplace(gray_np.astype(float))
            edges = np.abs(edges)
            edges = (edges / edges.max() * 255).astype(np.uint8)
        elif edge_type == 'Canny':
            blurred = ndimage.gaussian_filter(gray_np.astype(float), sigma=1.0)
            dx = ndimage.sobel(blurred, axis=0)
            dy = ndimage.sobel(blurred, axis=1)
            grad = np.hypot(dx, dy)
            edges = (grad > np.percentile(grad, 80)).astype(np.uint8) * 255

        # Blend edges with original image
        if strength > 0:
            gray_np = (1 - strength) * gray_np + strength * edges
            gray_np = np.clip(gray_np, 0, 255).astype(np.uint8)

        return Image.fromarray(gray_np)

    def _apply_emboss(self, gray, params):
        """Apply emboss/relief effects"""
        gray_np = np.array(gray)
        direction = params.get('emboss_direction', 'North')
        strength = params.get('emboss_strength', 0.5)

        # Create emboss kernels based on direction
        if direction == 'North':
            kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]])
        elif direction == 'North-East':
            kernel = np.array([[-1, -1, 0], [-1, 1, 1], [0, 1, 1]])
        elif direction == 'East':
            kernel = np.array([[0, -1, -2], [1, 1, -1], [2, 1, 0]])
        elif direction == 'South-East':
            kernel = np.array([[0, -1, -1], [1, 1, -1], [1, 1, 0]])
        elif direction == 'South':
            kernel = np.array([[0, 1, 2], [-1, 1, 1], [-2, -1, 0]])
        elif direction == 'South-West':
            kernel = np.array([[1, 1, 0], [1, 1, -1], [0, -1, -1]])
        elif direction == 'West':
            kernel = np.array([[2, 1, 0], [1, 1, -1], [0, -1, -2]])
        elif direction == 'North-West':
            kernel = np.array([[1, 1, 0], [1, 1, -1], [0, -1, -1]])
        else:  # Default to North
            kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]])

        # Apply convolution
        embossed = ndimage.convolve(gray_np.astype(float), kernel)

        # Normalize and scale
        embossed = (embossed - embossed.min()) / (embossed.max() - embossed.min()) * 255

        # Blend with original image
        gray_np = (1 - strength) * gray_np + strength * embossed
        gray_np = np.clip(gray_np, 0, 255).astype(np.uint8)

        return Image.fromarray(gray_np)

    def _apply_noise_reduction(self, gray, params):
        """Apply noise reduction filters"""
        gray_np = np.array(gray)
        noise_type = params.get('noise_reduction_type', 'Median')
        strength = params.get('noise_reduction_strength', 0.5)

        if noise_type == 'Median':
            filtered = ndimage.median_filter(gray_np, size=3)
        elif noise_type == 'Bilateral':
            spatial_blur = ndimage.gaussian_filter(gray_np.astype(float), sigma=1.0)
            intensity_diff = np.abs(gray_np.astype(float) - spatial_blur)
            weight = np.exp(-intensity_diff / 50.0)
            filtered = spatial_blur * weight + gray_np.astype(float) * (1 - weight)
        else:
            filtered = gray_np

        # Blend with original image
        gray_np = (1 - strength) * gray_np + strength * filtered
        gray_np = np.clip(gray_np, 0, 255).astype(np.uint8)

        return Image.fromarray(gray_np)

    def _apply_gamma_correction(self, gray, gamma):
        """Apply gamma correction"""
        gray_np = np.array(gray)
        gray_np = np.clip(255 * (gray_np / 255.0) ** gamma, 0, 255).astype(np.uint8)
        return Image.fromarray(gray_np)