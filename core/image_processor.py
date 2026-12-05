"""
Core image processing module for Holio.
No UI dependencies - pure processing logic.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy import ndimage

from core.security import (
    HolioError,
    VALID_EDGE_TYPES,
    VALID_EMBOSS_DIRECTIONS,
    VALID_NOISE_TYPES,
    ValidationError,
    clamp_finite_float,
    clamp_int,
)

# Eight distinct 45-degree directional emboss kernels (each sums to 1 to preserve mean luminance).
_EMBOSS_KERNELS: dict[str, np.ndarray] = {
    "North": np.array([[-1, -2, -1], [0, 1, 0], [1, 2, 1]], dtype=np.float64),
    "North-East": np.array([[0, -1, -2], [1, 1, -1], [2, 1, 0]], dtype=np.float64),
    "East": np.array([[1, 0, -1], [2, 1, -2], [1, 0, -1]], dtype=np.float64),
    "South-East": np.array([[2, 1, 0], [1, 1, -1], [0, -1, -2]], dtype=np.float64),
    "South": np.array([[1, 2, 1], [0, 1, 0], [-1, -2, -1]], dtype=np.float64),
    "South-West": np.array([[0, 1, 2], [-1, 1, 1], [-2, -1, 0]], dtype=np.float64),
    "West": np.array([[-1, 0, 1], [-2, 1, 2], [-1, 0, 1]], dtype=np.float64),
    "North-West": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float64),
}


class ImageProcessor:
    """Handles all image processing operations."""

    def __init__(self):
        self.defaults = {
            "brightness": 1.0,
            "contrast": 1.0,
            "sharpness": 1.0,
            "saturation": 1.0,
            "gamma": 1.0,
            "blur_radius": 0.0,
            "apply_equalize": False,
            "apply_unsharp": False,
            "unsharp_radius": 2.0,
            "unsharp_percent": 150,
            "unsharp_threshold": 3,
            "apply_edge_detection": False,
            "edge_detection_type": "Sobel",
            "edge_detection_strength": 0.5,
            "apply_emboss": False,
            "emboss_strength": 0.5,
            "emboss_direction": "North",
            "apply_noise_reduction": False,
            "noise_reduction_type": "Median",
            "noise_reduction_strength": 0.5,
        }

    def process_image(self, img: Image.Image, **params) -> Image.Image:
        """Process an image with all configured enhancements and return an 8-bit grayscale ('L') image."""
        if not isinstance(img, Image.Image):
            raise ValidationError("Input must be a PIL Image.")
        if img.width <= 0 or img.height <= 0:
            raise ValidationError("Input image has invalid dimensions.")

        try:
            working = img

            # Flatten transparency onto white so transparent areas don't turn black
            if working.mode in ("RGBA", "LA", "PA"):
                rgba = working.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                working = bg

            # Apply saturation only on color images before grayscale conversion
            saturation = clamp_finite_float(params.get("saturation", 1.0), 1.0, 0.0, 5.0)
            if abs(saturation - 1.0) > 1e-6 and working.mode != "L":
                if working.mode != "RGB":
                    working = working.convert("RGB")
                working = ImageEnhance.Color(working).enhance(saturation)

            # Convert to 8-bit grayscale
            gray = working if working.mode == "L" else working.convert("L")

            # Basic enhancements
            gray = self._apply_basic_enhancements(gray, params)

            # Gaussian blur
            blur_radius = clamp_finite_float(params.get("blur_radius", 0.0), 0.0, 0.0, 50.0)
            if blur_radius > 0.0:
                gray = gray.filter(ImageFilter.GaussianBlur(radius=blur_radius))

            # Noise reduction
            noise_strength = clamp_finite_float(
                params.get("noise_reduction_strength", 0.5), 0.5, 0.0, 1.0
            )
            if params.get("apply_noise_reduction", False) and noise_strength > 0.0:
                gray = self._apply_noise_reduction(gray, params, noise_strength)

            # Histogram equalization
            if params.get("apply_equalize", False):
                gray = ImageOps.equalize(gray)

            # Unsharp mask
            if params.get("apply_unsharp", False):
                u_radius = clamp_finite_float(params.get("unsharp_radius", 2.0), 2.0, 0.0, 50.0)
                u_percent = clamp_int(params.get("unsharp_percent", 150), 150, 0, 1000)
                u_threshold = clamp_int(params.get("unsharp_threshold", 3), 3, 0, 255)
                if u_radius > 0.0 and u_percent > 0:
                    gray = gray.filter(
                        ImageFilter.UnsharpMask(
                            radius=u_radius, percent=u_percent, threshold=u_threshold
                        )
                    )

            # Edge detection
            edge_strength = clamp_finite_float(
                params.get("edge_detection_strength", 0.5), 0.5, 0.0, 1.0
            )
            if params.get("apply_edge_detection", False) and edge_strength > 0.0:
                gray = self._apply_edge_detection(gray, params, edge_strength)

            # Emboss / relief
            emboss_strength = clamp_finite_float(
                params.get("emboss_strength", 0.5), 0.5, 0.0, 1.0
            )
            if params.get("apply_emboss", False) and emboss_strength > 0.0:
                gray = self._apply_emboss(gray, params, emboss_strength)

            # Gamma correction
            gamma = clamp_finite_float(params.get("gamma", 1.0), 1.0, 0.05, 10.0)
            gray = self._apply_gamma_correction(gray, gamma)

            return gray
        except HolioError:
            raise
        except Exception as exc:
            raise HolioError(f"Error processing image: {exc}") from exc

    def _apply_basic_enhancements(self, gray: Image.Image, params: dict) -> Image.Image:
        """Apply brightness, contrast, and sharpness adjustments."""
        brightness = clamp_finite_float(params.get("brightness", 1.0), 1.0, 0.05, 5.0)
        contrast = clamp_finite_float(params.get("contrast", 1.0), 1.0, 0.05, 5.0)
        sharpness = clamp_finite_float(params.get("sharpness", 1.0), 1.0, 0.0, 5.0)

        if abs(brightness - 1.0) > 1e-6:
            gray = ImageEnhance.Brightness(gray).enhance(brightness)
        if abs(contrast - 1.0) > 1e-6:
            gray = ImageEnhance.Contrast(gray).enhance(contrast)
        if abs(sharpness - 1.0) > 1e-6:
            gray = ImageEnhance.Sharpness(gray).enhance(sharpness)
        return gray

    def _apply_edge_detection(
        self, gray: Image.Image, params: dict, strength: float | None = None
    ) -> Image.Image:
        """Apply Sobel, Laplacian, or Canny (NMS + hysteresis) edge detection."""
        gray_f = np.asarray(gray, dtype=np.float64)
        edge_type = params.get("edge_detection_type", "Sobel")
        if edge_type not in VALID_EDGE_TYPES:
            edge_type = "Sobel"
        if strength is None:
            strength = clamp_finite_float(
                params.get("edge_detection_strength", 0.5), 0.5, 0.0, 1.0
            )

        if edge_type == "Sobel":
            # Compute gradients in float64 to avoid uint8 signed wraparound
            dy = ndimage.sobel(gray_f, axis=0)
            dx = ndimage.sobel(gray_f, axis=1)
            mag = np.hypot(dx, dy)
            max_mag = float(mag.max())
            edges = (mag / max_mag * 255.0) if max_mag > 1e-12 else np.zeros_like(gray_f)
        elif edge_type == "Laplacian":
            lap = np.abs(ndimage.laplace(gray_f))
            max_lap = float(lap.max())
            edges = (lap / max_lap * 255.0) if max_lap > 1e-12 else np.zeros_like(gray_f)
        else:  # Canny with non-maximum suppression and dual-threshold hysteresis
            edges = self._canny_edges(gray_f)

        blended = (1.0 - strength) * gray_f + strength * edges
        out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="L")

    @staticmethod
    def _canny_edges(gray_f: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """Vectorized Canny-style edge detector with NMS and hysteresis."""
        if gray_f.shape[0] < 3 or gray_f.shape[1] < 3:
            return np.zeros_like(gray_f)

        blurred = ndimage.gaussian_filter(gray_f, sigma=sigma)
        dy = ndimage.sobel(blurred, axis=0)
        dx = ndimage.sobel(blurred, axis=1)
        mag = np.hypot(dx, dy)
        max_mag = float(mag.max())
        if max_mag <= 1e-12:
            return np.zeros_like(gray_f)

        # Quantize gradient angle into 4 directions (0, 45, 90, 135 deg)
        angle = np.rad2deg(np.arctan2(dy, dx)) % 180.0
        padded = np.pad(mag, 1, mode="edge")
        center = mag

        # Neighbors along each quantized normal direction
        e0 = (center >= padded[1:-1, :-2]) & (center >= padded[1:-1, 2:])
        e45 = (center >= padded[:-2, 2:]) & (center >= padded[2:, :-2])
        e90 = (center >= padded[:-2, 1:-1]) & (center >= padded[2:, 1:-1])
        e135 = (center >= padded[:-2, :-2]) & (center >= padded[2:, 2:])

        dir0 = (angle < 22.5) | (angle >= 157.5)
        dir45 = (angle >= 22.5) & (angle < 67.5)
        dir90 = (angle >= 67.5) & (angle < 112.5)
        dir135 = (angle >= 112.5) & (angle < 157.5)

        nms_mask = (dir0 & e0) | (dir45 & e45) | (dir90 & e90) | (dir135 & e135)
        nms = np.where(nms_mask, center, 0.0)

        nonzero = nms[nms > 0]
        if nonzero.size == 0:
            return np.zeros_like(gray_f)

        high_thr = float(np.percentile(nonzero, 80))
        low_thr = high_thr * 0.4
        strong = nms >= high_thr
        weak = nms >= low_thr

        # Propagate strong edges across connected weak edges (8-connectivity)
        structure = np.ones((3, 3), dtype=bool)
        connected = ndimage.binary_propagation(strong, structure=structure, mask=weak)
        return np.where(connected, 255.0, 0.0)

    def _apply_emboss(
        self, gray: Image.Image, params: dict, strength: float | None = None
    ) -> Image.Image:
        """Apply directional emboss/relief effect safely without divide-by-zero."""
        gray_f = np.asarray(gray, dtype=np.float64)
        direction = params.get("emboss_direction", "North")
        if direction not in VALID_EMBOSS_DIRECTIONS:
            direction = "North"
        if strength is None:
            strength = clamp_finite_float(params.get("emboss_strength", 0.5), 0.5, 0.0, 1.0)

        kernel = _EMBOSS_KERNELS[direction]
        embossed = ndimage.convolve(gray_f, kernel, mode="nearest")

        lo = float(embossed.min())
        hi = float(embossed.max())
        span = hi - lo
        if span > 1e-12:
            embossed = (embossed - lo) / span * 255.0
        else:
            embossed = gray_f.copy()

        blended = (1.0 - strength) * gray_f + strength * embossed
        out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="L")

    def _apply_noise_reduction(
        self, gray: Image.Image, params: dict, strength: float | None = None
    ) -> Image.Image:
        """Apply Median or edge-preserving Bilateral-approximation noise reduction."""
        gray_u8 = np.asarray(gray, dtype=np.uint8)
        gray_f = gray_u8.astype(np.float64)
        noise_type = params.get("noise_reduction_type", "Median")
        if noise_type not in VALID_NOISE_TYPES:
            noise_type = "Median"
        if strength is None:
            strength = clamp_finite_float(
                params.get("noise_reduction_strength", 0.5), 0.5, 0.0, 1.0
            )

        if noise_type == "Median":
            filtered = ndimage.median_filter(gray_u8, size=3).astype(np.float64)
        else:  # Bilateral edge-preserving approximation
            spatial_blur = ndimage.gaussian_filter(gray_f, sigma=1.2)
            intensity_diff = np.abs(gray_f - spatial_blur)
            weight = np.exp(-intensity_diff / 35.0)
            filtered = spatial_blur * weight + gray_f * (1.0 - weight)

        blended = (1.0 - strength) * gray_f + strength * filtered
        out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="L")

    def _apply_gamma_correction(self, gray: Image.Image, gamma: float) -> Image.Image:
        """Apply fast LUT-based gamma correction."""
        g = clamp_finite_float(gamma, 1.0, 0.05, 10.0)
        if abs(g - 1.0) < 1e-6:
            return gray
        lut = np.clip(
            np.rint(255.0 * (np.arange(256, dtype=np.float64) / 255.0) ** g), 0, 255
        ).astype(np.uint8)
        gray_u8 = np.asarray(gray, dtype=np.uint8)
        return Image.fromarray(lut[gray_u8], mode="L")
