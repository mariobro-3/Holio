"""Tests for core.image_processor bugfixes and filter correctness."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from PIL import Image

from core.image_processor import ImageProcessor
from core.security import ValidationError


@pytest.fixture
def processor() -> ImageProcessor:
    return ImageProcessor()


@pytest.fixture
def step_image() -> Image.Image:
    arr = np.zeros((64, 64), dtype=np.uint8)
    arr[:, 32:] = 220
    arr[32:, :] = np.maximum(arr[32:, :], 140)
    return Image.fromarray(arr, mode="L")


class TestImageProcessorFixes:
    def test_sobel_does_not_overflow_uint8_and_detects_step(self, processor, step_image):
        res = processor.process_image(
            step_image,
            apply_edge_detection=True,
            edge_detection_type="Sobel",
            edge_detection_strength=1.0,
        )
        arr = np.asarray(res)
        # Edge line along x=31..32 should be bright (>200), flat interiors near 0
        assert arr[10, 31] > 180 or arr[10, 32] > 180
        assert arr[10, 5] < 10
        assert arr[10, 55] < 10

    @pytest.mark.parametrize("edge_type", ["Sobel", "Laplacian", "Canny", "UnknownType"])
    def test_edge_detection_flat_image_no_nan_or_warning(self, processor, edge_type):
        flat = Image.new("RGB", (32, 32), (128, 128, 128))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = processor.process_image(
                flat,
                apply_edge_detection=True,
                edge_detection_type=edge_type,
                edge_detection_strength=1.0,
            )
        assert out.mode == "L"
        assert np.all(np.isfinite(np.asarray(out)))

    def test_emboss_flat_image_no_nan(self, processor):
        flat = Image.new("L", (32, 32), 100)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = processor.process_image(
                flat, apply_emboss=True, emboss_strength=1.0, emboss_direction="North"
            )
        assert np.all(np.asarray(out) == 100)

    def test_emboss_all_eight_directions_are_distinct(self, processor, step_image):
        dirs = [
            "North",
            "North-East",
            "East",
            "South-East",
            "South",
            "South-West",
            "West",
            "North-West",
        ]
        outputs = {}
        for d in dirs:
            out = processor.process_image(
                step_image, apply_emboss=True, emboss_strength=1.0, emboss_direction=d
            )
            outputs[d] = np.asarray(out).tobytes()

        # Previously South-West and North-West had identical kernels
        assert outputs["South-West"] != outputs["North-West"]
        assert len(set(outputs.values())) == 8

    @pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "P"])
    def test_saturation_safe_across_image_modes(self, processor, mode):
        img = Image.new("RGBA", (24, 24), (200, 100, 50, 128)).convert(mode)
        out = processor.process_image(img, saturation=2.0)
        assert out.mode == "L"
        assert out.size == (24, 24)

    def test_gamma_clamping_and_accuracy(self, processor):
        grad = Image.fromarray(np.arange(256, dtype=np.uint8).reshape(1, 256), mode="L")
        out_id = processor.process_image(grad, gamma=1.0)
        assert np.array_equal(np.asarray(out_id), np.asarray(grad))

        out_dark = processor.process_image(grad, gamma=2.0)
        assert int(np.asarray(out_dark)[0, 128]) < 128

        # Invalid gamma (<=0 or NaN) must not raise ZeroDivisionError or produce NaN
        out_safe = processor.process_image(grad, gamma=0.0)
        assert out_safe.mode == "L"
        out_nan = processor.process_image(grad, gamma=float("nan"))
        assert np.array_equal(np.asarray(out_nan), np.asarray(grad))

    def test_rejects_non_image_input(self, processor):
        with pytest.raises(ValidationError):
            processor.process_image("not an image")  # type: ignore[arg-type]

    def test_all_filters_combined(self, processor, step_image):
        out = processor.process_image(
            step_image.convert("RGB"),
            brightness=1.1,
            contrast=1.2,
            sharpness=1.1,
            saturation=1.2,
            blur_radius=1.0,
            apply_noise_reduction=True,
            noise_reduction_type="Bilateral",
            noise_reduction_strength=0.4,
            apply_equalize=True,
            apply_unsharp=True,
            unsharp_radius=1.5,
            unsharp_percent=120,
            unsharp_threshold=2,
            apply_edge_detection=True,
            edge_detection_type="Canny",
            edge_detection_strength=0.3,
            apply_emboss=True,
            emboss_direction="North-East",
            emboss_strength=0.2,
            gamma=1.1,
        )
        assert out.mode == "L"
        assert out.size == step_image.size
