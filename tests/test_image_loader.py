from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from image_loader import assess_frame_quality, capture_image, to_pil_image


def test_to_pil_image_bgr_to_rgb():
    # Create a 10x10 numpy array with blue=255 in BGR format
    bgr_array = np.zeros((10, 10, 3), dtype=np.uint8)
    bgr_array[:, :, 0] = 255  # Blue channel in BGR

    pil_img = to_pil_image(bgr_array)
    assert isinstance(pil_img, Image.Image)
    assert pil_img.mode == "RGB"

    # OpenCV BGR channel 0 (blue) converts to RGB channel 2 (blue)
    rgb_pixel = pil_img.getpixel((0, 0))
    assert rgb_pixel == (0, 0, 255)


def test_to_pil_image_pil_input():
    img = Image.new("RGBA", (10, 10), color=(255, 0, 0, 255))
    pil_img = to_pil_image(img)
    assert pil_img.mode == "RGB"


def test_to_pil_image_invalid_type():
    with pytest.raises(TypeError):
        to_pil_image("not-an-image")


def test_assess_frame_quality_none():
    ok, msg = assess_frame_quality(None)
    assert ok is False
    assert "None" in msg or "missing" in msg


def test_assess_frame_quality_dark():
    dark_img = np.zeros((100, 100, 3), dtype=np.uint8)
    ok, msg = assess_frame_quality(dark_img, min_brightness=20.0)
    assert ok is False
    assert "dark" in msg.lower()


def test_assess_frame_quality_blurry():
    flat_img = np.full((100, 100, 3), 128, dtype=np.uint8)
    ok, msg = assess_frame_quality(flat_img, min_brightness=20.0, min_blur_variance=25.0)
    assert ok is False
    assert "blurry" in msg.lower()


def test_assess_frame_quality_sharp():
    rng = np.random.default_rng(42)
    sharp_img = rng.integers(0, 256, size=(100, 100, 3), dtype=np.uint8)
    ok, msg = assess_frame_quality(sharp_img, min_brightness=20.0, min_blur_variance=25.0)
    assert ok is True
    assert "acceptable" in msg.lower()


def test_capture_image_discards_two_warmup_frames():
    warmup_1 = np.zeros((10, 10, 3), dtype=np.uint8)
    warmup_2 = np.ones((10, 10, 3), dtype=np.uint8)
    final_frame = np.full((10, 10, 3), 200, dtype=np.uint8)

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.side_effect = [
        (True, warmup_1),
        (True, warmup_2),
        (True, final_frame),
    ]

    with patch("image_loader.cv2.VideoCapture", return_value=mock_cap):
        frame = capture_image(0)

    assert mock_cap.read.call_count == 3
    assert np.array_equal(frame, final_frame)
    mock_cap.release.assert_called_once()
