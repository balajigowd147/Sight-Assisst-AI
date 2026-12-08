import cv2
import numpy as np
from PIL import Image


def to_pil_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    elif isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Empty image array")
        if len(image.shape) == 2:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            rgb_image = image
        return Image.fromarray(rgb_image)
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")


def capture_image(camera_index: int = 0):
    cap = cv2.VideoCapture(camera_index)
    try:
        if not cap.isOpened():
            print("Cannot open camera")
            return None

        for _ in range(2):
            cap.read()

        ret, frame = cap.read()
        if not ret or frame is None:
            print("Failed to grab frame")
            return None

        return frame
    finally:
        cap.release()


def _to_grayscale(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        img_np = np.array(image.convert("RGB"))
        return cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Image is empty.")
        if len(image.shape) == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if len(image.shape) == 2:
            return image
        raise ValueError("Unsupported image array shape.")
    raise TypeError(f"Unsupported image type: {type(image)}")


def frames_differ(prev_frame, curr_frame, threshold: float = 8.0) -> bool:
    """Return True if prev_frame is None or resized (64x64) grayscale frames differ by >= threshold."""
    if prev_frame is None:
        return True
    if curr_frame is None:
        return False
    g1 = cv2.resize(_to_grayscale(prev_frame), (64, 64))
    g2 = cv2.resize(_to_grayscale(curr_frame), (64, 64))
    return float(cv2.absdiff(g1, g2).mean()) >= threshold


def assess_frame_quality(
    image, min_brightness: float = 20.0, min_blur_variance: float = 25.0
) -> tuple[bool, str]:
    if image is None:
        return False, "Image is missing or None."

    try:
        gray = _to_grayscale(image)
    except (ValueError, TypeError) as exc:
        return False, str(exc)

    mean_brightness = float(np.mean(gray))
    if mean_brightness < min_brightness:
        return False, "Image is too dark. Please adjust lighting or camera angle."

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if laplacian_var < min_blur_variance:
        return False, "Image is too blurry. Please hold the camera steady."

    return True, "Image quality is acceptable."
