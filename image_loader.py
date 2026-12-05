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

        ret, frame = cap.read()
        if not ret or frame is None:
            print("Failed to grab frame")
            return None

        return frame
    finally:
        cap.release()


def assess_frame_quality(
    image, min_brightness: float = 20.0, min_blur_variance: float = 25.0
) -> tuple[bool, str]:
    if image is None:
        return False, "Image is missing or None."

    if isinstance(image, Image.Image):
        img_np = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    elif isinstance(image, np.ndarray):
        if image.size == 0:
            return False, "Image is empty."
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif len(image.shape) == 2:
            gray = image
        else:
            return False, "Unsupported image array shape."
    else:
        return False, f"Unsupported image type: {type(image)}"

    mean_brightness = float(np.mean(gray))
    if mean_brightness < min_brightness:
        return False, "Image is too dark. Please adjust lighting or camera angle."

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if laplacian_var < min_blur_variance:
        return False, "Image is too blurry. Please hold the camera steady."

    return True, "Image quality is acceptable."
