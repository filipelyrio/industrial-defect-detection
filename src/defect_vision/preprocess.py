"""Deterministic OpenCV preprocessing for industrial surface inspection."""

from typing import Literal

import cv2
import numpy as np

AblationMode = Literal["raw", "clahe"]


def decode_image(payload: bytes) -> np.ndarray:
    """Decode raw image bytes into a 3-channel BGR uint8 OpenCV image."""
    buf = np.frombuffer(payload, dtype=np.uint8)
    if buf.size == 0:
        raise ValueError("Empty image payload")
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image bytes")
    return image


def apply_preprocessing(
    image: np.ndarray,
    mode: AblationMode = "raw",
    *,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
) -> np.ndarray:
    """Apply controlled contrast normalization for metallic surface inspection.

    In `clahe` mode, luminance contrast is locally equalized via CLAHE to
    mitigate illumination drift across hot-rolled steel strips without altering
    bounding-box geometry.
    """
    if mode not in ("raw", "clahe"):
        raise ValueError(f"Unsupported preprocessing mode: {mode}")
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        bgr = image.copy()
    else:
        raise ValueError(f"Expected 2D grayscale or 3-channel BGR image, got shape {image.shape}")

    if mode == "raw":
        return bgr

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def to_cnn_tensor_array(image: np.ndarray, size: int) -> np.ndarray:
    """Resize BGR image to (1, size, size) normalized float32 grayscale array."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized[np.newaxis, :, :]
