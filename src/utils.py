"""Corner ordering, output sizing, and image I/O."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def order_corners(points: np.ndarray) -> np.ndarray:
    """Return 4 points ordered top-left, top-right, bottom-right, bottom-left.

    Points are sorted clockwise (as seen on screen) around their centroid, then
    rotated so the one closest to the image origin (smallest x + y) comes first.
    Unlike the plain sum/difference trick, this never assigns one point to two
    corners when the document is rotated close to 45 degrees.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"Expected 4 points, got {pts.shape[0]}")

    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]

    sums = clockwise.sum(axis=1)
    # Ties (a perfect diamond) are broken by taking the higher point.
    start = min(range(4), key=lambda i: (sums[i], clockwise[i, 1]))
    return np.roll(clockwise, -start, axis=0)


def output_size(corners: np.ndarray) -> tuple[int, int]:
    """Return (width, height) of the rectified document.

    Uses the longer of each pair of opposite edges so no detail is downsampled.
    """
    tl, tr, br, bl = order_corners(corners)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return max(1, int(round(float(width)))), max(1, int(round(float(height))))


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as BGR, applying the EXIF orientation set by phone cameras.

    Pillow is used because cv2.imread fails on non-ASCII (e.g. Arabic) paths on Windows.
    """
    with Image.open(path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Save a grayscale or BGR image, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    Image.fromarray(image).save(path)


def list_images(folder: str | Path) -> list[Path]:
    """Return the image files directly inside a folder, sorted by name."""
    return sorted(
        p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
