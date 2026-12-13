"""Pure OpenCV functions: preprocessing, edges, corners, warp, enhancement.

Nothing here touches the filesystem or opens windows.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from src.utils import order_corners, output_size

PROCESSING_SIZE = 800  # longest side, in pixels, used for corner detection
MIN_AREA_RATIO = 0.15  # a document must cover at least this fraction of the photo
MIN_SIDE_SUPPORT = 0.6  # fraction of every side that must lie on a detected edge
SENSITIVE_CANNY = (20, 60)  # second pass for pale documents on pale backgrounds
PAGE_MARGIN = 1.07  # outward growth of page-region corners; losing text is worse than extra border
ENHANCE_MODES = ("adaptive", "clahe", "gray", "color")


@dataclass
class ScanResult:
    corners: np.ndarray  # ordered TL, TR, BR, BL in original image coordinates
    warped: np.ndarray  # rectified color image
    output: np.ndarray  # enhanced final scan


def resize_for_processing(image: np.ndarray, size: int = PROCESSING_SIZE) -> tuple:
    """Shrink so the longest side is at most `size`. Returns (resized, scale)."""
    scale = min(1.0, size / max(image.shape[:2]))
    if scale == 1.0:
        return image.copy(), 1.0
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return resized, scale


def preprocess(image: np.ndarray) -> np.ndarray:
    """Convert to grayscale and apply a Gaussian blur."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.GaussianBlur(gray, (5, 5), 0)


def detect_edges(blurred: np.ndarray, thresholds: tuple | None = None) -> np.ndarray:
    """Canny edge detection, by default with thresholds derived from the image contrast."""
    if thresholds is None:
        # Otsu's threshold tracks the paper/background contrast better than fixed values.
        high, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        high = float(np.clip(high, 50, 200))
        thresholds = (high * 0.4, high)
    edges = cv2.Canny(blurred, *thresholds)
    # Close small gaps so the page outline forms one contour.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def side_support(edges: np.ndarray, polygon: np.ndarray) -> float:
    """Return the edge coverage (0 to 1) of the polygon's weakest side."""
    thick = cv2.dilate(edges, np.ones((7, 7), np.uint8))
    points = polygon.reshape(-1, 2).astype(float)
    limit = np.array([edges.shape[1] - 1, edges.shape[0] - 1])
    weakest = 1.0
    for start, end in zip(points, np.roll(points, -1, axis=0), strict=True):
        samples = np.linspace(start, end, 100).round().astype(int).clip(0, limit)
        weakest = min(weakest, float(np.mean(thick[samples[:, 1], samples[:, 0]] > 0)))
    return weakest


def find_document_corners(
    edges: np.ndarray, min_area_ratio: float = MIN_AREA_RATIO
) -> np.ndarray | None:
    """Return the largest convex 4-point polygon in an edge map, or None."""
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * edges.shape[0] * edges.shape[1]

    best, best_area = None, min_area
    for contour in contours:
        # The hull bridges small breaks and notches (e.g. a thumb on the page edge).
        hull = cv2.convexHull(contour)
        if cv2.contourArea(hull) < best_area:
            continue
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.02, 0.03, 0.05):
            polygon = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(polygon) == 4:
                area = cv2.contourArea(polygon)
                # Background clutter can inflate a hull into a quad with made-up sides.
                if area >= best_area and side_support(edges, polygon) >= MIN_SIDE_SUPPORT:
                    best, best_area = polygon, area
                    break

    return None if best is None else order_corners(best)


def paper_mask(gray: np.ndarray) -> np.ndarray:
    """Mark bright paper pixels, cut apart along strong edges such as a book's spine."""
    # A grayscale closing erases text so that only page-sized structure remains.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    smooth = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel), (5, 5), 0)
    otsu, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Below Otsu's value so the shaded part of a page still counts as paper.
    _, mask = cv2.threshold(smooth, otsu * 0.7, 255, cv2.THRESH_BINARY)

    edges = cv2.Canny(smooth, *SENSITIVE_CANNY)
    mask[cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0] = 0

    # The spine is often faint in places, so extend long near-vertical edges across the image.
    height = gray.shape[0]
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360, 60, minLineLength=int(height * 0.2), maxLineGap=25
    )
    for x1, y1, x2, y2 in [] if lines is None else lines.reshape(-1, 4):
        if abs(y2 - y1) > 3 * abs(x2 - x1):
            slope = (x2 - x1) / (y2 - y1)
            top, bottom = int(x1 - slope * y1), int(x1 + slope * (height - y1))
            cv2.line(mask, (top, 0), (bottom, height), 0, 5)
    return mask


def find_page_region(gray: np.ndarray) -> np.ndarray | None:
    """Fit 4 corners to the largest paper-colored region, or return None.

    Handles pages with no closed 4-sided outline: open books, curled edges,
    or pages that run out of the frame.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(paper_mask(gray), connectivity=4)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (labels == largest).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    perimeter = cv2.arcLength(hull, True)

    for epsilon in np.arange(0.01, 0.1, 0.005):
        polygon = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(polygon) != 4:
            continue
        quad_area = cv2.contourArea(polygon)
        # Reject tiny regions, "the whole photo", and shapes that aren't page-like.
        if not 0.25 <= quad_area / gray.size <= 0.97:
            return None
        if stats[largest, cv2.CC_STAT_AREA] < 0.7 * quad_area:
            return None
        # An outward margin keeps curved edges and page numbers in the scan.
        corners = order_corners(polygon)
        center = corners.mean(axis=0)
        corners = center + (corners - center) * PAGE_MARGIN
        limit = np.array([gray.shape[1] - 1, gray.shape[0] - 1])
        return np.clip(corners, 0, limit).astype(np.float32)
    return None


def detect_document(image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Locate the document. Returns (corners in original coordinates or None, edge map)."""
    small, scale = resize_for_processing(image)
    blurred = preprocess(small)
    edges = detect_edges(blurred)
    corners = find_document_corners(edges)
    if corners is None:
        sensitive = detect_edges(blurred, SENSITIVE_CANNY)
        corners = find_document_corners(sensitive)
        if corners is not None:
            edges = sensitive
    if corners is None:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        corners = find_page_region(gray)
    if corners is not None:
        corners = corners / scale
    return corners, edges


def warp_perspective(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Flatten the quadrilateral described by `corners` into an upright rectangle."""
    ordered = order_corners(corners)
    width, height = output_size(ordered)
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(ordered, target)
    return cv2.warpPerspective(
        image, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def enhance(image: np.ndarray, mode: str = "adaptive") -> np.ndarray:
    """Apply the final "scanned" look.

    adaptive: local thresholding, best for text pages.
    clahe:    contrast equalization followed by Otsu binarization.
    gray:     contrast-equalized grayscale, keeps photos on ID cards legible.
    color:    the rectified image unchanged.
    """
    if mode not in ENHANCE_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {ENHANCE_MODES}")
    if mode == "color":
        return image.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    if mode == "adaptive":
        # The neighborhood scales with resolution so thick strokes don't turn hollow.
        block = max(15, min(gray.shape) // 30) | 1  # must be odd
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.adaptiveThreshold(
            smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 12
        )

    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if mode == "gray":
        return equalized
    _, binary = cv2.threshold(equalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def scan(
    image: np.ndarray, corners: np.ndarray | None = None, mode: str = "adaptive"
) -> ScanResult | None:
    """Run the full pipeline. Returns None if no corners are given or detected."""
    if corners is None:
        corners, _ = detect_document(image)
        if corners is None:
            return None
    corners = order_corners(corners)
    warped = warp_perspective(image, corners)
    return ScanResult(corners=corners, warped=warped, output=enhance(warped, mode))


def draw_corners(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return a copy of the image with the outline and corner labels drawn on it."""
    canvas = image.copy()
    pts = order_corners(corners).astype(int)
    thickness = max(2, max(canvas.shape[:2]) // 300)
    cv2.polylines(canvas, [pts], True, (0, 255, 0), thickness)
    for label, (x, y) in zip(("TL", "TR", "BR", "BL"), pts, strict=True):
        cv2.circle(canvas, (int(x), int(y)), thickness * 3, (0, 0, 255), -1)
        cv2.putText(
            canvas,
            label,
            (int(x) + thickness * 4, int(y) - thickness * 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            thickness / 3,
            (0, 0, 255),
            thickness,
        )
    return canvas
