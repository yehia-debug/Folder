"""Command-line entry point for single images and batch folders.

Usage:
    python -m src.cli                          # every image in data/raw
    python -m src.cli photo.jpg --debug
    python -m src.cli photo.jpg --manual       # click the corners yourself
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from src import pipeline
from src.utils import list_images, load_image, save_image

WINDOW = "Click 4 corners | r: reset | Enter: accept | Esc: skip"


def parse_corners(text: str) -> np.ndarray:
    """Parse "x1,y1,x2,y2,x3,y3,x4,y4" into a 4x2 array."""
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) != 8:
        raise argparse.ArgumentTypeError("expected 8 comma-separated numbers: x1,y1,...,x4,y4")
    return np.array(values, dtype=np.float32).reshape(4, 2)


def select_corners(image: np.ndarray) -> np.ndarray | None:
    """Let the user click the 4 corners in a window. Returns None if cancelled."""
    preview, scale = pipeline.resize_for_processing(image, 900)
    points: list[tuple[int, int]] = []

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            canvas = preview.copy()
            for point in points:
                cv2.circle(canvas, point, 6, (0, 0, 255), -1)
            if len(points) == 4:
                canvas = pipeline.draw_corners(canvas, np.array(points))
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("r"):
                points.clear()
            if key in (13, 10) and len(points) == 4:
                return np.array(points, dtype=np.float32) / scale
    finally:
        cv2.destroyAllWindows()


def process_file(path: Path, name: str, args: argparse.Namespace) -> bool:
    """Scan one image and write its results. Returns True on success."""
    image = load_image(path)

    corners = args.corners
    if corners is None:
        corners, edges = pipeline.detect_document(image)
        if args.debug:
            save_image(args.debug_dir / f"{name}_1_edges.png", edges)
        if args.manual:
            corners = select_corners(image)

    if corners is None:
        print(f"FAIL  {path.name}: no 4-corner document found (try --manual or --corners)")
        return False

    result = pipeline.scan(image, corners=corners, mode=args.mode)
    if args.debug:
        outline = pipeline.draw_corners(image, result.corners)
        save_image(args.debug_dir / f"{name}_2_corners.png", outline)
        save_image(args.debug_dir / f"{name}_3_warped.png", result.warped)

    destination = args.output / f"{name}.png"
    save_image(destination, result.output)
    height, width = result.output.shape[:2]
    print(f"OK    {path.name} -> {destination} ({width}x{height})")
    return True


def output_names(paths: list[Path]) -> list[str]:
    """Use each file's stem, adding the extension when two stems collide."""
    stems = [p.stem.lower() for p in paths]
    return [
        f"{p.stem}_{p.suffix[1:].lower()}" if stems.count(p.stem.lower()) > 1 else p.stem
        for p in paths
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli", description="Turn photos of documents into flat scans."
    )
    parser.add_argument(
        "input", nargs="?", type=Path, default=Path("data/raw"), help="image file or folder"
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("data/output"))
    parser.add_argument("--mode", choices=pipeline.ENHANCE_MODES, default="adaptive")
    parser.add_argument("--debug", action="store_true", help="save edge/corner/warp images")
    parser.add_argument("--debug-dir", type=Path, default=Path("data/debug"))
    parser.add_argument("--manual", action="store_true", help="always pick corners by hand")
    parser.add_argument("--corners", type=parse_corners, help="x1,y1,...,x4,y4 (single image only)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Arabic filenames must not crash printing on a legacy Windows code page.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if args.input.is_dir():
        if args.corners is not None:
            parser.error("--corners only works with a single image")
        paths = list_images(args.input)
    elif args.input.is_file():
        paths = [args.input]
    else:
        parser.error(f"input not found: {args.input}")

    if not paths:
        print(f"No images found in {args.input}")
        return 1

    succeeded = 0
    for path, name in zip(paths, output_names(paths), strict=True):
        try:
            succeeded += process_file(path, name, args)
        except (OSError, ValueError, cv2.error) as error:
            # One bad file shouldn't stop the rest of the batch.
            print(f"FAIL  {path.name}: {error}")

    print(f"\n{succeeded}/{len(paths)} scanned")
    return 0 if succeeded == len(paths) else 1


if __name__ == "__main__":
    sys.exit(main())
