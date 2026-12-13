"""Streamlit UI. Run: streamlit run app.py"""

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from src import pipeline
from src.utils import load_image

FILTERS = {
    "Color": "color",
    "Grayscale": "gray",
    "Black & white": "adaptive",
    "Black & white (high contrast)": "clahe",
}


def move_nearest(corners: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    """Return the corners with the one closest to `point` moved there."""
    moved = corners.copy()
    moved[np.argmin(np.linalg.norm(corners - point, axis=1))] = point
    return moved


def pick_corners(image: np.ndarray, detected: np.ndarray | None, key: str) -> np.ndarray:
    """Show the photo; each click moves the nearest corner."""
    if detected is None:
        h, w = image.shape[:2]
        detected = np.float32([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]) * [w, h]
    corners = st.session_state.setdefault(key, detected)
    if st.button("Reset corners"):
        st.session_state[key] = detected
        st.rerun()

    st.caption("Click where a corner should be. The nearest corner moves there.")
    preview, scale = pipeline.resize_for_processing(pipeline.draw_corners(image, corners), 700)
    click = streamlit_image_coordinates(
        cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), key=f"{key}-image"
    )
    # The component repeats its last click on every rerun, so apply each one only once.
    if click and click != st.session_state.get(f"{key}-click"):
        st.session_state[f"{key}-click"] = click
        # The browser may shrink the image, so map from displayed size back to the original.
        x = click["x"] * preview.shape[1] / click["width"] / scale
        y = click["y"] * preview.shape[0] / click["height"] / scale
        st.session_state[key] = move_nearest(corners, (x, y))
        st.rerun()
    return corners


def main() -> None:
    st.title("Document Scanner")
    upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"])
    if upload is None:
        return
    try:
        image = load_image(upload)
    except OSError:
        st.error("Could not read that image.")
        return

    mode = st.radio("Corners", ["Automatic", "Manual"], horizontal=True)
    corners, _ = pipeline.detect_document(image)

    if mode == "Manual":
        corners = pick_corners(image, corners, f"corners-{upload.file_id}")
    elif corners is None:
        st.warning("No page found. Switch to Manual and set the corners yourself.")
        return
    else:
        st.image(pipeline.draw_corners(image, corners), channels="BGR", width=350)

    choice = st.selectbox("Filter", list(FILTERS), index=None, placeholder="Choose a filter")
    if choice is None:
        return
    output = pipeline.scan(image, corners, FILTERS[choice]).output
    st.image(output, channels="BGR" if output.ndim == 3 else "RGB")
    st.download_button(
        "Download scan",
        cv2.imencode(".png", output)[1].tobytes(),
        file_name=f"{Path(upload.name).stem}_scan.png",
        mime="image/png",
    )


if __name__ == "__main__":
    main()
