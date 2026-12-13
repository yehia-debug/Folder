import cv2
import numpy as np
import pytest

import app
from src import cli, pipeline
from src.utils import load_image, order_corners, output_size, save_image

# A skewed page inside a 1200x1600 photo, ordered TL, TR, BR, BL.
PAGE = np.array([[220, 200], [950, 260], [1040, 1380], [140, 1300]], dtype=np.float32)


def make_photo(corners=PAGE, size=(1600, 1200)):
    """A bright page with some dark "text" on a dark background."""
    photo = np.full((*size, 3), 40, dtype=np.uint8)
    cv2.fillConvexPoly(photo, corners.astype(np.int32), (225, 225, 225))
    for y in range(450, 1100, 80):
        cv2.line(photo, (350, y), (800, y + 20), (30, 30, 30), 8)
    return photo


@pytest.mark.parametrize("permutation", [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]])
def test_order_corners_is_independent_of_input_order(permutation):
    np.testing.assert_array_equal(order_corners(PAGE[permutation]), PAGE)


def test_order_corners_accepts_opencv_contour_shape():
    np.testing.assert_array_equal(order_corners(PAGE.reshape(4, 1, 2)), PAGE)


def test_order_corners_diamond_keeps_all_four_points():
    diamond = np.array([[100, 0], [200, 100], [100, 200], [0, 100]], dtype=np.float32)
    ordered = order_corners(diamond[[2, 0, 3, 1]])
    assert len({tuple(p) for p in ordered}) == 4
    np.testing.assert_array_equal(ordered, diamond)


def test_order_corners_rejects_wrong_count():
    with pytest.raises(ValueError):
        order_corners(np.zeros((3, 2)))


def test_output_size_uses_longest_edges():
    trapezoid = np.array([[50, 0], [250, 0], [300, 400], [0, 400]], dtype=np.float32)
    width, height = output_size(trapezoid)
    assert width == 300
    assert height == round(float(np.hypot(50, 400)))


def test_warp_output_dimensions():
    rectangle = np.array([[10, 20], [310, 20], [310, 220], [10, 220]], dtype=np.float32)
    warped = pipeline.warp_perspective(np.zeros((400, 500, 3), np.uint8), rectangle)
    assert warped.shape == (200, 300, 3)


def test_detect_document_finds_page_corners():
    corners, _ = pipeline.detect_document(make_photo())
    assert corners is not None
    np.testing.assert_allclose(corners, PAGE, atol=10)


def test_detect_document_ignores_background_lines_touching_the_page():
    photo = make_photo()
    outside = np.full(photo.shape[:2], 255, np.uint8)
    cv2.fillConvexPoly(outside, PAGE.astype(np.int32), 0)
    lines = np.zeros_like(outside)
    for y in range(0, 1600, 90):
        cv2.line(lines, (0, y), (1199, y + 40), 255, 6)
    photo[(lines > 0) & (outside > 0)] = (140, 140, 140)

    corners, _ = pipeline.detect_document(photo)

    assert corners is not None
    np.testing.assert_allclose(corners, PAGE, atol=10)


def test_detect_document_handles_low_contrast_background():
    photo = make_photo()
    photo[np.all(photo == 40, axis=2)] = 200

    corners, _ = pipeline.detect_document(photo)

    assert corners is not None
    np.testing.assert_allclose(corners, PAGE, atol=10)


def test_detect_document_handles_page_with_curved_edges():
    # Bowed top and bottom, like an open book: no clean 4-sided outline.
    x = np.linspace(200, 1000, 50)
    bow = -60 * np.sin(np.linspace(0, np.pi, 50))
    outline = np.vstack([np.c_[x, 250 + bow], np.c_[x, 1350 + bow][::-1]]).astype(np.int32)
    photo = np.full((1600, 1200, 3), 40, np.uint8)
    cv2.fillPoly(photo, [outline], (225, 225, 225))

    corners, _ = pipeline.detect_document(photo)

    assert corners is not None
    np.testing.assert_allclose(corners[:, 0], [200, 1000, 1000, 200], atol=60)
    assert corners[:2, 1].max() < 280
    assert corners[2:, 1].min() > 1320


def test_detect_document_returns_none_for_blank_image():
    corners, _ = pipeline.detect_document(np.full((600, 800, 3), 128, np.uint8))
    assert corners is None
    assert pipeline.scan(np.full((600, 800, 3), 128, np.uint8)) is None


def test_scan_produces_binary_page_of_expected_size():
    result = pipeline.scan(make_photo())
    width, height = output_size(PAGE)
    assert result.output.shape[0] == pytest.approx(height, abs=15)
    assert result.output.shape[1] == pytest.approx(width, abs=15)
    assert set(np.unique(result.output)) <= {0, 255}


@pytest.mark.parametrize("mode", pipeline.ENHANCE_MODES)
def test_enhance_modes_keep_dimensions(mode):
    image = make_photo()
    assert pipeline.enhance(image, mode).shape[:2] == image.shape[:2]


def test_enhance_rejects_unknown_mode():
    with pytest.raises(ValueError):
        pipeline.enhance(make_photo(), "sepia")


def test_image_io_round_trip_with_arabic_filename(tmp_path):
    image = make_photo()
    path = tmp_path / "صفحة.png"
    save_image(path, image)
    np.testing.assert_array_equal(load_image(path), image)


def test_cli_batch_writes_outputs_and_debug_images(tmp_path):
    raw, out, debug = tmp_path / "raw", tmp_path / "out", tmp_path / "debug"
    save_image(raw / "page.png", make_photo())
    (raw / "broken.jpg").write_bytes(b"not an image")

    code = cli.main([str(raw), "-o", str(out), "--debug", "--debug-dir", str(debug)])

    assert code == 1  # the broken file is reported, the good one still processed
    assert (out / "page.png").exists()
    assert sorted(p.name for p in debug.iterdir()) == [
        "page_1_edges.png",
        "page_2_corners.png",
        "page_3_warped.png",
    ]


def test_cli_manual_corners_bypass_detection(tmp_path):
    source = tmp_path / "blank.png"
    save_image(source, np.full((600, 800, 3), 128, np.uint8))

    code = cli.main(
        [str(source), "-o", str(tmp_path / "out"), "--corners", "10,20,310,20,310,220,10,220"]
    )

    assert code == 0
    assert load_image(tmp_path / "out" / "blank.png").shape == (200, 300, 3)


def test_output_names_disambiguates_matching_stems(tmp_path):
    paths = [tmp_path / "a.jpg", tmp_path / "a.png", tmp_path / "b.jpg"]
    assert cli.output_names(paths) == ["a_jpg", "a_png", "b"]


def test_cli_manual_opens_picker_even_when_detection_works(tmp_path, monkeypatch):
    source = tmp_path / "page.png"
    save_image(source, make_photo())
    picked = np.array([[10, 20], [310, 20], [310, 220], [10, 220]], dtype=np.float32)
    monkeypatch.setattr(cli, "select_corners", lambda image: picked)

    assert cli.main([str(source), "-o", str(tmp_path / "out"), "--manual"]) == 0
    assert load_image(tmp_path / "out" / "page.png").shape == (200, 300, 3)


def test_ui_click_moves_only_the_nearest_corner():
    moved = app.move_nearest(PAGE, (1000, 250))
    np.testing.assert_array_equal(moved[1], [1000, 250])
    np.testing.assert_array_equal(moved[[0, 2, 3]], PAGE[[0, 2, 3]])
