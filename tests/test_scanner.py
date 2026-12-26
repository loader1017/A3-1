import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import main as app  # noqa: E402
from scanner.convolution import blur_loop, blur_vectorized, gaussian_kernel  # noqa: E402
from scanner.geometry import intersect_lines, order_points, output_size, warp_document  # noqa: E402
from scanner.io_utils import read_image, write_image  # noqa: E402
from scanner.pdf_export import save_pdf  # noqa: E402
from scanner.pipeline import binarize, odd, scan  # noqa: E402

SAMPLE = os.path.join(ROOT, "data", "images", "06_receipt_wood.png")


def synthetic():
    image = np.full((600, 800, 3), 60, np.uint8)
    quad = np.array([[220, 100], [560, 140], [600, 500], [180, 470]], np.int32)
    cv2.fillConvexPoly(image, quad, (240, 240, 240))
    return image, quad.astype(np.float32)


def test_order_points_any_input_order():
    expected = np.array([[10, 10], [110, 20], [105, 200], [5, 190]], np.float32)
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert np.allclose(order_points(expected[rng.permutation(4)]), expected)


def test_order_points_tilted_card():
    # 14번 명함: x+y 방식은 좌하를 좌상으로 잘못 고른다
    card = np.array([[646, 160], [1401, 419], [1156, 869], [208, 355]], np.float32)
    assert np.allclose(order_points(card[[3, 1, 0, 2]]), card)


def test_order_points_rejects_wrong_count():
    with pytest.raises(ValueError):
        order_points([[0, 0], [1, 1], [2, 2]])


def test_intersection_and_parallel():
    assert np.allclose(intersect_lines((0, 0), (2, 2), (0, 2), (2, 0)), (1, 1))
    assert intersect_lines((0, 0), (1, 0), (0, 1), (1, 1)) is None


def test_output_keeps_aspect_ratio():
    quad = np.array([[0, 0], [300, 0], [300, 600], [0, 600]], np.float32)
    assert output_size(quad) == (300, 600)
    warped, _ = warp_document(np.zeros((700, 400, 3), np.uint8), quad)
    assert warped.shape == (600, 300, 3)


@pytest.mark.parametrize("auto", [False, True])
def test_scan_synthetic(auto):
    image, quad = synthetic()
    detection, warped, binary = scan(image, auto=auto)
    assert np.abs(detection.quad - quad).max() < 8
    assert set(np.unique(binary)) <= {0, 255}


@pytest.mark.parametrize("auto", [False, True])
def test_blank_image_is_not_a_document(auto):
    detection, warped, binary = scan(np.full((400, 400, 3), 128, np.uint8), auto=auto)
    assert detection.quad is None and warped is None and binary is None


def test_adaptive_threshold_survives_shadow():
    page = np.tile(np.linspace(230, 90, 400).astype(np.uint8), (400, 1))
    page[100:104, 20:380] = (page[100:104, 20:380] * 0.4).astype(np.uint8)
    binary = binarize(page)
    assert (binary[101:103, 30:370] == 0).mean() > 0.95
    assert (binary[200:300] == 255).mean() > 0.99


def test_convolution_matches_opencv():
    gray = np.random.default_rng(1).integers(0, 256, (40, 50), dtype=np.uint8)
    assert abs(gaussian_kernel(7).sum() - 1) < 1e-12
    for size in (3, 7):
        fast = blur_vectorized(gray, size)
        assert np.array_equal(fast, blur_loop(gray, size))
        expected = cv2.GaussianBlur(gray, (size, size), 0)
        assert np.abs(fast.astype(int) - expected.astype(int)).max() <= 1


def test_odd():
    assert [odd(v) for v in (0, 1, 2, 7, 8)] == [1, 1, 3, 7, 9]


def test_korean_path_and_pdf(tmp_path):
    path = str(tmp_path / "한글 폴더" / "문서.png")
    image, _ = synthetic()
    write_image(path, image)
    assert np.array_equal(read_image(path), image)
    pdf = save_pdf(str(tmp_path / "out.pdf"), [image, image[:, :, 0]])
    with open(pdf, "rb") as f:
        assert f.read(5) == b"%PDF-"


def test_cli_no_gui(tmp_path):
    assert app.main([SAMPLE, "--no-gui", "--pdf", "-o", str(tmp_path)]) == 0
    names = {p.name for p in tmp_path.iterdir()}
    assert "06_receipt_wood_scanned.png" in names and "06_receipt_wood_scanned.pdf" in names
    assert len(names) == 7
    assert app.main([str(tmp_path / "none.jpg"), "--no-gui"]) == 2


class FakeCamera:
    def __init__(self, frame):
        self.frame, self.released = frame, False

    def isOpened(self):
        return True

    def read(self):
        return True, self.frame.copy()

    def release(self):
        self.released = True


def test_webcam_save_and_quit(tmp_path, monkeypatch):
    keys = iter([255, ord("s"), ord("q")])
    monkeypatch.setattr(app.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(app.cv2, "waitKey", lambda _: next(keys, 255))
    camera = FakeCamera(synthetic()[0])
    args = app.parse_args(["--webcam", "-o", str(tmp_path)])
    assert app.run_webcam(args, camera) == 0
    assert camera.released
    assert any(p.name.endswith("_scanned.png") for p in tmp_path.iterdir())
