"""Tests for detector: letterboxing, DetectionError, and sentinel handling."""
import queue

import pytest
from PIL import Image

import detector


# ---------------------------------------------------------------------------
# Letterboxing math
# ---------------------------------------------------------------------------

def test_letterbox_square():
    img = Image.new("RGB", (640, 640), "red")
    canvas, (pad_x, pad_y, scaled_w, scaled_h) = detector._letterbox_image(img, 640)
    assert canvas.size == (640, 640)
    assert (pad_x, pad_y, scaled_w, scaled_h) == (0, 0, 640, 640)


def test_letterbox_portrait():
    img = Image.new("RGB", (400, 800), "red")
    canvas, (pad_x, pad_y, scaled_w, scaled_h) = detector._letterbox_image(img, 640)
    # scale = min(640/400, 640/800) = 0.8 -> 320 x 640, centered horizontally.
    assert (scaled_w, scaled_h) == (320, 640)
    assert (pad_x, pad_y) == (160, 0)
    assert canvas.size == (640, 640)


def test_letterbox_landscape():
    img = Image.new("RGB", (800, 400), "red")
    canvas, (pad_x, pad_y, scaled_w, scaled_h) = detector._letterbox_image(img, 640)
    # scale = 0.8 -> 640 x 320, centered vertically.
    assert (scaled_w, scaled_h) == (640, 320)
    assert (pad_x, pad_y) == (0, 160)
    assert canvas.size == (640, 640)


def test_letterbox_letterbox_pixels_are_gray():
    img = Image.new("RGB", (400, 800), "black")
    canvas, (pad_x, pad_y, scaled_w, scaled_h) = detector._letterbox_image(img, 640)
    # Left padding column should be the gray fill, not the image.
    assert canvas.getpixel((pad_x // 2, 320)) == (114, 114, 114)


def test_unpad_box_full_content_portrait():
    # Content region in letterboxed coords is x in [0.25, 0.75], y in [0, 1].
    ux1, uy1, ux2, uy2 = detector._unpad_box(0.25, 0.0, 0.75, 1.0, 160, 0, 320, 640, 640)
    assert (ux1, uy1, ux2, uy2) == pytest.approx((0.0, 0.0, 1.0, 1.0))


def test_unpad_box_clamps_to_unit_range():
    ux1, uy1, ux2, uy2 = detector._unpad_box(0.0, -0.5, 1.0, 1.5, 0, 0, 640, 640, 640)
    assert (ux1, uy1, ux2, uy2) == pytest.approx((0.0, 0.0, 1.0, 1.0))


def test_unpad_box_degenerate_when_fully_padded():
    # A box entirely inside the left padding maps to x2 <= x1.
    ux1, uy1, ux2, uy2 = detector._unpad_box(0.0, 0.0, 0.2, 1.0, 160, 0, 320, 640, 640)
    assert ux2 <= ux1


# ---------------------------------------------------------------------------
# DetectionError
# ---------------------------------------------------------------------------

def test_detection_error_is_runtime_error():
    assert issubclass(detector.DetectionError, RuntimeError)


class _FakeQueue:
    def __init__(self, error):
        self.error = error

    def put(self, req):
        req.error = self.error
        req.event.set()


def test_detect_animals_raises_detection_error(monkeypatch):
    monkeypatch.setattr(detector, "_ensure_yolo_workers", lambda: None)
    monkeypatch.setattr(detector, "_wait_for_yolo_ready", lambda *a, **k: None)
    monkeypatch.setattr(detector, "_letterbox_image", lambda img, ts: (img, (0, 0, ts, ts)))
    monkeypatch.setattr(detector.torch, "from_numpy", lambda arr: arr, raising=False)
    monkeypatch.setattr(detector, "_yolo_queue", _FakeQueue("CUDA OOM"))

    img = Image.new("RGB", (64, 64))
    with pytest.raises(detector.DetectionError, match="YOLO inference failed: CUDA OOM"):
        detector.detect_animals(img)


# ---------------------------------------------------------------------------
# Sentinel handling in batch draining
# ---------------------------------------------------------------------------

def test_drain_batch_stops_at_sentinel():
    q = queue.Queue()
    q.put("a")
    q.put("b")
    q.put(detector._YOLO_STOP)
    q.put("c")
    batch, stop_seen = detector._drain_batch(q, 10, detector._YOLO_STOP)
    assert batch == ["a", "b"]
    assert stop_seen is True
    # The sentinel is consumed, never stacked into the batch.
    assert q.get_nowait() == "c"


def test_drain_batch_respects_limit():
    q = queue.Queue()
    q.put("a")
    q.put("b")
    batch, stop_seen = detector._drain_batch(q, 1, detector._YOLO_STOP)
    assert batch == ["a"]
    assert stop_seen is False
    assert q.get_nowait() == "b"


def test_drain_batch_empty():
    q = queue.Queue()
    batch, stop_seen = detector._drain_batch(q, 5, detector._YOLO_STOP)
    assert batch == []
    assert stop_seen is False
