"""Tests for embedder: cache suffix invalidation, crop margin, and crop cache round-trip."""
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import detector
import embedder

_BASE = Path(__file__).resolve().parent.parent


@pytest.fixture
def wtmp():
    d = _BASE / ".pytest-tmp-embed" / uuid.uuid4().hex
    d.mkdir(parents=True, exist_ok=True)
    yield str(d)
    shutil.rmtree(str(d), ignore_errors=True)


# ---------------------------------------------------------------------------
# Cache suffix invalidation
# ---------------------------------------------------------------------------

def _set_cache_inputs(monkeypatch, clip_name="ViT-B-16", clip_pretrained="openai",
                      yolo_name="yolov8n.pt", conf=0.25, iou=0.7, size=640):
    monkeypatch.setattr(embedder, "CLIP_MODEL_NAME", clip_name)
    monkeypatch.setattr(embedder, "CLIP_PRETRAINED", clip_pretrained)
    monkeypatch.setattr(detector, "YOLO_MODEL_NAME", yolo_name)
    monkeypatch.setattr(detector, "YOLO_CONF", conf)
    monkeypatch.setattr(detector, "IOU_THRESHOLD", iou)
    monkeypatch.setattr(detector, "YOLO_INPUT_SIZE", size)


def test_cache_suffix_defaults_unsuffixed(monkeypatch):
    _set_cache_inputs(monkeypatch)
    assert embedder._cache_suffix() == ""


def test_cache_suffix_conf_invalidates(monkeypatch):
    _set_cache_inputs(monkeypatch)
    default = embedder._cache_suffix()
    _set_cache_inputs(monkeypatch, conf=0.5)
    suffix = embedder._cache_suffix()
    assert suffix != default
    assert "conf" in suffix


def test_cache_suffix_iou_invalidates(monkeypatch):
    _set_cache_inputs(monkeypatch)
    default = embedder._cache_suffix()
    _set_cache_inputs(monkeypatch, iou=0.5)
    assert embedder._cache_suffix() != default


def test_cache_suffix_input_size_invalidates(monkeypatch):
    _set_cache_inputs(monkeypatch)
    default = embedder._cache_suffix()
    _set_cache_inputs(monkeypatch, size=320)
    suffix = embedder._cache_suffix()
    assert suffix != default
    assert "size320" in suffix


def test_cache_suffix_clip_model_invalidates(monkeypatch):
    _set_cache_inputs(monkeypatch)
    default = embedder._cache_suffix()
    _set_cache_inputs(monkeypatch, clip_name="ViT-L-14")
    assert embedder._cache_suffix() != default


# ---------------------------------------------------------------------------
# Crop margin expansion
# ---------------------------------------------------------------------------

def test_expand_bbox_math():
    ex1, ey1, ex2, ey2 = embedder._expand_bbox(0.5, 0.5, 0.6, 0.7, margin=0.10)
    # bw=0.1 -> dx=0.01; bh=0.2 -> dy=0.02.
    assert (ex1, ey1, ex2, ey2) == pytest.approx((0.49, 0.48, 0.61, 0.72))


def test_expand_bbox_clamped_to_image_bounds():
    ex1, ey1, ex2, ey2 = embedder._expand_bbox(0.0, 0.0, 0.1, 0.1, margin=0.5)
    assert (ex1, ey1) == (0.0, 0.0)
    assert (ex2, ey2) == pytest.approx((0.15, 0.15))


def test_crop_animals_expands_crop_keeps_bbox(monkeypatch):
    monkeypatch.setattr(embedder, "CROP_MARGIN", 0.10)
    monkeypatch.setattr(detector, "detect_animals", lambda img, conf=None: [(0.9, 0.5, 0.5, 0.6, 0.7)])
    img = Image.new("RGB", (100, 100), "red")
    crops = embedder.crop_animals(img)
    bbox, crop = crops[0]
    # Original tight bbox is preserved for Immich face placement.
    assert bbox == (0.5, 0.5, 0.6, 0.7)
    # Crop is expanded by the margin: (0.49, 0.48, 0.61, 0.72) on a 100px image.
    assert crop.size == (int(0.61 * 100) - int(0.49 * 100), int(0.72 * 100) - int(0.48 * 100))


def test_crop_animals_propagates_detection_error(monkeypatch):
    def boom(img, conf=None):
        raise detector.DetectionError("YOLO inference failed: boom")

    monkeypatch.setattr(detector, "detect_animals", boom)
    img = Image.new("RGB", (10, 10))
    with pytest.raises(detector.DetectionError, match="boom"):
        embedder.crop_animals(img)


# ---------------------------------------------------------------------------
# SQLite crop cache round-trip
# ---------------------------------------------------------------------------

def test_crop_cache_round_trip(wtmp):
    embedder.load_embed_cache(Path(wtmp))
    try:
        pairs = [([0.1, 0.2, 0.3, 0.4], np.array([1.0, 2.0, 3.0]))]
        embedder.store_crops("asset-1", pairs)
        loaded = embedder._load_crops("asset-1")
        assert loaded is not None
        bbox, vec = loaded[0]
        assert bbox == [0.1, 0.2, 0.3, 0.4]
        assert np.array_equal(vec, np.array([1.0, 2.0, 3.0]))

        # An empty list marks "no animal here" and round-trips too.
        embedder.store_crops("asset-2", [])
        assert embedder._load_crops("asset-2") == []

        assert embedder._load_crops("missing") is None
    finally:
        if embedder._crops_db is not None:
            embedder._crops_db.close()
        embedder._crops_db = None
