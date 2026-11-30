"""Tests for poller helpers, in particular the poll cursor advance logic."""
import poller


def test_advance_ms_increments_millisecond():
    assert poller._advance_ms("2026-07-25T14:35:03.549Z") == "2026-07-25T14:35:03.550Z"


def test_advance_ms_rolls_over_second():
    assert poller._advance_ms("2026-07-25T14:35:03.999Z") == "2026-07-25T14:35:04.000Z"


def test_advance_ms_rolls_over_day():
    assert poller._advance_ms("2026-07-25T23:59:59.999Z") == "2026-07-26T00:00:00.000Z"


def test_advance_ms_result_excludes_source_asset():
    """The whole point: an inclusive createdAfter/takenAfter filter using the
    advanced cursor must not match an asset with the original timestamp."""
    original = "2026-07-25T14:35:03.549Z"
    advanced = poller._advance_ms(original)
    assert advanced > original


# ---------------------------------------------------------------------------
# classify_outcome
# ---------------------------------------------------------------------------

def test_classify_outcome_unknown():
    assert poller.classify_outcome("unknown", 0.99, "2026-06-01T00:00:00Z", {}) == "unknown"


def test_classify_outcome_out_of_range_beats_low_confidence():
    """A low-confidence guess for a pet who was not even in range on that date must
    be dropped as out_of_range, not surfaced as a low-confidence review candidate."""
    cfg = {"since": "2025-01-01", "until": "2025-12-31"}
    outcome = poller.classify_outcome("Dobby", 0.67, "2026-06-01T00:00:00Z", cfg, threshold=0.8)
    assert outcome == "out_of_range"


def test_classify_outcome_out_of_range_beats_confident():
    cfg = {"since": "2025-01-01", "until": "2025-12-31"}
    outcome = poller.classify_outcome("Dobby", 0.95, "2026-06-01T00:00:00Z", cfg, threshold=0.8)
    assert outcome == "out_of_range"


def test_classify_outcome_low_confidence_when_in_range():
    cfg = {"since": "2025-01-01", "until": "2027-12-31"}
    outcome = poller.classify_outcome("Dobby", 0.67, "2026-06-01T00:00:00Z", cfg, threshold=0.8)
    assert outcome == "low_confidence"


def test_classify_outcome_confident_when_in_range():
    cfg = {"since": "2025-01-01", "until": "2027-12-31"}
    outcome = poller.classify_outcome("Dobby", 0.95, "2026-06-01T00:00:00Z", cfg, threshold=0.8)
    assert outcome == "confident"


def test_classify_outcome_no_date_bounds_never_out_of_range():
    outcome = poller.classify_outcome("Dobby", 0.67, "2026-06-01T00:00:00Z", {}, threshold=0.8)
    assert outcome == "low_confidence"


def _stub_scan(monkeypatch, assets, thumb):
    import classifier as clf_mod
    import data
    import embedder as emb
    import immich as imm
    import inference

    monkeypatch.setattr(data, "load_config", lambda dd: {"Rex": {"person_id": "p1"}})
    monkeypatch.setattr(data, "load_pet_refs", lambda name, dd: ["ref"])
    monkeypatch.setattr(data, "load_negatives", lambda dd: [])
    monkeypatch.setattr(clf_mod, "build_classifier", lambda *a: (["Rex"], None, None))
    monkeypatch.setattr(imm, "fetch_assets_taken_after", lambda since, before: assets)
    monkeypatch.setattr(emb, "fetch_thumbnail", thumb)
    monkeypatch.setattr(emb, "save_embed_cache", lambda: None)
    monkeypatch.setattr(inference, "describe_model_failure", lambda before: None)


def test_scan_counts_processed_for_every_outcome(tmp_path, monkeypatch):
    """processed counts each finished asset, whether it had no thumbnail or raised."""
    assets = [(f"a{i}", "2026-01-02T00:00:00.000Z") for i in range(5)]

    def thumb(aid):
        if aid == "a0":
            raise RuntimeError("boom")
        return None

    _stub_scan(monkeypatch, assets, thumb)
    counts: dict = {}
    poller.run_poll_cycle(str(tmp_path), live_counts=counts, manual=True, scan_since="2026-01-01T00:00:00.000Z")

    assert counts["fetched"] == 5
    assert counts["processed"] == 5
    assert counts["no_thumb"] == 4
    assert counts["failed"] == 1


def test_scan_processed_is_live_during_scan(tmp_path, monkeypatch):
    """The shared counts dict exposes progress while assets are still being processed."""
    assets = [(f"a{i}", "2026-01-02T00:00:00.000Z") for i in range(3)]
    counts: dict = {}
    seen = []

    def thumb(aid):
        seen.append((counts.get("fetched"), counts.get("processed")))
        return None

    import embedder as emb
    monkeypatch.setattr(emb, "SCAN_WORKERS", 1)
    _stub_scan(monkeypatch, assets, thumb)
    poller.run_poll_cycle(str(tmp_path), live_counts=counts, manual=True, scan_since="2026-01-01T00:00:00.000Z")

    assert all(total == 3 for total, _ in seen)
    assert seen[0][1] == 0
    assert counts["processed"] == 3


def test_processed_is_not_persisted_to_poll_status(tmp_path, monkeypatch):
    import data
    assets = [("a0", "2026-01-02T00:00:00.000Z")]
    _stub_scan(monkeypatch, assets, lambda aid: None)
    poller.run_poll_cycle(str(tmp_path), live_counts={}, manual=True, scan_since="2026-01-01T00:00:00.000Z")
    status = data.load_poll_status(tmp_path)
    assert status["counts"]["fetched"] == 1
    assert "processed" not in status["counts"]


# ---------------------------------------------------------------------------
# asset_in_range tolerant date parsing
# ---------------------------------------------------------------------------

def test_asset_in_range_tolerates_invalid_bounds():
    assert poller.asset_in_range("2026-06-01T00:00:00Z", "not-a-date", None) is True
    assert poller.asset_in_range("2026-06-01T00:00:00Z", None, "also-bad") is True
    assert poller.asset_in_range("2026-06-01T00:00:00Z", "2025-01-01", "2025-12-31") is False


# ---------------------------------------------------------------------------
# _safe_next_cursor
# ---------------------------------------------------------------------------

def test_safe_next_cursor_no_failures_advances_past_latest():
    assets = [
        ("a", "2026-01-01T00:00:00.000Z", "x"),
        ("b", "2026-01-01T01:00:00.000Z", "x"),
    ]
    assert poller._safe_next_cursor(assets, set(), "prev") == poller._advance_ms("2026-01-01T01:00:00.000Z")


def test_safe_next_cursor_holds_before_earliest_failed():
    assets = [
        ("ok1", "2026-01-01T00:00:00.000Z", "x"),
        ("bad", "2026-01-01T01:00:00.000Z", "x"),
        ("ok2", "2026-01-01T02:00:00.000Z", "x"),
    ]
    assert poller._safe_next_cursor(assets, {"bad"}, "prev") == poller._advance_ms("2026-01-01T00:00:00.000Z")


def test_safe_next_cursor_keeps_previous_when_first_asset_failed():
    assets = [
        ("bad", "2026-01-01T00:00:00.000Z", "x"),
        ("ok", "2026-01-01T01:00:00.000Z", "x"),
    ]
    assert poller._safe_next_cursor(assets, {"bad"}, "prev") == "prev"


# ---------------------------------------------------------------------------
# Detection failure and the classify -> post_face path
# ---------------------------------------------------------------------------

def _stub_scan_full(monkeypatch, assets, fetch_created_after=False):
    import data
    import classifier as clf_mod
    import embedder as emb
    import immich as imm
    import inference

    monkeypatch.setattr(data, "load_config", lambda dd: {"Rex": {"person_id": "p1"}})
    monkeypatch.setattr(data, "load_pet_refs", lambda name, dd: ["ref"])
    monkeypatch.setattr(data, "load_negatives", lambda dd: [])
    monkeypatch.setattr(clf_mod, "build_classifier", lambda *a: (["Rex"], None, None))
    monkeypatch.setattr(clf_mod, "classify", lambda vec, names, clf, scaler: ("Rex", 0.95))
    monkeypatch.setattr(imm, "fetch_asset_face_person_ids", lambda aid: set())
    monkeypatch.setattr(imm, "post_face_sync", lambda aid, pid, bbox=None, size=None: "face-1")
    monkeypatch.setattr(emb, "embed_image", lambda img: [1.0])
    monkeypatch.setattr(emb, "save_embed_cache", lambda: None)
    monkeypatch.setattr(inference, "describe_model_failure", lambda before: None)
    if fetch_created_after:
        monkeypatch.setattr(imm, "fetch_assets_created_after", lambda after: assets)
    else:
        monkeypatch.setattr(imm, "fetch_assets_taken_after", lambda since, before: assets)


def test_detection_error_marks_failed_without_fallback(tmp_path, monkeypatch):
    """A YOLO detection failure must mark the asset failed and never fall back to
    whole-image classification."""
    import embedder as emb

    assets = [("a0", "2026-01-02T00:00:00.000Z")]
    _stub_scan_full(monkeypatch, assets)
    embedded = []
    monkeypatch.setattr(emb, "fetch_thumbnail", lambda aid: object())
    monkeypatch.setattr(emb, "embed_image", lambda img: embedded.append(1) or [1.0])

    def boom(img, conf=None):
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(emb, "crop_animals", boom)

    counts: dict = {}
    poller.run_poll_cycle(str(tmp_path), live_counts=counts, manual=True, scan_since="2026-01-01T00:00:00.000Z")

    assert counts["failed"] == 1
    assert counts["added"] == 0
    assert embedded == []


def test_scan_confident_classify_posts_face(tmp_path, monkeypatch):
    """A confident classification reaches post_face_sync (which applies the review tag)."""
    import embedder as emb
    import immich as imm

    assets = [("a0", "2026-01-02T00:00:00.000Z")]
    _stub_scan_full(monkeypatch, assets)
    posted = []

    def post_face(aid, pid, bbox=None, size=None):
        posted.append((aid, pid))
        return "face-1"

    monkeypatch.setattr(imm, "post_face_sync", post_face)
    monkeypatch.setattr(emb, "fetch_thumbnail", lambda aid: object())
    monkeypatch.setattr(emb, "crop_animals", lambda img, conf=None: [])

    counts: dict = {}
    poller.run_poll_cycle(str(tmp_path), live_counts=counts, manual=True, scan_since="2026-01-01T00:00:00.000Z")

    assert posted == [("a0", "p1")]
    assert counts["added"] == 1


def test_partial_failure_holds_cursor(tmp_path, monkeypatch):
    """A non-manual cycle with one failed asset must not advance the cursor past that asset."""
    import data
    import embedder as emb

    bad_img = object()
    assets = [
        ("ok", "2026-01-01T00:00:00.000Z", "2026-01-01T00:00:00.000Z"),
        ("bad", "2026-01-01T01:00:00.000Z", "2026-01-01T01:00:00.000Z"),
    ]
    _stub_scan_full(monkeypatch, assets, fetch_created_after=True)
    saved = []
    monkeypatch.setattr(data, "load_last_timestamp", lambda dd: "2025-12-31T00:00:00.000Z")
    monkeypatch.setattr(data, "save_last_timestamp", lambda ts, dd: saved.append(ts))
    monkeypatch.setattr(emb, "fetch_thumbnail", lambda aid: bad_img if aid == "bad" else object())

    def crop(img, conf=None):
        if img is bad_img:
            raise RuntimeError("detector boom")
        return []

    monkeypatch.setattr(emb, "crop_animals", crop)

    poller.run_poll_cycle(str(tmp_path), live_counts={}, manual=False)

    assert saved == [poller._advance_ms("2026-01-01T00:00:00.000Z")]
