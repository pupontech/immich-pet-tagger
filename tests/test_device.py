"""Tests for device selection and inference worker count."""
import device


def _clear_workers_cache():
    device.inference_workers.cache_clear()


# ---------------------------------------------------------------------------
# pick_device
# ---------------------------------------------------------------------------

def test_pick_device_cpu():
    # conftest stubs torch: cuda unavailable, mps unavailable -> cpu.
    assert device.pick_device() == "cpu"


def test_pick_device_cuda(monkeypatch):
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    assert device.pick_device() == "cuda"


def test_pick_device_mps(monkeypatch):
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device.torch.backends.mps, "is_available", lambda: True)
    assert device.pick_device() == "mps"


# ---------------------------------------------------------------------------
# inference_workers
# ---------------------------------------------------------------------------

def test_inference_workers_default_cpu(monkeypatch):
    monkeypatch.delenv("MODEL_WORKERS", raising=False)
    monkeypatch.delenv("GPU_WORKERS", raising=False)
    _clear_workers_cache()
    assert device.inference_workers() == 1


def test_inference_workers_model_workers(monkeypatch):
    monkeypatch.setenv("MODEL_WORKERS", "3")
    monkeypatch.delenv("GPU_WORKERS", raising=False)
    _clear_workers_cache()
    assert device.inference_workers() == 3


def test_inference_workers_clamp_below_one(monkeypatch):
    monkeypatch.setenv("MODEL_WORKERS", "0")
    monkeypatch.delenv("GPU_WORKERS", raising=False)
    _clear_workers_cache()
    assert device.inference_workers() == 1


def test_inference_workers_gpu_workers_fallback(monkeypatch):
    monkeypatch.delenv("MODEL_WORKERS", raising=False)
    monkeypatch.setenv("GPU_WORKERS", "4")
    _clear_workers_cache()
    assert device.inference_workers() == 4


def test_inference_workers_gpu_fallback_clamped(monkeypatch):
    monkeypatch.delenv("MODEL_WORKERS", raising=False)
    monkeypatch.setenv("GPU_WORKERS", "0")
    _clear_workers_cache()
    assert device.inference_workers() == 1


def test_inference_workers_non_integer_uses_default(monkeypatch):
    monkeypatch.setenv("MODEL_WORKERS", "abc")
    monkeypatch.delenv("GPU_WORKERS", raising=False)
    _clear_workers_cache()
    assert device.inference_workers() == 1
