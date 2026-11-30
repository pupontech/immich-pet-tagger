"""Animal detector using YOLOv8n. Batched inference via queue, N parallel worker threads.
Pre-processing (PIL→tensor) happens in caller threads; batch threads only run the GPU kernel."""

import logging
import os
import queue
import threading
import time

import numpy as np
import torch
from PIL import Image

from device import inference_workers, pick_device, submit_lock

log = logging.getLogger("detector")

YOLO_BATCH_SIZE = int(os.environ.get("YOLO_BATCH_SIZE", 32))
YOLO_WORKERS = inference_workers()
YOLO_INPUT_SIZE = int(os.environ.get("YOLO_INPUT_SIZE", 640))
YOLO_MODEL_NAME = os.environ.get("YOLO_MODEL_NAME", "yolov8n.pt")
YOLO_CONF = float(os.environ.get("YOLO_CONF", 0.25))
IOU_THRESHOLD = float(os.environ.get("IOU_THRESHOLD", 0.7))

# Passed to the model call itself: a permissive floor so boxes are never discarded before
# reaching Python. The real cutoff (YOLO_CONF, optionally overridden per request, e.g. by
# the benchmark tool) is applied afterward, so testing a different confidence never needs
# a second inference pass over the same image.
_MODEL_CONF_FLOOR = 0.001

ANIMAL_CLASS_IDS = {
    14,  # bird
    15,  # cat
    16,  # dog
    17,  # horse
    18,  # sheep
    19,  # cow
    20,  # elephant
    21,  # bear
    22,  # zebra
    23,  # giraffe
}


class DetectionError(RuntimeError):
    """A YOLO inference failure, distinct from simply detecting no animals."""


class _YoloReq:
    __slots__ = ("tensor", "conf", "event", "result", "error", "pad_x", "pad_y", "scaled_w", "scaled_h")
    def __init__(self, tensor: torch.Tensor, conf: float):
        self.tensor = tensor
        self.conf = conf
        self.event = threading.Event()
        self.result: list | None = None
        self.error: str | None = None
        self.pad_x = 0
        self.pad_y = 0
        self.scaled_w = 0
        self.scaled_h = 0


def _letterbox_image(img: Image.Image, target_size: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize `img` to fit a `target_size`×`target_size` canvas preserving aspect
    ratio, centered on a gray (114, 114, 114) background. Returns
    (canvas, (pad_x, pad_y, scaled_w, scaled_h))."""
    img = img.convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("cannot letterbox an empty image")
    scale = min(target_size / w, target_size / h)
    scaled_w = max(1, round(w * scale))
    scaled_h = max(1, round(h * scale))
    resized = img.resize((scaled_w, scaled_h), Image.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - scaled_w) // 2
    pad_y = (target_size - scaled_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, (pad_x, pad_y, scaled_w, scaled_h)


def _unpad_box(x1: float, y1: float, x2: float, y2: float,
               pad_x: int, pad_y: int, scaled_w: int, scaled_h: int,
               target_size: int) -> tuple[float, float, float, float]:
    """Map a box normalized to the letterboxed `target_size` canvas back to
    original-image normalized [0.0, 1.0] coordinates, clamped to the image."""
    X1 = x1 * target_size
    Y1 = y1 * target_size
    X2 = x2 * target_size
    Y2 = y2 * target_size
    return (
        min(max((X1 - pad_x) / scaled_w, 0.0), 1.0),
        min(max((Y1 - pad_y) / scaled_h, 0.0), 1.0),
        min(max((X2 - pad_x) / scaled_w, 0.0), 1.0),
        min(max((Y2 - pad_y) / scaled_h, 0.0), 1.0),
    )


def _drain_batch(q: queue.Queue, limit: int, stop_sentinel):
    """Drain up to `limit` real items from `q` for a batch. Stops early and
    consumes the stop sentinel if it is pulled, so it never lands in the batch.
    Returns (batch, stop_seen)."""
    batch = []
    stop_seen = False
    try:
        while len(batch) < limit:
            item = q.get_nowait()
            if item is stop_sentinel:
                stop_seen = True
                break
            batch.append(item)
    except queue.Empty:
        pass
    return batch, stop_seen


_YOLO_STOP = object()

_yolo_queue: queue.Queue = queue.Queue()
_yolo_worker_threads: list[threading.Thread] = []
_yolo_worker_lock = threading.Lock()

yolo_batch_total = 0
yolo_batch_count = 0
_yolo_stats_lock = threading.Lock()

# Set when the first YOLO worker finishes loading. Never set if loading fails.
_yolo_worker_ready = threading.Event()
# Set to an error string if loading fails.
_yolo_load_error: str | None = None
# Batches that failed at runtime, see the same pair in embedder.
runtime_errors = 0
last_runtime_error: tuple[float, str] | None = None  # (time.monotonic(), message)


def is_yolo_ready() -> bool:
    return _yolo_worker_ready.is_set()


def get_yolo_error() -> str | None:
    return _yolo_load_error


def _yolo_batch_loop(worker_id: int) -> None:
    global yolo_batch_total, yolo_batch_count, _yolo_load_error, runtime_errors, last_runtime_error
    from ultralytics import YOLO
    device = pick_device()
    log.info(f"YOLO worker {worker_id} loading on {device}...")
    try:
        model = YOLO(YOLO_MODEL_NAME)
        with submit_lock(device):
            model.to(device)
    except Exception as e:
        _yolo_load_error = str(e)
        log.error(
            f"YOLO worker {worker_id} failed to load: {e}. "
            "On first start the model is downloaded (~6 MB). "
            "Ensure the container has internet access, then restart. "
            "Alternatively, copy yolov8n.pt into the data volume manually."
        )
        return
    _yolo_worker_ready.set()
    log.info(f"YOLO worker {worker_id} ready")

    while True:
        first = _yolo_queue.get()
        if first is _YOLO_STOP:
            break
        batch = [first]
        more, stop_seen = _drain_batch(_yolo_queue, YOLO_BATCH_SIZE - 1, _YOLO_STOP)
        batch.extend(more)

        with _yolo_stats_lock:
            yolo_batch_total += len(batch)
            yolo_batch_count += 1

        try:
            # Tensors are already preprocessed by caller threads: B×C×H×W, float32, [0,1], RGB.
            # Ultralytics skips PIL/numpy conversion when given a tensor directly.
            stacked = torch.stack([req.tensor for req in batch])
            with submit_lock(device):
                results_list = model(stacked, verbose=False, imgsz=YOLO_INPUT_SIZE, conf=_MODEL_CONF_FLOOR, iou=IOU_THRESHOLD)
                for req, result in zip(batch, results_list):
                    boxes = []
                    for box in result.boxes:
                        cls = int(box.cls[0])
                        if cls not in ANIMAL_CLASS_IDS:
                            continue
                        conf = float(box.conf[0])
                        if conf < req.conf:
                            continue
                        x1, y1, x2, y2 = box.xyxyn[0].tolist()
                        ux1, uy1, ux2, uy2 = _unpad_box(
                            x1, y1, x2, y2, req.pad_x, req.pad_y,
                            req.scaled_w, req.scaled_h, YOLO_INPUT_SIZE,
                        )
                        if ux2 <= ux1 or uy2 <= uy1:
                            continue
                        boxes.append((conf, ux1, uy1, ux2, uy2))
                    boxes.sort(reverse=True)
                    req.result = boxes  # (conf, x1, y1, x2, y2), highest confidence first
                    req.event.set()
        except Exception as e:
            log.warning(f"YOLO worker {worker_id} batch error: {e}")
            with _yolo_stats_lock:
                runtime_errors += 1
                last_runtime_error = (time.monotonic(), str(e) or type(e).__name__)
            for req in batch:
                req.error = str(e) or type(e).__name__
                req.event.set()

        if stop_seen:
            break


def _ensure_yolo_workers() -> None:
    with _yolo_worker_lock:
        alive = [t for t in _yolo_worker_threads if t.is_alive()]
        for i in range(len(alive), YOLO_WORKERS):
            t = threading.Thread(target=_yolo_batch_loop, args=(i,), daemon=True, name=f"yolo-batch-{i}")
            t.start()
            _yolo_worker_threads.append(t)


def start_workers() -> None:
    _ensure_yolo_workers()


def stop_workers() -> None:
    global _yolo_load_error
    with _yolo_worker_lock:
        alive = [t for t in _yolo_worker_threads if t.is_alive()]
        for _ in alive:
            _yolo_queue.put(_YOLO_STOP)
        for t in alive:
            t.join(timeout=60)
        _yolo_worker_threads.clear()
        _yolo_worker_ready.clear()
        _yolo_load_error = None
    log.info("YOLO workers stopped")


def wait_for_ready(timeout: float = 300) -> None:
    _wait_for_yolo_ready(timeout)


def _wait_for_yolo_ready(timeout: float = 300) -> None:
    deadline = time.time() + timeout
    while not _yolo_worker_ready.is_set():
        if _yolo_load_error:
            raise RuntimeError(f"YOLO not available: {_yolo_load_error}")
        if time.time() > deadline:
            raise RuntimeError(_yolo_load_error or "YOLO worker did not become ready")
        time.sleep(0.1)


def detect_animals(img: Image.Image, conf: float | None = None) -> list[tuple[float, float, float, float, float]]:
    """Returns (conf, x1, y1, x2, y2) for detected animals, highest confidence first.
    conf overrides YOLO_CONF for this call only (e.g. a benchmark testing a different
    cutoff); the underlying inference is unaffected either way, only the filter is.
    Raises DetectionError when the YOLO batch itself failed at runtime."""
    _ensure_yolo_workers()
    _wait_for_yolo_ready()
    # Pre-process in caller's thread (parallel across all scan workers), aspect-preserving.
    letterboxed, (pad_x, pad_y, scaled_w, scaled_h) = _letterbox_image(img, YOLO_INPUT_SIZE)
    arr = np.array(letterboxed, dtype=np.float32) / 255.0  # H×W×3, RGB, [0,1]
    tensor = torch.from_numpy(arr.transpose(2, 0, 1))  # C×H×W
    req = _YoloReq(tensor, conf if conf is not None else YOLO_CONF)
    req.pad_x, req.pad_y, req.scaled_w, req.scaled_h = pad_x, pad_y, scaled_w, scaled_h
    _yolo_queue.put(req)
    if not req.event.wait(timeout=120):
        raise RuntimeError("YOLO worker did not respond within 120 s. Model may still be downloading.")
    if req.error is not None:
        raise DetectionError(f"YOLO inference failed: {req.error}")
    return req.result
