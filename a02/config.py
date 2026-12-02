"""全局路径与默认参数。"""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
STATIC_DIR = BASE_DIR / "static"
DEMO_DIR = STATIC_DIR / "demo"
RUNTIME_DIR = BASE_DIR / "runtime"
UPLOAD_DIR = RUNTIME_DIR / "uploads"
RESULT_DIR = RUNTIME_DIR / "results"
EXPORT_DIR = RUNTIME_DIR / "exports"
HISTORY_FILE = RUNTIME_DIR / "history.json"
LOG_FILE = RUNTIME_DIR / "app.log"

MAX_UPLOAD_MB = 20
MAX_UPLOAD_PIXELS = 40_000_000
MAX_STORE_SIDE = 1024
EXPERIMENT_SIDE = 256
APP_VERSION = 3

DEFAULT_NOISE = {"type": "gaussian", "sigma": 10.0, "density": 0.05, "salt_ratio": 0.5, "seed": 42}
DEFAULT_FILTER = {
    "method": "median",
    "ksize": 5,
    "gaussian_sigma": 1.5,
    "sigma_s": 2.0,
    "sigma_r": 25.0,
    "boundary": "reflect",
}

METHOD_LABELS = {
    "mean": "均值滤波",
    "gaussian": "高斯滤波",
    "median": "中值滤波",
    "bilateral": "双边滤波",
}

BOUNDARY_LABELS = {"zero": "零填充", "edge": "复制边界", "reflect": "镜像反射"}


def ensure_dirs() -> None:
    for path in (DATASET_DIR, DEMO_DIR, RUNTIME_DIR, UPLOAD_DIR, RESULT_DIR, EXPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)
