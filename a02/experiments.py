"""批量实验：多图 × 多噪声 × 多算法，输出 CSV、图表数据与自动结论。"""

from __future__ import annotations

import csv
import json
import math
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import adaptive, config, filters, metrics, noise, storage

_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}

MAX_ACTIVE_JOBS = 2
MAX_KEPT_JOBS = 20
JOB_RETENTION_SECONDS = 2 * 3600


def _prune_locked() -> None:
    """回收已结束的任务，避免 _JOBS 无限增长。调用方需持有 _LOCK。"""
    now = time.time()
    for job_id, job in list(_JOBS.items()):
        if job.get("status") in ("done", "error"):
            finished = job.get("finished_at", job["started"])
            if now - finished > JOB_RETENTION_SECONDS:
                _JOBS.pop(job_id, None)
    if len(_JOBS) > MAX_KEPT_JOBS:
        finished_jobs = [
            (job_id, job)
            for job_id, job in _JOBS.items()
            if job.get("status") in ("done", "error")
        ]
        finished_jobs.sort(key=lambda item: item[1].get("finished_at", item[1]["started"]))
        for job_id, _ in finished_jobs[: len(_JOBS) - MAX_KEPT_JOBS]:
            _JOBS.pop(job_id, None)


def _active_locked() -> int:
    return sum(1 for job in _JOBS.values() if job.get("status") == "running")

DEFAULT_METHODS = [
    {"key": "mean", "method": "mean", "label": "均值 5×5", "ksize": 5},
    {"key": "gaussian", "method": "gaussian", "label": "高斯 5×5", "ksize": 5, "gaussian_sigma": 1.5},
    {"key": "median", "method": "median", "label": "中值 5×5", "ksize": 5},
    {
        "key": "bilateral",
        "method": "bilateral",
        "label": "双边 5×5（自适应σr）",
        "ksize": 5,
        "sigma_s": 2.0,
        "sigma_r": 25.0,
        "adaptive_sigma_r": True,
    },
]

DEFAULT_GAUSSIAN_LEVELS = [10, 25, 40]
DEFAULT_SP_LEVELS = [0.02, 0.05, 0.10]
NOISE_LABEL = {"gaussian": "高斯", "saltpepper": "椒盐"}


def _level_list(values, default, label: str, upper: float) -> list[float]:
    try:
        levels = [float(v) for v in (values if values is not None else default)]
    except (TypeError, ValueError):
        raise ValueError(f"{label}必须是数字数组") from None
    if not levels:
        raise ValueError(f"{label}不能为空")
    for level in levels:
        if not math.isfinite(level) or not (0 < level <= upper):
            raise ValueError(f"{label}的每个取值需位于 (0, {upper:g}] 区间")
    return levels


def start(image_ids: list[str], gaussian_levels=None, sp_levels=None, methods=None) -> str:
    available = storage.store.dataset_ids()
    requested = [i for i in (image_ids or []) if i]
    if requested:
        deduped: list[str] = []
        for image_id in requested:
            if image_id not in available:
                raise ValueError(f"实验图像不存在：{image_id}")
            if image_id not in deduped:
                deduped.append(image_id)
        image_ids = deduped
    else:
        image_ids = available[:4]
    if len(image_ids) < 2:
        raise ValueError("批量实验至少需要选择 2 张不同图像")
    gaussian_levels = _level_list(gaussian_levels, DEFAULT_GAUSSIAN_LEVELS, "高斯噪声强度", 120.0)
    sp_levels = _level_list(sp_levels, DEFAULT_SP_LEVELS, "椒盐噪声密度", 0.99)
    methods = _normalize_methods(methods, DEFAULT_METHODS, message="批量实验至少需要选择一种有效算法")

    job_id = uuid.uuid4().hex[:10]
    job = {
        "id": job_id,
        "status": "running",
        "progress": 0,
        "done": 0,
        "total": len(image_ids) * (len(gaussian_levels) + len(sp_levels)) * len(methods),
        "message": "正在初始化实验…",
        "started": time.time(),
        "elapsed": 0.0,
        "rows": [],
        "charts": [],
        "conclusions": [],
        "summary": [],
        "csv_url": "",
        "summary_url": "",
        "image_count": len(image_ids),
        "method_count": len(methods),
        "condition_count": len(gaussian_levels) + len(sp_levels),
    }
    with _LOCK:
        _prune_locked()
        if _active_locked() >= MAX_ACTIVE_JOBS:
            raise ValueError("已有实验正在运行，请等待完成后再试")
        _JOBS[job_id] = job
    thread = threading.Thread(
        target=_run,
        args=(job, image_ids, gaussian_levels, sp_levels, methods),
        daemon=True,
    )
    thread.start()
    return job_id


DEFAULT_WINDOWS = [3, 5, 7, 9, 11]
WINDOW_METHODS = [
    {"method": "mean", "label": "均值", "ksize": 5},
    {"method": "gaussian", "label": "高斯", "ksize": 5, "gaussian_sigma": 1.5},
    {"method": "median", "label": "中值", "ksize": 5},
    {"method": "bilateral", "label": "双边", "ksize": 5, "sigma_s": 2.0, "sigma_r": 25.0},
]
WINDOW_CONDITIONS = [("gaussian", 25.0), ("saltpepper", 0.05)]


def _normalize_windows(values) -> list[int]:
    try:
        raw = list(values) if values else list(DEFAULT_WINDOWS)
    except TypeError:
        raise ValueError("窗口列表必须是整数数组") from None
    windows: list[int] = []
    for value in raw:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError("窗口列表必须是整数数组") from None
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError("窗口必须为 3–31 之间的奇数")
        window = int(number)
        if window < 3 or window > 31 or window % 2 == 0:
            raise ValueError("窗口必须为 3–31 之间的奇数")
        windows.append(window)
    if not windows:
        raise ValueError("窗口列表不能为空")
    return sorted(set(windows))


def _normalize_methods(values, default, force_ksize=None, message="至少需要选择一种有效算法") -> list[dict]:
    methods: list[dict] = []
    seen: set[str] = set()
    for item in values or default:
        if not isinstance(item, dict):
            continue
        method = item.get("method")
        if method not in config.METHOD_LABELS or method in seen:
            continue
        label = item.get("label")
        label = label.strip() if isinstance(label, str) and label.strip() else config.METHOD_LABELS[method]
        normalized = dict(item, method=method, label=label)
        if force_ksize is not None:
            normalized["ksize"] = force_ksize
        methods.append(normalized)
        seen.add(method)
    if not methods:
        raise ValueError(message)
    return methods


def start_window(image_id=None, windows=None, methods=None) -> str:
    """窗口参数扫描：固定噪声条件，比较不同窗口下四种算法的表现。"""
    ids = storage.store.dataset_ids()
    if not ids:
        raise ValueError("dataset 目录缺少测试图像")
    if image_id:
        if image_id not in ids:
            raise ValueError(f"实验图像不存在：{image_id}")
    else:
        image_id = "ds_lena" if "ds_lena" in ids else ids[0]
    windows = _normalize_windows(windows)
    methods = _normalize_methods(methods, WINDOW_METHODS, force_ksize=5)

    job_id = uuid.uuid4().hex[:10]
    total = len(WINDOW_CONDITIONS) * len(windows) * len(methods)
    job = {
        "id": job_id,
        "mode": "window",
        "status": "running",
        "progress": 0,
        "done": 0,
        "total": total,
        "message": "正在初始化窗口参数实验…",
        "started": time.time(),
        "elapsed": 0.0,
        "rows": [],
        "charts": [],
        "conclusions": [],
        "summary": [],
        "csv_url": "",
        "summary_url": "",
        "image_count": 1,
        "method_count": len(methods),
        "condition_count": len(WINDOW_CONDITIONS),
        "window_count": len(windows),
    }
    with _LOCK:
        _prune_locked()
        if _active_locked() >= MAX_ACTIVE_JOBS:
            raise ValueError("已有实验正在运行，请等待完成后再试")
        _JOBS[job_id] = job
    threading.Thread(
        target=_run_window,
        args=(job, image_id, windows, methods),
        daemon=True,
    ).start()
    return job_id


def _run_window(job: dict, image_id: str, windows: list[int], methods: list[dict]) -> None:
    try:
        label = {item["id"]: item["name"] for item in storage.store.dataset()}.get(image_id, image_id)
        image = _center_crop(storage.store.load(image_id), config.EXPERIMENT_SIDE)
        rows: list[dict] = []
        done = 0
        for noise_type, level in WINDOW_CONDITIONS:
            if noise_type == "gaussian":
                noisy, _ = noise.add_gaussian(image, level, seed=42)
            else:
                noisy, _ = noise.add_salt_pepper(image, level, seed=42)
            for window in windows:
                for item in methods:
                    started = time.perf_counter()
                    out = filters.apply_filter(
                        noisy,
                        item["method"],
                        ksize=window,
                        boundary="reflect",
                        sigma=item.get("gaussian_sigma", 1.5),
                        sigma_s=item.get("sigma_s", 2.0),
                        sigma_r=item.get("sigma_r", 25.0),
                    )
                    elapsed = (time.perf_counter() - started) * 1000.0
                    result = metrics.evaluate(image, out, elapsed)
                    rows.append(
                        {
                            "image": label,
                            "noise_type": noise_type,
                            "level": level,
                            "method": item["method"],
                            "method_label": item["label"],
                            "ksize": window,
                            "sigma_r": round(float(item.get("sigma_r", 25.0)), 1)
                            if item["method"] == "bilateral"
                            else "",
                            **result,
                        }
                    )
                    done += 1
                    with _LOCK:
                        job["done"] = done
                        job["progress"] = round(done / max(job["total"], 1) * 100, 1)
                        job["message"] = (
                            f"{label} · {NOISE_LABEL[noise_type]} {level:g} · {item['label']} {window}×{window}"
                        )
                        job["rows"] = rows
        _finalize_window(job, rows, windows, methods, label)
    except Exception as exc:  # noqa: BLE001 - 后台任务错误需回传前端
        with _LOCK:
            job["status"] = "error"
            job["message"] = f"实验失败：{exc}"
            job["elapsed"] = round(time.time() - job["started"], 1)
            job["finished_at"] = time.time()


def _finalize_window(job: dict, rows: list[dict], windows: list[int], methods: list[dict], label: str) -> None:
    output_dir = config.EXPORT_DIR / f"job_{job['id']}"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["图像", "噪声类型", "噪声强度", "算法", "窗口", "PSNR(dB)", "SSIM", "耗时(ms)"])
        for row in rows:
            writer.writerow(
                [
                    row["image"],
                    NOISE_LABEL[row["noise_type"]],
                    f"{row['level']:g}",
                    row["method_label"],
                    row["ksize"],
                    f"{row['psnr']:.2f}",
                    f"{row['ssim']:.4f}",
                    f"{row['time_ms']:.1f}",
                ]
            )

    summary = []
    for noise_type, level in WINDOW_CONDITIONS:
        for item in methods:
            for window in windows:
                match = [
                    row
                    for row in rows
                    if row["noise_type"] == noise_type
                    and row["level"] == level
                    and row["method"] == item["method"]
                    and row["ksize"] == window
                ]
                if not match:
                    continue
                summary.append(
                    {
                        "noise_type": noise_type,
                        "level": level,
                        "method": item["method"],
                        "method_label": item["label"],
                        "ksize": window,
                        "psnr": round(float(np.mean([i["psnr"] for i in match])), 2),
                        "ssim": round(float(np.mean([i["ssim"] for i in match])), 4),
                        "time_ms": round(float(np.mean([i["time_ms"] for i in match])), 1),
                    }
                )
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["噪声类型", "噪声强度", "算法", "窗口", "平均PSNR(dB)", "平均SSIM", "平均耗时(ms)"])
        for item in summary:
            writer.writerow(
                [
                    NOISE_LABEL[item["noise_type"]],
                    f"{item['level']:g}",
                    item["method_label"],
                    item["ksize"],
                    f"{item['psnr']:.2f}",
                    f"{item['ssim']:.4f}",
                    f"{item['time_ms']:.1f}",
                ]
            )

    charts = _build_window_charts(summary, windows, methods)
    conclusions = _build_window_conclusions(summary, windows, methods, label)
    with _LOCK:
        job["status"] = "done"
        job["progress"] = 100
        job["message"] = "窗口参数实验完成"
        job["finished_at"] = time.time()
        job["elapsed"] = round(time.time() - job["started"], 1)
        job["rows"] = rows
        job["summary"] = summary
        job["charts"] = charts
        job["conclusions"] = conclusions
        job["csv_url"] = f"/exports/job_{job['id']}/metrics.csv"
        job["summary_url"] = f"/exports/job_{job['id']}/summary.csv"


def _build_window_charts(summary: list[dict], windows: list[int], methods: list[dict]) -> list[dict]:
    charts = []
    windows = sorted(set(windows))
    x_labels = [f"{window}×{window}" for window in windows]
    for noise_type, level in WINDOW_CONDITIONS:
        for metric, name, unit in (("psnr", "PSNR", "dB"), ("ssim", "SSIM", "")):
            series = []
            for item in methods:
                data = []
                for window in windows:
                    match = [
                        row
                        for row in summary
                        if row["noise_type"] == noise_type
                        and row["method"] == item["method"]
                        and row["ksize"] == window
                    ]
                    data.append(match[0][metric] if match else None)
                series.append({"name": item["label"], "data": data})
            charts.append(
                {
                    "key": f"window_{noise_type}_{metric}",
                    "title": f"{NOISE_LABEL[noise_type]}噪声 {level:g} · {name} 随窗口变化",
                    "x": x_labels,
                    "x_name": "窗口",
                    "y_name": unit,
                    "series": series,
                }
            )
    series = []
    for item in methods:
        data = []
        for window in windows:
            values = [
                row["time_ms"]
                for row in summary
                if row["method"] == item["method"] and row["ksize"] == window
            ]
            data.append(round(float(np.mean(values)), 1) if values else None)
        series.append({"name": item["label"], "data": data})
    charts.append(
        {
            "key": "window_runtime",
            "title": "运行耗时随窗口变化",
            "x": x_labels,
            "x_name": "窗口",
            "y_name": "ms",
            "series": series,
        }
    )
    return charts


def _build_window_conclusions(summary: list[dict], windows: list[int], methods: list[dict], label: str) -> list[str]:
    conclusions = []
    windows = sorted(set(windows))
    if not windows:
        return conclusions
    for noise_type, level in WINDOW_CONDITIONS:
        for item in methods:
            items = [
                row
                for row in summary
                if row["noise_type"] == noise_type and row["method"] == item["method"]
            ]
            if not items:
                continue
            best = max(items, key=lambda row: row["psnr"])
            smallest = windows[0]
            base = next((row for row in items if row["ksize"] == smallest), None)
            if len(windows) == 1:
                delta = ""
            elif base and best["ksize"] != smallest:
                delta = f"，比 {smallest}×{smallest} 提升 {best['psnr'] - base['psnr']:.2f} dB"
            elif base:
                delta = "，说明该条件下继续增大窗口反而因过度平滑导致 PSNR 下降"
            else:
                delta = ""
            conclusions.append(
                f"{NOISE_LABEL[noise_type]}噪声（{level:g}）下，{item['label']}滤波最优窗口为 "
                f"{best['ksize']}×{best['ksize']}（PSNR {best['psnr']:.2f} dB，SSIM {best['ssim']:.4f}）{delta}。"
            )
    if len(windows) >= 2:
        smallest, largest = windows[0], windows[-1]
        largest_times = [row["time_ms"] for row in summary if row["ksize"] == largest]
        smallest_times = [row["time_ms"] for row in summary if row["ksize"] == smallest]
        if largest_times and smallest_times:
            ratio = float(np.mean(largest_times)) / max(float(np.mean(smallest_times)), 1e-6)
            conclusions.append(
                f"窗口由 {smallest}×{smallest} 增大到 {largest}×{largest} 时，平均耗时约变为 "
                f"{ratio:.1f} 倍；窗口越大平滑越强，但边缘和细节损失也越明显，需要结合 PSNR/SSIM 与主观效果折中。"
            )
    conclusions.append(
        f"本实验固定使用内置图 {label}，统一中心裁剪为 {config.EXPERIMENT_SIDE}×{config.EXPERIMENT_SIDE}，"
        "噪声种子固定，因此不同窗口之间的差异只来自滤波窗口本身；高斯滤波的核 σ 固定为 1.5，"
        "窗口变化主要改变参与加权与截断的邻域范围。"
    )
    return conclusions


def meta() -> dict:
    """返回实验规模等前端展示信息，避免页面写死数字。"""
    ids = [item for item in storage.store.dataset_ids() if item.startswith("ds_")]
    names = {item["id"]: item["name"] for item in storage.store.dataset()}
    window_image = "ds_lena" if "ds_lena" in ids else (ids[0] if ids else "")
    return {
        "noise": {
            "images": min(len(ids), 4),
            "conditions": len(DEFAULT_GAUSSIAN_LEVELS) + len(DEFAULT_SP_LEVELS),
            "methods": len(DEFAULT_METHODS),
            "side": config.EXPERIMENT_SIDE,
        },
        "window": {
            "image": names.get(window_image, window_image or "-"),
            "conditions": len(WINDOW_CONDITIONS),
            "methods": len(WINDOW_METHODS),
            "windows": list(DEFAULT_WINDOWS),
            "side": config.EXPERIMENT_SIDE,
        },
    }


def status(job_id: str) -> dict:
    with _LOCK:
        _prune_locked()
        job = _JOBS.get(job_id)
        if job is None:
            raise KeyError("实验任务不存在或已过期")
        job["elapsed"] = round(time.time() - job["started"], 1) if job["status"] == "running" else job["elapsed"]
        return json.loads(json.dumps(job, ensure_ascii=False))


def _center_crop(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h < size or w < size:
        scale = size / min(h, w)
        from PIL import Image

        resized = Image.fromarray(img).resize((max(size, int(w * scale)), max(size, int(h * scale))), Image.LANCZOS)
        img = np.array(resized, dtype=np.uint8)
        h, w = img.shape[:2]
    y0 = (h - size) // 2
    x0 = (w - size) // 2
    return img[y0 : y0 + size, x0 : x0 + size]


def _run(job: dict, image_ids: list[str], gaussian_levels: list[float], sp_levels: list[float], methods: list[dict]) -> None:
    try:
        conditions: list[tuple[str, float]] = [("gaussian", v) for v in gaussian_levels]
        conditions += [("saltpepper", v) for v in sp_levels]
        rows: list[dict] = []
        loaded: dict[str, np.ndarray] = {}
        labels: dict[str, str] = {}
        dataset_meta = {item["id"]: item["name"] for item in storage.store.dataset()}

        for image_id in image_ids:
            labels[image_id] = dataset_meta.get(image_id, image_id)
            loaded[image_id] = _center_crop(storage.store.load(image_id), config.EXPERIMENT_SIDE)

        done = 0
        for image_id in image_ids:
            image = loaded[image_id]
            for noise_type, level in conditions:
                if noise_type == "gaussian":
                    noisy, _ = noise.add_gaussian(image, level, seed=42)
                else:
                    noisy, _ = noise.add_salt_pepper(image, level, seed=42)
                for config_item in methods:
                    sigma_r = config_item.get("sigma_r", 25.0)
                    if config_item["method"] == "bilateral" and config_item.get("adaptive_sigma_r") and noise_type == "gaussian":
                        sigma_r = adaptive.bilateral_sigma_r(level)
                    started = time.perf_counter()
                    out = filters.apply_filter(
                        noisy,
                        config_item["method"],
                        ksize=config_item.get("ksize", 5),
                        boundary="reflect",
                        sigma=config_item.get("gaussian_sigma", 1.5),
                        sigma_s=config_item.get("sigma_s", 2.0),
                        sigma_r=sigma_r,
                    )
                    elapsed = (time.perf_counter() - started) * 1000.0
                    result = metrics.evaluate(image, out, elapsed)
                    row = {
                        "image": labels[image_id],
                        "noise_type": noise_type,
                        "level": level,
                        "method": config_item["method"],
                        "method_label": config_item["label"],
                        "ksize": config_item.get("ksize", 5),
                        "sigma_r": round(float(sigma_r), 1) if config_item["method"] == "bilateral" else "",
                        **result,
                    }
                    rows.append(row)
                    done += 1
                    with _LOCK:
                        job["done"] = done
                        job["progress"] = round(done / max(job["total"], 1) * 100, 1)
                        job["message"] = (
                            f"{labels[image_id]} · {NOISE_LABEL[noise_type]} {level:g} · {config_item['label']}"
                        )
                        job["rows"] = rows
        _finalize(job, rows, labels, conditions, methods)
    except Exception as exc:  # noqa: BLE001 - 后台任务错误需回传前端
        with _LOCK:
            job["status"] = "error"
            job["message"] = f"实验失败：{exc}"
            job["elapsed"] = round(time.time() - job["started"], 1)
            job["finished_at"] = time.time()


def _finalize(job: dict, rows: list[dict], labels: dict[str, str], conditions, methods) -> None:
    output_dir = config.EXPORT_DIR / f"job_{job['id']}"
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_fields = ["图像", "噪声类型", "噪声强度", "算法", "窗口", "σr", "PSNR(dB)", "SSIM", "耗时(ms)"]
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(metric_fields)
        for row in rows:
            writer.writerow(
                [
                    row["image"],
                    NOISE_LABEL[row["noise_type"]],
                    f"{row['level']:g}",
                    row["method_label"],
                    row["ksize"],
                    row.get("sigma_r", ""),
                    f"{row['psnr']:.2f}",
                    f"{row['ssim']:.4f}",
                    f"{row['time_ms']:.1f}",
                ]
            )

    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["noise_type"], row["level"], row["method"])].append(row)
    summary = []
    for (noise_type, level, method), items in grouped.items():
        summary.append(
            {
                "noise_type": noise_type,
                "level": level,
                "method": method,
                "method_label": items[0]["method_label"],
                "sigma_r": items[0].get("sigma_r", ""),
                "psnr": round(float(np.mean([i["psnr"] for i in items])), 2),
                "ssim": round(float(np.mean([i["ssim"] for i in items])), 4),
                "time_ms": round(float(np.mean([i["time_ms"] for i in items])), 1),
            }
        )
    summary.sort(key=lambda item: (item["noise_type"], item["level"], item["method"]))
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["噪声类型", "噪声强度", "算法", "σr", "平均PSNR(dB)", "平均SSIM", "平均耗时(ms)"])
        for item in summary:
            writer.writerow(
                [
                    NOISE_LABEL[item["noise_type"]],
                    f"{item['level']:g}",
                    item["method_label"],
                    item.get("sigma_r", ""),
                    f"{item['psnr']:.2f}",
                    f"{item['ssim']:.4f}",
                    f"{item['time_ms']:.1f}",
                ]
            )

    charts = _build_charts(summary, methods)
    conclusions = _build_conclusions(summary, methods, labels)

    with _LOCK:
        job["status"] = "done"
        job["progress"] = 100
        job["message"] = "实验完成"
        job["finished_at"] = time.time()
        job["elapsed"] = round(time.time() - job["started"], 1)
        job["rows"] = rows
        job["summary"] = summary
        job["charts"] = charts
        job["conclusions"] = conclusions
        job["csv_url"] = f"/exports/job_{job['id']}/metrics.csv"
        job["summary_url"] = f"/exports/job_{job['id']}/summary.csv"


def _build_charts(summary: list[dict], methods: list[dict]) -> list[dict]:
    charts = []
    for noise_type in ("gaussian", "saltpepper"):
        levels = sorted({item["level"] for item in summary if item["noise_type"] == noise_type})
        for metric, label, unit in (("psnr", "平均 PSNR", "dB"), ("ssim", "平均 SSIM", "")):
            series = []
            for method in methods:
                data = []
                for level in levels:
                    match = [
                        item
                        for item in summary
                        if item["noise_type"] == noise_type
                        and item["level"] == level
                        and item["method"] == method["method"]
                    ]
                    data.append(match[0][metric] if match else None)
                series.append({"name": method["label"], "data": data})
            charts.append(
                {
                    "key": f"{noise_type}_{metric}",
                    "title": f"{NOISE_LABEL[noise_type]}噪声 · {label}",
                    "x": [f"{level:g}" for level in levels],
                    "x_name": "噪声密度" if noise_type == "saltpepper" else "σ",
                    "y_name": unit,
                    "series": series,
                }
            )
    labels = [method["label"] for method in methods]
    data = []
    for method in methods:
        values = [item["time_ms"] for item in summary if item["method"] == method["method"]]
        data.append(round(float(np.mean(values)), 1) if values else 0.0)
    charts.append(
        {
            "key": "runtime",
            "title": "平均单次运行耗时",
            "x": labels,
            "x_name": "",
            "y_name": "ms",
            "series": [{"name": "耗时", "data": data}],
            "type": "bar",
        }
    )
    return charts


def _build_conclusions(summary: list[dict], methods: list[dict], labels: dict[str, str]) -> list[str]:
    conclusions: list[str] = []
    noise_types = ("gaussian", "saltpepper")
    conditions = 0
    ssim_mismatch = 0

    for noise_type in noise_types:
        levels = sorted({item["level"] for item in summary if item["noise_type"] == noise_type})
        for level in levels:
            items = [
                item
                for item in summary
                if item["noise_type"] == noise_type and item["level"] == level
            ]
            if not items:
                continue
            conditions += 1
            best = max(items, key=lambda item: item["psnr"])
            worst = min(items, key=lambda item: item["psnr"])
            best_ssim = max(items, key=lambda item: item["ssim"])
            conclusions.append(
                f"{NOISE_LABEL[noise_type]}噪声（{level:g}）下，{best['method_label']} 的平均 PSNR 最高"
                f"（{best['psnr']:.2f} dB，SSIM {best['ssim']:.4f}），比最低的 {worst['method_label']} 高 "
                f"{best['psnr'] - worst['psnr']:.2f} dB。"
            )
            if best_ssim["method"] != best["method"]:
                ssim_mismatch += 1
                conclusions.append(
                    f"同一条件下 SSIM 最高的是 {best_ssim['method_label']}（{best_ssim['ssim']:.4f}），"
                    "两项指标对该条件的最优算法判断不一致。"
                )

    for noise_type in noise_types:
        levels = sorted({item["level"] for item in summary if item["noise_type"] == noise_type})
        rank_sum: dict[str, float] = defaultdict(float)
        rank_count: dict[str, int] = defaultdict(int)
        for level in levels:
            items = sorted(
                [item for item in summary if item["noise_type"] == noise_type and item["level"] == level],
                key=lambda item: item["psnr"],
                reverse=True,
            )
            for rank, item in enumerate(items, start=1):
                rank_sum[item["method_label"]] += rank
                rank_count[item["method_label"]] += 1
        if rank_sum:
            ordered = sorted(rank_sum, key=lambda name: rank_sum[name] / max(rank_count[name], 1))
            ranking = " > ".join(
                f"{name}（平均第 {rank_sum[name] / max(rank_count[name], 1):.1f} 名）" for name in ordered
            )
            conclusions.append(f"仅统计{NOISE_LABEL[noise_type]}噪声的 {len(levels)} 个强度，平均 PSNR 排名为：{ranking}。")

    for noise_type in noise_types:
        levels = sorted({item["level"] for item in summary if item["noise_type"] == noise_type})
        if len(levels) < 2:
            continue
        low, high = levels[0], levels[-1]
        low_items = [item for item in summary if item["noise_type"] == noise_type and item["level"] == low]
        high_items = [item for item in summary if item["noise_type"] == noise_type and item["level"] == high]
        if not low_items or not high_items:
            continue
        low_best = max(low_items, key=lambda item: item["psnr"])
        high_best = max(high_items, key=lambda item: item["psnr"])
        conclusions.append(
            f"{NOISE_LABEL[noise_type]}噪声从 {low:g} 增强到 {high:g} 时，该条件下最优算法的平均 PSNR "
            f"由 {low_best['psnr']:.2f} dB 降至 {high_best['psnr']:.2f} dB"
            f"（下降 {low_best['psnr'] - high_best['psnr']:.2f} dB），噪声越强，可恢复的信息越少。"
        )

    if conditions:
        if ssim_mismatch == 0:
            conclusions.append(
                f"在全部 {conditions} 个噪声条件中，PSNR 最优与 SSIM 最优均为同一算法，两项指标结论一致。"
            )
        else:
            conclusions.append(
                f"在 {conditions} 个噪声条件中，有 {ssim_mismatch} 个条件的 PSNR 最优与 SSIM 最优不是同一算法，"
                "说明单一指标不足以完整描述视觉质量，需结合主观对照判断。"
            )

    bilateral = next((item for item in methods if item["method"] == "bilateral"), None)
    if bilateral and bilateral.get("adaptive_sigma_r"):
        sigmas = sorted(
            {
                item["sigma_r"]
                for item in summary
                if item["method"] == "bilateral" and item.get("sigma_r") not in (None, "")
            }
        )
        if sigmas:
            conclusions.append(
                "说明：批量实验中的双边滤波对高斯噪声按 σr≈2.5σ 自适应设置"
                f"（本次实际取值 {', '.join(f'{float(value):g}' for value in sigmas)}），"
                "椒盐噪声条件下固定为 25；因此高斯噪声结果不能与固定 σr 的配置直接横向比较。"
            )

    conclusions.append(
        f"实验覆盖 {len(labels)} 张不同内容的图像，每张统一中心裁剪为 "
        f"{config.EXPERIMENT_SIDE}×{config.EXPERIMENT_SIDE}，全部指标以原始裁剪图为参考计算。"
    )
    return conclusions
