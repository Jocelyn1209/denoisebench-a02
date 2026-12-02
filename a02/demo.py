"""首屏演示快照：示例图、带噪图、去噪结果、指标与算法对比。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import adaptive, config, filters, metrics, noise, storage

DEMO_NOISE = {"type": "gaussian", "sigma": 25.0, "density": 0.05, "salt_ratio": 0.5, "seed": 42}
DEMO_FILTER = {
    "method": "bilateral",
    "ksize": 5,
    "gaussian_sigma": 1.5,
    "sigma_s": 2.0,
    "sigma_r": adaptive.bilateral_sigma_r(DEMO_NOISE["sigma"]),
    "boundary": "reflect",
}
COMPARE_METHODS = [
    {"method": "mean", "label": "均值滤波", "ksize": 5},
    {"method": "gaussian", "label": "高斯滤波", "ksize": 5, "gaussian_sigma": 1.5},
    {"method": "median", "label": "中值滤波", "ksize": 5},
    {
        "method": "bilateral",
        "label": "双边滤波",
        "ksize": 5,
        "sigma_s": 2.0,
        "sigma_r": adaptive.bilateral_sigma_r(DEMO_NOISE["sigma"]),
    },
]


def _pick_image() -> str:
    ids = storage.store.dataset_ids()
    if not ids:
        raise RuntimeError("dataset 目录缺少测试图像，请先运行 tools/fetch_dataset.py")
    return "ds_lena" if "ds_lena" in ids else ids[0]


def _run_filter(img: np.ndarray, item: dict) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    out = filters.apply_filter(
        img,
        item["method"],
        ksize=item.get("ksize", 5),
        boundary=item.get("boundary", "reflect"),
        sigma=item.get("gaussian_sigma", 1.5),
        sigma_s=item.get("sigma_s", 2.0),
        sigma_r=item.get("sigma_r", 25.0),
    )
    return out, (time.perf_counter() - started) * 1000.0


def build_snapshot(write_cache: bool = False) -> dict:
    """生成（或重新生成）演示快照。write_cache=True 时写入 static/demo。"""
    image_id = _pick_image()
    ref = storage.store.load(image_id)
    noisy, noise_info = noise.add_gaussian(ref, DEMO_NOISE["sigma"], seed=DEMO_NOISE["seed"])
    result, elapsed = _run_filter(noisy, DEMO_FILTER)
    analysis = adaptive.analyze(noisy)

    compare = []
    compare_arrays: list[tuple[dict, np.ndarray]] = []
    for item in COMPARE_METHODS:
        out, cost = _run_filter(noisy, item)
        compare_arrays.append((item, out))
        compare.append(
            {
                "method": item["method"],
                "label": item["label"],
                "params": {k: v for k, v in item.items() if k not in ("method", "label")},
                "metrics": metrics.evaluate(ref, out, cost),
            }
        )
    best = max(compare, key=lambda item: item["metrics"]["psnr"])

    if write_cache:
        config.DEMO_DIR.mkdir(parents=True, exist_ok=True)
        stamp = str(int(time.time()))
        # 使用 demo_ 前缀直接映射到 static/demo，运行时目录清理后首屏仍可交互
        ref_id = "demo_ref"
        noisy_id = "demo_noisy"
        result_id = "demo_result"

        def cache_url(name: str) -> str:
            return f"/static/demo/{name}?v={stamp}"

        Image.fromarray(ref).save(config.DEMO_DIR / "ref.png")
        Image.fromarray(noisy).save(config.DEMO_DIR / "noisy.png")
        Image.fromarray(result).save(config.DEMO_DIR / "result.png")
        for index, (_item, arr) in enumerate(compare_arrays):
            Image.fromarray(arr).save(config.DEMO_DIR / f"compare_{index}.png")

        for index, item in enumerate(compare):
            item["url"] = cache_url(f"compare_{index}.png")
        payload = {
            "version": config.APP_VERSION,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_id": image_id,
            "image": next((item for item in storage.store.dataset() if item["id"] == image_id), {}),
            "ref": {"id": ref_id, "url": cache_url("ref.png")},
            "noisy": {"id": noisy_id, "url": cache_url("noisy.png")},
            "result": {"id": result_id, "url": cache_url("result.png")},
            "noise": noise_info,
            "filter": DEMO_FILTER,
            "metrics": metrics.evaluate(ref, result, elapsed),
            "noisy_metrics": metrics.evaluate(ref, noisy, 0.0),
            "compare": compare,
            "best_method": best["method"],
            "analysis": analysis,
            "dataset": storage.store.dataset(),
        }
        (config.DEMO_DIR / "demo.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return payload

    # 实时兜底：写到 runtime，返回 /media 地址
    ref_id = storage.store.save_array(ref)
    noisy_id = storage.store.save_array(noisy)
    result_id = storage.store.save_array(result)
    storage.store.save_provenance(noisy_id, {"kind": "noisy", "ref_id": ref_id, "noise": noise_info})
    result_metrics = metrics.evaluate(ref, result, elapsed)
    storage.store.save_provenance(
        result_id,
        {
            "kind": "denoise",
            "ref_id": ref_id,
            "noisy_id": noisy_id,
            "method": DEMO_FILTER["method"],
            "method_label": config.METHOD_LABELS[DEMO_FILTER["method"]],
            "params": DEMO_FILTER,
            "metrics": result_metrics,
            "noise": noise_info,
        },
    )
    for item, arr in zip(compare, [out for _, out in compare_arrays]):
        out_id = storage.store.save_array(arr)
        item["url"] = storage.store.url(out_id)
        storage.store.save_provenance(
            out_id,
            {
                "kind": "compare",
                "ref_id": ref_id,
                "noisy_id": noisy_id,
                "method": item["method"],
                "method_label": item["label"],
                "params": item.get("params", {}),
                "metrics": item["metrics"],
                "noise": noise_info,
            },
        )
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_id": image_id,
        "image": next((item for item in storage.store.dataset() if item["id"] == image_id), {}),
        "ref": {"id": ref_id, "url": storage.store.url(ref_id)},
        "noisy": {"id": noisy_id, "url": storage.store.url(noisy_id)},
        "result": {"id": result_id, "url": storage.store.url(result_id)},
        "noise": noise_info,
        "filter": DEMO_FILTER,
        "metrics": result_metrics,
        "noisy_metrics": metrics.evaluate(ref, noisy, 0.0),
        "compare": compare,
        "best_method": best["method"],
        "analysis": analysis,
        "dataset": storage.store.dataset(),
    }


def _static_item_ok(item, require_id: bool = False) -> bool:
    if not isinstance(item, dict):
        return False
    if require_id and not item.get("id"):
        return False
    url = str(item.get("url") or "")
    if not url.startswith("/static/demo/"):
        return False
    name = url.split("?", 1)[0].rsplit("/", 1)[-1]
    return bool(name) and (config.DEMO_DIR / name).exists()


def _metric_ok(value) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("psnr"), (int, float))
        and not isinstance(value.get("psnr"), bool)
        and isinstance(value.get("ssim"), (int, float))
        and not isinstance(value.get("ssim"), bool)
    )


def _cache_ready(data) -> bool:
    """缓存必须版本一致、字段完整且引用的图片都还在，否则视为失效。"""
    if not isinstance(data, dict) or data.get("version") != config.APP_VERSION:
        return False
    image = data.get("image")
    if not isinstance(image, dict) or not image.get("id"):
        return False
    for key in ("ref", "noisy", "result"):
        if not _static_item_ok(data.get(key), require_id=True):
            return False
    noise_info = data.get("noise")
    if not isinstance(noise_info, dict) or noise_info.get("type") not in ("gaussian", "saltpepper", "none"):
        return False
    filt = data.get("filter")
    if not isinstance(filt, dict) or filt.get("method") not in config.METHOD_LABELS:
        return False
    ksize = filt.get("ksize")
    if not isinstance(ksize, int) or isinstance(ksize, bool) or not (3 <= ksize <= 31) or ksize % 2 == 0:
        return False
    if not _metric_ok(data.get("metrics")) or not _metric_ok(data.get("noisy_metrics")):
        return False
    compare = data.get("compare")
    if not isinstance(compare, list) or not compare:
        return False
    for item in compare:
        if not isinstance(item, dict) or item.get("method") not in config.METHOD_LABELS:
            return False
        if not isinstance(item.get("label"), str) or not item["label"].strip():
            return False
        if not _metric_ok(item.get("metrics")) or not _static_item_ok(item):
            return False
    if data.get("best_method") not in {item["method"] for item in compare}:
        return False
    analysis = data.get("analysis")
    if not isinstance(analysis, dict) or analysis.get("noise_type") not in ("gaussian", "saltpepper", "clean"):
        return False
    return isinstance(data.get("dataset"), list)


def load_snapshot() -> dict:
    path = Path(config.DEMO_DIR) / "demo.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if _cache_ready(data):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    try:
        return build_snapshot(write_cache=True)
    except OSError:
        return build_snapshot(write_cache=False)
