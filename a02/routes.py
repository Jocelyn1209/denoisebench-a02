"""HTTP API 路由。"""

from __future__ import annotations

import math
import threading
import time

from flask import Blueprint, abort, jsonify, request, send_file, send_from_directory

from . import adaptive, config, demo, experiments, filters, metrics, noise, storage

bp = Blueprint("api", __name__)

_METRIC_CACHE: dict[tuple[str, str], dict] = {}
_METRIC_LOCK = threading.Lock()


def _noisy_metrics(ref, noisy, ref_id: str, noisy_id: str) -> dict:
    """带噪图指标只依赖参考图与带噪图，缓存后避免每次去噪重复算 SSIM。"""
    key = (ref_id, noisy_id)
    with _METRIC_LOCK:
        cached = _METRIC_CACHE.get(key)
        if cached is not None:
            return dict(cached)
        if len(_METRIC_CACHE) >= 64:
            _METRIC_CACHE.clear()
    value = metrics.evaluate(ref, noisy, 0.0)
    with _METRIC_LOCK:
        _METRIC_CACHE[key] = value
    return dict(value)


def _json() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("请求体必须是 JSON 对象")
    return data


def _as_float(data: dict, key: str, default: float, minimum: float, maximum: float, label: str) -> float:
    value = data.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是数字")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}必须是数字") from None
    if not math.isfinite(number) or not (minimum <= number <= maximum):
        raise ValueError(f"{label}需在 {minimum:g}–{maximum:g} 之间")
    return number


def _as_int(data: dict, key: str, default: int, minimum: int, maximum: int, label: str) -> int:
    value = data.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是整数")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}必须是整数") from None
    if not number.is_integer() or not (minimum <= number <= maximum):
        raise ValueError(f"{label}需为 {minimum}–{maximum} 之间的整数")
    return int(number)


def _as_choice(data: dict, key: str, default: str, choices: set[str], label: str) -> str:
    value = str(data.get(key, default) or default)
    if value not in choices:
        raise ValueError(f"{label}仅支持 " + " / ".join(sorted(choices)))
    return value


def _validate_pair(ref_id: str, noisy_id: str):
    ref = storage.store.load(ref_id)
    noisy = storage.store.load(noisy_id)
    if ref.shape != noisy.shape:
        raise ValueError("参考图与带噪图尺寸不一致，请重新生成带噪图")
    provenance = storage.store.load_provenance(noisy_id)
    if provenance and provenance.get("ref_id") and provenance["ref_id"] != ref_id:
        raise ValueError("带噪图与所选参考图不匹配，请重新生成带噪图")
    return ref, noisy


def _noise_metadata(noisy_id: str):
    """噪声参数只信任生成带噪图时服务端写下的来源记录。"""
    provenance = storage.store.load_provenance(noisy_id)
    if provenance and isinstance(provenance.get("noise"), dict):
        return provenance["noise"]
    if noisy_id == "demo_noisy":
        snapshot = demo.load_snapshot()
        noise_info = snapshot.get("noise") if isinstance(snapshot, dict) else None
        if isinstance(noise_info, dict):
            return noise_info
    return None


def _save_metadata(result_id: str):
    """可保存的结果必须由服务端生成并带有完整指标来源。"""
    provenance = storage.store.load_provenance(result_id)
    if provenance and provenance.get("kind") in ("denoise", "compare"):
        method = provenance.get("method")
        if method not in config.METHOD_LABELS:
            return None
        if not isinstance(provenance.get("params"), dict) or not isinstance(provenance.get("metrics"), dict):
            return None
        return {
            "method": method,
            "method_label": config.METHOD_LABELS[method],
            "params": provenance["params"],
            "metrics": provenance["metrics"],
            "noise": provenance.get("noise"),
        }
    if result_id == "demo_result":
        snapshot = demo.load_snapshot()
        if not isinstance(snapshot, dict) or (snapshot.get("result") or {}).get("id") != result_id:
            return None
        filt = snapshot.get("filter")
        method = filt.get("method") if isinstance(filt, dict) else None
        if method not in config.METHOD_LABELS:
            return None
        if not isinstance(snapshot.get("metrics"), dict):
            return None
        return {
            "method": method,
            "method_label": config.METHOD_LABELS[method],
            "params": filt,
            "metrics": snapshot["metrics"],
            "noise": snapshot.get("noise"),
        }
    return None


def _image_ref(image_id: str) -> dict:
    path = storage.store.path(image_id)
    from PIL import Image

    with Image.open(path) as img:
        w, h = img.size
    return {"id": image_id, "url": storage.store.url(image_id), "w": w, "h": h}


def _run_filter(img, method: str, params: dict):
    started = time.perf_counter()
    result = filters.apply_filter(
        img,
        method,
        ksize=params.get("ksize", 5),
        boundary=params.get("boundary", "reflect"),
        sigma=params.get("gaussian_sigma", 1.5),
        sigma_s=params.get("sigma_s", 2.0),
        sigma_r=params.get("sigma_r", 25.0),
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    return result, elapsed


@bp.get("/api/health")
def health():
    return jsonify(
        ok=True,
        service="A02",
        version=config.APP_VERSION,
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


@bp.get("/api/demo")
def demo_snapshot():
    return jsonify(ok=True, snapshot=demo.load_snapshot())


@bp.get("/api/dataset")
def dataset():
    return jsonify(ok=True, items=storage.store.dataset())


@bp.post("/api/upload")
def upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        raise ValueError("请选择要上传的图片文件")
    raw = file.read()
    if len(raw) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"图片大小不能超过 {config.MAX_UPLOAD_MB} MB")
    meta = storage.store.save_upload(raw, file.filename)
    return jsonify(ok=True, image=meta)


@bp.delete("/api/upload/<image_id>")
def delete_upload(image_id: str):
    removed = storage.store.delete_upload(image_id)
    return jsonify(ok=True, removed_history=removed)


@bp.post("/api/noise")
def add_noise():
    data = _json()
    ref_id = data.get("ref_id")
    if not ref_id:
        raise ValueError("缺少参考图像编号")
    ref = storage.store.load(ref_id)
    noise_type = str(data.get("type") or "gaussian").lower()
    if noise_type == "gaussian":
        sigma = _as_float(data, "sigma", 10.0, 0.1, 120.0, "高斯噪声标准差 σ")
        seed = _as_int(data, "seed", 42, 0, 2**32 - 1, "随机种子")
        noisy, info = noise.add_gaussian(ref, sigma, seed=seed)
    elif noise_type == "saltpepper":
        density = _as_float(data, "density", 0.05, 0.0, 0.99, "噪声密度")
        salt_ratio = _as_float(data, "salt_ratio", 0.5, 0.0, 1.0, "盐/椒比例")
        seed = _as_int(data, "seed", 42, 0, 2**32 - 1, "随机种子")
        noisy, info = noise.add_salt_pepper(ref, density, salt_ratio=salt_ratio, seed=seed)
    elif noise_type == "none":
        noisy = ref.copy()
        info = {"type": "none"}
    else:
        raise ValueError("噪声类型仅支持 gaussian / saltpepper / none")
    noisy_id = storage.store.save_array(noisy)
    storage.store.save_provenance(noisy_id, {"kind": "noisy", "ref_id": ref_id, "noise": info})
    return jsonify(
        ok=True,
        ref=_image_ref(ref_id),
        noisy={"id": noisy_id, "url": storage.store.url(noisy_id)},
        noise=info,
        noisy_metrics=_noisy_metrics(ref, noisy, ref_id, noisy_id),
    )


@bp.post("/api/denoise")
def denoise():
    data = _json()
    ref_id = data.get("ref_id")
    noisy_id = data.get("noisy_id")
    if not ref_id or not noisy_id:
        raise ValueError("缺少参考图或带噪图编号")
    method = (data.get("method") or "").lower()
    if method not in config.METHOD_LABELS:
        raise ValueError("请选择有效的去噪算法")
    params = {
        "ksize": _as_int(data, "ksize", config.DEFAULT_FILTER["ksize"], 3, 31, "滤波窗口"),
        "boundary": _as_choice(
            data, "boundary", config.DEFAULT_FILTER["boundary"], {"zero", "edge", "reflect"}, "边界处理"
        ),
        "gaussian_sigma": _as_float(
            data, "gaussian_sigma", config.DEFAULT_FILTER["gaussian_sigma"], 0.1, 50.0, "高斯核标准差 σ"
        ),
        "sigma_s": _as_float(
            data, "sigma_s", config.DEFAULT_FILTER["sigma_s"], 0.1, 20.0, "双边滤波空域 σs"
        ),
        "sigma_r": _as_float(
            data, "sigma_r", config.DEFAULT_FILTER["sigma_r"], 1.0, 255.0, "双边滤波值域 σr"
        ),
    }
    ref, noisy = _validate_pair(ref_id, noisy_id)
    result, elapsed = _run_filter(noisy, method, params)
    result_id = storage.store.save_array(result)
    result_metrics = metrics.evaluate(ref, result, elapsed)
    noise_info = _noise_metadata(noisy_id)
    payload = {
        "method": method,
        "method_label": config.METHOD_LABELS[method],
        "params": params,
        "metrics": result_metrics,
        "noise": noise_info,
    }
    storage.store.save_provenance(
        result_id,
        {"kind": "denoise", "ref_id": ref_id, "noisy_id": noisy_id, **payload},
    )
    storage.store.add_history(
        {
            "ref_id": ref_id,
            "noisy_id": noisy_id,
            "result_id": result_id,
            **payload,
        }
    )
    return jsonify(
        ok=True,
        ref=_image_ref(ref_id),
        noisy={"id": noisy_id, "url": storage.store.url(noisy_id)},
        result={"id": result_id, "url": storage.store.url(result_id)},
        metrics=result_metrics,
        noisy_metrics=_noisy_metrics(ref, noisy, ref_id, noisy_id),
        method=method,
        method_label=config.METHOD_LABELS[method],
        params=params,
    )


@bp.post("/api/compare")
def compare():
    data = _json()
    ref_id = data.get("ref_id")
    noisy_id = data.get("noisy_id")
    if not ref_id or not noisy_id:
        raise ValueError("缺少参考图或带噪图编号")
    ref, noisy = _validate_pair(ref_id, noisy_id)
    base = {
        "ksize": _as_int(data, "ksize", 5, 3, 31, "滤波窗口"),
        "boundary": _as_choice(data, "boundary", "reflect", {"zero", "edge", "reflect"}, "边界处理"),
        "gaussian_sigma": _as_float(data, "gaussian_sigma", 1.5, 0.1, 50.0, "高斯核标准差 σ"),
        "sigma_s": _as_float(data, "sigma_s", 2.0, 0.1, 20.0, "双边滤波空域 σs"),
        "sigma_r": _as_float(data, "sigma_r", 25.0, 1.0, 255.0, "双边滤波值域 σr"),
    }
    results = []
    noise_info = _noise_metadata(noisy_id)
    for method in ("mean", "gaussian", "median", "bilateral"):
        out, elapsed = _run_filter(noisy, method, base)
        out_id = storage.store.save_array(out)
        result_metrics = metrics.evaluate(ref, out, elapsed)
        storage.store.save_provenance(
            out_id,
            {
                "kind": "compare",
                "ref_id": ref_id,
                "noisy_id": noisy_id,
                "method": method,
                "method_label": config.METHOD_LABELS[method],
                "params": base,
                "metrics": result_metrics,
                "noise": noise_info,
            },
        )
        results.append(
            {
                "method": method,
                "label": config.METHOD_LABELS[method],
                "id": out_id,
                "url": storage.store.url(out_id),
                "params": base,
                "metrics": result_metrics,
            }
        )
    best = max(results, key=lambda item: item["metrics"]["psnr"])
    return jsonify(
        ok=True,
        results=results,
        best_method=best["method"],
        best_label=best["label"],
        noisy_metrics=_noisy_metrics(ref, noisy, ref_id, noisy_id),
    )


@bp.post("/api/analyze")
def analyze():
    data = _json()
    noisy_id = data.get("noisy_id")
    if not noisy_id:
        raise ValueError("缺少带噪图编号")
    noisy = storage.store.load(noisy_id)
    return jsonify(ok=True, analysis=adaptive.analyze(noisy))


@bp.post("/api/experiment")
def start_experiment():
    data = _json()
    mode = str(data.get("mode") or "noise").lower()
    if mode not in ("noise", "window"):
        raise ValueError("实验模式仅支持 noise / window")
    if mode == "window":
        job_id = experiments.start_window(
            image_id=data.get("image_id"),
            windows=data.get("windows"),
            methods=data.get("methods"),
        )
    else:
        job_id = experiments.start(
            data.get("image_ids") or [],
            gaussian_levels=data.get("gaussian_levels"),
            sp_levels=data.get("sp_levels"),
            methods=data.get("methods"),
        )
    return jsonify(ok=True, job_id=job_id)


@bp.get("/api/experiment/meta")
def experiment_meta():
    return jsonify(ok=True, meta=experiments.meta())


@bp.get("/api/experiment/<job_id>")
def experiment_status(job_id: str):
    return jsonify(ok=True, job=experiments.status(job_id))


@bp.get("/api/history")
def history():
    return jsonify(ok=True, items=storage.store.list_history())


@bp.delete("/api/history")
def clear_history():
    return jsonify(ok=True, removed=storage.store.clear_history())


@bp.delete("/api/history/<entry_id>")
def delete_history(entry_id: str):
    if not storage.store.delete_history(entry_id):
        raise ValueError("记录不存在或已删除")
    return jsonify(ok=True)


@bp.post("/api/cleanup")
def cleanup_runtime():
    data = request.get_json(silent=True)
    hours = 6.0
    if isinstance(data, dict) and data.get("max_age_hours") is not None:
        hours = _as_float(data, "max_age_hours", 6.0, 0.1, 720.0, "保留时长")
    return jsonify(ok=True, result=storage.store.cleanup_runtime(hours))


@bp.post("/api/save")
def save_result():
    data = _json()
    result_id = str(data.get("result_id") or "")
    if not result_id:
        raise ValueError("当前没有可保存的处理结果")
    meta = _save_metadata(result_id)
    if meta is None:
        raise ValueError("该图像不是可保存的去噪结果，请先运行去噪并选择结果")
    exported = storage.store.export_result(
        {**meta, "result_id": result_id, "note": data.get("note", "")}
    )
    try:
        folder = str(config.EXPORT_DIR.relative_to(config.BASE_DIR)).replace("\\", "/")
    except ValueError:
        folder = str(config.EXPORT_DIR)
    return jsonify(ok=True, name=exported["name"], url=exported["url"], folder=folder)


@bp.get("/media/<image_id>")
def media(image_id: str):
    try:
        path = storage.store.path(image_id)
    except (ValueError, FileNotFoundError):
        abort(404)
    response = send_file(path, mimetype="image/png", max_age=0)
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.get("/exports/<path:filename>")
def exports(filename: str):
    root = config.EXPORT_DIR.resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root) or not target.exists():
        abort(404)
    return send_from_directory(config.EXPORT_DIR, filename, as_attachment=False)


# --------------------------------------------------------------------- 错误处理
@bp.errorhandler(ValueError)
def handle_value_error(error):
    return jsonify(ok=False, error=str(error)), 400


@bp.errorhandler(FileNotFoundError)
def handle_missing(error):
    return jsonify(ok=False, error=str(error)), 404


@bp.errorhandler(KeyError)
def handle_key(error):
    message = error.args[0] if error.args else "资源不存在"
    return jsonify(ok=False, error=str(message)), 404


@bp.errorhandler(Exception)
def handle_error(error):  # pragma: no cover - 兜底
    from flask import current_app

    current_app.logger.exception("API 处理失败")
    return jsonify(ok=False, error="服务器处理失败，请查看日志或稍后重试"), 500
