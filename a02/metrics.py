"""客观评价指标：PSNR、SSIM、MSE（自实现）。"""

from __future__ import annotations

import numpy as np

from .filters import _gaussian_kernel_1d, _sep_conv_gray

_C1 = (0.01 * 255.0) ** 2
_C2 = (0.03 * 255.0) ** 2
_SSIM_KSIZE = 11
_SSIM_SIGMA = 1.5


def to_gray(img: np.ndarray) -> np.ndarray:
    """转为灰度 Y 通道，返回 float64。"""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.astype(np.float64)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[..., 0].astype(np.float64)
        return (
            0.299 * arr[..., 0].astype(np.float64)
            + 0.587 * arr[..., 1].astype(np.float64)
            + 0.114 * arr[..., 2].astype(np.float64)
        )
    raise ValueError("不支持的图像维度")


def mse(ref: np.ndarray, out: np.ndarray) -> float:
    a = to_gray(ref)
    b = to_gray(out)
    if a.shape != b.shape:
        raise ValueError("参考图与结果图尺寸不一致，无法计算指标")
    diff = a - b
    return float(np.mean(diff * diff))


def psnr(ref: np.ndarray, out: np.ndarray) -> float:
    value = mse(ref, out)
    if value <= 1e-12:
        return 99.99
    return float(10.0 * np.log10((255.0 * 255.0) / value))


def ssim(ref: np.ndarray, out: np.ndarray) -> float:
    a = to_gray(ref)
    b = to_gray(out)
    if a.shape != b.shape:
        raise ValueError("参考图与结果图尺寸不一致，无法计算指标")
    if min(a.shape) <= _SSIM_KSIZE:
        # 极小图退化为全局统计，保证不崩溃
        return _ssim_global(a, b)
    kernel = _gaussian_kernel_1d(_SSIM_SIGMA, _SSIM_KSIZE)
    radius = _SSIM_KSIZE // 2
    mu_a = _crop(_sep_conv_gray(a, kernel, "reflect"), radius)
    mu_b = _crop(_sep_conv_gray(b, kernel, "reflect"), radius)
    mu_aa = mu_a * mu_a
    mu_bb = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sigma_aa = _crop(_sep_conv_gray(a * a, kernel, "reflect"), radius) - mu_aa
    sigma_bb = _crop(_sep_conv_gray(b * b, kernel, "reflect"), radius) - mu_bb
    sigma_ab = _crop(_sep_conv_gray(a * b, kernel, "reflect"), radius) - mu_ab
    numerator = (2 * mu_ab + _C1) * (2 * sigma_ab + _C2)
    denominator = (mu_aa + mu_bb + _C1) * (sigma_aa + sigma_bb + _C2)
    value = np.mean(numerator / denominator)
    return float(np.clip(value, -1.0, 1.0))


def _crop(arr: np.ndarray, radius: int) -> np.ndarray:
    return arr[radius:-radius, radius:-radius]


def _ssim_global(a: np.ndarray, b: np.ndarray) -> float:
    mu_a = float(a.mean())
    mu_b = float(b.mean())
    var_a = float(a.var())
    var_b = float(b.var())
    cov = float(np.mean((a - mu_a) * (b - mu_b)))
    numerator = (2 * mu_a * mu_b + _C1) * (2 * cov + _C2)
    denominator = (mu_a * mu_a + mu_b * mu_b + _C1) * (var_a + var_b + _C2)
    return float(np.clip(numerator / denominator, -1.0, 1.0))


def evaluate(ref: np.ndarray, out: np.ndarray, elapsed_ms: float) -> dict:
    return {
        "psnr": round(psnr(ref, out), 2),
        "ssim": round(ssim(ref, out), 4),
        "mse": round(mse(ref, out), 2),
        "time_ms": round(float(elapsed_ms), 1),
    }
