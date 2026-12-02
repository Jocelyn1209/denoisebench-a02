"""空域滤波算法（全部基于 NumPy 自实现）。

支持：
- 均值滤波（积分图）
- 高斯滤波（可分离卷积）
- 中值滤波（滑窗 + 分块）
- 双边滤波（空域 + 值域权重）

统一输入 uint8 灰度 (H, W) 或彩色 (H, W, 3)，输出同尺寸 uint8。
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BOUNDARIES = {"zero", "edge", "reflect"}


def _validate_ksize(ksize: int) -> int:
    ksize = int(ksize)
    if ksize < 3 or ksize > 31:
        raise ValueError("滤波窗口必须在 3–31 之间")
    if ksize % 2 == 0:
        raise ValueError("滤波窗口必须为奇数")
    return ksize


def _validate_boundary(boundary: str) -> str:
    if boundary not in BOUNDARIES:
        raise ValueError("边界模式仅支持 zero / edge / reflect")
    return boundary


def _pad(arr: np.ndarray, radius: int, boundary: str) -> np.ndarray:
    mode = {"zero": "constant", "edge": "edge", "reflect": "reflect"}[boundary]
    if mode == "constant":
        return np.pad(arr, radius, mode="constant", constant_values=0)
    # 图像尺寸小于半径时 reflect 会失败，退化为复制边界
    if arr.ndim >= 2 and (arr.shape[0] <= radius or arr.shape[1] <= radius):
        return np.pad(arr, radius, mode="edge")
    return np.pad(arr, radius, mode=mode)


def gaussian_kernel_auto(sigma: float) -> int:
    """按 3σ 原则给出推荐窗口（奇数，上限 31）。"""
    sigma = max(float(sigma), 0.1)
    k = int(2 * np.ceil(3 * sigma) + 1)
    if k % 2 == 0:
        k += 1
    return int(np.clip(k, 3, 31))


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _box_mean_gray(arr: np.ndarray, ksize: int, boundary: str) -> np.ndarray:
    h, w = arr.shape
    pad = ksize // 2
    padded = _pad(arr.astype(np.float64), pad, boundary)
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    integral[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)
    total = (
        integral[ksize : ksize + h, ksize : ksize + w]
        - integral[0:h, ksize : ksize + w]
        - integral[ksize : ksize + h, 0:w]
        + integral[0:h, 0:w]
    )
    return total / float(ksize * ksize)


def mean_filter(img: np.ndarray, ksize: int = 5, boundary: str = "reflect") -> np.ndarray:
    ksize = _validate_ksize(ksize)
    boundary = _validate_boundary(boundary)
    if img.ndim == 2:
        return _to_uint8(_box_mean_gray(img, ksize, boundary))
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[..., c] = _to_uint8(_box_mean_gray(img[..., c], ksize, boundary))
    return out


def _gaussian_kernel_1d(sigma: float, ksize: int) -> np.ndarray:
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("高斯核标准差 σ 必须大于 0")
    radius = ksize // 2
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _sep_conv_gray(arr: np.ndarray, kernel: np.ndarray, boundary: str) -> np.ndarray:
    h, w = arr.shape
    radius = len(kernel) // 2
    padded = _pad(arr.astype(np.float64), radius, boundary)
    vertical = np.zeros((h, padded.shape[1]), dtype=np.float64)
    for t, weight in enumerate(kernel):
        vertical += weight * padded[t : t + h, :]
    out = np.zeros((h, w), dtype=np.float64)
    for t, weight in enumerate(kernel):
        out += weight * vertical[:, t : t + w]
    return out


def gaussian_filter(
    img: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.5,
    boundary: str = "reflect",
) -> np.ndarray:
    ksize = _validate_ksize(ksize)
    boundary = _validate_boundary(boundary)
    kernel = _gaussian_kernel_1d(sigma, ksize)
    if img.ndim == 2:
        return _to_uint8(_sep_conv_gray(img, kernel, boundary))
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[..., c] = _to_uint8(_sep_conv_gray(img[..., c], kernel, boundary))
    return out


def _median_gray(arr: np.ndarray, ksize: int, boundary: str, stripe: int = 96) -> np.ndarray:
    h, w = arr.shape
    radius = ksize // 2
    padded = _pad(arr, radius, boundary)
    out = np.empty((h, w), dtype=np.uint8)
    mid = (ksize * ksize) // 2
    for y0 in range(0, h, stripe):
        y1 = min(h, y0 + stripe)
        windows = sliding_window_view(padded[y0 : y1 + ksize - 1, :], (ksize, ksize))
        flat = windows.reshape(y1 - y0, w, ksize * ksize)
        out[y0:y1] = np.partition(flat, mid, axis=-1)[..., mid]
    return out


def median_filter(img: np.ndarray, ksize: int = 5, boundary: str = "reflect") -> np.ndarray:
    ksize = _validate_ksize(ksize)
    boundary = _validate_boundary(boundary)
    if img.ndim == 2:
        return _median_gray(img, ksize, boundary)
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[..., c] = _median_gray(img[..., c], ksize, boundary)
    return out


def _bilateral_gray(
    arr: np.ndarray,
    ksize: int,
    sigma_s: float,
    sigma_r: float,
    boundary: str,
) -> np.ndarray:
    if sigma_s <= 0 or sigma_r <= 0:
        raise ValueError("双边滤波的 σs 与 σr 必须大于 0")
    h, w = arr.shape
    radius = ksize // 2
    padded = _pad(arr.astype(np.float32), radius, boundary)
    center = padded[radius : radius + h, radius : radius + w]
    spatial = np.empty((ksize, ksize), dtype=np.float32)
    for dy in range(ksize):
        for dx in range(ksize):
            d2 = (dy - radius) ** 2 + (dx - radius) ** 2
            spatial[dy, dx] = np.exp(-d2 / (2.0 * sigma_s * sigma_s))
    acc = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    inv_range = 1.0 / (2.0 * sigma_r * sigma_r)
    for dy in range(ksize):
        for dx in range(ksize):
            neighbor = padded[dy : dy + h, dx : dx + w]
            diff = neighbor - center
            weight = spatial[dy, dx] * np.exp(-(diff * diff) * inv_range)
            acc += weight * neighbor
            weight_sum += weight
    return acc / np.maximum(weight_sum, 1e-8)


def bilateral_filter(
    img: np.ndarray,
    ksize: int = 5,
    sigma_s: float = 2.0,
    sigma_r: float = 25.0,
    boundary: str = "reflect",
) -> np.ndarray:
    ksize = _validate_ksize(ksize)
    boundary = _validate_boundary(boundary)
    sigma_s = float(sigma_s)
    sigma_r = float(sigma_r)
    if img.ndim == 2:
        return _to_uint8(_bilateral_gray(img, ksize, sigma_s, sigma_r, boundary))
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[..., c] = _to_uint8(_bilateral_gray(img[..., c], ksize, sigma_s, sigma_r, boundary))
    return out


def apply_filter(
    img: np.ndarray,
    method: str,
    ksize: int = 5,
    boundary: str = "reflect",
    sigma: float = 1.5,
    sigma_s: float = 2.0,
    sigma_r: float = 25.0,
) -> np.ndarray:
    method = (method or "").lower()
    if method == "mean":
        return mean_filter(img, ksize, boundary)
    if method == "gaussian":
        return gaussian_filter(img, ksize, sigma, boundary)
    if method == "median":
        return median_filter(img, ksize, boundary)
    if method == "bilateral":
        return bilateral_filter(img, ksize, sigma_s, sigma_r, boundary)
    raise ValueError("未知的滤波方法，仅支持 mean / gaussian / median / bilateral")
