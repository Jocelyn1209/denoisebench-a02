"""噪声模拟：高斯噪声与椒盐噪声。"""

from __future__ import annotations

import numpy as np


def _as_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def add_gaussian(img: np.ndarray, sigma: float, seed: int | None = None) -> tuple[np.ndarray, dict]:
    """叠加零均值高斯噪声。

    img 允许 uint8 灰度 (H, W) 或彩色 (H, W, 3)。
    """
    if img is None or img.size == 0:
        raise ValueError("图像为空，无法添加噪声")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("高斯噪声标准差 σ 必须大于 0")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, img.shape)
    noisy = _as_uint8(img.astype(np.float64) + noise)
    info = {"type": "gaussian", "sigma": sigma, "seed": seed}
    return noisy, info


def add_salt_pepper(
    img: np.ndarray,
    density: float,
    salt_ratio: float = 0.5,
    seed: int | None = None,
) -> tuple[np.ndarray, dict]:
    """叠加椒盐噪声，density 为受影响像素比例。"""
    if img is None or img.size == 0:
        raise ValueError("图像为空，无法添加噪声")
    density = float(density)
    if not (0 <= density < 1):
        raise ValueError("椒盐噪声密度必须位于 [0, 1) 区间")
    salt_ratio = float(np.clip(salt_ratio, 0.0, 1.0))
    rng = np.random.default_rng(seed)
    noisy = np.array(img, copy=True)
    if img.ndim == 2:
        h, w = img.shape
        channels = None
    else:
        h, w = img.shape[:2]
        channels = img.shape[2]

    mask = rng.random((h, w)) < density
    is_salt = rng.random((h, w)) < salt_ratio
    if channels is None:
        noisy[mask & is_salt] = 255
        noisy[mask & ~is_salt] = 0
    else:
        for c in range(channels):
            noisy[..., c][mask & is_salt] = 255
            noisy[..., c][mask & ~is_salt] = 0
    actual = float(mask.mean())
    info = {
        "type": "saltpepper",
        "density": density,
        "actual_density": actual,
        "salt_ratio": salt_ratio,
        "seed": seed,
    }
    return noisy, info
