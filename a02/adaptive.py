"""噪声类型/强度估计与滤波参数推荐（提高任务）。

不依赖原始参考图，仅根据带噪图像本身的统计特性判断：
- Laplacian 残差的 MAD 估计高斯噪声标准差
- 0/255 极值孤立点比例估计椒盐噪声密度
"""

from __future__ import annotations

import numpy as np

from .filters import median_filter
from .metrics import to_gray


def estimate_sigma(gray: np.ndarray) -> float:
    """Immerkær 改进法：拉普拉斯残差的稳健中位数估计。"""
    a = np.pad(gray.astype(np.float64), 1, mode="edge")
    lap = (
        -4.0 * a[1:-1, 1:-1]
        + a[:-2, 1:-1]
        + a[2:, 1:-1]
        + a[1:-1, :-2]
        + a[1:-1, 2:]
    )
    mad = float(np.median(np.abs(lap)))
    # 4 邻域拉普拉斯核对噪声的放大系数为 sqrt(20)
    return float(mad / 0.6745 / np.sqrt(20.0))


def estimate_channel_sigma(img: np.ndarray) -> float:
    """逐通道估计噪声标准差并取均值。

    指标计算使用 BT.601 亮度 Y，彩色独立噪声在 Y 上会被加权衰减
    （约 0.669 倍）；滤波参数应按单通道噪声强度设置。
    """
    arr = np.asarray(img)
    if arr.ndim == 2:
        return estimate_sigma(arr)
    values = [estimate_sigma(arr[..., c]) for c in range(arr.shape[2])]
    return float(np.mean(values))


def bilateral_sigma_r(sigma: float) -> float:
    """值域参数与噪声强度匹配：σr≈2.5σ，上限受 0–255 动态范围约束。"""
    return float(np.clip(int(np.floor(2.5 * float(sigma) + 0.5)), 20, 100))


def estimate_impulse(gray: np.ndarray) -> tuple[float, float]:
    """返回 (孤立极值点比例, 极值像素比例)。"""
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    med = median_filter(u8, 3, "reflect")
    extreme = ((u8 == 0) | (u8 == 255)) & (np.abs(u8.astype(np.int16) - med.astype(np.int16)) > 60)
    ratio = float(extreme.mean())
    extreme_ratio = float(((u8 == 0) | (u8 == 255)).mean())
    return ratio, extreme_ratio


def analyze(noisy: np.ndarray) -> dict:
    gray = to_gray(noisy)
    sigma_y = estimate_sigma(gray)
    sigma_est = estimate_channel_sigma(noisy)
    impulse_ratio, extreme_ratio = estimate_impulse(gray)
    impulse_share = impulse_ratio / max(extreme_ratio, 1e-6)

    # 低密度椒盐的孤立极值很少，需要同时看极值中“孤立”的比例；
    # 极高 σ 的高斯噪声也会产生大量 0/255 截断点，但 σ 估计明显偏高。
    is_saltpepper = (
        impulse_ratio >= 0.003
        and impulse_share >= 0.30
        and (impulse_ratio >= 0.02 or sigma_est <= 25.0)
    )
    # 截图、文档等图像自身含大量纯黑/纯白像素，会稀释“孤立极值占比”；
    # 此时只要孤立极值仍有 0.8% 以上且 σ 估计很低，仍判为椒盐，
    # 避免把叠加的椒盐噪声误判成“近无噪声”。
    if not is_saltpepper and impulse_ratio >= 0.008 and sigma_est <= 8.0:
        is_saltpepper = True
    if is_saltpepper:
        noise_type = "saltpepper"
        confidence = float(np.clip(0.55 + impulse_ratio * 12, 0.55, 0.98))
    elif sigma_est >= 3.0:
        noise_type = "gaussian"
        confidence = float(np.clip(0.55 + min(sigma_est, 40) / 80.0, 0.55, 0.95))
    else:
        noise_type = "clean"
        confidence = 0.6

    reasons: list[str] = []
    if noise_type == "saltpepper":
        if impulse_ratio < 0.03:
            ksize = 3
        elif impulse_ratio < 0.10:
            ksize = 5
        elif impulse_ratio < 0.20:
            ksize = 7
        else:
            ksize = 9
        method = "median"
        params = {"ksize": ksize, "gaussian_sigma": 1.5, "sigma_s": 2.0, "sigma_r": 25.0}
        reasons.append(
            f"检测到约 {impulse_ratio * 100:.2f}% 的孤立极值像素（0/255 且与 3×3 中值差异显著），符合椒盐噪声特征。"
        )
        reasons.append(
            f"中值滤波对脉冲型噪声具有排序取中值的天然抑制能力，推荐 {ksize}×{ksize} 窗口；密度越大窗口需相应增大。"
        )
        reasons.append("均值/高斯滤波会把极值噪声平均扩散到邻域，导致残留噪点与模糊，不建议作为首选。")
    elif noise_type == "gaussian":
        sigma_r = bilateral_sigma_r(sigma_est)
        method = "bilateral"
        params = {
            "ksize": 5,
            "gaussian_sigma": 1.5,
            "sigma_s": 2.0,
            "sigma_r": sigma_r,
        }
        reasons.append(
            f"逐通道拉普拉斯残差稳健估计得到 σ≈{sigma_est:.2f}；亮度 Y 通道估计为 {sigma_y:.2f}，"
            "两者差异来自 BT.601 加权，滤波参数按单通道强度设置。"
        )
        reasons.append(
            f"推荐 5×5 双边滤波：σs=2.0 控制空间邻域，σr={sigma_r:g}（≈2.5σ）与噪声强度匹配；"
            "σr 过小会保留噪点，过大会退化为高斯平滑。"
        )
        reasons.append("均值与固定小 σ 的高斯滤波会同时抹平边缘；中值滤波对高斯噪声的排序抑制能力有限。")
        reasons.append("注意：该估计基于图像自身的拉普拉斯残差，原图纹理丰富时 σ 会被高估，建议结合目视效果微调 σr。")
    else:
        method = "bilateral"
        params = {"ksize": 3, "gaussian_sigma": 1.5, "sigma_s": 1.5, "sigma_r": 15.0}
        reasons.append("未检测到明显的高斯或椒盐噪声（σ 估计低于 3，孤立极值点极少）。")
        reasons.append("建议使用小窗口双边滤波做轻微保边平滑，避免过度处理造成细节损失。")

    recommendation = {"method": method, **params}
    return {
        "noise_type": noise_type,
        "noise_label": {"gaussian": "高斯噪声", "saltpepper": "椒盐噪声", "clean": "近无噪声"}[noise_type],
        "sigma_est": round(sigma_est, 2),
        "sigma_y": round(sigma_y, 2),
        "impulse_ratio": round(impulse_ratio, 4),
        "extreme_ratio": round(extreme_ratio, 4),
        "confidence": round(confidence, 2),
        "recommendation": recommendation,
        "reasons": reasons,
    }
