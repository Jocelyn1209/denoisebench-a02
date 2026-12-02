"""准备 A02 使用的标准测试图像。

优先下载公开测试图（camera/astronaut/coffee/chelsea/lena/baboon），
网络不可用时生成程序化测试图，保证系统始终有图可用。
"""

from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

SOURCES = {
    "fruits": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/fruits.jpg",
    "home": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/home.jpg",
    "messi5": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/messi5.jpg",
    "butterfly": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/butterfly.jpg",
    "lena": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/lena.jpg",
    "baboon": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/baboon.jpg",
}

TARGET_LONG_SIDE = 512


def fetch(name: str, url: str) -> Image.Image:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (A02 course design)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    scale = TARGET_LONG_SIDE / max(w, h)
    if scale < 1:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return img


def ensure_font(size: int):
    for candidate in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def synthetic(index: int) -> Image.Image:
    """生成带渐变、边缘、纹理和文字的替代测试图。"""
    size = 512
    rng = np.random.default_rng(index + 7)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    base = np.stack(
        [
            40 + 150 * (xx / size) + 25 * np.sin(yy / 18.0),
            35 + 120 * (yy / size) + 20 * np.cos(xx / 23.0),
            60 + 90 * ((xx + yy) / (2 * size)),
        ],
        axis=-1,
    )
    base += rng.normal(0, 5, base.shape)
    arr = np.clip(base, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    colors = [(245, 245, 245), (20, 20, 20), (230, 120, 60), (60, 160, 220)]
    for i in range(5):
        x0 = 40 + i * 85
        y0 = 80 + (i % 3) * 110
        draw.rectangle([x0, y0, x0 + 70, y0 + 70], outline=colors[i % 4], width=4)
        draw.ellipse([x0 + 8, y0 + 8, x0 + 62, y0 + 62], outline=colors[(i + 1) % 4], width=3)
    font = ensure_font(34)
    draw.text((44, 420), f"TEST IMAGE {index}", fill=(255, 255, 255), font=font)
    draw.text((44, 460), "A02 DENOISE", fill=(255, 255, 255), font=ensure_font(24))
    return img


def main() -> int:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for name, url in SOURCES.items():
        target = DATASET_DIR / f"{name}.png"
        if target.exists():
            ok += 1
            print(f"[skip] {target.name} 已存在")
            continue
        try:
            img = fetch(name, url)
            img.save(target)
            ok += 1
            print(f"[ok]   {target.name} {img.size[0]}x{img.size[1]}")
        except Exception as exc:  # noqa: BLE001 - 下载失败需要兜底
            print(f"[warn] 下载 {name} 失败：{exc}")

    if ok < 4:
        print("[info] 标准图不足 4 张，生成程序化测试图")
        for i in range(4):
            target = DATASET_DIR / f"synthetic_{i + 1}.png"
            if not target.exists():
                synthetic(i + 1).save(target)
                print(f"[ok]   {target.name} 512x512")

    images = sorted(DATASET_DIR.glob("*.png"))
    print(f"[done] 共 {len(images)} 张图像，目录：{DATASET_DIR}")
    return 0 if len(images) >= 4 else 1


if __name__ == "__main__":
    sys.exit(main())
