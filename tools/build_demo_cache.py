"""生成首屏演示缓存（static/demo）。实现完成后运行一次即可，演示时无需再计算。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from a02 import config, demo  # noqa: E402


def main() -> int:
    config.ensure_dirs()
    snapshot = demo.build_snapshot(write_cache=True)
    path = config.DEMO_DIR / "demo.json"
    print(f"[ok] 演示缓存已生成：{path}")
    print(
        "[info] 示例图 {img} · 噪声 {noise} · 去噪 {method} · "
        "PSNR {psnr} dB · SSIM {ssim}".format(
            img=snapshot["image"].get("name"),
            noise=snapshot["noise"].get("type"),
            method=snapshot["filter"]["method"],
            psnr=snapshot["metrics"]["psnr"],
            ssim=snapshot["metrics"]["ssim"],
        )
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["metrics"]["psnr"] == snapshot["metrics"]["psnr"]
    return 0


if __name__ == "__main__":
    sys.exit(main())
