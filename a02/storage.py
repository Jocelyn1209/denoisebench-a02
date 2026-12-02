"""图像存储、历史记录与结果导出。"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import config

logger = logging.getLogger(__name__)
_HISTORY_LOCK = threading.RLock()
_IMAGE_ID_RE = re.compile(r"^(ds_[A-Za-z0-9_-]+|up_[0-9a-f]{12}|out_[0-9a-f]{12}|demo_[A-Za-z0-9_]+)$")

_DATASET_LABELS = {
    "lena": "Lena",
    "baboon": "Baboon",
    "fruits": "水果",
    "home": "室内",
    "butterfly": "蝴蝶",
    "messi5": "人物",
}
_DATASET_ORDER = ["lena", "baboon", "fruits", "home", "butterfly", "messi5"]


def _to_rgb8(img: Image.Image) -> Image.Image:
    """统一转为 8 位 RGB；浮点/多位深按标称范围拉伸，透明通道合成到白底。"""
    mode = img.mode
    if mode.startswith("I;16") or mode in ("I", "F"):
        arr = np.array(img, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 0.0
        if not finite.size:
            arr = np.zeros_like(arr)
        elif lo < 0.0 or hi > 65535.0:
            arr = (arr - lo) * (255.0 / (hi - lo)) if hi > lo else np.zeros_like(arr)
        else:
            # 0–1 浮点、8/10/12/16 位容器各自按标称上限线性映射
            if hi <= 1.0:
                nominal = 1.0
            elif hi <= 255.0:
                nominal = 255.0
            elif hi <= 1023.0:
                nominal = 1023.0
            elif hi <= 4095.0:
                nominal = 4095.0
            else:
                nominal = 65535.0
            arr = arr * (255.0 / nominal)
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).convert("RGB")
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")


class ImageStore:
    def __init__(self) -> None:
        config.ensure_dirs()
        self._dataset: dict[str, Path] = {}
        self._refresh_dataset()

    # ------------------------------------------------------------------ 数据集
    def _refresh_dataset(self) -> None:
        self._dataset.clear()
        files = {p.stem: p for p in config.DATASET_DIR.glob("*.png")}
        order = [name for name in _DATASET_ORDER if name in files]
        order += [name for name in sorted(files) if name not in order]
        for name in order:
            self._dataset[f"ds_{name}"] = files[name]

    def dataset(self) -> list[dict]:
        items = []
        for image_id, path in self._dataset.items():
            try:
                with Image.open(path) as img:
                    w, h = img.size
            except OSError:
                continue
            stem = image_id[3:]
            items.append(
                {
                    "id": image_id,
                    "name": _DATASET_LABELS.get(stem, stem),
                    "url": self.url(image_id),
                    "w": w,
                    "h": h,
                }
            )
        # 上传图按时间倒序排在前面，刷新页面后仍可继续选择
        uploads = []
        for path in config.UPLOAD_DIR.glob("up_*.png"):
            image_id = path.stem
            if not _IMAGE_ID_RE.match(image_id):
                continue
            try:
                with Image.open(path) as img:
                    w, h = img.size
                stamp = path.stat().st_mtime
            except OSError:
                continue
            uploads.append(
                (
                    stamp,
                    {
                        "id": image_id,
                        "name": "上传 " + time.strftime("%m-%d %H:%M", time.localtime(stamp)),
                        "url": self.url(image_id),
                        "w": w,
                        "h": h,
                        "uploaded": True,
                    },
                )
            )
        uploads.sort(key=lambda item: item[0], reverse=True)
        return [item for _, item in uploads] + items

    def dataset_ids(self) -> list[str]:
        return list(self._dataset.keys())

    # ------------------------------------------------------------------ 路径
    def path(self, image_id: str) -> Path:
        image_id = str(image_id or "")
        if not _IMAGE_ID_RE.match(image_id):
            raise ValueError("无效的图像编号")
        if image_id.startswith("ds_"):
            base = config.DATASET_DIR
            path = self._dataset.get(image_id)
            if path is None:
                self._refresh_dataset()
                path = self._dataset.get(image_id)
        elif image_id.startswith("up_"):
            base = config.UPLOAD_DIR
            path = base / f"{image_id}.png"
        elif image_id.startswith("out_"):
            base = config.RESULT_DIR
            path = base / f"{image_id}.png"
        else:  # demo_
            base = config.DEMO_DIR
            path = base / f"{image_id[5:]}.png"
        if path is None:
            raise FileNotFoundError("图像不存在或已被清理")
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            raise FileNotFoundError("图像不存在或已被清理") from None
        if not resolved.is_relative_to(base.resolve()):
            raise ValueError("无效的图像编号")
        return resolved

    def url(self, image_id: str) -> str:
        return f"/media/{image_id}"

    def load(self, image_id: str) -> np.ndarray:
        with Image.open(self.path(image_id)) as img:
            return np.array(img.convert("RGB"), dtype=np.uint8)

    # ------------------------------------------------------------------ 写入
    def save_array(self, arr: np.ndarray, kind: str = "out") -> str:
        prefix = "up" if kind == "upload" else "out"
        folder = config.UPLOAD_DIR if kind == "upload" else config.RESULT_DIR
        image_id = f"{prefix}_{uuid.uuid4().hex[:12]}"
        Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(folder / f"{image_id}.png")
        return image_id

    def save_upload(self, raw: bytes, filename: str = "") -> dict:
        if not raw:
            raise ValueError("上传内容为空")
        try:
            img = Image.open(io.BytesIO(raw))
            w, h = img.size
        except Exception as exc:  # noqa: BLE001 - 用户输入
            raise ValueError("无法识别该图片，请使用 JPG / PNG / BMP / WEBP 格式") from exc
        if w * h > config.MAX_UPLOAD_PIXELS:
            raise ValueError(
                f"图片像素数不能超过 {config.MAX_UPLOAD_PIXELS // 10000} 万（当前 {w}×{h}）"
            )
        try:
            img.load()
        except Exception as exc:  # noqa: BLE001 - 用户输入
            raise ValueError("无法识别该图片，请使用 JPG / PNG / BMP / WEBP 格式") from exc
        img = ImageOps.exif_transpose(img)
        img = _to_rgb8(img)
        w, h = img.size
        longest = max(w, h)
        resized = False
        if longest > config.MAX_STORE_SIDE:
            scale = config.MAX_STORE_SIDE / longest
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
            resized = True
        image_id = f"up_{uuid.uuid4().hex[:12]}"
        img.save(config.UPLOAD_DIR / f"{image_id}.png")
        return {
            "id": image_id,
            "name": Path(filename).stem or "上传图像",
            "url": self.url(image_id),
            "w": img.size[0],
            "h": img.size[1],
            "resized": resized,
            "uploaded": True,
        }

    def delete_upload(self, image_id: str) -> int:
        """删除上传图像及其相关历史记录，返回清理的历史条数。

        内置演示图不允许删除，避免批量实验缺少图像；上传图文件删除后不可恢复。
        """
        image_id = str(image_id or "")
        if not _IMAGE_ID_RE.match(image_id) or not image_id.startswith("up_"):
            raise ValueError("只能删除上传的图像")
        path = config.UPLOAD_DIR / f"{image_id}.png"
        if not path.exists():
            raise FileNotFoundError("图像不存在或已被删除")
        path.unlink()
        with _HISTORY_LOCK:
            history = self._read_history()
            remain = [
                item
                for item in history
                if image_id not in (item.get("ref_id"), item.get("noisy_id"), item.get("result_id"))
            ]
            removed = len(history) - len(remain)
            if removed:
                self._write_history(remain)
        return removed

    def export_result(self, payload: dict) -> dict:
        result_id = payload.get("result_id") or ""
        path = self.path(result_id)
        method = payload.get("method")
        if method not in config.METHOD_LABELS:
            method = "result"
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{uuid.uuid4().hex[:4]}"
        name = f"A02_{method}_{stamp}"
        target = config.EXPORT_DIR / f"{name}.png"
        target.write_bytes(path.read_bytes())
        meta = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "method": payload.get("method"),
            "method_label": payload.get("method_label"),
            "params": payload.get("params"),
            "metrics": payload.get("metrics"),
            "noise": payload.get("noise"),
            "note": payload.get("note", ""),
        }
        (config.EXPORT_DIR / f"{name}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"name": target.name, "url": f"/exports/{target.name}"}

    # ------------------------------------------------------------------ 来源记录
    def _provenance_path(self, image_id: str) -> Path:
        image_id = str(image_id or "")
        if not _IMAGE_ID_RE.match(image_id):
            raise ValueError("无效的图像编号")
        return config.RESULT_DIR / f"{image_id}.json"

    def save_provenance(self, image_id: str, payload: dict) -> None:
        path = self._provenance_path(image_id)
        data = {"image_id": image_id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **payload}
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def load_provenance(self, image_id: str) -> dict | None:
        try:
            path = self._provenance_path(image_id)
        except ValueError:
            return None
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    # ------------------------------------------------------------------ 历史
    def _read_history(self) -> list[dict]:
        if not config.HISTORY_FILE.exists():
            return []
        try:
            data = json.loads(config.HISTORY_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("history.json 损坏，已隔离：%s", exc)
            self._quarantine_history()
            return []
        if not isinstance(data, list):
            logger.warning("history.json 顶层不是数组，已隔离")
            self._quarantine_history()
            return []

        valid: list[dict] = []
        changed = False
        for item in data:
            if not isinstance(item, dict):
                changed = True
                continue
            item = dict(item)
            entry_id = item.get("id")
            if not isinstance(entry_id, str) or not entry_id.strip():
                item["id"] = uuid.uuid4().hex[:10]
                changed = True
            elif entry_id != entry_id.strip():
                item["id"] = entry_id.strip()
                changed = True
            valid.append(item)
        if changed:
            logger.warning("history.json 含无效条目，隔离原文件后保留 %d 条有效记录", len(valid))
            self._quarantine_history()
            try:
                self._write_history(valid)
            except OSError as exc:
                logger.warning("无效历史条目重写失败：%s", exc)
        return valid

    def _quarantine_history(self) -> None:
        try:
            target = config.HISTORY_FILE.with_name(
                f"history.corrupt-{time.strftime('%Y%m%d_%H%M%S')}.json"
            )
            config.HISTORY_FILE.replace(target)
        except OSError:
            pass

    def _write_history(self, history: list[dict]) -> None:
        config.HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = config.HISTORY_FILE.with_name(f".history-{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, config.HISTORY_FILE)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def add_history(self, entry: dict) -> None:
        with _HISTORY_LOCK:
            history = self._read_history()
            entry = dict(entry)
            entry.setdefault("id", uuid.uuid4().hex[:10])
            entry["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            history.insert(0, entry)
            self._write_history(history[:40])

    def list_history(self) -> list[dict]:
        with _HISTORY_LOCK:
            items = self._read_history()
        for item in items:
            for key in ("ref_id", "noisy_id", "result_id"):
                if item.get(key):
                    item[f"{key.replace('_id', '_url')}"] = self.url(item[key])
        return items

    def delete_history(self, entry_id: str) -> bool:
        with _HISTORY_LOCK:
            history = self._read_history()
            remain = [item for item in history if item.get("id") != entry_id]
            if len(remain) == len(history):
                return False
            self._write_history(remain)
            return True

    def clear_history(self) -> int:
        with _HISTORY_LOCK:
            count = len(self._read_history())
            self._write_history([])
            return count

    # ------------------------------------------------------------------ 缓存清理
    def cleanup_runtime(self, max_age_hours: float = 6.0) -> dict:
        """清理旧的处理结果与来源记录。

        只清理 runtime/results 中既未被历史引用、又超过保留时长的文件；
        上传图属于用户素材，永远不会自动删除。返回清理统计供前端展示。
        """
        cutoff = time.time() - max_age_hours * 3600.0
        with _HISTORY_LOCK:
            keep = set()
            for item in self._read_history():
                for key in ("ref_id", "noisy_id", "result_id"):
                    value = item.get(key)
                    if value:
                        keep.add(str(value))
        removed = 0
        freed = 0
        failed = 0
        for path in list(config.RESULT_DIR.glob("*.png")) + list(config.RESULT_DIR.glob("*.json")):
            if path.stem in keep:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if stat.st_mtime >= cutoff:
                continue
            try:
                path.unlink()
            except OSError:
                failed += 1
                continue
            removed += 1
            freed += stat.st_size
        return {
            "removed": removed,
            "freed_mb": round(freed / 1048576.0, 2),
            "kept": len(keep),
            "failed": failed,
            "max_age_hours": max_age_hours,
        }


store = ImageStore()
