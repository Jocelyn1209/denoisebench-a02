"""API、存储与实验结论的回归测试。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from a02 import adaptive, config, create_app, demo, experiments, noise, storage


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self._orig = {
            name: getattr(config, name)
            for name in (
                "RUNTIME_DIR",
                "UPLOAD_DIR",
                "RESULT_DIR",
                "EXPORT_DIR",
                "HISTORY_FILE",
            )
        }
        config.RUNTIME_DIR = root
        config.UPLOAD_DIR = root / "uploads"
        config.RESULT_DIR = root / "results"
        config.EXPORT_DIR = root / "exports"
        config.HISTORY_FILE = root / "history.json"
        config.ensure_dirs()
        self.app = create_app()
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        for name, value in self._orig.items():
            setattr(config, name, value)
        self.tmp.cleanup()

    def _noise(self, ref_id: str = "ds_lena", **extra) -> dict:
        payload = {"ref_id": ref_id, "type": "gaussian", "sigma": 25, "seed": 42, **extra}
        response = self.client.post("/api/noise", json=payload)
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()

    def _upload_image(self, image: Image.Image, filename: str, fmt: str = "PNG") -> dict:
        buffer = io.BytesIO()
        image.save(buffer, format=fmt)
        buffer.seek(0)
        response = self.client.post(
            "/api/upload",
            data={"file": (buffer, filename)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["image"]

    def test_health_version(self) -> None:
        data = self.client.get("/api/health").get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["service"], "A02")
        self.assertEqual(data["version"], config.APP_VERSION)

    def test_flow_noise_denoise_save_history(self) -> None:
        noisy = self._noise()
        response = self.client.post(
            "/api/denoise",
            json={
                "ref_id": "ds_lena",
                "noisy_id": noisy["noisy"]["id"],
                "method": "bilateral",
                "ksize": 5,
                "sigma_s": 2.0,
                "sigma_r": 63,
            },
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 200, data)
        self.assertGreater(data["metrics"]["psnr"], 25)
        self.assertLessEqual(data["metrics"]["psnr"], 99.99)

        saved = self.client.post(
            "/api/save",
            json={
                "result_id": data["result"]["id"],
                "method": "bilateral",
                "method_label": "双边滤波",
                "params": data["params"],
                "metrics": data["metrics"],
            },
        ).get_json()
        self.assertTrue(saved["ok"])
        self.assertTrue((config.EXPORT_DIR / saved["name"]).exists())
        self.assertFalse((config.RUNTIME_DIR / ".." / "evil.png").exists())

        items = self.client.get("/api/history").get_json()["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["method"], "bilateral")
        delete = self.client.delete(f"/api/history/{items[0]['id']}")
        self.assertEqual(delete.status_code, 200)
        self.assertEqual(self.client.get("/api/history").get_json()["items"], [])

    def test_noise_parameter_validation_is_chinese(self) -> None:
        cases = [
            ({"sigma": "abc"}, "必须是数字"),
            ({"sigma": 0}, "σ"),
            ({"seed": 1.5}, "整数"),
        ]
        for extra, keyword in cases:
            response = self.client.post(
                "/api/noise", json={"ref_id": "ds_lena", "type": "gaussian", **extra}
            )
            self.assertEqual(response.status_code, 400)
            self.assertIn(keyword, response.get_json()["error"])

        response = self.client.post(
            "/api/denoise",
            json={
                "ref_id": "x",
                "noisy_id": "y",
                "method": "mean",
                "ksize": 5.5,
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("整数", response.get_json()["error"])

        response = self.client.post(
            "/api/denoise",
            json={
                "ref_id": "x",
                "noisy_id": "y",
                "method": "mean",
                "boundary": "wrap",
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("边界处理", response.get_json()["error"])

    def test_demo_snapshot_is_interactive(self) -> None:
        snapshot = self.client.get("/api/demo").get_json()["snapshot"]
        self.assertEqual(snapshot["noisy"]["id"], "demo_noisy")
        self.assertEqual(snapshot["result"]["id"], "demo_result")
        analyzed = self.client.post("/api/analyze", json={"noisy_id": snapshot["noisy"]["id"]})
        self.assertEqual(analyzed.status_code, 200, analyzed.get_json())
        denoised = self.client.post(
            "/api/denoise",
            json={
                "ref_id": snapshot["image"]["id"],
                "noisy_id": snapshot["noisy"]["id"],
                "method": "median",
                "ksize": 5,
            },
        )
        self.assertEqual(denoised.status_code, 200, denoised.get_json())

    def test_provenance_mismatch_rejected(self) -> None:
        noisy = self._noise()
        response = self.client.post(
            "/api/denoise",
            json={
                "ref_id": "ds_baboon",
                "noisy_id": noisy["noisy"]["id"],
                "method": "mean",
                "ksize": 5,
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("不匹配", response.get_json()["error"])

    def test_history_schema_salvages_valid_entries(self) -> None:
        config.HISTORY_FILE.write_text(
            json.dumps([1, "bad", {"id": "keep", "method": "mean"}]),
            encoding="utf-8",
        )
        items = self.client.get("/api/history").get_json()["items"]
        self.assertEqual([item["id"] for item in items], ["keep"])
        self.assertEqual(len(list(config.RUNTIME_DIR.glob("history.corrupt-*.json"))), 1)
        stored = json.loads(config.HISTORY_FILE.read_text(encoding="utf-8"))
        self.assertEqual([item["id"] for item in stored], ["keep"])

        create_app()
        self.assertEqual(self.client.get("/api/history").status_code, 200)

    def test_denoise_history_uses_server_noise_metadata(self) -> None:
        noisy = self._noise(sigma=10, seed=7)
        response = self.client.post(
            "/api/denoise",
            json={
                "ref_id": "ds_lena",
                "noisy_id": noisy["noisy"]["id"],
                "method": "median",
                "ksize": 3,
                "noise": {"type": "gaussian", "sigma": 60, "seed": 999},
            },
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 200, data)
        item = self.client.get("/api/history").get_json()["items"][0]
        self.assertEqual(item["noise"]["sigma"], 10)
        self.assertEqual(item["noise"]["seed"], 7)

        provenance = storage.store.load_provenance(data["result"]["id"])
        self.assertIsNotNone(provenance)
        self.assertEqual(provenance["kind"], "denoise")
        self.assertEqual(provenance["ref_id"], "ds_lena")
        self.assertEqual(provenance["noisy_id"], noisy["noisy"]["id"])
        self.assertEqual(provenance["metrics"]["psnr"], data["metrics"]["psnr"])

    def test_save_rejects_forged_results(self) -> None:
        noisy = self._noise()
        upload_id = storage.store.save_array(np.zeros((8, 8, 3), np.uint8), kind="upload")
        for result_id in (noisy["noisy"]["id"], upload_id):
            response = self.client.post("/api/save", json={"result_id": result_id})
            self.assertEqual(response.status_code, 400, response.get_json())
            self.assertIn("结果", response.get_json()["error"])
        self.assertEqual(list(config.EXPORT_DIR.iterdir()), [])

    def test_save_uses_server_metadata(self) -> None:
        noisy = self._noise()
        denoised = self.client.post(
            "/api/denoise",
            json={
                "ref_id": "ds_lena",
                "noisy_id": noisy["noisy"]["id"],
                "method": "bilateral",
                "ksize": 5,
                "sigma_s": 2.0,
                "sigma_r": 63,
            },
        ).get_json()
        response = self.client.post(
            "/api/save",
            json={
                "result_id": denoised["result"]["id"],
                "method": "mean",
                "method_label": "均值滤波",
                "params": {"ksize": 31},
                "metrics": {"psnr": 99.99, "ssim": 1.0, "mse": 0.0, "time_ms": 0.0},
                "noise": {"type": "gaussian", "sigma": 60, "seed": 999},
                "note": "report",
            },
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 200, data)
        self.assertTrue(data["name"].startswith("A02_bilateral_"))

        stem = Path(data["name"]).stem
        meta = json.loads((config.EXPORT_DIR / f"{stem}.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["method"], "bilateral")
        self.assertEqual(meta["params"]["ksize"], denoised["params"]["ksize"])
        self.assertEqual(meta["metrics"]["psnr"], denoised["metrics"]["psnr"])
        self.assertEqual(meta["noise"]["sigma"], 25)
        self.assertEqual(meta["note"], "report")

    def test_demo_result_can_still_be_saved(self) -> None:
        snapshot = self.client.get("/api/demo").get_json()["snapshot"]
        response = self.client.post(
            "/api/save",
            json={
                "result_id": snapshot["result"]["id"],
                "method": "mean",
                "metrics": {"psnr": 0.0, "ssim": 0.0},
            },
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 200, data)
        meta = json.loads(
            (config.EXPORT_DIR / f"{Path(data['name']).stem}.json").read_text(encoding="utf-8")
        )
        self.assertEqual(meta["method"], snapshot["filter"]["method"])
        self.assertEqual(meta["metrics"]["psnr"], snapshot["metrics"]["psnr"])

    def test_float_and_twelve_bit_uploads_are_scaled(self) -> None:
        unit = np.linspace(0.0, 1.0, 80 * 80, dtype=np.float32).reshape(80, 80)
        image = self._upload_image(Image.fromarray(unit), "float.tif", "TIFF")
        stored = storage.store.load(image["id"])
        self.assertGreater(float(stored.mean()), 80)
        self.assertLess(float(stored.mean()), 180)
        self.assertEqual(int(stored.max()), 255)

        twelve = np.linspace(0, 4095, 80 * 80, dtype=np.uint16).reshape(80, 80)
        image = self._upload_image(Image.fromarray(twelve), "twelve.png")
        stored = storage.store.load(image["id"])
        self.assertGreater(float(stored.mean()), 80)
        self.assertLess(float(stored.mean()), 180)
        self.assertEqual(int(stored.max()), 255)

    def test_upload_rejects_too_many_pixels(self) -> None:
        original = config.MAX_UPLOAD_PIXELS
        config.MAX_UPLOAD_PIXELS = 100
        try:
            buffer = io.BytesIO()
            Image.new("RGB", (20, 20), (120, 120, 120)).save(buffer, format="PNG")
            buffer.seek(0)
            response = self.client.post(
                "/api/upload",
                data={"file": (buffer, "big.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(response.status_code, 400, response.get_json())
            self.assertIn("像素", response.get_json()["error"])
        finally:
            config.MAX_UPLOAD_PIXELS = original

    def test_delete_upload_removes_file_and_history(self) -> None:
        image = self._upload_image(Image.new("RGB", (32, 32), (90, 120, 150)), "local.png")
        noisy = self._noise(ref_id=image["id"])
        response = self.client.post(
            "/api/denoise",
            json={"ref_id": image["id"], "noisy_id": noisy["noisy"]["id"], "method": "median", "ksize": 5},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertTrue(image.get("uploaded"))
        self.assertTrue((config.UPLOAD_DIR / f"{image['id']}.png").exists())

        response = self.client.delete(f"/api/upload/{image['id']}")
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertGreaterEqual(response.get_json()["removed_history"], 1)
        self.assertFalse((config.UPLOAD_DIR / f"{image['id']}.png").exists())
        history = self.client.get("/api/history").get_json()["items"]
        self.assertFalse([item for item in history if item["ref_id"] == image["id"]])

        response = self.client.delete("/api/upload/ds_lena")
        self.assertEqual(response.status_code, 400)
        self.assertTrue((storage.store.path("ds_lena")).exists())

    def test_method_not_allowed_returns_json(self) -> None:
        response = self.client.get("/api/noise")
        self.assertEqual(response.status_code, 405)
        self.assertTrue(response.is_json)
        self.assertFalse(response.get_json()["ok"])
        self.assertIn("方法", response.get_json()["error"])

    def test_sixteen_bit_upload_is_scaled(self) -> None:
        rng = np.random.default_rng(1)
        arr = rng.integers(0, 65536, size=(80, 80), dtype=np.uint16)
        buffer = io.BytesIO()
        Image.fromarray(arr).save(buffer, format="PNG")
        buffer.seek(0)
        response = self.client.post(
            "/api/upload",
            data={"file": (buffer, "gray16.png")},
            content_type="multipart/form-data",
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 200, data)
        stored = storage.store.load(data["image"]["id"])
        self.assertGreater(float(stored.mean()), 100)
        self.assertLess(float(stored.mean()), 155)


class StorageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self._orig = {
            name: getattr(config, name)
            for name in ("RUNTIME_DIR", "UPLOAD_DIR", "RESULT_DIR", "EXPORT_DIR", "HISTORY_FILE")
        }
        config.RUNTIME_DIR = root
        config.UPLOAD_DIR = root / "uploads"
        config.RESULT_DIR = root / "results"
        config.EXPORT_DIR = root / "exports"
        config.HISTORY_FILE = root / "history.json"
        config.ensure_dirs()

    def tearDown(self) -> None:
        for name, value in self._orig.items():
            setattr(config, name, value)
        self.tmp.cleanup()

    def test_concurrent_history_writes_stay_valid(self) -> None:
        def add(index: int) -> None:
            storage.store.add_history({"note": str(index), "result_id": "out_missing"})

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(add, range(12)))

        data = json.loads(config.HISTORY_FILE.read_text(encoding="utf-8"))
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 12)
        self.assertEqual(len({item["id"] for item in data}), 12)

    def test_corrupt_history_is_quarantined(self) -> None:
        config.HISTORY_FILE.write_text("{broken", encoding="utf-8")
        self.assertEqual(storage.store.list_history(), [])
        quarantined = list(config.RUNTIME_DIR.glob("history.corrupt-*.json"))
        self.assertEqual(len(quarantined), 1)
        self.assertFalse(config.HISTORY_FILE.exists())

    def test_invalid_history_schema_is_sanitized(self) -> None:
        config.HISTORY_FILE.write_text(
            json.dumps([1, "bad", {"id": "keep", "method": "mean"}]),
            encoding="utf-8",
        )
        items = storage.store.list_history()
        self.assertEqual([item["id"] for item in items], ["keep"])
        self.assertEqual(len(list(config.RUNTIME_DIR.glob("history.corrupt-*.json"))), 1)
        stored = json.loads(config.HISTORY_FILE.read_text(encoding="utf-8"))
        self.assertEqual([item["id"] for item in stored], ["keep"])
        self.assertIsInstance(storage.store.cleanup_runtime(0.0), dict)

    def test_non_list_history_is_quarantined(self) -> None:
        config.HISTORY_FILE.write_text('{"id": "x"}', encoding="utf-8")
        self.assertEqual(storage.store.list_history(), [])
        self.assertEqual(len(list(config.RUNTIME_DIR.glob("history.corrupt-*.json"))), 1)
        self.assertFalse(config.HISTORY_FILE.exists())

    def test_export_method_is_sanitized(self) -> None:
        image_id = storage.store.save_array(np.zeros((8, 8, 3), dtype=np.uint8))
        result = storage.store.export_result({"result_id": image_id, "method": "../../evil"})
        self.assertTrue(result["name"].startswith("A02_result_"))
        self.assertNotIn("/", result["name"])
        self.assertNotIn("\\", result["name"])
        self.assertTrue((config.EXPORT_DIR / result["name"]).exists())


class DemoCacheSchemaTest(unittest.TestCase):
    def test_incomplete_cache_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            original = config.DEMO_DIR
            config.DEMO_DIR = Path(tmp)
            try:
                for name in ("ref.png", "noisy.png", "result.png", "compare_0.png"):
                    (config.DEMO_DIR / name).write_bytes(b"placeholder")
                complete = {
                    "version": config.APP_VERSION,
                    "image": {"id": "ds_lena", "url": "/media/ds_lena"},
                    "ref": {"id": "demo_ref", "url": "/static/demo/ref.png"},
                    "noisy": {"id": "demo_noisy", "url": "/static/demo/noisy.png"},
                    "result": {"id": "demo_result", "url": "/static/demo/result.png"},
                    "noise": {"type": "gaussian", "sigma": 25.0},
                    "filter": {"method": "bilateral", "ksize": 5},
                    "metrics": {"psnr": 30.0, "ssim": 0.9},
                    "noisy_metrics": {"psnr": 20.0, "ssim": 0.5},
                    "compare": [
                        {
                            "method": "bilateral",
                            "label": "双边滤波",
                            "params": {"ksize": 5},
                            "url": "/static/demo/compare_0.png",
                            "metrics": {"psnr": 30.0, "ssim": 0.9},
                        }
                    ],
                    "best_method": "bilateral",
                    "analysis": {"noise_type": "gaussian"},
                    "dataset": [],
                }
                self.assertTrue(demo._cache_ready(complete))
                for key in ("image", "noise", "filter", "metrics", "analysis", "compare", "dataset"):
                    broken = dict(complete)
                    broken.pop(key)
                    self.assertFalse(demo._cache_ready(broken), key)

                broken = json.loads(json.dumps(complete))
                broken["filter"]["ksize"] = 4
                self.assertFalse(demo._cache_ready(broken))

                broken = json.loads(json.dumps(complete))
                broken["result"]["id"] = ""
                self.assertFalse(demo._cache_ready(broken))
            finally:
                config.DEMO_DIR = original


class AdaptiveAndExperimentTest(unittest.TestCase):
    def test_sigma_r_matching(self) -> None:
        self.assertEqual(adaptive.bilateral_sigma_r(1), 20)
        self.assertEqual(adaptive.bilateral_sigma_r(25), 63)
        self.assertEqual(adaptive.bilateral_sigma_r(80), 100)

    def test_high_gaussian_uses_bilateral_not_degenerate_gaussian(self) -> None:
        rng = np.random.default_rng(2)
        img = rng.integers(40, 210, size=(96, 96, 3), dtype=np.uint8)
        noisy, _ = noise.add_gaussian(img, 40, seed=3)
        result = adaptive.analyze(noisy)
        self.assertEqual(result["noise_type"], "gaussian")
        self.assertEqual(result["recommendation"]["method"], "bilateral")
        self.assertEqual(result["recommendation"]["ksize"], 5)
        self.assertGreaterEqual(result["recommendation"]["sigma_r"], 20)
        self.assertLessEqual(result["recommendation"]["sigma_r"], 100)

    def test_window_normalization(self) -> None:
        self.assertEqual(experiments._normalize_windows([7, 3, 5, 5]), [3, 5, 7])
        with self.assertRaises(ValueError):
            experiments._normalize_windows([4])
        with self.assertRaises(ValueError):
            experiments._normalize_windows([4.5])
        with self.assertRaises(ValueError):
            experiments._normalize_windows([33])

    def test_single_window_conclusion_has_no_growth_claim(self) -> None:
        summary = [
            {"noise_type": "gaussian", "level": 25.0, "method": "mean", "method_label": "均值", "ksize": 5, "psnr": 30.0, "ssim": 0.80, "time_ms": 1.0},
            {"noise_type": "saltpepper", "level": 0.05, "method": "mean", "method_label": "均值", "ksize": 5, "psnr": 25.0, "ssim": 0.70, "time_ms": 1.0},
        ]
        methods = [{"method": "mean", "label": "均值"}]
        text = "\n".join(experiments._build_window_conclusions(summary, [5], methods, "Lena"))
        self.assertNotIn("增大", text)
        self.assertNotIn("由 5×5", text)

    def test_unsorted_windows_use_smallest_as_baseline(self) -> None:
        summary = []
        for noise_type, level, values in (
            ("gaussian", 25.0, [28.0, 32.0, 30.0]),
            ("saltpepper", 0.05, [22.0, 26.0, 24.0]),
        ):
            for window, psnr in zip((3, 5, 7), values):
                summary.append(
                    {
                        "noise_type": noise_type,
                        "level": level,
                        "method": "mean",
                        "method_label": "均值",
                        "ksize": window,
                        "psnr": psnr,
                        "ssim": 0.80,
                        "time_ms": float(window),
                    }
                )
        methods = [{"method": "mean", "label": "均值"}]
        text = "\n".join(experiments._build_window_conclusions(summary, [7, 3, 5], methods, "Lena"))
        self.assertIn("比 3×3 提升", text)
        self.assertIn("由 3×3 增大到 7×7", text)
        self.assertNotIn("7×7 增大到", text)

    def test_conclusions_are_data_driven(self) -> None:
        summary = [
            {"noise_type": "gaussian", "level": 10, "method": "mean", "method_label": "均值 5×5", "sigma_r": "", "psnr": 27.0, "ssim": 0.80},
            {"noise_type": "gaussian", "level": 10, "method": "bilateral", "method_label": "双边 5×5（自适应σr）", "sigma_r": 25.0, "psnr": 32.0, "ssim": 0.90},
            {"noise_type": "saltpepper", "level": 0.05, "method": "median", "method_label": "中值 5×5", "sigma_r": "", "psnr": 30.0, "ssim": 0.85},
            {"noise_type": "saltpepper", "level": 0.05, "method": "mean", "method_label": "均值 5×5", "sigma_r": "", "psnr": 22.0, "ssim": 0.60},
        ]
        methods = [
            {"method": "mean", "label": "均值 5×5"},
            {"method": "bilateral", "label": "双边 5×5（自适应σr）", "adaptive_sigma_r": True},
            {"method": "median", "label": "中值 5×5"},
        ]
        text = "\n".join(experiments._build_conclusions(summary, methods, {"a": "Lena"}))
        self.assertIn("高斯噪声（10）下，双边 5×5", text)
        self.assertIn("椒盐噪声（0.05）下，中值 5×5", text)
        self.assertIn("σr≈2.5σ", text)
        self.assertIn("本次实际取值 25", text)
        self.assertNotIn("通常保留更多边缘细节", text)


if __name__ == "__main__":
    unittest.main()
