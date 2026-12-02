"""算法正确性与鲁棒性测试。

运行：python -m unittest tests.test_algorithms -v
滤波结果与 OpenCV 仅用于数值对照，系统运行时不调用 OpenCV。
"""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from a02 import adaptive, filters, metrics, noise, storage


def sample_image(seed: int = 0, size: int = 96) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    base = 90 + 60 * np.sin(xx / 9.0) + 40 * np.cos(yy / 13.0)
    arr = np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)
    return np.dstack([arr, np.roll(arr, 7, axis=1), np.roll(arr, 11, axis=0)])


class ImageConversionTest(unittest.TestCase):
    def test_unit_float_is_scaled(self) -> None:
        arr = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
        out = np.array(storage._to_rgb8(Image.fromarray(arr)))
        self.assertGreater(float(out.mean()), 80)
        self.assertLess(float(out.mean()), 180)
        self.assertEqual(int(out.max()), 255)

    def test_twelve_bit_is_scaled(self) -> None:
        arr = np.linspace(0, 4095, 64 * 64, dtype=np.uint16).reshape(64, 64)
        out = np.array(storage._to_rgb8(Image.fromarray(arr)))
        self.assertGreater(float(out.mean()), 80)
        self.assertLess(float(out.mean()), 180)
        self.assertEqual(int(out.max()), 255)

    def test_sixteen_bit_full_range_is_scaled(self) -> None:
        arr = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
        out = np.array(storage._to_rgb8(Image.fromarray(arr)))
        self.assertGreater(float(out.mean()), 80)
        self.assertLess(float(out.mean()), 180)
        self.assertEqual(int(out.max()), 255)


class FilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gray = sample_image(1)[..., 0]
        self.color = sample_image(2)

    def test_mean_matches_cv2_interior(self) -> None:
        out = filters.mean_filter(self.gray, 5, "reflect")
        self.assertEqual(out.shape, self.gray.shape)
        self.assertEqual(out.dtype, np.uint8)
        if cv2 is not None:
            ref = cv2.blur(self.gray, (5, 5))
            inner = slice(3, -3)
            self.assertLessEqual(np.abs(out[inner, inner].astype(int) - ref[inner, inner].astype(int)).max(), 1)

    def test_gaussian_matches_cv2_interior(self) -> None:
        out = filters.gaussian_filter(self.gray, 5, 1.5, "reflect")
        if cv2 is not None:
            ref = cv2.GaussianBlur(self.gray, (5, 5), 1.5)
            inner = slice(4, -4)
            self.assertLessEqual(np.abs(out[inner, inner].astype(int) - ref[inner, inner].astype(int)).max(), 2)

    def test_median_matches_cv2_interior(self) -> None:
        out = filters.median_filter(self.gray, 5, "reflect")
        if cv2 is not None:
            ref = cv2.medianBlur(self.gray, 5)
            inner = slice(3, -3)
            self.assertTrue(np.array_equal(out[inner, inner], ref[inner, inner]))

    def test_all_boundaries_and_color(self) -> None:
        for boundary in ("zero", "edge", "reflect"):
            for method in ("mean", "gaussian", "median", "bilateral"):
                out = filters.apply_filter(
                    self.color, method, ksize=3, boundary=boundary, sigma=1.2, sigma_s=1.5, sigma_r=20
                )
                self.assertEqual(out.shape, self.color.shape, (method, boundary))
                self.assertEqual(out.dtype, np.uint8)

    def test_bilateral_preserves_edges_better_than_mean(self) -> None:
        step = np.zeros((64, 64), dtype=np.uint8)
        step[:, 32:] = 255
        mean_out = filters.mean_filter(step, 5, "edge").astype(float)
        bilateral_out = filters.bilateral_filter(step, 5, 2.0, 20.0, "edge").astype(float)
        mean_edge = np.abs(np.diff(mean_out[32, :])).max()
        bilateral_edge = np.abs(np.diff(bilateral_out[32, :])).max()
        self.assertGreater(bilateral_edge, mean_edge)

    def test_invalid_params(self) -> None:
        with self.assertRaises(ValueError):
            filters.mean_filter(self.gray, 4)
        with self.assertRaises(ValueError):
            filters.gaussian_filter(self.gray, 5, 0)
        with self.assertRaises(ValueError):
            filters.mean_filter(self.gray, 5, "wrap")
        with self.assertRaises(ValueError):
            filters.apply_filter(self.gray, "unknown")

    def test_tiny_image(self) -> None:
        tiny = np.full((2, 2), 128, dtype=np.uint8)
        for method in ("mean", "gaussian", "median", "bilateral"):
            out = filters.apply_filter(tiny, method, ksize=3)
            self.assertEqual(out.shape, (2, 2))


class MetricsTest(unittest.TestCase):
    def test_identical_images(self) -> None:
        img = sample_image(3)
        self.assertEqual(metrics.psnr(img, img), 99.99)
        self.assertAlmostEqual(metrics.ssim(img, img), 1.0, places=6)
        self.assertEqual(metrics.mse(img, img), 0.0)

    def test_noise_lowers_metrics(self) -> None:
        img = sample_image(4)
        noisy, _ = noise.add_gaussian(img, 20, seed=1)
        self.assertLess(metrics.psnr(img, noisy), 40)
        self.assertLess(metrics.ssim(img, noisy), 0.95)
        self.assertGreater(metrics.psnr(img, noisy), 20)

    def test_shape_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            metrics.psnr(np.zeros((10, 10), np.uint8), np.zeros((10, 9), np.uint8))


class NoiseTest(unittest.TestCase):
    def test_gaussian_deterministic(self) -> None:
        img = sample_image(5)
        a, _ = noise.add_gaussian(img, 15, seed=7)
        b, _ = noise.add_gaussian(img, 15, seed=7)
        c, _ = noise.add_gaussian(img, 15, seed=8)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_salt_pepper_ratio(self) -> None:
        img = sample_image(6, size=200)
        noisy, info = noise.add_salt_pepper(img, 0.08, seed=3)
        affected = np.any(noisy != img, axis=2)
        self.assertAlmostEqual(float(affected.mean()), 0.08, delta=0.01)
        self.assertAlmostEqual(info["actual_density"], 0.08, delta=0.01)

    def test_invalid(self) -> None:
        img = sample_image(7)
        with self.assertRaises(ValueError):
            noise.add_gaussian(img, 0)
        with self.assertRaises(ValueError):
            noise.add_salt_pepper(img, 1.2)
        with self.assertRaises(ValueError):
            noise.add_gaussian(np.zeros((0, 0), np.uint8), 5)


class StorageSecurityTest(unittest.TestCase):
    def test_reject_path_traversal(self) -> None:
        for image_id in (
            r"up_..\..\..\dataset\lena",
            "../../dataset/lena",
            "up_../../dataset/lena",
            "ds_lena/../../app",
        ):
            with self.assertRaises(ValueError):
                storage.store.path(image_id)
            self.assertIsNone(storage.store.load_provenance(image_id))

    def test_accept_known_ids(self) -> None:
        path = storage.store.path("ds_lena")
        self.assertTrue(path.exists())


class AdaptiveTest(unittest.TestCase):
    def test_detect_gaussian(self) -> None:
        img = sample_image(8, size=128)
        noisy, _ = noise.add_gaussian(img, 25, seed=11)
        result = adaptive.analyze(noisy)
        self.assertEqual(result["noise_type"], "gaussian")
        self.assertGreater(result["sigma_est"], 10)
        self.assertLess(result["sigma_est"], 45)
        self.assertIn(result["recommendation"]["method"], ("gaussian", "bilateral"))
        self.assertTrue(result["reasons"])

    def test_detect_salt_pepper(self) -> None:
        img = sample_image(9, size=128)
        noisy, _ = noise.add_salt_pepper(img, 0.05, seed=12)
        result = adaptive.analyze(noisy)
        self.assertEqual(result["noise_type"], "saltpepper")
        self.assertEqual(result["recommendation"]["method"], "median")
        self.assertIn(result["recommendation"]["ksize"], (3, 5, 7, 9))

    def test_detect_low_density_salt_pepper(self) -> None:
        img = sample_image(9, size=160)
        noisy, _ = noise.add_salt_pepper(img, 0.005, seed=13)
        result = adaptive.analyze(noisy)
        self.assertEqual(result["noise_type"], "saltpepper")
        self.assertEqual(result["recommendation"]["method"], "median")
        self.assertIn(result["recommendation"]["ksize"], (3, 5, 7, 9))

    def test_extreme_gaussian_is_not_salt_pepper(self) -> None:
        img = sample_image(10, size=128)
        noisy, _ = noise.add_gaussian(img, 120, seed=14)
        result = adaptive.analyze(noisy)
        self.assertEqual(result["noise_type"], "gaussian")
        self.assertEqual(result["recommendation"]["method"], "bilateral")

    def test_high_saturation_image_salt_pepper(self) -> None:
        canvas = np.full((160, 160, 3), 255, dtype=np.uint8)
        canvas[40:90, 30:70] = 0
        canvas[100:150, 90:140] = 0
        noisy, _ = noise.add_salt_pepper(canvas, 0.05, seed=21)
        result = adaptive.analyze(noisy)
        self.assertEqual(result["noise_type"], "saltpepper")
        self.assertEqual(result["recommendation"]["method"], "median")
        self.assertNotEqual(adaptive.analyze(canvas)["noise_type"], "saltpepper")
        gauss, _ = noise.add_gaussian(canvas, 25, seed=21)
        self.assertEqual(adaptive.analyze(gauss)["noise_type"], "gaussian")

    def test_textured_clean_image_gets_caveat(self) -> None:
        yy, xx = np.mgrid[0:128, 0:128]
        stripe = (127.5 + 100 * np.sin(xx * np.pi / 2)).astype(np.uint8)
        textured = np.dstack([stripe, stripe, stripe])
        result = adaptive.analyze(textured)
        self.assertNotEqual(result["noise_type"], "saltpepper")
        self.assertTrue(any("纹理" in reason for reason in result["reasons"]))


if __name__ == "__main__":
    unittest.main()
