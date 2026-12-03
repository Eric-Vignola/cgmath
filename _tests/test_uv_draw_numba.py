"""UVData's draws need neither cv2 nor scikit-image with the cv2 renderer:
OpenCV's drawing is ported to numba (geometry/utils/_numba/_rasterize.py),
pixel for pixel.

* The raster functions against cv2 itself, on random shapes in the sprites the
  draws make: raster_polygon (cv2.fillPoly), raster_polyline (cv2.polylines,
  LINE_AA and LINE_8), raster_line (cv2.line, LINE_8 and LINE_AA, thickness 1
  to 15) and raster_circle (cv2.circle filled, LINE_8 and LINE_AA), over
  blank and noisy sprites.
* Every draw against the same draw made with cv2, as the draws were before:
  the per-item loop with each raster function swapped back for the cv2 call it
  stands in for. Antialiasing on and off, thick edges, dots of each radius,
  with masks, colours and selections.
* buffer_from_file reads with PIL and gives the buffers cv2.imread gave.
* A fresh interpreter with cv2 and skimage hidden draws the same pictures.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from cgmath._tests.test_uv_draw_batched import BACKGROUND, _colors, _layout, _masks, _selections
from cgmath.geometry import mesh as mesh_module
from cgmath.geometry.mesh import cv2, Image, UVData
from cgmath.geometry.utils import raster_circle, raster_line, raster_polygon, raster_polyline


# --------------------------- the draws with cv2 ------------------------------ #


def _cv2_polygon(sprite, contours):
    cv2.fillPoly(sprite, contours, 255)


def _cv2_polyline(sprite, contour, antialias=True):
    cv2.polylines(sprite, [contour], True, 255, 1, cv2.LINE_AA if antialias else cv2.LINE_8)


def _cv2_line(sprite, start, end, thickness=1, antialias=False):
    cv2.line(sprite, tuple(start), tuple(end), 255, thickness, lineType=cv2.LINE_AA if antialias else cv2.LINE_8)


def _cv2_circle(sprite, center, radius, antialias=False):
    cv2.circle(sprite, center, radius, 255, -1, cv2.LINE_AA if antialias else cv2.LINE_8)


def _no_batching(*args, **kwargs):
    return None


def _triangle() -> UVData:
    """a UVData of one triangle, to read pictures into"""
    return UVData(points=np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]), counts=np.array([3], dtype=np.int32), indices=np.arange(3, dtype=np.int32))


def _draw(uv, method, with_cv2, antialias, **kwargs):
    """draws on a copy of uv over BACKGROUND, as the draws do now or, with_cv2,
    as they did: the per-item loop drawing each shape with cv2. Returns the
    picture, the pixel counters and the result"""
    uv           = uv.copy()
    uv.antialias = antialias
    uv.clear_buffer(BACKGROUND)
    if with_cv2:
        with mock.patch.object(UVData, "_batch_arguments", _no_batching), mock.patch.multiple(
            mesh_module,
            raster_polygon  = _cv2_polygon,
            raster_polyline = _cv2_polyline,
            raster_line     = _cv2_line,
            raster_circle   = _cv2_circle,
        ):
            result = getattr(uv, method)(**kwargs)
    else:
        result = getattr(uv, method)(**kwargs)
    return uv.buffer.copy(), uv.pixel_counts.copy(), uv.pixel_overlaps.copy(), uv.pixel_ratios.copy(), result


def _same(test, before, now):
    test.assertTrue(np.array_equal(before[0], now[0]), f"{int(np.count_nonzero(np.any(before[0] != now[0], axis=2)))} pixels differ")
    test.assertEqual(before[1].tolist(), now[1].tolist(), "pixel counts differ")
    test.assertEqual(before[2].tolist(), now[2].tolist(), "pixel overlaps differ")
    test.assertEqual(before[3].tolist(), now[3].tolist(), "pixel ratios differ")
    if before[4] is None:
        test.assertIsNone(now[4])
    else:
        test.assertEqual(np.asarray(before[4]).tolist(), np.asarray(now[4]).tolist())


# ------------------------------- random shapes ------------------------------- #


def _sprite(rng, height, width):
    """blank, or noise: the antialiased draws blend into what is there"""
    if rng.random() < 0.5:
        return np.zeros((height, width), np.uint8)
    return rng.integers(0, 256, (height, width), dtype=np.uint8)


def _points(rng, n, width, height):
    return np.stack([rng.integers(0, width, n), rng.integers(0, height, n)], axis=1).astype(np.int64)


# ----------------------------------- tests ----------------------------------- #


@unittest.skipIf(cv2 is None, "needs cv2")
class TestRasterMatchesCv2(unittest.TestCase):
    """each raster function against the cv2 call it stands in for"""

    def assertSprites(self, expected, got, what):
        if not np.array_equal(expected, got):
            self.fail(f"{int(np.count_nonzero(expected != got))} pixels differ from cv2 on {what}")

    def test_polygon(self):
        rng = np.random.default_rng(21)
        for _ in range(1500):
            width, height = int(rng.integers(1, 80)), int(rng.integers(1, 80))
            contours = [_points(rng, int(rng.integers(1, 12)), width, height) for _ in range(int(rng.integers(1, 4)))]
            expected = _sprite(rng, height, width)
            got      = expected.copy()
            cv2.fillPoly(expected, [c.astype(np.int32) for c in contours], 255)
            raster_polygon(got, contours)
            self.assertSprites(expected, got, [c.tolist() for c in contours])

    def test_polyline(self):
        rng = np.random.default_rng(22)
        for antialias in (True, False):
            for _ in range(2000):
                width, height = int(rng.integers(1, 80)), int(rng.integers(1, 80))
                contour  = _points(rng, int(rng.integers(1, 10)), width, height)
                expected = _sprite(rng, height, width)
                got      = expected.copy()
                cv2.polylines(expected, [contour.astype(np.int32)], True, 255, 1, cv2.LINE_AA if antialias else cv2.LINE_8)
                raster_polyline(got, contour, antialias)
                self.assertSprites(expected, got, (antialias, contour.tolist()))

    def test_line(self):
        """thickness 1 to 15, the ends in the sprite: anywhere in it, or as
        the draws make it, the line's box grown by thickness - 1"""
        rng = np.random.default_rng(23)
        for antialias in (False, True):
            for _ in range(3000):
                thickness = int(rng.choice([1, 1, 2, 3, int(rng.integers(1, 16))]))
                if rng.random() < 0.5:
                    width, height = int(rng.integers(1, 90)), int(rng.integers(1, 90))
                    ends = _points(rng, 2, width, height)
                else:
                    ends = rng.integers(0, int(rng.choice([3, 20, 120])), (2, 2))
                    ends = ends - ends.min(0) + (thickness - 1)
                    width, height = (ends.max(0) + thickness).tolist()
                if rng.random() < 0.1:
                    ends[1] = ends[0]
                expected = _sprite(rng, height, width)
                got      = expected.copy()
                cv2.line(expected, tuple(ends[0].tolist()), tuple(ends[1].tolist()), 255, thickness, cv2.LINE_AA if antialias else cv2.LINE_8)
                raster_line(got, ends[0], ends[1], thickness, antialias)
                self.assertSprites(expected, got, (antialias, thickness, ends.tolist(), (width, height)))

    def test_circle(self):
        """radius 0 to 40, the centre in the sprite or out of it"""
        rng = np.random.default_rng(24)
        for antialias in (False, True):
            for _ in range(3000):
                width, height = int(rng.integers(1, 70)), int(rng.integers(1, 70))
                radius   = int(rng.choice([0, 1, 2, 3, int(rng.integers(0, 41))]))
                center   = (int(rng.integers(-15, width + 15)), int(rng.integers(-15, height + 15)))
                expected = _sprite(rng, height, width)
                got      = expected.copy()
                cv2.circle(expected, center, radius, 255, -1, cv2.LINE_AA if antialias else cv2.LINE_8)
                raster_circle(got, center, radius, antialias)
                self.assertSprites(expected, got, (antialias, center, radius, (width, height)))

    def test_the_dots_draw_points_makes(self):
        for antialias in (False, True):
            for radius in range(1, 30):
                with self.subTest(antialias=antialias, radius=radius):
                    expected = np.zeros((2 * radius - 1, 2 * radius - 1), np.uint8)
                    got      = expected.copy()
                    cv2.circle(expected, (radius - 1, radius - 1), radius - 1, 255, -1, cv2.LINE_AA if antialias else cv2.LINE_8)
                    raster_circle(got, (radius - 1, radius - 1), radius - 1, antialias)
                    self.assertSprites(expected, got, radius)


class TestRasterArguments(unittest.TestCase):
    """what cv2 refused, refused: TypeError or ValueError where cv2 raised its
    error, and points off the sprite, where the numba lines would write past it"""

    def test_refused(self):
        sprite = np.zeros((10, 10), np.uint8)
        for call, error in (
            (lambda: raster_line(sprite, (1, 1), (5, 5), True), TypeError),
            (lambda: raster_line(sprite, (1, 1), (5, 5), 2.0), TypeError),
            (lambda: raster_line(sprite, (1, 1), (5, 5), 0), ValueError),
            (lambda: raster_line(sprite, (1, 1), (5, 5), 32768), ValueError),
            (lambda: raster_line(sprite, (1, 1), (10, 5)), ValueError),
            (lambda: raster_line(sprite, (-1, 1), (5, 5)), ValueError),
            (lambda: raster_line(sprite, (1.0, 1.0), (5.0, 5.0)), TypeError),
            (lambda: raster_polygon(sprite, [np.zeros((0, 2), int)]), ValueError),
            (lambda: raster_polygon(sprite, [np.array([[1, 1], [8, 2], [4, 7]]), np.zeros((0, 2), int)]), ValueError),
            (lambda: raster_polygon(sprite, [np.array([[1, 1], [8, 2], [4, 10]])]), ValueError),
            (lambda: raster_polyline(sprite, np.array([[1, 1], [11, 2]]), False), ValueError),
            (lambda: raster_circle(sprite, (4, 4), -1), ValueError),
            (lambda: raster_circle(sprite, (4.0, 4), 2), TypeError),
            (lambda: raster_line(np.zeros((10, 10), np.float32), (1, 1), (5, 5)), ValueError),
            (lambda: raster_line(np.zeros((10, 10, 3), np.uint8), (1, 1), (5, 5)), ValueError),
        ):
            with self.assertRaises(error):
                call()
        self.assertEqual(int(sprite.sum()), 0)

    def test_accepted(self):
        """what cv2 took: numpy integers, an empty outline, a circle off the sprite"""
        sprite = np.zeros((10, 10), np.uint8)
        raster_line(sprite, np.array([1, 1], np.int32), np.array([8, 5], np.int64), np.int64(3), np.True_)
        raster_polyline(sprite, np.zeros((0, 2), int))
        raster_circle(sprite, (40, -40), 3, True)
        raster_polygon(sprite, [])
        self.assertGreater(int(sprite.sum()), 0)


@unittest.skipIf(cv2 is None, "needs cv2")
class TestDrawsMatchCv2(unittest.TestCase):
    """each draw as it was, with cv2 in the per-item loop, against the draw now"""

    def _check(self, method, count_of, antialias=(False, True), seeds=(7,), all_selections=False, **kwargs):
        checked = 0
        for seed in seeds:
            uv    = _layout(seed)
            count = count_of(uv)
            for aa in antialias:
                for mask_name, mask in _masks(uv):
                    for color_name, color in _colors(count):
                        for selection, options in _selections(count):
                            if not all_selections and selection != "all" and color_name != "one":
                                continue
                            with self.subTest(seed=seed, antialias=aa, mask=mask_name, color=color_name, selection=selection, **kwargs):
                                tolerance = 0.3 if mask_name == "array" else 0.0
                                args      = dict(mask=mask, color=color, tolerance=tolerance, **options, **kwargs)
                                before    = _draw(uv, method, True, aa, **args)
                                now       = _draw(uv, method, False, aa, **args)
                                _same(self, before, now)
                                checked += 1
        self.assertGreater(checked, 0)

    def test_draw_faces(self):
        self._check("draw_faces", lambda uv: uv.counts.size, seeds=(7, 8), all_selections=True)

    def test_draw_edges(self):
        for thickness in (1, 2, 3, 5):
            self._check("draw_edges", lambda uv: uv.e2v.shape[0], thickness=thickness)

    def test_draw_points(self):
        for radius in (1, 2, 3, 6):
            self._check("draw_points", lambda uv: uv.points.shape[0], radius=radius)

    def test_draw_mask(self):
        uv = _layout(9)
        for contour in (False, True):
            with self.subTest(contour=contour):
                pictures = []
                for with_cv2 in (True, False):
                    drawn = _draw(uv, "draw_mask", with_cv2, False, indices=np.arange(1, uv.counts.size, 4), contour=contour)
                    pictures.append(drawn[0])
                self.assertTrue(np.array_equal(*pictures))


@unittest.skipIf(Image is None, "needs PIL")
class TestBufferFromFile(unittest.TestCase):
    """the cv2 renderer reads images with PIL"""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        rng        = np.random.default_rng(3)
        cls.rgb    = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
        cls.rgb[5:15, 5:30] = (200, 30, 10)
        cls.alpha  = rng.integers(0, 256, (37, 53), dtype=np.uint8)
        cls.gray16 = rng.integers(0, 65536, (37, 53), dtype=np.uint16)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def _save(self, name, image, **options):
        path = os.path.join(self.folder.name, name)
        image.save(path, **options)
        return path

    @staticmethod
    def _read(path):
        uv = _triangle()
        uv.buffer_from_file(path)
        return uv.buffer

    def _files(self):
        """the formats PIL and cv2 read alike, the EXIF orientation applied"""
        rgb, alpha = Image.fromarray(self.rgb), Image.fromarray(self.alpha)
        exif       = Image.Exif()
        exif[0x0112] = 6
        palette    = rgb.quantize(64)
        files = [
            self._save("rgb.png", rgb),
            self._save("rgba.png", Image.merge("RGBA", (*rgb.split(), alpha))),
            self._save("gray.png", alpha),
            self._save("gray_alpha.png", Image.merge("LA", (alpha, alpha.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))),
            self._save("palette.png", palette),
            self._save("palette_transparency.png", palette, transparency=3),
            self._save("palette_4bit.png", rgb.quantize(16), bits=4),
            self._save("one_bit.png", alpha.point(lambda v: 255 if v > 128 else 0).convert("1")),
            self._save("gray16.png", Image.fromarray(self.gray16)),
            self._save("rotated.png", rgb, exif=exif.tobytes()),
            self._save("baseline.jpg", rgb, quality=90),
            self._save("progressive.jpg", rgb, quality=85, progressive=True),
            self._save("gray.jpg", alpha, quality=90),
            self._save("rotated.jpg", rgb, quality=90, exif=exif.tobytes()),
            self._save("rgb.bmp", rgb),
        ]
        if cv2 is not None:
            path = os.path.join(self.folder.name, "rgb16.png")
            cv2.imwrite(path, np.random.default_rng(4).integers(0, 65536, (37, 53, 3), dtype=np.uint16))
            files.append(path)
        return files

    @unittest.skipIf(cv2 is None, "needs cv2")
    def test_buffers_as_cv2_read_them(self):
        for path in self._files():
            with self.subTest(file=os.path.basename(path)):
                expected = cv2.cvtColor(cv2.flip(cv2.imread(path), 0), cv2.COLOR_RGB2BGR)
                buffer   = self._read(path)
                self.assertEqual(buffer.dtype, np.uint8)
                self.assertEqual(buffer.shape, expected.shape)
                self.assertTrue(np.array_equal(buffer, expected))
                self.assertTrue(buffer.flags.c_contiguous and buffer.flags.writeable)

    def test_rgba_png(self):
        """RGB, alpha dropped, upside down"""
        path   = self._save("rgba_alone.png", Image.merge("RGBA", (*Image.fromarray(self.rgb).split(), Image.fromarray(self.alpha))))
        buffer = self._read(path)
        self.assertTrue(np.array_equal(buffer, self.rgb[::-1]))
        self.assertTrue(buffer.flags.c_contiguous and buffer.flags.writeable)

    def test_gray16_png(self):
        """16-bit gray to its high byte, in the three channels, as cv2 read it"""
        buffer = self._read(self._save("gray16_alone.png", Image.fromarray(self.gray16)))
        high   = (self.gray16 >> 8).astype(np.uint8)[::-1]
        self.assertTrue(np.array_equal(buffer, np.repeat(high[:, :, None], 3, axis=2)))

    def test_one_row(self):
        """a picture one pixel high gives a buffer it can draw into"""
        buffer = self._read(self._save("row.png", Image.fromarray(self.rgb[:1])))
        self.assertTrue(np.array_equal(buffer, self.rgb[:1]))
        self.assertTrue(buffer.flags.writeable)

    @unittest.skipIf(cv2 is None, "needs cv2")
    def test_without_pil_cv2_reads(self):
        path     = self._save("rgb_cv2.png", Image.fromarray(self.rgb))
        expected = self._read(path)
        with mock.patch.object(mesh_module, "Image", None):
            buffer = self._read(path)
        self.assertTrue(np.array_equal(buffer, expected))

    def test_without_pil_or_cv2_raises(self):
        path = self._save("rgb_none.png", Image.fromarray(self.rgb))
        with mock.patch.object(mesh_module, "Image", None), mock.patch.object(mesh_module, "cv2", None):
            with self.assertRaises(RuntimeError):
                self._read(path)


# the draws a fresh interpreter makes with cv2 and skimage hidden
_CASES = [
    ("draw_faces", False, {}),
    ("draw_faces", True, {}),
    ("draw_edges", False, {}),
    ("draw_edges", True, {}),
    ("draw_edges", False, {"thickness": 3}),
    ("draw_edges", True, {"thickness": 4}),
    ("draw_points", False, {"radius": 4}),
    ("draw_points", True, {"radius": 5}),
]

_CHILD = r"""
import json, sys, warnings
sys.path[:] = json.loads(sys.argv[1])
sys.modules["cv2"]     = None  # import cv2 raises ImportError
sys.modules["skimage"] = None

# the deprecated renderer and RenderMethod (cgmath 4.1 removes them): any
# use of them on the way raises
warnings.filterwarnings("error", message=".*cgmath 4.1", category=DeprecationWarning)

import numpy as np
from cgmath.geometry import mesh
from cgmath.geometry.mesh import UVData
from cgmath._tests.test_uv_draw_batched import BACKGROUND, _layout
from cgmath._tests.test_uv_draw_numba import _triangle

assert mesh.cv2 is None and mesh.skimage is None, "cv2 or skimage imported"
cases, out, image = json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]

uv     = _layout(7)
result = {"renderer": np.array(_triangle()._render_method.value)}
for k, (method, antialias, options) in enumerate(cases):
    drawn = uv.copy()
    assert drawn._render_method is mesh._RenderMethod.CV2
    drawn.antialias = antialias
    drawn.clear_buffer(BACKGROUND)
    getattr(drawn, method)(color=None, **options)
    result[f"buffer{k}"] = drawn.buffer
    result[f"counts{k}"] = drawn.pixel_counts

drawn = _triangle()
drawn.buffer_from_file(image)
result["image"] = drawn.buffer
np.savez(out, **result)
"""


class TestWithoutCv2OrSkimage(unittest.TestCase):
    @unittest.skipIf(Image is None, "needs PIL (buffer_from_file)")
    def test_draws_without_them(self):
        """a fresh interpreter, where neither imports, draws with the cv2
        renderer by default, never touching the deprecated renderer or
        RenderMethod (their warning raises there), and gives the pictures
        cv2 gave (or, without cv2 here either, those drawn here)"""
        with tempfile.TemporaryDirectory() as folder:
            out   = os.path.join(folder, "drawn.npz")
            image = os.path.join(folder, "image.png")
            rgb   = np.random.default_rng(9).integers(0, 256, (20, 30, 4), dtype=np.uint8)
            Image.fromarray(rgb).save(image)

            child = subprocess.run(
                [sys.executable, "-c", _CHILD, json.dumps(sys.path), json.dumps(_CASES), out, image],
                capture_output = True,
                text           = True,
                timeout        = 900,
            )
            self.assertEqual(child.returncode, 0, child.stderr[-3000:])
            with np.load(out) as drawn:
                drawn = dict(drawn)

        self.assertEqual(str(drawn["renderer"]), "cv2")
        self.assertTrue(np.array_equal(drawn["image"], rgb[::-1, :, :3]))

        uv = _layout(7)
        for k, (method, antialias, options) in enumerate(_CASES):
            with self.subTest(method=method, antialias=antialias, **options):
                expected = _draw(uv, method, cv2 is not None, antialias, color=None, **options)
                self.assertTrue(np.array_equal(drawn[f"buffer{k}"], expected[0]))
                self.assertEqual(drawn[f"counts{k}"].tolist(), expected[1].tolist())
                self.assertGreater(int(expected[1].sum()), 0)


if __name__ == "__main__":
    unittest.main()
