"""UVData.draw_faces, draw_edges and draw_points against the compositing they
had before two speed-ups.

* A draw given no mask made a zeroed mask the size of the whole buffer for
  every face, edge or point it composited. It now skips the overlap test.
* The antialiased fill ran a parallel kernel for every face. It now runs on
  one thread.

The old compositing is copied below as it was (``geometry/utils/main.py`` and
``geometry/utils/_numba/_rasterize.py`` at cf38641) and patched into the mesh
module to draw the reference, through the per-item loops (the one-call draws
are turned off for it, see test_uv_draw_batched). Each draw must match it
byte for byte, picture
and pixel counts, overlaps and ratios alike, and return the same faces: with
antialiasing on and off, with and without a mask, in one colour, a colour per
face and the encoded index colours, on both renderers.
"""

import tracemalloc
import unittest
from unittest import mock

import numpy as np
from cgmath.geometry import mesh as mesh_module
from cgmath.geometry.mesh import cv2, skimage, UVData
from cgmath.geometry.utils import composite_sprite, composite_sprite_aa
from numba import njit, prange


# --------------------- the compositing before the change --------------------- #


@njit(fastmath=True, parallel=False, cache=True)
def _old_composite_sprite_kernel(sprite, buffer, mask, offset, color):
    count   = 0
    overlap = 0
    ratio   = 0.0

    for x in range(sprite.shape[1]):
        xx = offset[0] + x

        if xx >= 0 and xx < buffer.shape[1]:
            for y in range(sprite.shape[0]):
                yy = offset[1] + y

                if yy >= 0 and yy < buffer.shape[0]:
                    if sprite[y, x] > 0:
                        count += 1

                        # blend in the color
                        w = float(sprite[y, x]) / 255.0
                        c = 0.0

                        for i in range(3):
                            c                 = float(color[i]) - float(buffer[yy, xx, i])
                            c                 = np.round(c * w)
                            c                 = c + float(buffer[yy, xx, i])
                            buffer[yy, xx, i] = c

                        if np.sum(mask[yy, xx]) > 0:
                            overlap += 1

    if count > 0:
        ratio = overlap / count

    return count, overlap, ratio


@njit(fastmath=True, parallel=True, cache=True)
def _old_composite_sprite_aa_kernel(sprite, sprite_buffer):
    for y in prange(sprite.shape[0]):
        for x in range(sprite.shape[1]):
            if sprite[y, x] > 0:
                w = float(sprite[y, x]) / 255.0
                c = 255.0 - float(sprite_buffer[y, x])
                c = np.round(c * w)
                c = c + float(sprite_buffer[y, x])
                sprite_buffer[y, x] = c


def _old_composite_sprite(sprite, buffer, mask=None, offset=(0, 0), color=(255, 255, 255)):
    sprite = np.asarray(sprite, dtype=np.uint8)
    buffer = np.asarray(buffer, dtype=np.uint8)
    offset = np.asarray(offset, dtype=np.int32)
    color  = np.asarray(color,  dtype=np.uint8)

    if mask is None:
        mask = np.zeros(buffer.shape, dtype=np.uint8)
    else:
        mask = np.asarray(mask, dtype=np.uint8)

    return _old_composite_sprite_kernel(sprite, buffer, mask, offset, color)


def _old_composite_sprite_aa(sprite, buffer):
    sprite = np.asarray(sprite, dtype=np.uint8)
    buffer = np.asarray(buffer, dtype=np.uint8)

    _old_composite_sprite_aa_kernel(sprite, buffer)


# ---------------------------------- layout ----------------------------------- #

RESOLUTION = (61, 47)
BACKGROUND = (30, 60, 90)
RENDERERS  = [name for name, module in (("cv2", cv2), ("skimage", skimage)) if module is not None]


def _layout() -> UVData:
    """a small layout with what a draw meets: a jittered grid of quads whose
    neighbours overlap, a triangle over them, a hexagon, an n-gon with a hole,
    faces across each edge of the buffer, one wholly outside it, a sliver and
    a face inside one pixel"""
    rng    = np.random.default_rng(11)
    gx, gy = np.meshgrid(np.linspace(0.04, 0.52, 5), np.linspace(0.05, 0.50, 4))
    grid   = np.stack([gx.ravel(), gy.ravel()], axis=1) + rng.uniform(-0.05, 0.05, (20, 2))
    points = list(grid)
    faces  = [[j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i] for j in range(3) for i in range(4)]

    def add(*corners):
        start = len(points)
        points.extend(np.asarray(corners, dtype=np.float64))
        faces.append(list(range(start, start + len(corners))))
        return faces[-1]

    add((0.30, 0.20), (0.95, 0.45), (0.45, 0.75))                                     # over the grid
    angles = np.arange(6) * np.pi / 3
    add(*np.stack([0.75 + 0.15 * np.cos(angles), 0.75 + 0.15 * np.sin(angles)], axis=1))
    outer = add((0.62, 0.05), (0.97, 0.05), (0.97, 0.38), (0.62, 0.38))
    inner = add((0.72, 0.14), (0.72, 0.28), (0.86, 0.28), (0.86, 0.14))
    faces.pop()
    faces[-1] = outer + inner                                                          # n-gon with a hole
    holed     = len(faces) - 1
    add((-0.15, 0.85), (0.25, 1.15), (0.20, 0.70))                                     # across left and top
    add((0.90, -0.10), (1.10, -0.05), (1.05, 0.12), (0.88, 0.08))                      # across right and bottom
    add((1.20, 0.50), (1.40, 0.50), (1.30, 0.70))                                      # wholly outside
    add((0.05, 0.92), (0.95, 0.95), (0.50, 0.935))                                     # sliver
    add((0.500, 0.500), (0.501, 0.500), (0.500, 0.501))                                # inside one pixel

    uv = UVData(
        points       = np.asarray(points, dtype=np.float64),
        counts       = np.array([len(face) for face in faces], dtype=np.int32),
        indices      = np.concatenate(faces).astype(np.int32),
        hole_faces   = np.array([holed], dtype=np.int32),
        hole_counts  = np.array([len(inner)], dtype=np.int32),
        hole_indices = np.array(inner, dtype=np.int32),
    )
    uv.resolution = RESOLUTION
    return uv


def _masks():
    """the masks a draw is given: none, a zero one, a UVData and an array"""
    shape   = (RESOLUTION[1], RESOLUTION[0], 3)
    uv_mask = _layout()
    uv_mask.draw_mask(indices=[0, 5, 12, 13, 14])
    rng     = np.random.default_rng(5)
    array   = (rng.random(shape) < 0.2).astype(np.uint8) * rng.integers(1, 256, shape, dtype=np.uint8)
    return [("none", None), ("zeros", np.zeros(shape, np.uint8)), ("uvdata", uv_mask), ("array", array)]


def _colors(count):
    """one colour, a colour per face (or edge, or point) and the encoded indices"""
    rng = np.random.default_rng(count)
    return [("one", (255, 255, 255)), ("each", rng.integers(0, 256, (count, 3))), ("encoded", None)]


def _per_item(*args, **kwargs):
    """stands in for UVData._batch_arguments: the draws take their loops"""
    return None


def _draw(method, renderer, antialias, mask, color, old, **kwargs):
    """draws on a fresh layout over BACKGROUND, with the old compositing if
    `old`, and returns the picture, the pixel counters and the draw's result"""
    uv           = _layout()
    uv.renderer  = renderer
    uv.antialias = antialias
    uv.clear_buffer(BACKGROUND)
    if old:
        with mock.patch.object(mesh_module, "composite_sprite", _old_composite_sprite), mock.patch.object(
            mesh_module, "composite_sprite_aa", _old_composite_sprite_aa
        ), mock.patch.object(UVData, "_batch_arguments", _per_item):
            result = getattr(uv, method)(mask=mask, color=color, **kwargs)
    else:
        result = getattr(uv, method)(mask=mask, color=color, **kwargs)
    return uv.buffer.copy(), uv.pixel_counts.copy(), uv.pixel_overlaps.copy(), uv.pixel_ratios.copy(), result


# ----------------------------------- tests ----------------------------------- #


@unittest.skipIf(cv2 is None and skimage is None, "needs cv2 or scikit-image")
class TestDrawMatchesTheOldCompositing(unittest.TestCase):
    def _check(self, method, count, renderers=RENDERERS, **kwargs):
        drawn = 0
        for renderer in renderers:
            for antialias in (False, True):
                for mask_name, mask in _masks():
                    for color_name, color in _colors(count):
                        with self.subTest(renderer=renderer, antialias=antialias, mask=mask_name, color=color_name, **kwargs):
                            old = _draw(method, renderer, antialias, mask, color, True, **kwargs)
                            new = _draw(method, renderer, antialias, mask, color, False, **kwargs)
                            self.assertTrue(np.array_equal(old[0], new[0]), "the pictures differ")
                            self.assertEqual(old[1].tolist(), new[1].tolist(), "pixel counts differ")
                            self.assertEqual(old[2].tolist(), new[2].tolist(), "pixel overlaps differ")
                            self.assertEqual(old[3].tolist(), new[3].tolist(), "pixel ratios differ")
                            if old[4] is None:
                                self.assertIsNone(new[4])
                            else:
                                self.assertEqual(np.asarray(old[4]).tolist(), np.asarray(new[4]).tolist())

                            # the layout drew something, and a mask overlapped some of it
                            self.assertGreater(int(np.count_nonzero(np.any(new[0] != BACKGROUND, axis=2))), 0)
                            if mask_name in ("uvdata", "array"):
                                self.assertGreater(int(new[2].sum()), 0)
                            drawn += 1
        self.assertEqual(drawn, len(renderers) * 2 * 4 * 3)

    def test_draw_faces(self):
        self._check("draw_faces", _layout().counts.size)

    def test_draw_edges(self):
        self._check("draw_edges", _layout().e2v.shape[0])

    @unittest.skipIf(cv2 is None, "needs cv2: scikit-image draws edges one pixel wide")
    def test_draw_thick_edges(self):
        self._check("draw_edges", _layout().e2v.shape[0], renderers=["cv2"], thickness=3)

    def test_draw_points(self):
        self._check("draw_points", _layout().points.shape[0], radius=3)

    def test_draw_mask(self):
        for renderer in RENDERERS:
            for contour in (False, True):
                with self.subTest(renderer=renderer, contour=contour):
                    pictures = []
                    for old in (True, False):
                        uv          = _layout()
                        uv.renderer = renderer
                        with mock.patch.object(
                            mesh_module, "composite_sprite", _old_composite_sprite if old else composite_sprite
                        ), mock.patch.object(UVData, "_batch_arguments", _per_item if old else UVData._batch_arguments):
                            uv.draw_mask(indices=[1, 2, 13], contour=contour)
                        pictures.append(uv.buffer.copy())
                    self.assertTrue(np.array_equal(*pictures))


class TestCompositeSprite(unittest.TestCase):
    """the kernels against the old ones on every (sprite value, buffer value) pair"""

    def setUp(self):
        # every (sprite value, buffer value) pair once
        self.sprite = np.repeat(np.arange(256, dtype=np.uint8), 256).reshape(256, 256)
        self.values = np.tile(np.arange(256, dtype=np.uint8), 256).reshape(256, 256)

    def test_composite_sprite_without_a_mask(self):
        """no mask: the old zero mask's picture and counts, no overlap"""
        background = np.repeat(self.values[:, :, None], 3, axis=2)
        for offset in ((0, 0), (-37, 61), (150, -20)):
            for color in ((0, 255, 7), (255, 0, 128), (1, 254, 99), (128, 127, 255)):
                with self.subTest(offset=offset, color=color):
                    old, new = background.copy(), background.copy()
                    expected = _old_composite_sprite(self.sprite, old, None, offset, color)
                    result   = composite_sprite(self.sprite, new, None, offset, color)
                    self.assertEqual(result, expected)
                    self.assertEqual(result[1:], (0, 0.0))
                    self.assertTrue(np.array_equal(old, new))

    def test_composite_sprite_with_a_mask(self):
        """a mask: the old picture, counts and overlaps"""
        rng        = np.random.default_rng(3)
        background = np.repeat(self.values[:, :, None], 3, axis=2)
        mask       = (rng.random(background.shape) < 0.3).astype(np.uint8) * 200
        for offset in ((0, 0), (-37, 61)):
            with self.subTest(offset=offset):
                old, new = background.copy(), background.copy()
                expected = _old_composite_sprite(self.sprite, old, mask, offset, (10, 200, 77))
                result   = composite_sprite(self.sprite, new, mask, offset, (10, 200, 77))
                self.assertEqual(result, expected)
                self.assertGreater(result[1], 0)
                self.assertTrue(np.array_equal(old, new))

    def test_composite_sprite_aa(self):
        """the one-thread antialiased fill gives the parallel one's picture"""
        for shape in ((256, 256), (1, 65536), (65536, 1), (509, 131)):
            with self.subTest(shape=shape):
                size   = shape[0] * shape[1]
                sprite = np.resize(self.sprite.ravel(), size).reshape(shape)
                old    = np.resize(self.values.ravel(), size).reshape(shape)
                new    = old.copy()
                _old_composite_sprite_aa(sprite, old)
                composite_sprite_aa(sprite, new)
                self.assertTrue(np.array_equal(old, new))

    def test_no_mask_allocates_no_buffer(self):
        """no mask: nothing the size of the buffer is made"""
        buffer = np.zeros((1024, 1024, 3), np.uint8)
        sprite = np.full((4, 4), 255, np.uint8)
        composite_sprite(sprite, buffer, None, (10, 10), (1, 2, 3))  # compiled before tracing
        tracemalloc.start()
        try:
            composite_sprite(sprite, buffer, None, (10, 10), (1, 2, 3))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, buffer.nbytes // 100)


if __name__ == "__main__":
    unittest.main()
