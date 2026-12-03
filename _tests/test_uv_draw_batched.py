"""UVData's one-call draws against the per-item loops they stand in for, and
their numba raster against cv2 itself.

* draw_faces with the cv2 renderer fills every face in one numba call, with a
  port of cv2.fillPoly's LINE_8 fill (holes included), and with antialiasing
  outlines it with a port of cv2.polylines' LINE_AA line.
* draw_edges with the cv2 renderer draws every edge in one call, with a port
  of cv2.line: LINE_8 or LINE_AA, of any thickness.
* draw_points composites its sprite at every point in one call, on either
  renderer.

The loops draw each face, edge or point with the per-item raster functions
and composite it with composite_sprite. Each draw must give their picture,
pixel counts, overlaps and ratios and their result, byte for byte: on random
layouts (convex, concave and self-crossing faces, slivers, collinear and
repeated points, faces off the buffer, faces of fewer than 3 points, holes),
with each draw option. (test_uv_draw_numba checks those raster functions
against cv2.)
"""

import builtins
import unittest
import warnings
from unittest import mock

import numpy as np
from cgmath.geometry import mesh as mesh_module
from cgmath.geometry.mesh import cv2, skimage, UVData  # cv2 only for TestRasterMatchesCv2
from cgmath.geometry.utils import composite_sprite
from cgmath.geometry.utils import main as utils_main
from cgmath.geometry.utils._numba import _rasterize

BACKGROUND = (30, 60, 90)


# ------------------------------- random shapes ------------------------------- #


def _shape(rng, box):
    """corners in [0, box]: random (crossing), convex, star, collinear, sliver,
    repeated points, all on a row or a column"""
    kind = int(rng.integers(0, 7))
    n    = int(rng.integers(3, 10))
    if kind == 0:
        return rng.uniform(0, box, (n, 2))
    if kind == 1:
        t = np.sort(rng.uniform(0, 2 * np.pi, n))
        return (np.stack([np.cos(t), np.sin(t)], 1) * rng.uniform(0.3, 1.0) + 1) * box / 2
    if kind == 2:
        t = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False) + rng.random()
        r = np.where(np.arange(2 * n) % 2 == 0, 1.0, rng.uniform(0.1, 0.6)) * box / 2
        return np.stack([np.cos(t) * r, np.sin(t) * r], 1) + box / 2
    if kind == 3:
        a, b = rng.uniform(0, box, (2, 2))
        return a + np.outer(rng.random(n), b - a)
    if kind == 4:
        a, b = rng.uniform(0, box, (2, 2))
        return np.array([a, b, (a + b) / 2 + rng.normal(0, box / 200, 2)])
    if kind == 5:
        p = rng.uniform(0, box, (max(2, n // 2), 2))
        return p[rng.integers(0, len(p), n)]
    p = rng.uniform(0, box, (n, 2))
    p[:, int(rng.integers(0, 2))] = p[0, int(rng.integers(0, 2))]
    return p


def _layout(seed, n_faces=160, resolution=(97, 83), hole_points=(1, 6)) -> UVData:
    """random faces over and across the buffer, sizes from under a pixel to
    half of it, a jittered grid of quads sharing points, and faces with one or
    more holes, holes of 1 and 2 points among them (hole_points: the range of
    their point counts)"""
    rng    = np.random.default_rng(seed)
    points = []
    faces  = []
    holes  = []  # (face, hole points)

    gx, gy = np.meshgrid(np.linspace(0.1, 0.5, 5), np.linspace(0.1, 0.45, 4))
    points.extend(np.stack([gx.ravel(), gy.ravel()], 1) + rng.uniform(-0.04, 0.04, (20, 2)))
    faces.extend([j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i] for j in range(3) for i in range(4))

    for _ in range(n_faces):
        box     = float(rng.choice([0.004, 0.02, 0.08, 0.25, 0.5]))
        corners = _shape(rng, box) + rng.uniform(-0.15, 1.15 - box, 2)
        start   = len(points)
        points.extend(corners)
        faces.append(list(range(start, start + len(corners))))

    for k in (1, 2, 2, 1):
        # faces of 1 and 2 points: the loop skips them
        start = len(points)
        points.extend(rng.uniform(0.1, 0.9, (k, 2)))
        faces.append(list(range(start, start + k)))

    for _ in range(12):
        # an outer ring with holes inside it
        center = rng.uniform(0.1, 0.9, 2)
        radius = float(rng.uniform(0.03, 0.2))
        t      = np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(3, 9))))
        outer  = list(range(len(points), len(points) + len(t)))
        points.extend(center + radius * np.stack([np.cos(t), np.sin(t)], 1))
        face   = list(outer)
        for _ in range(int(rng.integers(1, 4))):
            k    = int(rng.integers(*hole_points))
            th   = np.sort(rng.uniform(0, 2 * np.pi, k))
            hc   = center + rng.uniform(-0.4, 0.4, 2) * radius
            hole = list(range(len(points), len(points) + k))
            points.extend(hc + radius * 0.3 * np.stack([np.cos(th), np.sin(th)], 1))
            face.extend(hole)
            holes.append((len(faces), hole))
        faces.append(face)

    uv = UVData(
        points       = np.asarray(points, dtype=np.float64),
        counts       = np.array([len(f) for f in faces], dtype=np.int32),
        indices      = np.concatenate(faces).astype(np.int32),
        hole_faces   = np.array([f for f, _ in holes], dtype=np.int32),
        hole_counts  = np.array([len(h) for _, h in holes], dtype=np.int32),
        hole_indices = np.concatenate([h for _, h in holes]).astype(np.int32),
    )
    uv.resolution = resolution
    return uv


def _masks(uv):
    """none, zeros, a UVData and an array"""
    shape   = (uv.resolution[1], uv.resolution[0], 3)
    rng     = np.random.default_rng(5)
    uv_mask = _layout(1, resolution=tuple(uv.resolution))
    uv_mask.draw_mask(indices=np.arange(0, uv_mask.counts.size, 3))
    array   = (rng.random(shape) < 0.25).astype(np.uint8) * rng.integers(1, 256, shape, dtype=np.uint8)
    return [("none", None), ("zeros", np.zeros(shape, np.uint8)), ("uvdata", uv_mask), ("array", array)]


def _colors(count):
    """one colour, one per item, the encoded indices, and RGBA rows"""
    rng = np.random.default_rng(count)
    return [
        ("one", (255, 255, 255)),
        ("each", rng.integers(0, 256, (count, 3))),
        ("encoded", None),
        ("rgba", rng.integers(0, 256, (count, 4))),
    ]


def _selections(count):
    """every item, a shuffled subset with repeats, negative indices, and the
    rest of a subset (invert)"""
    rng    = np.random.default_rng(count + 1)
    subset = rng.choice(count, count // 2, replace=False)
    return [
        ("all", dict()),
        ("subset", dict(indices=np.concatenate([subset, subset[:5]]))),
        ("negative", dict(indices=-1 - rng.choice(count, count // 3, replace=False))),
        ("invert", dict(indices=subset, invert=True)),
    ]


def _no_batching(*args, **kwargs):
    return None


def _set_renderer(uv, renderer):
    """sets uv's renderer unless it is "cv2", the default: the renderer is
    deprecated (cgmath 4.1 removes it), and its DeprecationWarning is
    expected and kept out of the test output"""
    if renderer == "cv2":
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        uv.renderer = renderer
    assert any(issubclass(w.category, DeprecationWarning) for w in caught), "setting the renderer did not warn"


def _draw(uv, method, batched, renderer="cv2", antialias=False, **kwargs):
    """draws on a copy of uv over BACKGROUND, through the one-call path or
    the loop, and returns the picture, the pixel counters and the result
    (a copy does not keep the renderer: it is set on the copy)"""
    uv = uv.copy()
    _set_renderer(uv, renderer)
    uv.antialias = antialias
    uv.clear_buffer(BACKGROUND)
    if batched:
        result = getattr(uv, method)(**kwargs)
    else:
        with mock.patch.object(UVData, "_batch_arguments", _no_batching):
            result = getattr(uv, method)(**kwargs)
    return uv.buffer.copy(), uv.pixel_counts.copy(), uv.pixel_overlaps.copy(), uv.pixel_ratios.copy(), result


# ----------------------------------- tests ----------------------------------- #


class _Compare(unittest.TestCase):
    def assertSameDraw(self, loop, batched):
        self.assertTrue(np.array_equal(loop[0], batched[0]), f"{int(np.count_nonzero(np.any(loop[0] != batched[0], axis=2)))} pixels differ")
        self.assertEqual(loop[1].tolist(), batched[1].tolist(), "pixel counts differ")
        self.assertEqual(loop[2].tolist(), batched[2].tolist(), "pixel overlaps differ")
        self.assertEqual(loop[3].tolist(), batched[3].tolist(), "pixel ratios differ")
        if loop[4] is None:
            self.assertIsNone(batched[4])
        else:
            self.assertEqual(np.asarray(loop[4]).tolist(), np.asarray(batched[4]).tolist())

    def _check(self, method, count_of, calls, renderers=("cv2",), antialias=(False,), seeds=(7, 8), **kwargs):
        """every mask x colour x selection, on random layouts: the one-call
        path must have run for each draw and given the loop's results"""
        checked = 0
        for seed in seeds:
            uv    = _layout(seed)
            count = count_of(uv)
            for renderer in renderers:
                for aa in antialias:
                    for mask_name, mask in _masks(uv):
                        for color_name, color in _colors(count):
                            for selection, options in _selections(count):
                                with self.subTest(seed=seed, renderer=renderer, antialias=aa, mask=mask_name, color=color_name, selection=selection):
                                    tolerance = 0.3 if mask_name == "array" else 0.0
                                    args      = dict(mask=mask, color=color, tolerance=tolerance, renderer=renderer, antialias=aa, **options, **kwargs)
                                    loop      = _draw(uv, method, False, **args)
                                    with mock.patch.object(mesh_module, calls, wraps=getattr(mesh_module, calls)) as spy:
                                        batched = _draw(uv, method, True, **args)
                                    self.assertEqual(spy.call_count, 1, "the one-call path did not run")
                                    self.assertSameDraw(loop, batched)
                                    if method != "draw_points":
                                        self.assertGreater(int(np.count_nonzero(np.any(batched[0] != BACKGROUND, axis=2))), 0)
                                    checked += 1
        self.assertEqual(checked, len(seeds) * len(renderers) * len(antialias) * 4 * 4 * 4)


class TestBatchedDrawsMatchTheLoops(_Compare):
    def test_draw_faces(self):
        self._check("draw_faces", lambda uv: uv.counts.size, "composite_polygons", antialias=(False, True))

    def test_draw_edges(self):
        self._check("draw_edges", lambda uv: uv.e2v.shape[0], "composite_lines", antialias=(False, True))

    def test_draw_thick_edges(self):
        for thickness in (2, 3, 6):
            with self.subTest(thickness=thickness):
                self._check("draw_edges", lambda uv: uv.e2v.shape[0], "composite_lines", antialias=(False, True), seeds=(7,), thickness=thickness)

    def test_draw_points(self):
        renderers = ["cv2"] + (["skimage"] if skimage is not None else [])
        for radius in (1, 2, 4):
            with self.subTest(radius=radius):
                self._check("draw_points", lambda uv: uv.points.shape[0], "composite_sprites", renderers=renderers, antialias=(False, True), seeds=(7,), radius=radius)

    def test_draw_mask(self):
        uv = _layout(9)
        for contour in (False, True):
            with self.subTest(contour=contour):
                pictures = []
                for batched in (False, True):
                    drawn = uv.copy()
                    if batched:
                        drawn.draw_mask(indices=np.arange(1, drawn.counts.size, 4), contour=contour)
                    else:
                        with mock.patch.object(UVData, "_batch_arguments", _no_batching):
                            drawn.draw_mask(indices=np.arange(1, drawn.counts.size, 4), contour=contour)
                    pictures.append(drawn.buffer.copy())
                self.assertTrue(np.array_equal(*pictures))

    def test_clear_buffer_and_draws_in_a_row(self):
        """draws over each other's picture, cleared or not, alike"""
        uv = _layout(10, resolution=(256, 190))
        pictures = []
        for batched in (False, True):
            drawn = uv.copy()
            drawn.clear_buffer(BACKGROUND)
            with mock.patch.object(UVData, "_batch_arguments", UVData._batch_arguments if batched else _no_batching):
                drawn.draw_faces(color=None)
                drawn.draw_edges(color=(250, 10, 10))
                drawn.draw_points(color=(10, 250, 10), radius=2)
                drawn.draw_faces(indices=np.arange(0, drawn.counts.size, 2), color=(0, 0, 255), clear_buffer=False)
                faces = drawn.draw_faces(mask=drawn.buffer.copy(), color=(9, 9, 9), indices=[3, 5, 8], clear_buffer=True)
            pictures.append((drawn.buffer.copy(), drawn.pixel_counts.copy(), faces))
        self.assertTrue(np.array_equal(pictures[0][0], pictures[1][0]))
        self.assertEqual(pictures[0][1].tolist(), pictures[1][1].tolist())
        self.assertEqual(np.asarray(pictures[0][2]).tolist(), np.asarray(pictures[1][2]).tolist())

    @unittest.skipIf(skimage is None, "needs scikit-image")
    def test_skimage_keeps_the_loop(self):
        """the skimage renderer keeps its loop: the one-call draws stay out
        of it (holes of 3 points or more: skimage's loop cannot draw the
        outline of a 1-point hole)"""
        uv = _layout(11, hole_points=(3, 6))
        for method in ("draw_faces", "draw_edges"):
            for aa in (False, True):
                with self.subTest(method=method, antialias=aa):
                    with mock.patch.object(mesh_module, "composite_polygons") as polygons, mock.patch.object(mesh_module, "composite_lines") as lines:
                        drawn = _draw(uv, method, True, renderer="skimage", antialias=aa, color=None)
                    self.assertEqual(polygons.call_count + lines.call_count, 0)
                    self.assertGreater(int(drawn[1].sum()), 0)

    def test_odd_thickness_keeps_the_loop(self):
        """a thickness cv2.line would refuse goes to the loop, which raises
        as cv2 raised (its error then; TypeError or ValueError now)"""
        uv = _layout(11)
        for thickness, error in ((True, TypeError), (0, ValueError), (-2, ValueError), (2.0, TypeError)):
            with self.subTest(thickness=thickness):
                with mock.patch.object(mesh_module, "composite_lines") as lines, self.assertRaises(error):
                    _draw(uv, "draw_edges", True, color=None, thickness=thickness)
                self.assertEqual(lines.call_count, 0)

    @staticmethod
    def _holed_face():
        """two faces, the second with every point in its hole"""
        uv = UVData(
            points       = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9], [0.2, 0.2], [0.8, 0.2], [0.5, 0.7]]),
            counts       = np.array([3, 3], dtype=np.int32),
            indices      = np.array([3, 4, 5, 0, 1, 2], dtype=np.int32),
            hole_faces   = np.array([1], dtype=np.int32),
            hole_counts  = np.array([3], dtype=np.int32),
            hole_indices = np.array([0, 1, 2], dtype=np.int32),
        )
        uv.resolution = (40, 40)
        return uv

    def test_empty_contour_keeps_the_loop(self):
        """a face whose points all lie in its holes has an empty outer
        contour: the loop draws, as before"""
        with mock.patch.object(mesh_module, "composite_polygons") as polygons, mock.patch.object(mesh_module, "raster_polygon") as fill:
            self._holed_face().draw_faces()
        self.assertEqual(polygons.call_count, 0)
        self.assertEqual(fill.call_count, 2)  # face 0, then face 1 with its empty outer contour, as before

    def test_empty_contour_raises(self):
        """the empty contour raises once face 0 is drawn, as cv2.fillPoly
        raised (its error then, ValueError now)"""
        uv = self._holed_face()
        with self.assertRaises(ValueError):
            uv.draw_faces()
        self.assertGreater(int(uv.pixel_counts[0]), 0)
        self.assertEqual(int(uv.pixel_counts[1]), 0)

    def test_nothing_to_draw(self):
        """no faces to draw leaves the buffer unmade, as the loop does"""
        uv = _layout(12)
        uv.draw_faces(indices=np.array([], dtype=int))
        self.assertIsNone(uv._buffer)
        self.assertEqual(int(uv.pixel_counts.sum()), 0)


@unittest.skipIf(cv2 is None, "needs cv2")
class TestRasterMatchesCv2(unittest.TestCase):
    """the numba fill and line against cv2.fillPoly and cv2.line, each shape
    in a sprite the size of its bounding box, as the draws make it"""

    @staticmethod
    def _numba_fill(contours, width, height):
        sprite = np.zeros((height, width), np.uint8)
        xs     = np.concatenate([c[:, 0] for c in contours]).astype(np.int64)
        ys     = np.concatenate([c[:, 1] for c in contours]).astype(np.int64)
        starts = np.concatenate([[0], np.cumsum([len(c) for c in contours])]).astype(np.int64)
        n      = max(1, xs.size)
        edges  = [np.empty(n, np.int64) for _ in range(4)]
        _rasterize._cv_fill_poly(sprite, xs, ys, starts, len(contours), *edges, np.empty(n + 1, np.int64), np.empty(n, np.int64))
        return sprite

    def test_fill(self):
        rng = np.random.default_rng(2)
        for holes in (False, True):
            with self.subTest(holes=holes):
                for _ in range(5000):
                    box      = float(rng.choice([1, 5, 30, 120, 600]))
                    contours = [np.round(_shape(rng, box)).astype(np.int64)]
                    if holes:
                        # holes of 1 to 5 points
                        for _ in range(int(rng.integers(1, 4))):
                            contours.append(np.round(rng.uniform(0, box, (int(rng.integers(1, 6)), 2))).astype(np.int64))
                    lo       = np.concatenate(contours).min(0)
                    contours = [c - lo for c in contours]
                    hi       = np.concatenate(contours).max(0)
                    width, height = int(hi[0]) + 1, int(hi[1]) + 1
                    expected = np.zeros((height, width), np.uint8)
                    cv2.fillPoly(expected, [np.ascontiguousarray(c, np.int32) for c in contours], 255)
                    got = self._numba_fill(contours, width, height)
                    if not np.array_equal(expected, got):
                        self.fail(f"fill differs from cv2 on {[c.tolist() for c in contours]}")

    def test_line(self):
        rng = np.random.default_rng(3)
        for _ in range(6000):
            box = int(rng.choice([2, 10, 100, 2048]))
            p   = rng.integers(0, box + 1, (2, 2))
            p   = p - p.min(0)
            width, height = int(p[:, 0].max()) + 1, int(p[:, 1].max()) + 1
            expected = np.zeros((height, width), np.uint8)
            cv2.line(expected, (int(p[0, 0]), int(p[0, 1])), (int(p[1, 0]), int(p[1, 1])), 255, 1, cv2.LINE_8)
            got = np.zeros((height, width), np.uint8)
            _rasterize._cv_line(got, int(p[0, 0]), int(p[0, 1]), int(p[1, 0]), int(p[1, 1]))
            if not np.array_equal(expected, got):
                self.fail(f"line differs from cv2 on {p.tolist()}")


class TestCompositeSpriteImport(unittest.TestCase):
    def test_kernel_imported_once(self):
        """composite_sprite imports its kernel on the first call, not at each:
        with PySide loaded, every import statement goes through shiboken"""
        buffer = np.zeros((8, 8, 3), np.uint8)
        sprite = np.full((2, 2), 255, np.uint8)
        composite_sprite(sprite, buffer, None, (1, 1), (1, 2, 3))
        self.assertIsNotNone(utils_main._composite_sprite_kernel)

        imported = []
        real     = builtins.__import__

        def spy(name, *args, **kwargs):
            imported.append(name)
            return real(name, *args, **kwargs)

        with mock.patch.object(builtins, "__import__", spy):
            for _ in range(3):
                composite_sprite(sprite, buffer, None, (1, 1), (1, 2, 3))
        self.assertEqual([n for n in imported if "_rasterize" in n], [])


if __name__ == "__main__":
    unittest.main()
