"""UVData's draws and the compositing functions refuse a colour their kernels
would read past, before anything is drawn.

The kernels read 3 values (RGB) of a colour for each item: of the one colour
given for every item, or of row i for item i. They read them unchecked, so a
colour of fewer values, rows of fewer, or fewer rows than items drew whatever
lay past them in memory; other shapes raised a numba TypingError, or an
IndexError part way through a draw. Each of these now raises ValueError naming
the colour's shape, that of the array numpy makes of it, which the kernels
get: the draws before anything is drawn, resized, reset or cleared, the
compositing functions before their kernel runs (they also refuse items of the
wrong number of dimensions, so that the colours are never blamed for those).
A colour of 3 values or more draws as it did, its first 3 values, each item
taking the row it took before.
"""

import contextlib
import unittest
from unittest import mock

import numpy as np
from cgmath.geometry import mesh as mesh_module
from cgmath.geometry.mesh import UVData
from cgmath.geometry.utils import composite_lines, composite_polygons, composite_sprite, composite_sprites
from cgmath.geometry.utils import main as utils_main
from cgmath.geometry.utils._numba import _rasterize

BACKGROUND = (30, 60, 90)
POINTS     = [[0.1, 0.1], [0.45, 0.1], [0.3, 0.45], [0.55, 0.55], [0.9, 0.6], [0.7, 0.9]]

# each draw, the number of items it draws by default, and its own options
DRAWS = (
    ("draw_faces", lambda uv: uv.counts.size, {}),
    ("draw_edges", lambda uv: uv.e2v.shape[0], {}),
    ("draw_points", lambda uv: uv.points.shape[0], {"radius": 2}),
)

# what the draws call to draw: none may run for a colour they refuse
DRAWING = (
    "raster_polygon",
    "raster_polyline",
    "raster_line",
    "raster_circle",
    "composite_sprite",
    "composite_sprite_aa",
    "composite_polygons",
    "composite_lines",
    "composite_sprites",
)


def _layout() -> UVData:
    """two triangles, 6 edges and 6 points, in a 48 pixel buffer"""
    uv = UVData(points=np.array(POINTS), counts=np.array([3, 3], dtype=np.int32), indices=np.arange(6, dtype=np.int32))
    uv.resolution = 48
    return uv


class _MisreportedShape:
    """a colour whose own .shape claims more than numpy finds in it: the
    checks must go by the array numpy makes of it, which the kernels get"""

    def __init__(self, values, shape):
        self._values = np.asarray(values)
        self.shape   = shape

    def __array__(self, dtype=None, copy=None):
        return self._values if dtype is None else self._values.astype(dtype)

    def __repr__(self):
        return f"_MisreportedShape({self._values.tolist()}, shape={self.shape})"


def _short_colours(n):
    """(name, colour, the shape its error names) for each colour the draws
    would read past or could not draw, for a draw of n items"""
    rng = np.random.default_rng(n)
    return [
        ("one value whose .shape says 3", _MisreportedShape([200], (3,)), (1,)),
        ("rows of 1 whose .shape says 3", _MisreportedShape([[200]] * n, (n, 3)), (n, 1)),
        ("tuple of 2", (255, 0), (2,)),
        ("list of 2", [255, 0], (2,)),
        ("tuple of 1", (200,), (1,)),
        ("int", 200, ()),
        ("numpy int", np.uint8(200), ()),
        ("empty tuple", (), (0,)),
        ("rows of 2, a list", [[255, 0]] * n, (n, 2)),
        ("rows in rows, a list", [[[255, 0, 0]]] * n, (n, 1, 3)),
        ("rows of rows of 3, a list", [[[255, 0, 0]] * 3] * n, (n, 3, 3)),
        ("numpy of 3", np.array([255, 0, 0]), (3,)),
        ("numpy of 2", np.array([255, 0]), (2,)),
        ("numpy 0-d", np.array(200), ()),
        ("numpy rows of 0", np.zeros((n, 0), dtype=int), (n, 0)),
        ("numpy rows of 1", rng.integers(1, 256, (n, 1)), (n, 1)),
        ("numpy rows of 2", rng.integers(1, 256, (n, 2)), (n, 2)),
        ("numpy rows, one too few", rng.integers(1, 256, (n - 1, 3)), (n - 1, 3)),
        ("numpy rows in rows", rng.integers(1, 256, (n, 1, 3)), (n, 1, 3)),
        ("numpy rows of rows of 3", rng.integers(1, 256, (n, 3, 3)), (n, 3, 3)),
    ]


def _no_batching(*args, **kwargs):
    return None


def _state(uv):
    """the picture, the pixel counters and the resolution"""
    return (
        uv.buffer.copy(),
        uv.pixel_counts.copy(),
        uv.pixel_overlaps.copy(),
        uv.pixel_ratios.copy(),
        np.array(uv.resolution),
    )


def _draw(method, color, batched, antialias=False, background=BACKGROUND, **kwargs):
    """draws on a new layout over background, through the one-call path or
    the loop; the picture and the pixel counters"""
    uv = _layout()
    uv.antialias = antialias
    uv.clear_buffer(background)
    with contextlib.ExitStack() as stack:
        if not batched:
            stack.enter_context(mock.patch.object(UVData, "_batch_arguments", _no_batching))
        getattr(uv, method)(color=color, **kwargs)
    return _state(uv)[:4]


def _paths():
    return (("one-call", True), ("loop", False))


# ----------------------------------- tests ----------------------------------- #


class TestDrawsRefuseShortColours(unittest.TestCase):
    def _refused(self, method, color, batched, **kwargs) -> str:
        """draws color after a draw that set the counters, asked to clear
        the buffer and given a mask of another resolution: the draw must
        raise ValueError, call nothing that draws, and leave the picture,
        the counters and the resolution as they were. Its message"""
        uv = _layout()
        uv.clear_buffer(BACKGROUND)
        half = np.zeros((48, 48, 3), np.uint8)
        half[:, :24] = 255
        getattr(uv, method)(color=(10, 200, 30), mask=half, **kwargs)
        before = _state(uv)
        self.assertGreater(int(before[1].sum()), 0)
        self.assertGreater(int(before[2].sum()), 0)

        with contextlib.ExitStack() as stack:
            spies = [stack.enter_context(mock.patch.object(mesh_module, name, wraps=getattr(mesh_module, name))) for name in DRAWING]
            if not batched:
                stack.enter_context(mock.patch.object(UVData, "_batch_arguments", _no_batching))
            with self.assertRaises(ValueError) as caught:
                getattr(uv, method)(color=color, mask=np.zeros((20, 24, 3), np.uint8), clear_buffer=True, **kwargs)

        self.assertEqual([name for name, spy in zip(DRAWING, spies) if spy.called], [])
        after = _state(uv)
        for name, a, b in zip(("picture", "counts", "overlaps", "ratios", "resolution"), before, after):
            self.assertTrue(np.array_equal(a, b), f"the {name} changed")
        return str(caught.exception)

    def test_each_draw_refuses_each_short_colour(self):
        """on the one-call path and the loop alike"""
        checked = 0
        for method, count_of, kwargs in DRAWS:
            n = count_of(_layout())
            for name, color, shape in _short_colours(n):
                for path, batched in _paths():
                    with self.subTest(draw=method, color=name, path=path):
                        message = self._refused(method, color, batched, **kwargs)
                        self.assertIn(f"not shape {shape}", message)
                        checked += 1
        self.assertEqual(checked, len(DRAWS) * len(_short_colours(1)) * 2)

    def test_the_tuple_hint_is_for_one_colour(self):
        """a numpy colour of one value or one row is told to be a tuple;
        rows of the wrong shape are not. The draws' own check refuses each,
        naming the colour's shape"""
        uv = _layout()
        for color, hinted in ((np.array([255, 0, 0]), True), (np.array(200), True), (np.zeros((6, 2)), False), (np.zeros((5, 3)), False), (np.zeros((6, 1, 3)), False)):
            with self.subTest(shape=color.shape):
                with self.assertRaises(ValueError) as caught:
                    uv.draw_points(color=color)
                self.assertIn(f"for each of the 6 items drawn, not shape {color.shape}", str(caught.exception))
                self.assertEqual("pass one colour for all as a tuple" in str(caught.exception), hinted)

    def test_rows_count_the_items_drawn(self):
        """a numpy colour needs a row for each item drawn, not for each item
        there is: indices and invert choose them"""
        uv = _layout()
        uv.draw_edges(indices=np.array([0, 2]), color=np.full((2, 3), 255))
        uv.draw_edges(indices=np.array([0]), invert=True, color=np.full((5, 3), 255))
        uv.draw_edges(indices=np.array([], dtype=int), color=np.zeros((0, 3)))
        for options, color, shape in (
            (dict(indices=np.array([0, 2])), np.full((1, 3), 255), "2 items drawn, not shape (1, 3)"),
            (dict(indices=np.array([0]), invert=True), np.full((4, 3), 255), "5 items drawn, not shape (4, 3)"),
            (dict(indices=np.array([], dtype=int)), np.array([255, 0, 0]), "0 items drawn, not shape (3,)"),
        ):
            with self.subTest(**{k: str(v) for k, v in options.items()}, shape=shape):
                with self.assertRaises(ValueError) as caught:
                    uv.draw_edges(color=color, **options)
                self.assertIn(shape, str(caught.exception))

    def test_a_boolean_mask_counts_the_items_it_selects(self):
        """indices given as a boolean mask draw the items it selects: a
        numpy colour needs a row for each of those, and with one draws the
        picture the selected indices draw"""
        for method, count_of, kwargs in DRAWS:
            n       = count_of(_layout())
            mask    = np.zeros(n, dtype=bool)
            mask[1::2] = True
            k       = int(mask.sum())
            palette = np.random.default_rng(n).integers(1, 256, (n, 3))
            for path, batched in _paths():
                with self.subTest(draw=method, path=path):
                    got  = _draw(method, palette[mask], batched, indices=mask, **kwargs)
                    want = _draw(method, palette[mask], batched, indices=np.flatnonzero(mask), **kwargs)
                    self.assertTrue(np.array_equal(got[0], want[0]))
                    with self.assertRaises(ValueError) as caught:
                        _draw(method, palette[mask][:-1], batched, indices=mask, **kwargs)
                    self.assertIn(f"for each of the {k} items drawn, not shape ({k - 1}, 3)", str(caught.exception))

    def test_draw_mask_draws(self):
        """draw_mask's own colours pass: face 1 in white over black"""
        uv = _layout()
        uv.draw_mask(indices=np.array([1]))
        white = np.all(uv.buffer == 255, axis=2)
        self.assertGreater(int(white.sum()), 0)
        self.assertTrue(np.all(uv.buffer[~white] == 0))


class TestDrawsDrawLongColoursAsBefore(unittest.TestCase):
    def test_every_form_draws_the_first_3_values(self):
        """one colour (a tuple, a list, of 3 values or more), a row per item
        (a list or a numpy array, of 3 values or more, uint8 or not, more
        rows than items), one row as a list: the same picture and counters,
        on the one-call path and the loop, each drawn pixel of the colour"""
        rgb = (255, 40, 7)
        for method, count_of, kwargs in DRAWS:
            n    = count_of(_layout())
            rows = np.tile(rgb, (n, 1))
            forms = {
                "tuple": rgb,
                "list": list(rgb),
                "tuple of 4": rgb + (9,),
                "tuple of 5": rgb + (9, 9),
                "one row, a list": [list(rgb)],
                "rows, a list": rows.tolist(),
                "numpy rows": rows,
                "numpy uint8 rows": rows.astype(np.uint8),
                "numpy rows of 4": np.concatenate([rows, np.full((n, 1), 9)], axis=1),
                "numpy, more rows than items": np.concatenate([rows, rows[:, ::-1]]),
            }
            for antialias in (False, True):
                reference = _draw(method, rgb, False, antialias=antialias, **kwargs)
                if not antialias:
                    drawn = np.any(reference[0] != BACKGROUND, axis=2)
                    self.assertGreater(int(drawn.sum()), 0)
                    self.assertTrue(np.all(reference[0][drawn] == rgb))
                for name, color in forms.items():
                    for path, batched in _paths():
                        with self.subTest(draw=method, color=name, antialias=antialias, path=path):
                            got = _draw(method, color, batched, antialias=antialias, **kwargs)
                            for what, a, b in zip(("picture", "counts", "overlaps", "ratios"), reference, got):
                                self.assertTrue(np.array_equal(a, b), f"the {what} differ")

    def test_each_item_takes_its_row(self):
        """rows given as a list repeat over the items drawn, the k-th taking
        row k % len(rows); numpy rows go to the items in the order drawn,
        the k-th taking row k, indices or a boolean mask choosing them: the
        red of each point's pixel, the points drawn one pixel each"""
        rows = np.array([[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0], [60, 0, 0]])
        mask = np.array([False, True, False, True, False, False])
        for name, options, reds in (
            ("rows, a list", dict(color=[[100, 0, 0], [200, 0, 0]]), [100, 200, 100, 200, 100, 200]),
            ("rows, a list, a selection", dict(color=[[100, 0, 0], [200, 0, 0]], indices=[4, 2]), [0, 0, 200, 0, 100, 0]),
            ("numpy rows", dict(color=rows), [10, 20, 30, 40, 50, 60]),
            ("numpy rows, a selection", dict(color=rows, indices=[4, 2]), [0, 0, 20, 0, 10, 0]),
            ("numpy rows, a boolean mask", dict(color=rows[:2], indices=mask), [0, 10, 0, 20, 0, 0]),
        ):
            for path, batched in _paths():
                with self.subTest(colour=name, path=path):
                    picture = _draw("draw_points", batched=batched, radius=1, background=(0, 0, 0), **options)[0]
                    pixels  = np.round(np.array(POINTS) * 47).astype(int)
                    self.assertEqual([int(picture[y, x, 0]) for x, y in pixels], reds)


class TestCompositeSprite(unittest.TestCase):
    SPRITE = np.full((3, 3), 255, np.uint8)

    def test_refuses_short_colours(self):
        """before its kernel runs, the buffer untouched; a short colour of
        values past 255 too, which numpy 2 would refuse to convert"""
        for color, shape in (
            ((255, 0), (2,)),
            ([255, 0], (2,)),
            (np.array([255, 0]), (2,)),
            ((200,), (1,)),
            ((), (0,)),
            (200, ()),
            ((300, 0), (2,)),
            (np.array([[255, 0, 0]]), (1, 3)),
            (np.zeros((2, 3)), (2, 3)),
            (np.zeros((3, 3)), (3, 3)),
            (np.zeros((4, 3)), (4, 3)),
            ([[300, 0, 0]], (1, 3)),
            (_MisreportedShape([200], (3,)), (1,)),
        ):
            with self.subTest(color=repr(color)):
                buffer = np.zeros((8, 8, 3), np.uint8)
                with mock.patch.object(utils_main, "_composite_sprite_kernel") as kernel, self.assertRaises(ValueError) as caught:
                    composite_sprite(self.SPRITE, buffer, None, (2, 2), color)
                self.assertFalse(kernel.called)
                self.assertIn(f"not shape {shape}", str(caught.exception))
                self.assertFalse(buffer.any())

    def test_draws_the_first_3_values(self):
        expected = np.zeros((8, 8, 3), np.uint8)
        expected[2:5, 2:5] = (255, 40, 7)
        for color in ((255, 40, 7), [255, 40, 7], np.array([255, 40, 7]), (255, 40, 7, 9), np.array([255, 40, 7, 9, 9], np.uint8)):
            with self.subTest(color=repr(color)):
                buffer = np.zeros((8, 8, 3), np.uint8)
                count, overlap, ratio = composite_sprite(self.SPRITE, buffer, None, (2, 2), color)
                self.assertEqual((count, overlap, ratio), (9, 0, 0.0))
                self.assertTrue(np.array_equal(buffer, expected))


class TestCompositeMany(unittest.TestCase):
    """composite_polygons, composite_lines and composite_sprites: a row of 3
    values or more for each item"""

    SPRITE = np.full((3, 3), 255, np.uint8)
    POINTS = np.array([[1, 1], [10, 2], [5, 9], [9, 9], [15, 10], [12, 15]])

    def _calls(self, as_lists=False):
        """(name, kernel name, a call drawing two items with colors, a pixel
        (x, y) of each item that no other item covers); the items as nested
        lists with as_lists"""

        def items(array):
            return array.tolist() if as_lists else array

        def polygons(buffer, colors, counters):
            composite_polygons(items(self.POINTS), items(np.array([[0, 1, 2], [3, 4, 5]])), None, buffer, None, colors, np.arange(2), *counters)

        def lines(buffer, colors, counters):
            composite_lines(items(np.array([[[1, 1], [10, 3]], [[2, 12], [14, 5]]])), buffer, None, colors, np.arange(2), *counters)

        def sprites(buffer, colors, counters):
            composite_sprites(self.SPRITE, items(np.array([[1, 1], [10, 10]])), buffer, None, colors, np.arange(2), *counters)

        return (
            ("composite_polygons", "_composite_polygons", polygons, ((5, 4), (12, 11))),
            ("composite_lines", "_composite_lines", lines, ((1, 1), (14, 5))),
            ("composite_sprites", "_composite_sprites", sprites, ((2, 2), (11, 11))),
        )

    @staticmethod
    def _counters():
        return np.zeros(2, int), np.zeros(2, int), np.zeros(2, float)

    def test_refuse_short_rows(self):
        """before their kernel runs, the buffer and counters untouched"""
        rng = np.random.default_rng(3)
        for name, kernel_name, call, _ in self._calls():
            for label, colors, shape in (
                ("rows of 2", rng.integers(1, 256, (2, 2)), (2, 2)),
                ("rows of 2, past 255", [[300, 0], [0, 255]], (2, 2)),
                ("rows of 0", np.zeros((2, 0)), (2, 0)),
                ("one row too few", rng.integers(1, 256, (1, 3)), (1, 3)),
                ("no rows", np.zeros((0, 3)), (0, 3)),
                ("one colour", np.array([255, 0, 0]), (3,)),
                ("one colour, a tuple", (255, 0, 0), (3,)),
                ("rows in rows", rng.integers(1, 256, (2, 1, 3)), (2, 1, 3)),
                ("rows of rows of 3", rng.integers(1, 256, (2, 3, 3)), (2, 3, 3)),
                ("int", 200, ()),
                ("rows whose .shape says (2, 3)", _MisreportedShape([[200], [150]], (2, 3)), (2, 1)),
            ):
                with self.subTest(function=name, colors=label):
                    buffer, counters = np.zeros((16, 16, 3), np.uint8), self._counters()
                    with mock.patch.object(_rasterize, kernel_name) as kernel, self.assertRaises(ValueError) as caught:
                        call(buffer, colors, counters)
                    self.assertFalse(kernel.called)
                    self.assertIn(f"for each of the 2 items, not shape {shape}", str(caught.exception))
                    self.assertFalse(buffer.any())
                    self.assertFalse(any(c.any() for c in counters))

    def test_refuse_items_of_other_dimensions(self):
        """items the colours cannot be counted against raise, naming them as
        given, before the kernel runs: one polygon, edge or offset not in a
        list, a number, or one dimension too many"""
        colors = np.full((1, 3), 255)
        calls  = {
            "_composite_polygons": lambda items, b, c: composite_polygons(self.POINTS, items, None, b, None, colors, np.arange(1), *c),
            "_composite_lines": lambda items, b, c: composite_lines(items, b, None, colors, np.arange(1), *c),
            "_composite_sprites": lambda items, b, c: composite_sprites(self.SPRITE, items, b, None, colors, np.arange(1), *c),
        }
        for kernel_name, items, message in (
            ("_composite_polygons", np.array([0, 1, 2]), "vertex_indices must have 2 dimensions, not shape (3,)"),
            ("_composite_polygons", 0, "vertex_indices must have 2 dimensions, not shape ()"),
            ("_composite_polygons", np.array([[[0], [1], [2]]]), "vertex_indices must have 2 dimensions, not shape (1, 3, 1)"),
            ("_composite_lines", np.array([[1, 1], [10, 3]]), "edges must have 3 dimensions, not shape (2, 2)"),
            ("_composite_lines", 3, "edges must have 3 dimensions, not shape ()"),
            ("_composite_lines", np.array([[[[1, 1], [10, 3]]]]), "edges must have 3 dimensions, not shape (1, 1, 2, 2)"),
            ("_composite_sprites", np.array([1, 1]), "offsets must have 2 dimensions, not shape (2,)"),
            ("_composite_sprites", 5, "offsets must have 2 dimensions, not shape ()"),
            ("_composite_sprites", np.array([[[1, 1]]]), "offsets must have 2 dimensions, not shape (1, 1, 2)"),
        ):
            with self.subTest(kernel=kernel_name, items=repr(items)):
                buffer, counters = np.zeros((16, 16, 3), np.uint8), self._counters()
                with mock.patch.object(_rasterize, kernel_name) as kernel, self.assertRaises(ValueError) as caught:
                    calls[kernel_name](items, buffer, counters)
                self.assertFalse(kernel.called)
                self.assertEqual(str(caught.exception), message)

    def test_take_their_items_as_lists(self):
        """points, vertex_indices, edges and offsets given as nested lists
        draw what the same arrays draw"""
        rows = np.array([[255, 40, 7], [7, 40, 255]])
        for (name, _, as_arrays, _), (_, _, as_lists, _) in zip(self._calls(), self._calls(as_lists=True)):
            with self.subTest(function=name):
                want = np.zeros((16, 16, 3), np.uint8), self._counters()
                as_arrays(want[0], rows, want[1])
                self.assertTrue(want[0].any())
                got = np.zeros((16, 16, 3), np.uint8), self._counters()
                as_lists(got[0], rows, got[1])
                for a, b in zip((want[0], *want[1]), (got[0], *got[1])):
                    self.assertTrue(np.array_equal(a, b))

    def test_draw_the_first_3_values_of_each_row(self):
        """row i colours item i, its first 3 values; extra rows are not drawn"""
        rows = np.array([[255, 40, 7], [7, 40, 255]])
        for name, kernel_name, call, pixels in self._calls():
            reference = None
            for label, colors in (
                ("rows of 3", rows),
                ("uint8 rows", rows.astype(np.uint8)),
                ("rows of 4", np.concatenate([rows, [[9], [9]]], axis=1)),
                ("more rows than items", np.concatenate([rows, [[1, 2, 3], [4, 5, 6]]])),
                ("rows, a list", rows.tolist()),
            ):
                with self.subTest(function=name, colors=label):
                    buffer, counters = np.zeros((16, 16, 3), np.uint8), self._counters()
                    call(buffer, colors, counters)
                    for (x, y), row in zip(pixels, rows):
                        self.assertEqual(buffer[y, x].tolist(), row.tolist())
                    drawn = (buffer, *counters)
                    if reference is None:
                        reference = drawn
                        self.assertTrue(all(int(c) > 0 for c in counters[0]))
                    for a, b in zip(reference, drawn):
                        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
