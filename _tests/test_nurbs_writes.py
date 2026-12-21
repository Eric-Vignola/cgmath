"""
A write of a NURBS surface's or curve's fields drops the caches it leaves
stale (``_STALE_AFTER``): the knots, the counts, the control vertices, the
evaluators, the arc length tables and the control point parameters worked
out of it. Every public read then answers as a new object made with the
written value does, bit for bit, whether the object was read before the
write or not; knots or weights a new object refuses at its first read are
refused at the next one.
"""
import copy
import pickle
import unittest
import warnings

import numpy as np
from cgmath.geometry.bspline import NurbsCurveData
from cgmath.geometry.bspline_patch import NurbsSurfaceData
from scipy.integrate import IntegrationWarning

KNOTS_U = (0.0, 0.0, 0.0, 0.7, 2.5, 4.0, 4.0, 4.0)       # 6 rows of degree 3
KNOTS_V = (1.0, 1.0, 1.5, 3.0, 4.0, 4.0)                 # 5 columns of degree 2
KNOTS   = (0.0, 0.0, 0.0, 1.0, 1.5, 4.0, 5.0, 5.0, 5.0)  # 7 control points of degree 3


def grid(nu: int, nv: int, seed: int = 0) -> np.ndarray:
    """a wavy control grid, nu by nv, a little noise on it"""
    rng = np.random.default_rng(seed)
    u, v = np.meshgrid(np.linspace(-3.0, 3.0, nu), np.linspace(-2.0, 2.0, nv), indexing="ij")
    return np.stack([u, v, np.sin(u) * np.cos(v)], axis=-1) + rng.normal(scale=0.05, size=(nu, nv, 3))


def chain(n: int, seed: int = 0) -> np.ndarray:
    """the control points of a bending chain, a little noise on them"""
    rng = np.random.default_rng(seed)
    t   = np.linspace(0.0, 1.0, n)
    return np.column_stack([t * 10.0, np.sin(t * 3.0) * 2.0, np.cos(t * 2.0)]) + rng.normal(scale=0.05, size=(n, 3))


def weights(shape, seed: int = 5) -> np.ndarray:
    """one weight per control point, from 0.5 to 1.5"""
    return 0.5 + np.random.default_rng(seed).random(shape)


def surface(**more) -> NurbsSurfaceData:
    """a cubic by quadratic patch over a 6 by 5 grid, open both ways, but for ``more``"""
    fields = {"points": grid(6, 5), "degree_u": 3, "degree_v": 2, "periodic_u": False, "periodic_v": False}
    fields.update(more)
    return NurbsSurfaceData(**fields)


def curve(**more) -> NurbsCurveData:
    """an open cubic over 7 control points, but for ``more``"""
    fields = {"points": chain(7), "degree": 3, "periodic": False}
    fields.update(more)
    return NurbsCurveData(**fields)


# (what, the fields before the write, the field written, a new copy of its value)
SURFACE_WRITES = (
    ("points moved", {}, "points", lambda: grid(6, 5, seed=9)),
    ("points of another count", {}, "points", lambda: grid(8, 7, seed=9)),
    ("degree_u from 3 to 2", {}, "degree_u", lambda: 2),
    ("degree_u from 3 to 1", {}, "degree_u", lambda: 1),
    ("degree_u from 3 to 2, periodic", {"periodic_u": True}, "degree_u", lambda: 2),
    ("degree_u from 3 to 2, both uniform", {"uniform_u": True, "uniform_v": True}, "degree_u", lambda: 2),
    ("degree_v from 2 to 3", {}, "degree_v", lambda: 3),
    ("periodic_u on", {}, "periodic_u", lambda: True),
    ("periodic_u on, weighted", {"weights": weights((6, 5))}, "periodic_u", lambda: True),
    ("periodic_u off", {"periodic_u": True}, "periodic_u", lambda: False),
    ("periodic_v on", {}, "periodic_v", lambda: True),
    ("periodic_v off", {"periodic_v": True}, "periodic_v", lambda: False),
    ("uniform_u on", {}, "uniform_u", lambda: True),
    ("uniform_u off", {"uniform_u": True}, "uniform_u", lambda: False),
    ("uniform_v on", {}, "uniform_v", lambda: True),
    ("uniform_v off", {"uniform_v": True}, "uniform_v", lambda: False),
    ("registered_u on", {"periodic_u": True}, "registered_u", lambda: True),
    ("registered_u on, uniform", {"periodic_u": True, "uniform_u": True}, "registered_u", lambda: True),
    ("registered_v on", {"periodic_v": True}, "registered_v", lambda: True),
    (
        "registered_v off, uniform",
        {"periodic_v": True, "uniform_v": True, "registered_v": True},
        "registered_v",
        lambda: False,
    ),
    ("arc_length_samples", {"uniform_u": True, "uniform_v": True}, "arc_length_samples", lambda: 37),
    ("knots_u set", {}, "knots_u", lambda: np.array(KNOTS_U)),
    ("knots_u cleared", {"knots_u": np.array(KNOTS_U)}, "knots_u", lambda: None),
    ("knots_v set", {}, "knots_v", lambda: np.array(KNOTS_V)),
    ("knots_v set, both uniform", {"uniform_u": True, "uniform_v": True}, "knots_v", lambda: np.array(KNOTS_V)),
    ("knots_v cleared", {"knots_v": np.array(KNOTS_V)}, "knots_v", lambda: None),
    ("weights set", {}, "weights", lambda: weights((6, 5))),
    ("weights set, both uniform", {"uniform_u": True, "uniform_v": True}, "weights", lambda: weights((6, 5))),
    ("weights changed", {"weights": weights((6, 5))}, "weights", lambda: weights((6, 5), seed=6)),
    ("weights cleared", {"weights": weights((6, 5))}, "weights", lambda: None),
    ("use_numba off", {}, "use_numba", lambda: False),
)

CURVE_WRITES = (
    ("points moved", {}, "points", lambda: chain(7, seed=9)),
    ("points of another count", {}, "points", lambda: chain(10, seed=9)),
    ("degree from 3 to 2", {}, "degree", lambda: 2),
    ("degree from 3 to 1", {}, "degree", lambda: 1),
    ("degree from 3 to 2, periodic", {"periodic": True}, "degree", lambda: 2),
    ("degree from 3 to 2, uniform", {"uniform": True}, "degree", lambda: 2),
    ("periodic on", {}, "periodic", lambda: True),
    ("periodic off", {"periodic": True}, "periodic", lambda: False),
    ("uniform on", {}, "uniform", lambda: True),
    ("uniform off", {"uniform": True}, "uniform", lambda: False),
    ("registered on", {"periodic": True}, "registered", lambda: True),
    ("registered on, uniform", {"periodic": True, "uniform": True}, "registered", lambda: True),
    ("arc_length_samples", {"uniform": True}, "arc_length_samples", lambda: 37),
    ("knots set", {}, "knots", lambda: np.array(KNOTS)),
    ("knots cleared", {"knots": np.array(KNOTS)}, "knots", lambda: None),
    ("weights set", {}, "weights", lambda: weights(7)),
    ("weights set, uniform", {"uniform": True}, "weights", lambda: weights(7)),
    ("weights set, periodic", {"periodic": True}, "weights", lambda: weights(7)),
    ("weights cleared", {"weights": weights(7)}, "weights", lambda: None),
    ("use_numba off", {}, "use_numba", lambda: False),
)


def outcome(read):
    """what a read gives, or the error it raises, as its type and message"""
    try:
        return read()
    except Exception as error:  # noqa: BLE001 -- the error itself is compared
        return (type(error), str(error))


def quiet(read):
    """``read`` with scipy's integration warning held back: the slow length
    of a degree-1 curve, kinked at each control point, subdivides as far as
    it may"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        return read()


def same(got, expected) -> bool:
    """bit for bit: arrays and numbers by value and dtype, NaN as NaN; tuples,
    lists, dicts and other objects part by part (a scipy spline by its knots
    and coefficients)"""
    if type(got) is not type(expected):
        return False
    if got is None or isinstance(got, (str, type)):
        return got == expected
    if isinstance(got, (tuple, list)):
        return len(got) == len(expected) and all(same(a, b) for a, b in zip(got, expected))
    if isinstance(got, dict):
        return got.keys() == expected.keys() and all(same(got[k], expected[k]) for k in got)
    if isinstance(got, (np.ndarray, np.generic, bool, int, float)):
        got, expected = np.asarray(got), np.asarray(expected)
        return (
            got.shape == expected.shape
            and got.dtype == expected.dtype
            and bool(np.array_equal(got, expected, equal_nan=got.dtype.kind in "fc"))
        )
    return same(vars(got), vars(expected))


def surface_reads(patch: NurbsSurfaceData, new: NurbsSurfaceData) -> dict:
    """every public read of ``patch``, at parameters and points taken from
    ``new``: inside each direction's range and outside an open one, points
    above the patch to sample, rays down onto it"""
    low_u, high_u = (0.0, 1.0) if new.uniform_u else new.domain_u
    low_v, high_v = (0.0, 1.0) if new.uniform_v else new.domain_v
    uu, vv        = np.meshgrid(np.linspace(low_u, high_u, 7), np.linspace(low_v, high_v, 6), indexing="ij")
    u, v          = uu.ravel(), vv.ravel()
    out_u   = np.r_[u, low_u - 0.3, high_u + 0.2]
    out_v   = np.r_[v, low_v - 0.1, high_v + 0.4]
    above   = new.evaluate(u[::3], v[::3]) + [0.0, 0.0, 0.3]
    sampled = ("points", "tangents", "params", "distances", "basis")
    cast    = ("points", "tangents", "params", "distances", "basis", "occluded", "hit")
    reads = (
        ("kv_u", lambda: patch.kv_u),
        ("kv_v", lambda: patch.kv_v),
        ("count_u", lambda: patch.count_u),
        ("count_v", lambda: patch.count_v),
        ("geometry_u", lambda: patch.geometry_u),
        ("geometry_v", lambda: patch.geometry_v),
        ("cv", lambda: patch.cv),
        ("domain_u", lambda: patch.domain_u),
        ("domain_v", lambda: patch.domain_v),
        ("total_length_u", lambda: patch.total_length_u),
        ("total_length_v", lambda: patch.total_length_v),
        ("length_u", lambda: patch.length_u),
        ("length_v", lambda: patch.length_v),
        ("get_length_u(fast=False)", lambda: quiet(lambda: patch.get_length_u(fast=False))),
        ("area", lambda: patch.area),
        ("control_point_params", lambda: patch.control_point_params),
        ("evaluate", lambda: patch.evaluate(u, v)),
        ("compute", lambda: patch.compute(out_u, out_v)),
        ("compute_fast", lambda: patch.compute_fast(out_u, out_v)),
        ("basis", lambda: patch.basis(u, v)),
        ("sample", lambda: [getattr(patch.sample(above), name) for name in sampled]),
        ("raycast", lambda: [getattr(patch.raycast(above + [0.0, 0.0, 2.0], [0.0, 0.0, -1.0]), name) for name in cast]),
        ("== a new patch", lambda: patch == new),
    )
    return {name: outcome(read) for name, read in reads}


def curve_reads(line: NurbsCurveData, new: NurbsCurveData) -> dict:
    """every public read of ``line``, at parameters and points taken from
    ``new``: inside its range and outside an open one, points beside it to
    sample"""
    low, high = (0.0, 1.0) if new.uniform else new.domain
    u       = np.linspace(low, high, 23)
    out     = np.r_[u, low - 0.3, high + 0.2]
    beside  = new.compute(u[::2])[0] + [0.0, 0.3, 0.0]
    sampled = ("points", "tangents", "params", "distances", "basis")
    reads = (
        ("kv", lambda: line.kv),
        ("count", lambda: line.count),
        ("geometry", lambda: line.geometry),
        ("cv", lambda: line.cv),
        ("domain", lambda: line.domain),
        ("total_length", lambda: line.total_length),
        ("length", lambda: line.length),
        ("get_length(fast=False)", lambda: quiet(lambda: line.get_length(fast=False))),
        ("control_point_params", lambda: line.control_point_params),
        ("compute", lambda: line.compute(out)),
        ("compute_fast", lambda: line.compute_fast(out)),
        ("basis", lambda: line.basis(u)),
        ("sample", lambda: [getattr(line.sample(beside), name) for name in sampled]),
        ("== a new curve", lambda: line == new),
    )
    return {name: outcome(read) for name, read in reads}


class _Writes(unittest.TestCase):
    """one write, on an object read through or never read, against a new
    object of the written fields"""

    make   = None  # builds the object from its fields
    reads  = None  # every public read, at parameters taken from the new object
    writes = ()

    def written(self, before: dict, name: str, value, read: bool):
        """the object written, read through first if ``read``, and a new one of the written fields"""
        made = type(self).make(**before)
        if read:
            type(self).reads(made, made)
        setattr(made, name, value())
        return made, type(self).make(**{**before, name: value()})

    def assert_reads(self, made, new) -> None:
        got      = type(self).reads(made, new)
        expected = type(self).reads(new, new)
        for name in expected:
            self.assertTrue(same(got[name], expected[name]), name)

    def check(self, *names: str, read: bool = True) -> None:
        for what, before, name, value in self.writes:
            if name in names:
                with self.subTest(what):
                    self.assert_reads(*self.written(before, name, value, read))


class TestSurfaceAfterAWrite(_Writes):
    """a patch read through, every cache filled, then one field written:
    every read as a new patch of the written fields gives it"""

    make   = staticmethod(surface)
    reads  = staticmethod(surface_reads)
    writes = SURFACE_WRITES

    def test_points(self):
        self.check("points")

    def test_degrees(self):
        self.check("degree_u", "degree_v")

    def test_wraps(self):
        self.check("periodic_u", "periodic_v")

    def test_uniform(self):
        self.check("uniform_u", "uniform_v")

    def test_registered(self):
        self.check("registered_u", "registered_v")

    def test_arc_length_samples(self):
        self.check("arc_length_samples")

    def test_knots(self):
        self.check("knots_u", "knots_v")

    def test_weights(self):
        self.check("weights")

    def test_use_numba(self):
        self.check("use_numba")

    def test_two_writes_a_read_between(self):
        patch = surface()
        surface_reads(patch, patch)
        patch.degree_u = 2
        patch.kv_u
        patch.knots_u = np.array([0.0, 0.0, 1.0, 1.5, 2.0, 3.0, 3.0])
        self.assert_reads(patch, surface(degree_u=2, knots_u=np.array([0.0, 0.0, 1.0, 1.5, 2.0, 3.0, 3.0])))

    def test_the_array_written_back(self):
        # a write inside the array is not seen; the array written back is
        patch = surface()
        surface_reads(patch, patch)
        patch.points[2, 3] += [0.0, 0.0, 1.5]
        patch.points = patch.points
        self.assert_reads(patch, surface(points=patch.points.copy()))


class TestSurfaceWrittenBeforeAnyRead(_Writes):
    """a patch written before anything was read: every read as a new patch
    of the written fields gives it"""

    make   = staticmethod(surface)
    reads  = staticmethod(surface_reads)
    writes = SURFACE_WRITES

    def test_each_write(self):
        self.check(*{name for _, _, name, _ in SURFACE_WRITES}, read=False)


class TestCurveAfterAWrite(_Writes):
    """a curve read through, every cache filled, then one field written:
    every read as a new curve of the written fields gives it"""

    make   = staticmethod(curve)
    reads  = staticmethod(curve_reads)
    writes = CURVE_WRITES

    def test_points(self):
        self.check("points")

    def test_degree(self):
        self.check("degree")

    def test_wrap(self):
        self.check("periodic")

    def test_uniform(self):
        self.check("uniform")

    def test_registered(self):
        self.check("registered")

    def test_arc_length_samples(self):
        self.check("arc_length_samples")

    def test_knots(self):
        self.check("knots")

    def test_weights(self):
        self.check("weights")

    def test_use_numba(self):
        self.check("use_numba")


class TestCurveWrittenBeforeAnyRead(_Writes):
    """a curve written before anything was read: every read as a new curve
    of the written fields gives it"""

    make   = staticmethod(curve)
    reads  = staticmethod(curve_reads)
    writes = CURVE_WRITES

    def test_each_write(self):
        self.check(*{name for _, _, name, _ in CURVE_WRITES}, read=False)


class TestEachWriteDropsWhatItLeavesStale(unittest.TestCase):
    """after a write, no cache ``_STALE_AFTER`` names for it holds a value,
    and every other one holds what a new object of the written fields builds"""

    def check(self, cls, make, reads, writes) -> None:
        for what, before, name, value in writes:
            with self.subTest(what):
                made = make(**before)
                reads(made, made)
                setattr(made, name, value())
                new = make(**{**before, name: value()})
                reads(new, new)
                stale = getattr(cls, "_STALE_AFTER", {}).get(name, frozenset())
                for cache in cls._STATE:
                    held = made.__dict__.get(cache)
                    if cache in stale:
                        self.assertIsNone(held, cache)
                    else:
                        self.assertTrue(same(held, new.__dict__.get(cache)), cache)

    def test_surface(self):
        self.check(NurbsSurfaceData, surface, surface_reads, SURFACE_WRITES)

    def test_curve(self):
        self.check(NurbsCurveData, curve, curve_reads, CURVE_WRITES)

    def test_nothing_is_cached_before_a_read(self):
        # the constructor and a load write every field before any cache
        # exists: there is nothing for them to drop
        patch = surface(uniform_u=True, knots_v=np.array(KNOTS_V), weights=weights((6, 5)))
        self.assertEqual({name for name in NurbsSurfaceData._STATE if name in patch.__dict__}, set())
        loaded = NurbsSurfaceData.from_dict(patch.to_dict())
        self.assertEqual({name for name in NurbsSurfaceData._STATE if name in loaded.__dict__}, set())


class TestRefusedAsANewOneRefuses(unittest.TestCase):
    """a value a new object refuses is refused the same way after a write:
    knots and weights at the next read, a grid of the wrong shape at the
    write itself, which then leaves the object as it was"""

    def first_read(self, made, new, read) -> None:
        got, expected = outcome(lambda: read(made)), outcome(lambda: read(new))
        self.assertIsInstance(expected, tuple)
        self.assertEqual(expected[0], ValueError)
        self.assertTrue(same(got, expected), f"{got!r} against {expected!r}")

    def test_surface_knots_and_weights(self):
        for what, name, value in (
            ("knots_u one short", "knots_u", lambda: np.array(KNOTS_U[:-1])),
            ("knots_v repeated past the degree", "knots_v", lambda: np.array([1.0, 1.0, 1.0, 3.0, 4.0, 4.0])),
            ("a weight of 0", "weights", lambda: np.where(np.eye(6, 5) > 0, 0.0, 1.0)),
            ("weights of another shape", "weights", lambda: weights((5, 5))),
        ):
            with self.subTest(what):
                patch = surface()
                surface_reads(patch, patch)
                setattr(patch, name, value())
                self.first_read(patch, surface(**{name: value()}), lambda item: item.evaluate(0.5, 0.5))

    def test_curve_knots_and_weights(self):
        for what, name, value in (
            ("knots one short", "knots", lambda: np.array(KNOTS[:-1])),
            ("a weight of 0", "weights", lambda: np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])),
            ("weights of another count", "weights", lambda: weights(5)),
        ):
            with self.subTest(what):
                line = curve()
                curve_reads(line, line)
                setattr(line, name, value())
                self.first_read(line, curve(**{name: value()}), lambda item: item.compute(0.5))

    def test_points_of_the_wrong_shape(self):
        for make, reads, flat in (
            (surface, surface_reads, np.zeros((6, 5))),
            (curve, curve_reads, np.zeros((7, 3, 1))),
        ):
            with self.subTest(make.__name__):
                made   = make()
                before = reads(made, made)
                with self.assertRaises(ValueError) as written:
                    made.points = flat
                with self.assertRaises(ValueError) as built:
                    make(points=flat)
                self.assertEqual(str(written.exception), str(built.exception))
                after = reads(made, made)
                for name in before:
                    self.assertTrue(same(after[name], before[name]), name)


class TestCopiesOfAWrittenObject(unittest.TestCase):
    """a written object copies, pickles and loads as a new one of its
    fields, caches left behind"""

    def test_copies(self):
        for made, new, reads in (
            (surface(), surface(degree_u=2, knots_v=np.array(KNOTS_V)), surface_reads),
            (curve(), curve(periodic=True, uniform=True), curve_reads),
        ):
            with self.subTest(type(made).__name__):
                reads(made, made)
                for name in ("degree_u", "knots_v") if isinstance(made, NurbsSurfaceData) else ("periodic", "uniform"):
                    setattr(made, name, copy.deepcopy(getattr(new, name)))
                expected = reads(new, new)
                for label, back in (
                    ("copy()", made.copy()),
                    ("copy.copy", copy.copy(made)),
                    ("copy.deepcopy", copy.deepcopy(made)),
                    ("pickle", pickle.loads(pickle.dumps(made))),
                    ("json", type(made).from_json(made.to_json())),
                ):
                    self.assertEqual({name for name in type(made)._STATE if name in back.__dict__}, set(), label)
                    self.assertEqual(back, made, label)
                    got = reads(back, new)
                    for name in expected:
                        self.assertTrue(same(got[name], expected[name]), f"{label}: {name}")


if __name__ == "__main__":
    unittest.main()
