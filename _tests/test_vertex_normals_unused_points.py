"""MeshData.get_vertex_normals on a mesh holding a point no face uses.

sum_vertex_normals sums a face corner's normal into the row of its point's
number, so each point's normal sits in its own row, wherever a point no face
uses is numbered; that point's row is NaN. It summed by the point's rank among
the points the faces use, which is its number only when no such point comes
before it: past one, every normal sat a row early, the last point used got
NaN, and the curved patches built from those rows went wrong (NaN points in a
Bezier or Gregory subdivide, wrong normals from sample and raycast, a
ZeroDivisionError from a Gregory sample).

Each case is checked against the same mesh without the point, bit for bit,
its rows mapped.
"""

import unittest

import numpy as np
from cgmath.geometry import MeshData

UNUSED = [3.25, -2.5, 4.0]
QUAD   = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [1.1, 1.0, 0.3], [0.0, 0.9, -0.1]]


def make(points, faces, hard=None) -> MeshData:
    mesh = MeshData(
        points  = np.asarray(points, dtype=np.float64),
        indices = np.concatenate([np.asarray(face, dtype=np.int32) for face in faces]),
        counts  = np.array([len(face) for face in faces], dtype=np.int32),
    )
    if hard is not None:
        mesh.hard_edges = hard
    return mesh


def cube() -> MeshData:
    points = [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    return make(points, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])


def ball() -> MeshData:
    """a cube subdivided twice, 96 quads, each point pushed in or out by up to a tenth"""
    mesh = cube()
    mesh.subdivide(2)
    points      = np.asarray(mesh.points, dtype=np.float64)
    points      = points / np.linalg.norm(points, axis=1, keepdims=True)
    mesh.points = points * (1.0 + 0.1 * np.random.default_rng(7).uniform(-1.0, 1.0, size=(len(points), 1)))
    return mesh


def cylinder(hard: bool = False) -> MeshData:
    """a tube of 6 quads, each end a fan of triangles about a pole; ``hard``: both rims hard"""
    sides  = 6
    points = [[np.cos(2 * np.pi * s / sides), np.sin(2 * np.pi * s / sides), z] for z in (-0.5, 0.5) for s in range(sides)]
    points = np.array(points + [[0.0, 0.0, -0.8], [0.0, 0.0, 0.8]])
    points += 0.05 * np.random.default_rng(11).uniform(-1.0, 1.0, size=points.shape)
    faces = [[s, (s + 1) % sides, (s + 1) % sides + sides, s + sides] for s in range(sides)]
    faces += [[12, (s + 1) % sides, s] for s in range(sides)]
    faces += [[13, sides + s, sides + (s + 1) % sides] for s in range(sides)]
    rims = [[s, (s + 1) % sides] for s in range(sides)] + [[sides + s, sides + (s + 1) % sides] for s in range(sides)]
    return make(points, faces, rims if hard else None)


def cut_ball() -> MeshData:
    """the ball with every third quad split into two triangles: 128 faces, 64 of them triangles"""
    mesh  = ball()
    faces = []
    at    = 0
    for k, count in enumerate(mesh.counts):
        face = [int(v) for v in mesh.indices[at : at + count]]
        at    += count
        faces += [face[:3], [face[0], face[2], face[3]]] if k % 3 == 0 else [face]
    return make(mesh.points, faces)


MESHES = {
    "cube":          cube,
    "ball":          ball,
    "cylinder":      cylinder,
    "hard cylinder": lambda: cylinder(hard=True),
    "lone quad":     lambda: make(QUAD, [[0, 1, 2, 3]]),
}


def with_unused(plain: MeshData, at: int) -> MeshData:
    """the mesh with a point no face uses inserted at row ``at``: each point at or after it numbered one more"""
    points  = np.insert(np.asarray(plain.points, dtype=np.float64), at, UNUSED, axis=0)
    indices = np.asarray(plain.indices)
    mesh    = MeshData(points=points, indices=(indices + (indices >= at)).astype(np.int32), counts=np.asarray(plain.counts).copy())
    if plain.hard_edges is not None:
        pairs           = np.asarray(plain.hard_edges, dtype=np.int64)
        mesh.hard_edges = pairs + (pairs >= at)
    return mesh


def renumbered(ids, at: int) -> np.ndarray:
    """vertex numbers of the plain mesh as the mesh with the point at ``at`` numbers them (-1 stays)"""
    ids = np.asarray(ids)
    return np.where(ids >= 0, ids + (ids >= at), ids).astype(ids.dtype)


def cases():
    """(label, the plain mesh, the row of the point no face uses, the mesh holding it), first, middle and last"""
    for name, build in MESHES.items():
        plain = build()
        count = plain.point_count
        for where, at in (("first", 0), ("middle", count // 2), ("last", count)):
            yield f"{name}, unused {where}", plain, at, with_unused(plain, at)


class TestVertexNormalRows(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.seterr, **np.seterr(invalid="ignore"))  # the unused point's 0 / 0

    def test_each_point_s_normal_is_in_its_own_row(self):
        """every weighting: each point a face uses has the normal it has
        without the point no face uses, bit for bit"""
        for label, plain, at, mesh in cases():
            used = renumbered(np.arange(plain.point_count), at)
            for angle in (True, False):
                for area in (True, False):
                    with self.subTest(label, angle_weighted=angle, area_weighted=area):
                        np.testing.assert_array_equal(
                            mesh.get_vertex_normals(angle, area)[used], plain.get_vertex_normals(angle, area)
                        )

    def test_the_point_no_face_uses_gets_no_normal(self):
        """its row is NaN, and no other row is"""
        for label, plain, at, mesh in cases():
            with self.subTest(label):
                np.testing.assert_array_equal(np.flatnonzero(np.isnan(mesh.get_vertex_normals()).any(axis=1)), [at])

    def test_a_row_by_point_number(self):
        """sum_vertex_normals sums each corner's row into its point's row:
        a hinge of two quads, the point no face uses first"""
        hinge = make(
            [UNUSED, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -1.0], [1.0, 1.0, -1.0]],
            [[1, 2, 3, 4], [2, 5, 6, 3]],
        )
        corners = np.repeat([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], 4, axis=0)
        half    = 0.5**0.5
        np.testing.assert_allclose(
            hinge.sum_vertex_normals(corners)[1:],
            [[0, 0, 1], [half, 0, half], [half, 0, half], [0, 0, 1], [1, 0, 0], [1, 0, 0]],
            atol=1e-15,
        )

    def test_a_mesh_with_no_unused_point_gives_what_it_gave(self):
        """with every point used, a point's number is its rank: the sum by
        rank, as it was summed before, bit for bit"""
        for name, build in MESHES.items():
            mesh = build()
            for angle in (True, False):
                for area in (True, False):
                    with self.subTest(name, angle_weighted=angle, area_weighted=area):
                        corners = mesh._get_weighted_corner_normals(angle, area)
                        _, rank = np.unique(mesh.indices, return_inverse=True)
                        summed = np.zeros((mesh.point_count, 3))
                        np.add.at(summed, rank, corners)
                        lengths = np.einsum("...i,...i", summed, summed) ** 0.5
                        np.testing.assert_array_equal(mesh.get_vertex_normals(angle, area), summed / lengths[:, None])


class TestCurvedPatchesWithUnusedPoint(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.seterr, **np.seterr(invalid="ignore"))

    def test_subdivide_bezier_and_gregory(self):
        """the point no face uses stays in its row, and every other point,
        the faces and the hard edges are the ones made without it"""
        for label, plain, at, mesh in cases():
            for method in ("bezier", "gregory"):
                for hard in (True, False):
                    for steps in (1, 2):
                        with self.subTest(label, method=method, hard_edges=hard, steps=steps):
                            one, two = plain.copy(), mesh.copy()
                            one.subdivide(steps, method=method, hard_edges=hard)
                            two.subdivide(steps, method=method, hard_edges=hard)
                            self.assertTrue(np.isfinite(np.asarray(two.points)).all())
                            np.testing.assert_array_equal(two.points,  np.insert(np.asarray(one.points), at, UNUSED, axis=0))
                            np.testing.assert_array_equal(two.indices, renumbered(one.indices, at))
                            np.testing.assert_array_equal(two.counts,  one.counts)
                            if one.hard_edges is not None:
                                np.testing.assert_array_equal(two.hard_edges, renumbered(one.hard_edges, at))

    def test_sample_and_raycast(self):
        """each method, hard edges both ways: every field the mesh without
        the point gives, bit for bit, the face points renumbered"""
        for label, plain, at, mesh in cases():
            rng    = np.random.default_rng(len(plain.indices))
            points = np.asarray(plain.points)
            query  = rng.uniform(points.min(axis=0) - 0.3, points.max(axis=0) + 0.3, size=(40, 3))
            aim    = points[rng.integers(0, plain.point_count, size=40)] - query
            for method in ("bilinear", "bezier", "gregory"):
                for hard in (True, False):
                    for kind in ("sample", "raycast"):
                        with self.subTest(label, kind=kind, method=method, hard_edges=hard):
                            if kind == "sample":
                                one = plain.sample(query, method=method, hard_edges=hard)
                                two = mesh.sample(query, method=method, hard_edges=hard)
                            else:
                                one = plain.raycast(query, aim, method=method, hard_edges=hard)
                                two = mesh.raycast(query, aim, method=method, hard_edges=hard)
                            names = ["projections", "distances", "weights", "indices", "uvs", "normals", "occluded"]
                            for name in names:
                                np.testing.assert_array_equal(getattr(two, name), getattr(one, name), err_msg=name)
                            np.testing.assert_array_equal(two.geometry, renumbered(one.geometry, at))


class TestSampleOnATriangleWithUnusedPointLast(unittest.TestCase):
    """sample blends a query's normal from the 4 rows of its face. A
    triangle's fourth, -1, reads the last row, NaN where the last point is
    one no face uses: it is zeroed, as raycast zeroes it, so the normal and
    the occluded flag come from the triangle's 3 corners."""

    def setUp(self):
        self.addCleanup(np.seterr, **np.seterr(invalid="ignore"))

    def test_a_quad_and_a_triangle(self):
        """above the triangle and below it, each method: the normal the
        mesh without the point gives, at unit length, and the flags"""
        points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [1.0, 1.0, 0.2], [0.0, 1.0, 0.0], [2.0, 0.5, 0.3]]
        faces  = [[0, 1, 2, 3], [1, 4, 2]]
        plain  = make(points, faces)
        mesh   = make(points + [[5.0, 5.0, 5.0]], faces)
        query  = np.array([[1.5, 0.5, 0.6], [1.5, 0.5, -0.5]])
        for method in ("bilinear", "bezier", "gregory"):
            with self.subTest(method=method):
                one = plain.sample(query, method=method)
                two = mesh.sample(query, method=method)
                np.testing.assert_array_equal(two.indices, [1, 1])
                np.testing.assert_array_equal(two.normals, one.normals)
                np.testing.assert_allclose(np.linalg.norm(two.normals, axis=1), 1.0, rtol=0.0, atol=1e-12)
                np.testing.assert_array_equal(two.occluded, [False, True])

    def test_a_ball_cut_into_triangles(self):
        """2,000 queries, each method: every normal finite and at unit
        length, and every field the mesh without the point gives, bit for
        bit"""
        plain = cut_ball()
        mesh  = with_unused(plain, plain.point_count)
        query = np.random.default_rng(3).uniform(-1.3, 1.3, size=(2000, 3))
        for method in ("bilinear", "bezier", "gregory"):
            with self.subTest(method=method):
                one = plain.sample(query, method=method)
                two = mesh.sample(query, method=method)
                self.assertTrue(np.isfinite(two.normals).all())
                np.testing.assert_allclose(np.linalg.norm(two.normals, axis=1), 1.0, rtol=0.0, atol=1e-12)
                for name in ["projections", "distances", "weights", "indices", "uvs", "normals", "occluded", "geometry"]:
                    np.testing.assert_array_equal(getattr(two, name), getattr(one, name), err_msg=name)


if __name__ == "__main__":
    unittest.main()
