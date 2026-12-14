"""
A write of a mesh's fields drops the caches it leaves stale: a write of
``points`` what was worked out of the points (the BVHs ``raycast`` casts
through among them), a write of the faces every cache, a write of
``hard_edges`` what folds along them. ``sample`` and ``raycast`` then
answer as a fresh mesh made the same way does.
"""
import unittest

import numpy as np
from cgmath.geometry.mesh import MeshData

METHODS        = ("bilinear", "bezier", "gregory")
SAMPLE_FIELDS  = ("projections", "distances", "weights", "indices", "normals", "occluded", "uvs", "geometry")
RAYCAST_FIELDS = SAMPLE_FIELDS + ("hit",)


def quads(faces, points) -> MeshData:
    return MeshData(
        indices = np.array([i for face in faces for i in face], dtype=np.int32),
        counts  = np.array([len(face) for face in faces], dtype=np.int32),
        points  = np.array(points, dtype=np.float64),
    )


def cube() -> MeshData:
    points = [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    return quads([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]], points)


def ball(steps: int) -> MeshData:
    """the cube cut `steps` times, on the unit sphere: 24 quads for 1, 96 for 2, 384 for 3"""
    mesh = cube()
    mesh.subdivide(steps)
    points = np.asarray(mesh.points)
    return MeshData(indices=mesh.indices, counts=mesh.counts, points=points / np.linalg.norm(points, axis=1)[:, None])


def sheet(n: int) -> MeshData:
    """n x n quads, flat, x and z from 0 to n, every other one cut in two triangles"""
    points = [[x, 0.0, z] for z in range(n + 1) for x in range(n + 1)]
    faces  = []
    for z in range(n):
        for x in range(n):
            a, b, c, d = z * (n + 1) + x, (z + 1) * (n + 1) + x, (z + 1) * (n + 1) + x + 1, z * (n + 1) + x + 1
            faces += [[a, b, c], [a, c, d]] if (x + z) % 2 else [[a, b, c, d]]
    return quads(faces, points)


def hard(mesh: MeshData, every: int = 3) -> MeshData:
    mesh.hard_edges = np.array(mesh.e2v[::every], dtype=np.int32)
    return mesh


def queries(mesh: MeshData, count: int = 200, seed: int = 1) -> np.ndarray:
    rng    = np.random.default_rng(seed)
    points = np.asarray(mesh.points)
    low, high = points.min(axis=0), points.max(axis=0)
    return (low + high) / 2.0 + rng.uniform(-0.7, 0.7, size=(count, 3)) * (high - low + 0.1)


def rays(mesh: MeshData, count: int = 200, seed: int = 2):
    """from outside the box, aimed at points inside it"""
    rng    = np.random.default_rng(seed)
    points = np.asarray(mesh.points)
    low, high = points.min(axis=0), points.max(axis=0)
    middle, size = (low + high) / 2.0, float(np.max(high - low))
    out     = rng.normal(size=(count, 3))
    origins = middle + 1.5 * size * out / np.linalg.norm(out, axis=1)[:, None]
    return origins, middle + rng.uniform(-0.4, 0.4, size=(count, 3)) * (high - low) - origins


def warm(mesh: MeshData) -> None:
    """every cache the mesh can hold, filled"""
    found, (origins, directions) = queries(mesh, 20), rays(mesh, 20)
    for method in METHODS:
        for hard_edges in (True, False):
            mesh.sample(found, method=method, hard_edges=hard_edges)
            mesh.raycast(origins, directions, method=method, hard_edges=hard_edges)
    mesh.get_vertex_normals()
    mesh.get_edge_normals()
    mesh.get_edge_lengths()
    mesh.get_overlap_vertices()
    mesh.valid
    mesh.shell_points
    for name in ("bvh_bilinear", "bvh_bezier", "bvh_gregory"):
        getattr(mesh, name)


def assert_same(test, got, expected, fields):
    for name in fields:
        np.testing.assert_array_equal(getattr(got, name), getattr(expected, name), err_msg=name)
        test.assertEqual(np.asarray(getattr(got, name)).dtype, np.asarray(getattr(expected, name)).dtype, name)


class TestAWriteOfPointsReachesTheBvh(unittest.TestCase):
    """a mesh of more than 64 faces, cast on once, then moved by a write of
    its points: the rays at where it now is hit it"""

    def test_a_sheet_moved_to_the_side(self):
        # 0 of 100 hit with each method: the BVHs, built over the points
        # before the write, were kept, and the rays went through boxes where
        # the sheet was
        rng     = np.random.default_rng(2)
        origins = np.column_stack([rng.uniform(20.5, 29.5, 100), np.full(100, 50.0), rng.uniform(0.5, 9.5, 100)])
        for method in METHODS:
            with self.subTest(method=method):
                mesh = sheet(10)
                self.assertGreater(mesh.face_count, 64)
                mesh.raycast(origins - [20.0, 0.0, 0.0], np.array([0.0, -1.0, 0.0]), method=method)
                mesh.points = np.asarray(mesh.points) + [20.0, 0.0, 0.0]
                hits        = mesh.raycast(origins, np.array([0.0, -1.0, 0.0]), method=method)
                self.assertEqual(int(np.sum(hits.hit)), 100)
                np.testing.assert_allclose(hits.projections[:, 1], 0.0, atol=1e-12)

    def test_a_ball_moved(self):
        mesh = ball(3)
        origins, directions = rays(mesh)
        shift = np.array([10.0, 0.0, 0.0])
        for method in METHODS:
            with self.subTest(method=method):
                before = mesh.raycast(origins, directions, method=method)
                self.assertGreater(int(np.sum(before.hit)), 100)
                mesh.points = np.asarray(mesh.points) + shift
                after       = mesh.raycast(origins + shift, directions, method=method)
                np.testing.assert_array_equal(after.hit, before.hit)
                np.testing.assert_allclose(after.projections[after.hit], before.projections[before.hit] + shift, atol=1e-9)
                mesh.points = np.asarray(mesh.points) - shift


class TestEachWriteDropsWhatItLeavesStale(unittest.TestCase):
    """the caches each write drops, and those it keeps"""

    def held(self, mesh: MeshData) -> set:
        return {name for name in MeshData._STATE if mesh.__dict__.get(name) is not None}

    def test_a_write_of_points(self):
        mesh = hard(ball(3))
        warm(mesh)
        topology    = {name: mesh.__dict__[name] for name in ("_f2v", "_e2v", "_e2f", "_hard_groups")}
        mesh.points = np.asarray(mesh.points) * 2.0
        dropped = {
            "_face_normals", "_face_vertex_angles", "_edge_lengths", "_edge_normals", "_overlap_vertices",
            "_patch_normal_rows", "_degenerate_faces", "_valid", "_shell_points",
            "_bvh_bilinear", "_bvh_bezier", "_bvh_gregory",
        }
        self.assertEqual(self.held(mesh) & dropped, set())
        for name, value in topology.items():
            # the faces did not change: what was worked out of them alone stays
            self.assertIs(mesh.__dict__[name], value, name)

    def test_a_write_of_the_faces(self):
        for field in ("indices", "counts", "hole_faces", "hole_counts", "hole_indices"):
            with self.subTest(field=field):
                mesh = hard(ball(2))
                warm(mesh)
                setattr(mesh, field, getattr(mesh, field))
                self.assertEqual(self.held(mesh), set())

    def test_a_write_of_hard_edges(self):
        mesh = hard(ball(3))
        warm(mesh)
        kept            = {name: mesh.__dict__[name] for name in ("_f2v", "_face_normals", "_bvh_bilinear")}
        mesh.hard_edges = None
        self.assertEqual(self.held(mesh) & {"_hard_groups", "_patch_normal_rows", "_bvh_bezier", "_bvh_gregory"}, set())
        for name, value in kept.items():
            self.assertIs(mesh.__dict__[name], value, name)

    def test_a_write_of_the_stored_normals_drops_nothing(self):
        mesh = ball(3)
        warm(mesh)
        mesh.set_normals()
        before              = self.held(mesh)
        mesh.normals        = np.asarray(mesh.normals) * -1.0
        mesh.normal_indices = None
        self.assertEqual(self.held(mesh), before)
        self.assertIn("_bvh_bezier", before)


class TestAfterAWriteTheMeshAnswersAsAFreshOne(unittest.TestCase):
    """sample and raycast after a write, on a mesh cast on before it, give
    every field of a mesh made the same way and never cast on, bit for bit;
    64 faces or fewer (no BVH) and more"""

    def check(self, build, write):
        mesh, fresh = build(), build()
        warm(mesh)
        write(mesh)
        write(fresh)
        found, (origins, directions) = queries(fresh), rays(fresh)
        for method in METHODS:
            for hard_edges in (True, False):
                with self.subTest(method=method, hard_edges=hard_edges):
                    assert_same(
                        self,
                        mesh.sample(found, method=method, hard_edges=hard_edges),
                        fresh.sample(found, method=method, hard_edges=hard_edges),
                        SAMPLE_FIELDS,
                    )
                    assert_same(
                        self,
                        mesh.raycast(origins, directions, method=method, hard_edges=hard_edges),
                        fresh.raycast(origins, directions, method=method, hard_edges=hard_edges),
                        RAYCAST_FIELDS,
                    )

    def test_points_moved(self):
        def move(mesh):
            mesh.points = np.asarray(mesh.points) * [1.0, 1.3, 0.8] + [20.0, 0.0, 0.0]

        for label, build in (
            ("24 quads", lambda: ball(1)),
            ("384 quads", lambda: ball(3)),
            ("24 quads, hard edges", lambda: hard(ball(1))),
            ("384 quads, hard edges", lambda: hard(ball(3))),
            ("150 quads and triangles", lambda: sheet(10)),
        ):
            with self.subTest(mesh=label):
                self.check(build, move)

    def test_points_and_faces_of_another_mesh(self):
        def take(other):
            def write(mesh):
                made            = other()
                mesh.indices    = made.indices.copy()
                mesh.counts     = made.counts.copy()
                mesh.points     = made.points.copy()
                mesh.hard_edges = None if made.hard_edges is None else made.hard_edges.copy()
            return write

        for label, build, other in (
            ("24 quads to 150 faces", lambda: ball(1), lambda: sheet(10)),
            ("384 quads to 37 faces", lambda: hard(ball(3)), lambda: sheet(5)),
            ("150 faces to 384 quads, hard edges", lambda: sheet(10), lambda: hard(ball(3))),
        ):
            with self.subTest(mesh=label):
                self.check(build, take(other))

    def test_hard_edges_written(self):
        for label, build, pairs in (
            ("24 quads, none to some", lambda: ball(1), lambda mesh: mesh.e2v[::3]),
            ("384 quads, none to some", lambda: ball(3), lambda mesh: mesh.e2v[::3]),
            ("384 quads, some to others", lambda: hard(ball(3)), lambda mesh: mesh.e2v[::2]),
            ("384 quads, some to none", lambda: hard(ball(3)), lambda mesh: None),
        ):
            with self.subTest(mesh=label):
                self.check(build, lambda mesh: setattr(mesh, "hard_edges", pairs(mesh)))


if __name__ == "__main__":
    unittest.main()
