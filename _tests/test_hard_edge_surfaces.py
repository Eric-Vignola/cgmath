"""MeshData.hard_edges as a fold in the surface subdivide, sample and raycast
work on.

A hard edge is fully sharp. Catmull-Clark gives it the rules an open border
has: the point made on it is its middle, a vertex on two sharp edges moves
along them alone and one on three or more stays; each hard edge is then the
two halves it is cut into, so the next pass keeps the fold. The curved
patches (BEZIER, GREGORY) take one normal a face corner, the normal of the
corners around a vertex that no hard edge parts, and on a hard edge the curve
leaves a vertex along the line the two faces' tangent planes share, so both
faces build one curve and fold along it. ``hard_edges=False`` gives the
result a mesh holding no hard edge gives.
"""

import unittest

import numpy as np
from cgmath.geometry import MorphData, SkinData
from cgmath.geometry.mesh import _subdivide_rows, MeshData
from cgmath.geometry.utils.main import subdivide_catmull_clark


def make(points, faces) -> MeshData:
    return MeshData(
        points  = np.asarray(points, dtype=np.float64),
        indices = np.concatenate([np.asarray(face, dtype=np.int32) for face in faces]),
        counts  = np.array([len(face) for face in faces], dtype=np.int32),
    )


def cube() -> MeshData:
    """a cube of side 2 about the origin, six quads facing out"""
    points = [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    return make(points, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])


def hard_cube() -> MeshData:
    """the cube, every edge hard"""
    mesh            = cube()
    mesh.hard_edges = mesh.e2v
    return mesh


def cylinder(sides: int = 16) -> MeshData:
    """radius 1 from z = 0 to z = 2, quads around, a fan of triangles on
    each cap; both rims hard"""
    turns  = np.arange(sides) * 2.0 * np.pi / sides
    ring   = np.stack([np.cos(turns), np.sin(turns)], axis=1)
    points = [[x, y, 0.0] for x, y in ring] + [[x, y, 2.0] for x, y in ring] + [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]
    faces, rims = [], []
    for i in range(sides):
        j = (i + 1) % sides
        faces += [[i, j, sides + j, sides + i], [2 * sides, j, i], [2 * sides + 1, sides + i, sides + j]]
        rims  += [[i, j], [sides + i, sides + j]]
    mesh            = make(points, faces)
    mesh.hard_edges = rims
    return mesh


def ball() -> MeshData:
    """the cube subdivided twice, round, 96 quads; one loop of hard edges
    around it, on the plane z = 0"""
    mesh = cube()
    mesh.subdivide(2)
    pairs           = np.asarray(mesh.e2v)
    flat            = np.abs(np.asarray(mesh.points)[pairs][:, :, 2]).max(axis=1) < 1e-9
    mesh.hard_edges = pairs[flat]
    return mesh


def sheet(hard=()) -> MeshData:
    """a bent open grid of 6 x 4 quads, (i, j) its point at column i, row j;
    ``hard`` the pairs of (i, j) points made hard"""
    nx, ny = 7, 5
    xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, nx), np.linspace(-1.0, 1.0, ny), indexing="ij")
    points = np.stack([xs.ravel(), ys.ravel(), 0.3 * np.sin(2.0 * xs.ravel()) * np.cos(ys.ravel())], axis=1)
    faces = [
        [i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1] for i in range(nx - 1) for j in range(ny - 1)
    ]
    mesh = make(points, faces)
    if hard:
        mesh.hard_edges = [[a[0] * ny + a[1], b[0] * ny + b[1]] for a, b in hard]
    return mesh


def triangles(mesh: MeshData) -> MeshData:
    """the mesh's quads each cut into two triangles, its hard edges kept"""
    faces = []
    for a, b, c, d in np.asarray(mesh.indices).reshape(-1, 4).tolist():
        faces += [[a, b, c], [a, c, d]]
    cut            = make(mesh.points, faces)
    cut.hard_edges = mesh.hard_edges
    return cut


def subdivided(mesh: MeshData, steps: int, **options) -> MeshData:
    held = mesh.copy()
    held.subdivide(steps, **options)
    return held


def soft(mesh: MeshData) -> MeshData:
    """a copy holding no hard edge"""
    held            = mesh.copy()
    held.hard_edges = None
    return held


def off_cube(points) -> float:
    """how far the farthest point is from the surface of the flat cube of side 2"""
    p       = np.abs(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    outside = np.linalg.norm(np.maximum(p - 1.0, 0.0), axis=1)
    inside  = np.where(p.max(axis=1) <= 1.0, 1.0 - p.max(axis=1), 0.0)
    return float(np.maximum(outside, inside).max())


def edge_set(mesh: MeshData) -> set:
    return {tuple(sorted(edge)) for edge in np.asarray(mesh.e2v).tolist()}


class TestCatmullClark(unittest.TestCase):
    """a hard edge takes the rules an open border has"""

    def test_the_cube_stays_the_flat_cube(self):
        mesh = subdivided(hard_cube(), 3)
        self.assertEqual(mesh.face_count, 6 * 4**3)
        self.assertLess(off_cube(mesh.points), 1e-12)
        self.assertGreater(off_cube(subdivided(soft(hard_cube()), 3).points), 0.3)

    def test_a_point_made_on_a_hard_edge_is_its_middle(self):
        mesh    = hard_cube()
        pairs   = np.asarray(mesh.e2v)
        after   = subdivided(mesh, 1)
        middles = np.asarray(after.points)[mesh.point_count + np.arange(len(pairs))]
        np.testing.assert_array_equal(middles, np.asarray(mesh.points)[pairs].mean(axis=1))

    def test_the_cylinder_keeps_its_caps_flat(self):
        mesh = subdivided(cylinder(), 2)
        z    = np.asarray(mesh.points)[:, 2]
        self.assertEqual((z.min(), z.max()), (0.0, 2.0))
        # every point a cap makes stays in its plane: as many as the cap
        # alone, subdivided as a mesh of its own, has
        sides = 16
        ring  = np.asarray(cylinder().points)[sides : 2 * sides]
        fan   = make(np.vstack([ring, [[0.0, 0.0, 2.0]]]), [[sides, i, (i + 1) % sides] for i in range(sides)])
        self.assertEqual(int((z == 2.0).sum()), subdivided(fan, 2).point_count)
        self.assertEqual(int((z == 0.0).sum()), subdivided(fan, 2).point_count)
        # soft, the rims round off and pull the cap's outer points down
        rounded = np.asarray(subdivided(soft(cylinder()), 2).points)[:, 2]
        self.assertLess(int((rounded == 2.0).sum()), subdivided(fan, 2).point_count // 2)

    def test_the_vertex_rules(self):
        """on two sharp edges: 3/4 of itself and 1/8 of each neighbour on
        them; on three or more: stays; on one hard edge: as with none"""
        cases = (
            ("an edge that ends at a vertex", (((2, 2), (3, 2)),), (2, 2), "soft"),
            ("a line of two edges", (((2, 2), (3, 2)), ((3, 2), (4, 2))), (3, 2), "along"),
            ("an edge that reaches an open border", (((0, 2), (1, 2)),), (0, 2), "stays"),
            ("three edges at a vertex", (((2, 2), (3, 2)), ((3, 2), (4, 2)), ((3, 2), (3, 3))), (3, 2), "stays"),
        )
        for label, hard, at, rule in cases:
            with self.subTest(label):
                mesh = sheet(hard)
                v    = at[0] * 5 + at[1]
                got  = np.asarray(subdivided(mesh, 1).points)[v]
                old  = np.asarray(mesh.points)
                if rule == "soft":
                    expected = np.asarray(subdivided(soft(mesh), 1).points)[v]
                elif rule == "stays":
                    expected = old[v]
                else:
                    expected = 0.75 * old[v] + 0.125 * (old[v - 5] + old[v + 5])
                np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-15)

    def test_a_hard_border_edge_changes_nothing(self):
        mesh = sheet((((0, 0), (1, 0)), ((1, 0), (2, 0)), ((0, 0), (0, 1))))
        np.testing.assert_allclose(subdivided(mesh, 2).points, subdivided(soft(mesh), 2).points, rtol=0.0, atol=1e-15)

    def test_the_hard_edges_after(self):
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder()), ("ball", ball()), ("triangles", triangles(sheet((((1, 2), (2, 2)), ((2, 2), (3, 2))))))):
            for steps in (1, 2):
                with self.subTest(label, steps=steps):
                    after = subdivided(mesh, steps)
                    pairs = np.asarray(after.hard_edges)
                    self.assertEqual(len(pairs), len(mesh.hard_edges) * 2**steps)
                    self.assertTrue(set(map(tuple, pairs.tolist())) <= edge_set(after))
                    self.assertEqual(after.get_face_vertex_normals().shape, (after.indices.size, 3))
        self.assertIsNone(subdivided(soft(hard_cube()), 2).hard_edges)
        np.testing.assert_array_equal(subdivided(hard_cube(), 0).hard_edges, hard_cube().hard_edges)

    def test_the_options_keep_the_hard_edges(self):
        mesh = sheet((((1, 2), (2, 2)), ((2, 2), (3, 2)), ((3, 2), (3, 3))))
        for options in ({"keep_borders": True}, {"keep_edges": True}, {"fit": True}):
            with self.subTest(**options):
                after = subdivided(mesh, 1, **options)
                self.assertEqual(len(after.hard_edges), 6)
                self.assertTrue(set(map(tuple, np.asarray(after.hard_edges).tolist())) <= edge_set(after))
        kept = subdivided(mesh, 1, keep_edges=True)
        np.testing.assert_array_equal(kept.points, subdivided(soft(mesh), 1, keep_edges=True).points)

    def test_hard_edges_false_is_the_mesh_with_none(self):
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder()), ("sheet", sheet((((0, 2), (1, 2)), ((1, 2), (2, 2)))))):
            for options in ({}, {"keep_borders": True}, {"keep_edges": True}):
                with self.subTest(label, **options):
                    off  = subdivided(mesh, 2, hard_edges=False, **options)
                    none = subdivided(soft(mesh), 2, **options)
                    np.testing.assert_array_equal(off.points, none.points)
                    np.testing.assert_array_equal(off.indices, none.indices)
                    self.assertIsNone(off.hard_edges)
        self.assertIsNone(subdivided(hard_cube(), 0, hard_edges=False).hard_edges)

    def test_the_kernel_takes_the_edges_by_number(self):
        mesh  = hard_cube()
        args  = (mesh.points, mesh.indices, mesh.counts, mesh.f2v, mesh.f2e, mesh.e2v, mesh.e2f, mesh.v2f, mesh.v2e)
        today = subdivide_catmull_clark(*args)
        for got in (subdivide_catmull_clark(*args, hard_edges=None), subdivide_catmull_clark(*args, hard_edges=[])):
            for a, b in zip(got, today):
                np.testing.assert_array_equal(a, b)
        sharp = subdivide_catmull_clark(*args, hard_edges=np.arange(12))
        np.testing.assert_array_equal(sharp[0], subdivided(mesh, 1).points)


class TestRecords(unittest.TestCase):
    """a skin and blend shape targets follow the mesh by the same rule"""

    METHODS = ("catmull-clark", "bilinear", "bezier", "gregory")

    def test_a_target_follows_its_mesh(self):
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder())):
            offsets = np.random.default_rng(3).normal(size=(mesh.point_count, 3)) * 0.1
            for method in self.METHODS:
                with self.subTest(label, method=method):
                    morph = MorphData(
                        offsets=offsets, indices=np.arange(mesh.point_count, dtype=np.int32), name="t", mesh_uuid=mesh.uuid
                    )
                    moved        = mesh.copy()
                    moved.points = np.asarray(mesh.points) + offsets
                    morph.subdivide(mesh, 2, method=method)
                    rest  = subdivided(mesh, 2, method=method)
                    dense = np.zeros_like(np.asarray(rest.points))
                    dense[np.asarray(morph.indices)] = np.asarray(morph.offsets)
                    expected = np.asarray(subdivided(moved, 2, method=method).points) - np.asarray(rest.points)
                    np.testing.assert_allclose(dense, expected, rtol=0.0, atol=1e-12)

    def test_skin_weights_still_sum_to_one(self):
        mesh    = cylinder()
        weights = np.random.default_rng(4).random((mesh.point_count, 3))
        weights /= weights.sum(axis=1, keepdims=True)
        for method in self.METHODS:
            with self.subTest(method=method):
                skin = SkinData(weights=weights.copy(), influences=["a", "b", "c"], mesh_uuid=mesh.uuid)
                skin.subdivide(mesh, 2, method=method)
                self.assertEqual(len(skin.weights), subdivided(mesh, 2, method=method).point_count)
                np.testing.assert_allclose(np.asarray(skin.weights).sum(axis=1), 1.0, rtol=0.0, atol=1e-12)

    def test_rows_are_blended_as_the_points(self):
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder()), ("sheet", sheet((((0, 2), (1, 2)), ((1, 2), (2, 2)))))):
            for options in ({}, {"keep_borders": True}, {"keep_edges": True}):
                with self.subTest(label, **options):
                    rows = _subdivide_rows(mesh, np.asarray(mesh.points), 2, "catmull-clark", **options)
                    np.testing.assert_array_equal(rows, subdivided(mesh, 2, **options).points)
                    rows = _subdivide_rows(mesh, np.asarray(mesh.points), 2, "catmull-clark", hard_edges=False, **options)
                    np.testing.assert_array_equal(rows, subdivided(soft(mesh), 2, **options).points)


if __name__ == "__main__":
    unittest.main()
