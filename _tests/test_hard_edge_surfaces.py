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
from cgmath.geometry import MorphData, MorphList, SkinData, SkinList
from cgmath.geometry._bilinear_surface import _quad_geometry
from cgmath.geometry.mesh import _subdivide_rows, MeshData, SampleMethod
from cgmath.geometry.resample import MeshDataResampler
from cgmath.geometry.utils.main import _patch_control_points, bezier_evaluate, bezier_vectors, subdivide_catmull_clark
from cgmath.render import look_at, render
from cgmath.render.raytracer import _generate_camera_rays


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


# --- the curved patches ---

CURVED = ("bezier", "gregory")

# where a quad's corners are in (u, v); a triangle is a quad whose last
# corner is its third, so its last side runs from (0, 1) to (0, 0)
CORNER_UV = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def rows_of(normals: np.ndarray, faces) -> np.ndarray:
    """the normals queries on ``faces`` read: a normal a vertex as it is, the
    12 a face of a folded patch a row a query"""
    return normals if normals.ndim == 2 else normals[np.asarray(faces)]


def along_edges(mesh: MeshData, method: str, steps: int = 9, hard_edges: bool = True) -> dict:
    """{(a, b): (points, unit normals)} of each face's patch along its side
    from vertex a to b, at ``steps`` places from a to b"""
    normals  = mesh._curve_normals(hard_edges)
    geometry = _quad_geometry(mesh.geometry)
    counts   = np.asarray(mesh.counts)
    starts   = np.cumsum(counts) - counts
    t        = np.linspace(0.0, 1.0, steps)[:, None]
    found    = {}
    for face, (start, count) in enumerate(zip(starts, counts)):
        corners = np.asarray(mesh.indices)[start : start + count].tolist()
        for k in range(count):
            first  = 3 if (count == 3 and k == 2) else k
            uv     = CORNER_UV[first] * (1.0 - t) + CORNER_UV[(first + 1) % 4] * t
            rows   = rows_of(normals, np.full(steps, face))
            at     = np.repeat(geometry[face : face + 1], steps, axis=0)
            points = bezier_evaluate(mesh.points, rows, at, uv, method=method)
            U, V = bezier_vectors(mesh.points, rows, at, uv, method=method)
            cross = np.cross(U, V)
            with np.errstate(divide="ignore", invalid="ignore"):  # none at a triangle's third corner
                cross /= np.linalg.norm(cross, axis=1, keepdims=True)
            found[(corners[k], corners[(k + 1) % count])] = (points, cross)
    return found


def joins(mesh: MeshData, method: str) -> tuple:
    """(gap, {(a, b): degrees}): how far apart the two faces of an edge put
    it, the worst edge; and the angle between the faces' normals along each
    edge with two faces, at its inner places (a triangle's patch has no
    normal of its own at its third corner)"""
    found = along_edges(mesh, method)
    gap, angles = 0.0, {}
    for (a, b), (points, normals) in found.items():
        if a < b and (b, a) in found:
            other_points, other_normals = found[(b, a)]
            gap            = max(gap, float(np.abs(points - other_points[::-1]).max()))
            dots           = np.einsum("ij,ij->i", normals[1:-1], other_normals[::-1][1:-1])
            angles[(a, b)] = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    return gap, angles


def queries(mesh: MeshData, count: int = 300, seed: int = 1, spread: float = 1.4) -> np.ndarray:
    centre = np.asarray(mesh.points).mean(axis=0)
    return centre + np.random.default_rng(seed).normal(size=(count, 3)) * spread


def rays(mesh: MeshData, count: int = 300, seed: int = 2) -> tuple:
    """rays from a sphere of radius 6 about the mesh toward its middle"""
    rng     = np.random.default_rng(seed)
    centre  = np.asarray(mesh.points).mean(axis=0)
    origins = rng.normal(size=(count, 3))
    origins *= 6.0 / np.linalg.norm(origins, axis=1, keepdims=True)
    origins += centre
    return origins, centre + rng.normal(size=(count, 3)) * 0.4 - origins


def patch_grid(mesh: MeshData, method: str, faces, cells: int = 8) -> np.ndarray:
    """points of the patches of ``faces`` on a (cells + 1) x (cells + 1) grid"""
    side     = np.linspace(0.0, 1.0, cells + 1)
    uv       = np.stack(np.meshgrid(side, side, indexing="ij"), axis=-1).reshape(-1, 2)
    faces    = np.repeat(np.asarray(faces), len(uv))
    geometry = _quad_geometry(mesh.geometry)[faces]
    return bezier_evaluate(mesh.points, rows_of(mesh._curve_normals(), faces), geometry, np.tile(uv, (len(faces) // len(uv), 1)), method=method)


def edge_variants() -> tuple:
    return (
        ("a hard edge that ends at a vertex", sheet((((2, 2), (3, 2)),))),
        ("a hard edge that reaches an open border", sheet((((0, 2), (1, 2)), ((1, 2), (2, 2))))),
        ("a hard edge on a border edge", sheet((((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (2, 1))))),
        ("a mesh of triangles", triangles(sheet((((1, 2), (2, 2)), ((2, 2), (3, 2)), ((3, 2), (3, 3)))))),
        ("the cube in triangles", triangles(hard_cube())),
    )


SAMPLE_FIELDS = ("projections", "distances", "weights", "indices", "normals", "occluded", "uvs", "geometry")


class TestPatches(unittest.TestCase):
    """BEZIER and GREGORY fold along the hard edges"""

    def test_the_cube_stays_the_flat_cube(self):
        for method in ("catmull-clark", "bilinear") + CURVED:
            with self.subTest("subdivide", method=method):
                self.assertLess(off_cube(subdivided(hard_cube(), 2, method=method).points), 1e-12)
        for method in CURVED:
            with self.subTest("sample and raycast", method=method):
                mesh = hard_cube()
                self.assertLess(off_cube(mesh.sample(queries(mesh), method=method).projections), 1e-12)
                hits = mesh.raycast(*rays(mesh), method=method, forward_only=False)
                self.assertGreater(int(hits.hit.sum()), 250)
                self.assertLess(off_cube(np.asarray(hits.projections)[hits.hit]), 1e-12)
                self.assertGreater(off_cube(soft(mesh).sample(queries(mesh), method=method).projections), 0.3)

    def test_the_cylinder_keeps_flat_caps_and_a_round_wall(self):
        mesh   = cylinder()
        counts = np.asarray(mesh.counts)
        caps, walls = np.flatnonzero(counts == 3), np.flatnonzero(counts == 4)
        for method in CURVED:
            with self.subTest(method=method):
                z = patch_grid(mesh, method, caps)[:, 2]
                self.assertLess(np.minimum(np.abs(z), np.abs(z - 2.0)).max(), 1e-12)
                radius = np.linalg.norm(patch_grid(mesh, method, walls)[:, :2], axis=1)
                self.assertGreaterEqual(radius.min(), 0.999)
                self.assertLessEqual(radius.max(), 1.0 + 1e-12)
                rounded = np.linalg.norm(patch_grid(soft(mesh), method, walls)[:, :2], axis=1)
                self.assertGreater(rounded.max(), 1.2)

    def test_both_faces_of_an_edge_make_one_curve(self):
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder()), ("ball", ball())):
            for method in CURVED:
                with self.subTest(label, method=method):
                    gap, angles = joins(mesh, method)
                    self.assertEqual(len(angles), len(mesh.e2v))
                    self.assertLess(gap, 1e-12)

    def test_gregory_shares_one_plane_along_a_soft_edge_and_folds_along_a_hard_one(self):
        for label, mesh, fold in (("cube", hard_cube(), 90.0), ("cylinder", cylinder(), 90.0), ("ball", ball(), None)):
            with self.subTest(label):
                hard = set(map(tuple, np.asarray(mesh.hard_edges).tolist()))
                _, angles = joins(mesh, "gregory")
                folds  = np.concatenate([angle for edge, angle in angles.items() if edge in hard])
                smooth = [angle for edge, angle in angles.items() if edge not in hard]
                if smooth:
                    self.assertLess(np.concatenate(smooth).max(), 1e-4)
                if fold is None:
                    self.assertGreater(folds.min(), 10.0)
                else:
                    np.testing.assert_allclose(folds, fold, rtol=0.0, atol=1e-6)


class TestMeshes(unittest.TestCase):
    """hard edges anywhere, on quads and on triangles"""

    def test_no_gap_and_no_error(self):
        for label, mesh in edge_variants():
            for method in CURVED:
                with self.subTest(label, method=method):
                    gap, _ = joins(mesh, method)
                    self.assertLess(gap, 1e-12)
                    mesh.sample(queries(mesh), method=method)
                    self.assertGreater(int(mesh.raycast(*rays(mesh), method=method).hit.sum()), 0)
                    self.assertEqual(subdivided(mesh, 1, method=method).hard_edges.shape[1], 2)

    def test_the_points_subdivide_makes_are_on_the_patches_sample_finds(self):
        """found to within the sampler's tolerance, tightened here: at its
        default (a step of 1e-8 of the face) a mesh of triangles is found to
        about 2e-9, with or without hard edges"""
        meshes = (("cube", hard_cube()), ("cylinder", cylinder()), ("ball", ball())) + edge_variants()
        for label, mesh in meshes:
            for method in CURVED:
                with self.subTest(label, method=method):
                    made  = subdivided(mesh, 2, method=method)
                    found = mesh.sample(np.asarray(made.points), method=method, iteration_tolerance=1e-13)
                    self.assertLess(np.asarray(found.distances).max(), 1e-9)

    def test_a_few_faces_with_their_rows_make_the_patches_of_the_whole_mesh(self):
        mesh     = ball()
        rows     = mesh._patch_normals()
        geometry = _quad_geometry(mesh.geometry)
        points   = np.ascontiguousarray(mesh.points, dtype=np.float64)
        some     = np.arange(5, 60, 7)
        for gregory in (False, True):
            whole = _patch_control_points(geometry, points, rows, gregory)
            np.testing.assert_array_equal(_patch_control_points(geometry[some], points, rows[some], gregory), whole[some])

    def test_rows_that_fold_nothing_make_the_patches_of_the_vertex_normals(self):
        """12 normals a face all its corners' vertex normals: the patches of
        the vertex normals, control point for control point"""
        mesh     = soft(ball())
        normals  = mesh.get_vertex_normals(angle_weighted=True, area_weighted=False)
        geometry = _quad_geometry(mesh.geometry)
        corners  = normals[geometry]
        rows     = np.concatenate([corners, corners[:, [0, 1, 3, 2, 0, 3, 1, 2]]], axis=1)
        points   = np.ascontiguousarray(mesh.points, dtype=np.float64)
        for gregory in (False, True):
            np.testing.assert_array_equal(
                _patch_control_points(geometry, points, rows, gregory), _patch_control_points(geometry, points, normals, gregory)
            )
        with self.assertRaises(ValueError):
            bezier_evaluate(points, rows[:5], geometry[:6], np.zeros((6, 2)))


class TestCuts(unittest.TestCase):
    """BILINEAR, BEZIER and GREGORY keep each hard edge as its pieces"""

    def test_the_hard_edges_after_a_cut(self):
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder()), ("triangles", edge_variants()[3][1])):
            for method in ("bilinear",) + CURVED:
                for steps in (1, 3):
                    with self.subTest(label, method=method, steps=steps):
                        after = subdivided(mesh, steps, method=method)
                        pairs = np.asarray(after.hard_edges)
                        self.assertEqual(len(pairs), len(mesh.hard_edges) * (steps + 1))
                        self.assertTrue(set(map(tuple, pairs.tolist())) <= edge_set(after))
                        # the pieces of each hard edge run from one of its ends to the other
                        ends, counted = np.unique(pairs, return_counts=True)
                        np.testing.assert_array_equal(np.setdiff1d(ends[counted % 2 == 1], np.unique(mesh.hard_edges)), [])
                        self.assertEqual(after.get_face_vertex_normals().shape, (after.indices.size, 3))
        flat = subdivided(cylinder(), 2, method="bilinear")
        np.testing.assert_array_equal(flat.points, subdivided(soft(cylinder()), 2, method="bilinear").points)
        np.testing.assert_array_equal(subdivided(cylinder(), 0, method="bezier").hard_edges, cylinder().hard_edges)


class TestHardEdgesFalse(unittest.TestCase):
    """hard_edges=False: the arrays of the same mesh holding none"""

    def test_subdivide_sample_and_raycast(self):
        meshes = (("cube", hard_cube()), ("cylinder", cylinder()), ("ball", ball()), ("triangles", edge_variants()[3][1]))
        for label, mesh in meshes:
            none = soft(mesh)
            for method in ("catmull-clark", "bilinear") + CURVED:
                with self.subTest(f"{label}, subdivide", method=method):
                    off = subdivided(mesh, 2, method=method, hard_edges=False)
                    np.testing.assert_array_equal(off.points, subdivided(none, 2, method=method).points)
                    np.testing.assert_array_equal(off.indices, subdivided(none, 2, method=method).indices)
                    self.assertIsNone(off.hard_edges)
            for method in ("bilinear",) + CURVED:
                with self.subTest(f"{label}, sample and raycast", method=method):
                    got, expected = mesh.sample(queries(mesh), method=method, hard_edges=False), none.sample(queries(mesh), method=method)
                    for field in SAMPLE_FIELDS:
                        np.testing.assert_array_equal(getattr(got, field), getattr(expected, field))
                    got      = mesh.raycast(*rays(mesh), method=method, forward_only=False, hard_edges=False)
                    expected = none.raycast(*rays(mesh), method=method, forward_only=False)
                    for field in SAMPLE_FIELDS + ("hit",):
                        np.testing.assert_array_equal(getattr(got, field), getattr(expected, field))

    def test_a_mesh_holding_no_hard_edge_curves_by_its_vertex_normals(self):
        mesh = soft(ball())
        self.assertIsNone(mesh._patch_normals())
        np.testing.assert_array_equal(mesh._curve_normals(), mesh.get_vertex_normals(angle_weighted=True, area_weighted=False))


class TestCaches(unittest.TestCase):
    """what is kept is dropped when what it is made of changes"""

    def test_a_write_of_hard_edges_is_read_by_the_next_raycast(self):
        mesh = ball()  # 96 faces: raycast keeps a BVH
        loop = mesh.hard_edges
        origins, directions = rays(mesh)
        for method in CURVED:
            with self.subTest(method=method):
                folded          = mesh.raycast(origins, directions, method=method)
                mesh.hard_edges = None
                expected        = soft(ball()).raycast(origins, directions, method=method)
                np.testing.assert_array_equal(mesh.raycast(origins, directions, method=method).projections, expected.projections)
                mesh.hard_edges = loop
                np.testing.assert_array_equal(mesh.raycast(origins, directions, method=method).projections, folded.projections)
                self.assertGreater(np.nanmax(np.abs(np.asarray(folded.projections) - np.asarray(expected.projections))), 0.01)

    def test_a_write_of_points_is_read_by_the_next_sample(self):
        """the cube sheared: its faces flat still, their normals others"""
        shear = np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0]])
        mesh  = hard_cube()
        mesh.sample(queries(mesh), method="bezier")
        mesh.points = np.asarray(mesh.points) @ shear
        found       = np.asarray(mesh.sample(queries(mesh), method="bezier").projections)
        self.assertLess(off_cube(found @ np.linalg.inv(shear)), 1e-12)


class TestFollowers(unittest.TestCase):
    """resample and the renderer curve a source by its hard edges"""

    def test_resample_onto_the_folded_source(self):
        source        = hard_cube()
        target        = subdivided(cube(), 2, method="bilinear")
        target.points = np.asarray(target.points) * 1.05
        for method in CURVED:
            with self.subTest(method=method):
                resampler = MeshDataResampler(source, target)
                self.assertLess(off_cube(resampler.resample_mesh(method=method).points), 1e-12)
                # a few faces of the source alone, closest point and rays
                faces   = np.array([0, 2, 4])
                normals = source._curve_normals()
                for directions in (None, -np.asarray(target.points)):
                    projections, _, hit = resampler._project_onto_faces(
                        np.asarray(target.points), faces, normals, directions=directions, method=SampleMethod(method)
                    )
                    self.assertTrue(set(np.unique(hit).tolist()) <= set(faces.tolist()))
                    self.assertLess(off_cube(projections), 1e-12)

    def test_the_frame_shows_the_folded_patches(self):
        camera = look_at((3.2, 2.4, 4.4), (0.0, 0.0, 0.0))
        size   = (32, 32)
        origins, directions = _generate_camera_rays(camera, 35.0, size[0], size[1])
        flat = hard_cube().raycast(origins, directions, method="bilinear")
        for method in CURVED:
            with self.subTest(method=method):
                frame = render(
                    mesh=hard_cube(), sample_method=method, camera_matrix=camera, angle_of_view=35.0, resolution=size, return_depth=True
                )
                hits = hard_cube().raycast(origins, directions, method=method)
                np.testing.assert_array_equal(~np.isnan(frame.depth), hits.hit.reshape(size[1], size[0]))
                np.testing.assert_allclose(frame.depth, hits.distances.reshape(size[1], size[0]), atol=1e-12)
                np.testing.assert_allclose(hits.distances[hits.hit], flat.distances[hits.hit], rtol=0.0, atol=1e-9)


# --- a slight fold, and one opened step by step ---

SIDE = 6  # a grid of SIDE x SIDE unit quads


def grid(hard, opened: float = 0.0, nudge: float = 0.0) -> MeshData:
    """SIDE x SIDE unit quads in the plane z = 0, the rows past y = 3 turned
    up about that line by ``opened`` radians, every point moved by up to
    ``nudge`` (a fixed draw); ``hard`` the pairs made hard"""
    points = []
    for y in range(SIDE + 1):
        for x in range(SIDE + 1):
            past = max(y - 3, 0)
            points.append([x, min(y, 3) + past * np.cos(opened), past * np.sin(opened)])
    points          = np.array(points) + np.random.default_rng(3).normal(size=(len(points), 3)) * nudge
    row             = SIDE + 1
    faces           = [[y * row + x, y * row + x + 1, (y + 1) * row + x + 1, (y + 1) * row + x] for y in range(SIDE) for x in range(SIDE)]
    mesh            = make(points, faces)
    mesh.hard_edges = hard
    return mesh


def hard_row(y, x0, x1) -> list:
    return [[y * (SIDE + 1) + x, y * (SIDE + 1) + x + 1] for x in range(x0, x1)]


def hard_column(x, y0, y1) -> list:
    return [[y * (SIDE + 1) + x, (y + 1) * (SIDE + 1) + x] for y in range(y0, y1)]


# a straight line of hard edges across the grid, along y = 3, and an L
LINES = (("a straight line", hard_row(3, 0, SIDE)), ("an L", hard_row(3, 0, 3) + hard_column(3, 3, SIDE)))


class TestStability(unittest.TestCase):
    """where the two normals of a hard edge all but meet, the line their
    planes share is all but undefined: the fold then follows the plane of
    their mean, and the surface moves as little as the points do"""

    def test_a_nudge_moves_the_folded_surface_as_little(self):
        for label, hard in LINES:
            for method in CURVED:
                with self.subTest(label, method=method):
                    still = subdivided(grid(hard), 3, method=method)
                    moved = subdivided(grid(hard, nudge=1e-6), 3, method=method)
                    self.assertLess(np.linalg.norm(np.asarray(moved.points) - np.asarray(still.points), axis=1).max(), 1e-5)

    def test_every_normal_is_found_on_a_nudged_sheet(self):
        rng     = np.random.default_rng(6)
        queries = np.column_stack([rng.random((200, 2)) * SIDE, rng.normal(size=200) * 0.5])
        for label, hard in LINES:
            mesh     = grid(hard, nudge=1e-6)
            rows     = mesh._patch_normals()
            geometry = _quad_geometry(mesh.geometry)
            for method in CURVED:
                with self.subTest(label, method=method):
                    found = mesh.sample(queries, method=method)
                    hits  = mesh.raycast(queries + [0.0, 0.0, 5.0], [0.0, 0.0, -1.0], method=method)
                    self.assertTrue(bool(hits.hit.all()))
                    for result in (found, hits):
                        self.assertTrue(np.isfinite(np.asarray(result.normals)).all())
                        faces = np.asarray(result.indices)
                        U, V = bezier_vectors(mesh.points, rows[faces], geometry[faces], np.asarray(result.uvs), method=method)
                        lengths = np.linalg.norm(np.cross(U, V), axis=1)
                        self.assertTrue(bool(np.isfinite(lengths).all()) and lengths.min() > 0.1)

    def test_a_flat_sheet_folds_nothing(self):
        for label, hard in LINES:
            for method in CURVED:
                with self.subTest(label, method=method):
                    mesh = grid(hard)
                    np.testing.assert_allclose(
                        subdivided(mesh, 3, method=method).points, subdivided(soft(mesh), 3, method=method).points, rtol=0.0, atol=1e-12
                    )

    def test_a_fold_opened_step_by_step_moves_the_surface_smoothly(self):
        """the rows past the line turned up from 0 to 60 degrees, a degree a
        step: no step moves the subdivided points more than the turn moves
        the farthest of them (3 units from the line, a degree: 0.052;
        measured 1.00 of it), and the hard edges' own part of the surface
        (the folded points less the soft ones) moves by under 2e-3 a step
        (measured 1.23e-3) and turns by a second difference under 1e-4
        (measured 2.2e-5). The fold line's rule alone jumped 0.14 at the
        first degree on the L."""
        turn = 3.0 * np.radians(1.0)
        for label, hard in LINES:
            for method in CURVED:
                with self.subTest(label, method=method):
                    folds, parts = [], []
                    for degrees in range(61):
                        mesh   = grid(hard, opened=np.radians(degrees))
                        folded = np.asarray(subdivided(mesh, 3, method=method).points)
                        folds.append(folded)
                        parts.append(folded - np.asarray(subdivided(mesh, 3, method=method, hard_edges=False).points))
                    folds, parts = np.array(folds), np.array(parts)
                    self.assertLess(np.linalg.norm(np.diff(folds, axis=0), axis=2).max(), 1.05 * turn)
                    self.assertLess(np.linalg.norm(np.diff(parts, axis=0), axis=2).max(), 2e-3)
                    self.assertLess(np.linalg.norm(parts[2:] - 2.0 * parts[1:-1] + parts[:-2], axis=2).max(), 1e-4)


class TestFollowersOptOut(unittest.TestCase):
    """a skin and blend shape targets take hard_edges=False with the mesh"""

    METHODS = ("catmull-clark", "bilinear", "bezier", "gregory")

    def test_a_skin_and_a_target_follow_a_mesh_subdivided_without_its_hard_edges(self):
        mesh    = cylinder()
        none    = soft(mesh)
        weights = np.random.default_rng(8).random((mesh.point_count, 3))
        weights /= weights.sum(axis=1, keepdims=True)
        offsets = np.random.default_rng(9).normal(size=(mesh.point_count, 3)) * 0.1
        ids     = np.arange(mesh.point_count, dtype=np.int32)
        for method in self.METHODS:
            with self.subTest(method=method):
                skins = [SkinData(weights=weights.copy(), influences=["a", "b", "c"], mesh_uuid=held.uuid) for held in (mesh, none, mesh)]
                skins[0].subdivide(mesh, 2, method=method, hard_edges=False)
                skins[1].subdivide(none, 2, method=method)
                SkinList([skins[2]]).subdivide(mesh, 2, method=method, hard_edges=False)
                np.testing.assert_array_equal(skins[0].weights, skins[1].weights)
                np.testing.assert_array_equal(skins[2].weights, skins[1].weights)

                morphs = [MorphData(offsets=offsets, indices=ids, name="t", mesh_uuid=held.uuid) for held in (mesh, none, mesh)]
                morphs[0].subdivide(mesh, 2, method=method, hard_edges=False)
                morphs[1].subdivide(none, 2, method=method)
                MorphList([morphs[2]]).subdivide(mesh, 2, method=method, hard_edges=False)
                for field in ("offsets", "indices"):
                    np.testing.assert_array_equal(getattr(morphs[0], field), getattr(morphs[1], field))
                    np.testing.assert_array_equal(getattr(morphs[2], field), getattr(morphs[1], field))
                # and by default they follow the hard edges, as the mesh does
                folded = MorphData(offsets=offsets, indices=ids, name="t", mesh_uuid=mesh.uuid)
                folded.subdivide(mesh, 2, method=method)
                count = subdivided(mesh, 2, method=method).point_count
                dense = np.zeros((2, count, 3))
                for at, morph in enumerate((folded, morphs[1])):
                    dense[at][np.asarray(morph.indices)] = np.asarray(morph.offsets)
                if method != "bilinear":
                    self.assertGreater(np.abs(dense[0] - dense[1]).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()
