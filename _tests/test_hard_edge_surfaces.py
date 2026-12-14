"""MeshData.hard_edges as a fold in the surface subdivide, sample and raycast
work on.

A hard edge is fully sharp. Catmull-Clark gives it the rules an open border
has: the point made on it is its middle, a vertex on two sharp edges moves
along them alone and one on three or more stays; each hard edge is then the
two halves it is cut into, so the next pass keeps the fold. The curved
patches (BEZIER, GREGORY) take one normal a face corner, the normal of the
corners around a vertex that no hard edge parts, and on a hard edge the curve
leaves a vertex along the line the two faces' tangent planes share, so both
faces build one curve and fold along it. The normal sample, raycast and the
renderer give a hit blends those corner normals of the face hit alone, with
every method, BILINEAR included, so it folds there too. ``hard_edges=False``
gives the result a mesh holding no hard edge gives. sample and raycast fold
by default; subdivide, and the skin, targets and materials that follow it,
fold only with ``hard_edges=True``: by default they give what
``hard_edges=False`` gives, and the mesh drops its hard edges. A material
takes the argument with its mesh; hard edges move points, never faces, so its
faces are the same either way.
"""

import inspect
import unittest

import numpy as np
from cgmath.geometry import MaterialData, MaterialList, MorphData, MorphList, SkinData, SkinList
from cgmath.geometry._bilinear_surface import _quad_geometry
from cgmath.geometry.mesh import _subdivide_rows, MeshData, SampleMethod, UVData
from cgmath.geometry.resample import MeshDataResampler
from cgmath.geometry.utils.main import _patch_control_points, bezier_evaluate, bezier_vectors, subdivide_catmull_clark
from cgmath.render import _tiles, look_at, render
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
        mesh = subdivided(hard_cube(), 3, hard_edges=True)
        self.assertEqual(mesh.face_count, 6 * 4**3)
        self.assertLess(off_cube(mesh.points), 1e-12)
        self.assertGreater(off_cube(subdivided(soft(hard_cube()), 3).points), 0.3)

    def test_a_point_made_on_a_hard_edge_is_its_middle(self):
        mesh    = hard_cube()
        pairs   = np.asarray(mesh.e2v)
        after   = subdivided(mesh, 1, hard_edges=True)
        middles = np.asarray(after.points)[mesh.point_count + np.arange(len(pairs))]
        np.testing.assert_array_equal(middles, np.asarray(mesh.points)[pairs].mean(axis=1))

    def test_the_cylinder_keeps_its_caps_flat(self):
        mesh = subdivided(cylinder(), 2, hard_edges=True)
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
                got  = np.asarray(subdivided(mesh, 1, hard_edges=True).points)[v]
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
        np.testing.assert_allclose(subdivided(mesh, 2, hard_edges=True).points, subdivided(soft(mesh), 2).points, rtol=0.0, atol=1e-15)

    def test_the_hard_edges_after(self):
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder()), ("ball", ball()), ("triangles", triangles(sheet((((1, 2), (2, 2)), ((2, 2), (3, 2))))))):
            for steps in (1, 2):
                with self.subTest(label, steps=steps):
                    after = subdivided(mesh, steps, hard_edges=True)
                    pairs = np.asarray(after.hard_edges)
                    self.assertEqual(len(pairs), len(mesh.hard_edges) * 2**steps)
                    self.assertTrue(set(map(tuple, pairs.tolist())) <= edge_set(after))
                    self.assertEqual(after.get_face_vertex_normals().shape, (after.indices.size, 3))
        self.assertIsNone(subdivided(soft(hard_cube()), 2, hard_edges=True).hard_edges)
        np.testing.assert_array_equal(subdivided(hard_cube(), 0, hard_edges=True).hard_edges, hard_cube().hard_edges)

    def test_the_options_keep_the_hard_edges(self):
        mesh = sheet((((1, 2), (2, 2)), ((2, 2), (3, 2)), ((3, 2), (3, 3))))
        for options in ({"keep_borders": True}, {"keep_edges": True}, {"method": "catmull-clark-fit"}):
            with self.subTest(**options):
                after = subdivided(mesh, 1, hard_edges=True, **options)
                self.assertEqual(len(after.hard_edges), 6)
                self.assertTrue(set(map(tuple, np.asarray(after.hard_edges).tolist())) <= edge_set(after))
        kept = subdivided(mesh, 1, keep_edges=True, hard_edges=True)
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
        np.testing.assert_array_equal(sharp[0], subdivided(mesh, 1, hard_edges=True).points)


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
                    morph.subdivide(mesh, 2, method=method, hard_edges=True)
                    rest  = subdivided(mesh, 2, method=method, hard_edges=True)
                    dense = np.zeros_like(np.asarray(rest.points))
                    dense[np.asarray(morph.indices)] = np.asarray(morph.offsets)
                    expected = np.asarray(subdivided(moved, 2, method=method, hard_edges=True).points) - np.asarray(rest.points)
                    np.testing.assert_allclose(dense, expected, rtol=0.0, atol=1e-12)

    def test_skin_weights_still_sum_to_one(self):
        mesh    = cylinder()
        weights = np.random.default_rng(4).random((mesh.point_count, 3))
        weights /= weights.sum(axis=1, keepdims=True)
        for method in self.METHODS:
            with self.subTest(method=method):
                skin = SkinData(weights=weights.copy(), influences=["a", "b", "c"], mesh_uuid=mesh.uuid)
                skin.subdivide(mesh, 2, method=method, hard_edges=True)
                self.assertEqual(len(skin.weights), subdivided(mesh, 2, method=method, hard_edges=True).point_count)
                np.testing.assert_allclose(np.asarray(skin.weights).sum(axis=1), 1.0, rtol=0.0, atol=1e-12)

    def test_rows_are_blended_as_the_points(self):
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder()), ("sheet", sheet((((0, 2), (1, 2)), ((1, 2), (2, 2)))))):
            for options in ({}, {"keep_borders": True}, {"keep_edges": True}):
                with self.subTest(label, **options):
                    rows = _subdivide_rows(mesh, np.asarray(mesh.points), 2, "catmull-clark", hard_edges=True, **options)
                    np.testing.assert_array_equal(rows, subdivided(mesh, 2, hard_edges=True, **options).points)
                    rows = _subdivide_rows(mesh, np.asarray(mesh.points), 2, "catmull-clark", hard_edges=False, **options)
                    np.testing.assert_array_equal(rows, subdivided(soft(mesh), 2, **options).points)


# --- the curved patches ---

CURVED = ("bezier", "gregory")
FIT    = "catmull-clark-fit"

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
                self.assertLess(off_cube(subdivided(hard_cube(), 2, method=method, hard_edges=True).points), 1e-12)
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
                    self.assertEqual(subdivided(mesh, 1, method=method, hard_edges=True).hard_edges.shape[1], 2)

    def test_the_points_subdivide_makes_are_on_the_patches_sample_finds(self):
        """found to within the sampler's tolerance, tightened here: at its
        default (a step of 1e-8 of the face) a mesh of triangles is found to
        about 2e-9, with or without hard edges"""
        meshes = (("cube", hard_cube()), ("cylinder", cylinder()), ("ball", ball())) + edge_variants()
        for label, mesh in meshes:
            for method in CURVED:
                with self.subTest(label, method=method):
                    made  = subdivided(mesh, 2, method=method, hard_edges=True)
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
                        after = subdivided(mesh, steps, method=method, hard_edges=True)
                        pairs = np.asarray(after.hard_edges)
                        self.assertEqual(len(pairs), len(mesh.hard_edges) * (steps + 1))
                        self.assertTrue(set(map(tuple, pairs.tolist())) <= edge_set(after))
                        # the pieces of each hard edge run from one of its ends to the other
                        ends, counted = np.unique(pairs, return_counts=True)
                        np.testing.assert_array_equal(np.setdiff1d(ends[counted % 2 == 1], np.unique(mesh.hard_edges)), [])
                        self.assertEqual(after.get_face_vertex_normals().shape, (after.indices.size, 3))
        flat = subdivided(cylinder(), 2, method="bilinear", hard_edges=True)
        np.testing.assert_array_equal(flat.points, subdivided(soft(cylinder()), 2, method="bilinear").points)
        np.testing.assert_array_equal(subdivided(cylinder(), 0, method="bezier", hard_edges=True).hard_edges, cylinder().hard_edges)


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

    def test_a_write_leaves_no_stale_normal(self):
        """after a write of hard_edges, of the points or of the faces, the
        hits and the normals they return are a fresh mesh's, made the same
        way: a write leaves no stale normal or BVH. Rays on the ball (96
        faces, cast through a BVH) and on the cylinder (48 faces, none)"""
        changes = (
            ("hard_edges written", lambda mesh, held: setattr(mesh, "hard_edges", None)),
            ("hard_edges written back", lambda mesh, held: setattr(mesh, "hard_edges", held)),
            ("points written", lambda mesh, held: setattr(mesh, "points", np.asarray(mesh.points) * [1.0, 1.3, 0.8])),
            ("faces changed", lambda mesh, held: mesh.triangulate(np.zeros(mesh.face_count, dtype=int))),
        )
        calls = (("ball", ball, "sample"), ("ball", ball, "raycast"), ("cylinder", cylinder, "sample"), ("cylinder", cylinder, "raycast"))
        for label, make, call in calls:
            for method in ("bilinear",) + CURVED:
                mesh, fresh = make(), make()
                held = mesh.hard_edges
                args = (queries(mesh),) if call == "sample" else rays(mesh)
                getattr(mesh, call)(*args, method=method)
                for change, write in changes:
                    with self.subTest(label, call=call, method=method, change=change):
                        write(mesh, held)
                        write(fresh, held)
                        twin = fresh.copy()
                        twin.reset_cached_data()
                        got, expected = getattr(mesh, call)(*args, method=method), getattr(twin, call)(*args, method=method)
                        np.testing.assert_array_equal(got.projections, expected.projections)
                        np.testing.assert_array_equal(got.normals,     expected.normals)
                        np.testing.assert_array_equal(got.occluded,    expected.occluded)
                        if call == "raycast":
                            np.testing.assert_array_equal(got.hit, expected.hit)
                self.assertIsNotNone(mesh.hard_edges)  # triangulate keeps them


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

    def test_the_bands_shade_by_the_normals_raycast_returns(self):
        """a band's hits are MeshData.raycast's, normals included, bit for
        bit, on a mesh holding hard edges (the ball: 96 faces, by its BVH)"""
        for label, mesh in (("cube", hard_cube()), ("ball", ball()), ("cylinder", cylinder())):
            origins, directions = rays(mesh, count=400)
            for method in ("bilinear",) + CURVED:
                with self.subTest(label, method=method):
                    entry = {"mesh": mesh, "uv": None, "sample_method": method, "twosided": True, "world_matrix": np.eye(4)}
                    hit, found = _tiles._cast_hits(_tiles._prepare(entry), origins, directions)
                    expected = mesh.raycast(origins, directions, method=method, forward_only=True)
                    np.testing.assert_array_equal(hit, expected.hit)
                    wanted = (expected.indices, expected.weights, expected.projections, expected.normals, expected.distances)
                    for got, want in zip(found, wanted):
                        self.assertEqual(got.tobytes(), np.asarray(want)[hit].tobytes())

    def test_the_hard_cube_renders_as_six_separate_faces(self):
        """every edge hard, the cube shades as a cube whose faces share no
        vertex, whose vertex normals are its face normals; soft, it does
        not. 160 x 120 samples: the threaded frame is cut into bands"""
        camera  = look_at((3.2, 2.4, 4.4), (0.0, 0.0, 0.0))
        options = {"camera_matrix": camera, "angle_of_view": 35.0, "resolution": (160, 120)}
        corners = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        apart   = make(np.asarray(cube().points)[np.concatenate(corners)], np.arange(24).reshape(6, 4))
        for method in ("bilinear",) + CURVED:
            for threads in (None, 4):
                with self.subTest(method=method, threads=threads):
                    frame    = render(mesh=hard_cube(), sample_method=method, threads=threads, **options).array
                    expected = render(mesh=apart, sample_method="bilinear", threads=threads, **options).array
                    np.testing.assert_allclose(frame, expected, rtol=0.0, atol=1e-6)
                    rounded = render(mesh=cube(), sample_method="bilinear", threads=threads, **options).array
                    self.assertGreater(np.abs(rounded - expected).max(), 0.05)


# --- the normal a hit returns ---

# a ray that grazes down onto the cube's top near its +x edge: a front-face hit
GRAZE = (np.array([[0.5, 0.1, 1.04]]), np.array([[1.0, 0.0, -0.1]]))


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def by_an_edge(count: int = 300, gap: float = 1e-7, seed: int = 5) -> tuple:
    """spots on the cube of side 2, each ``gap`` from an edge of the face it
    is on, and the outward normal of that face"""
    rng                 = np.random.default_rng(seed)
    rows                = np.arange(count)
    axis                = rng.integers(0, 3, count)
    sign                = rng.choice([-1.0, 1.0], count)
    spots               = rng.uniform(-1.0, 1.0, (count, 3))
    beside              = (axis + rng.integers(1, 3, count)) % 3
    spots[rows, beside] = rng.choice([-1.0, 1.0], count) * (1.0 - gap)
    spots[rows, axis]   = sign
    normals             = np.zeros((count, 3))
    normals[rows, axis] = sign
    return spots, normals


def blended(mesh: MeshData, result) -> np.ndarray:
    """the rule: each hit's face's own 4 corner normals, blended by its weights, at unit length"""
    rows = mesh._patch_normals()[np.asarray(result.indices), :4]
    return unit(np.einsum("nk,nkd->nd", np.asarray(result.weights), rows))


def across_edges(mesh: MeshData, method: str, hard_edges: bool = True, step: float = 1e-5) -> tuple:
    """the normals raycast returns just inside each face of each edge with a
    face on both sides, at 5 places along it, ``step`` in (u, v) from it, as
    (normals (edges, 2, 5, 3), hit faces (edges, 2, 5), faces aimed at, the
    angle in degrees between the two faces' own corner normals blended at
    the edge, (edges, 5), and whether each edge is hard). For a quad mesh
    round about the origin."""
    rows     = mesh._patch_normals()
    curve    = mesh._curve_normals(hard_edges)
    points   = np.asarray(mesh.points)
    geometry = _quad_geometry(mesh.geometry)
    hard     = set(map(tuple, np.asarray(mesh.hard_edges).tolist()))
    t        = np.linspace(0.1, 0.9, 5)[:, None]
    spots, aimed, folds, kinds = [], [], [], []
    for (a, b), pair in zip(np.asarray(mesh.e2v).tolist(), np.asarray(mesh.e2f).tolist()):
        if min(pair) < 0:
            continue
        sides = []
        for face in pair:
            corners = geometry[face].tolist()
            k, j = corners.index(a), corners.index(b)
            uv     = CORNER_UV[k] * (1.0 - t) + CORNER_UV[j] * t
            inward = 0.5 - uv
            uv     = uv + step * inward / np.linalg.norm(inward, axis=1, keepdims=True)
            at     = np.repeat(geometry[face : face + 1], len(t), axis=0)
            if method == "bilinear":
                u, v = uv[:, :1], uv[:, 1:]
                weights = np.hstack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v])
                spots.append(np.einsum("nk,nkd->nd", weights, points[at]))
            else:
                spots.append(bezier_evaluate(points, rows_of(curve, np.full(len(t), face)), at, uv, method=method))
            aimed.append(np.full(len(t), face))
            sides.append(unit(rows[face, k] * (1.0 - t) + rows[face, j] * t))
        folds.append(np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", *sides), -1.0, 1.0))))
        kinds.append((min(a, b), max(a, b)) in hard)
    spots = np.concatenate(spots)
    out   = unit(spots)
    hits  = mesh.raycast(spots + 0.2 * out, -out, method=method, hard_edges=hard_edges)
    shape = (len(folds), 2, len(t))
    return np.asarray(hits.normals).reshape(shape + (3,)), np.asarray(hits.indices).reshape(shape), np.concatenate(aimed).reshape(shape), np.array(folds), np.array(kinds)


class TestHitNormals(unittest.TestCase):
    """the normal a hit returns blends its own face's corner normals, so it
    folds along a hard edge where the surface does, BILINEAR included"""

    METHODS = ("bilinear",) + CURVED

    def test_the_cube_returns_each_face_its_own_normal(self):
        """every edge hard: the face's normal, to the last bit here, also a
        ten-millionth from an edge; soft, the normals lean"""
        spots, outward = by_an_edge()
        for label, mesh in (("cube", hard_cube()), ("the cube in triangles", triangles(hard_cube()))):
            faces = mesh.get_face_normals()
            for method in self.METHODS:
                with self.subTest(label, method=method):
                    for found in (mesh.sample(queries(mesh), method=method), mesh.sample(spots + 1e-3 * outward, method=method)):
                        np.testing.assert_allclose(found.normals, faces[found.indices], rtol=0.0, atol=1e-12)
                    for hits in (mesh.raycast(*rays(mesh), method=method, forward_only=False), mesh.raycast(spots + outward, -outward, method=method)):
                        self.assertGreater(int(hits.hit.sum()), 250)
                        np.testing.assert_allclose(hits.normals[hits.hit], faces[hits.indices[hits.hit]], rtol=0.0, atol=1e-12)
                    near = mesh.raycast(spots + outward, -outward, method=method)
                    np.testing.assert_allclose(near.projections, spots, rtol=0.0, atol=1e-12)
                    leaning = soft(mesh).raycast(spots + outward, -outward, method=method)
                    self.assertGreater(np.abs(leaning.normals - outward).max(), 0.5)

    def test_a_loop_of_hard_edges_folds_the_normal_there_alone(self):
        """the ball: across a soft edge the two faces' normals meet (they
        part by the step in from the edge, measured 4.6e-4 degrees); across
        the hard loop they part by the fold (20.1 degrees or more), each
        face's own corner normals blended at the edge (measured 2.1e-4 off);
        hard_edges=False: the loop meets as a soft edge does"""
        mesh = ball()
        for method in self.METHODS:
            with self.subTest(method=method):
                normals, hit, aimed, folds, hard = across_edges(mesh, method)
                np.testing.assert_array_equal(hit, aimed)
                angles = np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", normals[:, 0], normals[:, 1]), -1.0, 1.0)))
                self.assertEqual(int(hard.sum()), len(mesh.hard_edges))
                self.assertLess(angles[~hard].max(), 1e-3)
                self.assertGreater(angles[hard].min(), 20.0)
                np.testing.assert_allclose(angles[hard], folds[hard], rtol=0.0, atol=1e-3)
                normals, hit, aimed, _, _ = across_edges(mesh, method, hard_edges=False)
                np.testing.assert_array_equal(hit, aimed)
                angles = np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", normals[:, 0], normals[:, 1]), -1.0, 1.0)))
                self.assertLess(angles.max(), 1e-3)

    def test_the_normal_is_the_blend_of_its_face_s_corner_normals(self):
        """at unit length and finite, on quads and triangles (a triangle's
        fourth corner its third), and the occluded flag made from it"""
        meshes = (("cylinder", cylinder()), ("ball", ball()), ("sheet in triangles", edge_variants()[3][1]), ("nudged L", grid(LINES[1][1], nudge=1e-6)))
        for label, mesh in meshes:
            for method in self.METHODS:
                with self.subTest(label, method=method):
                    found = mesh.sample(queries(mesh, count=400), method=method)
                    np.testing.assert_allclose(found.normals, blended(mesh, found), rtol=0.0, atol=1e-15)
                    q = queries(mesh, count=400)
                    np.testing.assert_array_equal(found.occluded, np.einsum("ij,ij->i", found.projections - q, found.normals) > 0)
                    origins, directions = rays(mesh, count=400)
                    hits = mesh.raycast(origins, directions, method=method, forward_only=False)
                    on   = hits.hit
                    np.testing.assert_allclose(hits.normals[on], blended(mesh, hits)[on], rtol=0.0, atol=1e-15)
                    np.testing.assert_array_equal(hits.occluded[on], np.einsum("ij,ij->i", directions, hits.normals)[on] < 0)
                    np.testing.assert_array_equal(hits.normals[~on], 0.0)
                    for normals in (found.normals, hits.normals[on]):
                        self.assertTrue(bool(np.isfinite(normals).all()))
                        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, rtol=0.0, atol=1e-15)

    def test_bilinear_finds_the_same_points(self):
        """BILINEAR's points do not change with hard edges: only the
        normals and the occluded flags do"""
        for label, mesh in (("cube", hard_cube()), ("cylinder", cylinder()), ("ball", ball())):
            with self.subTest(label):
                folded, flat = mesh.sample(queries(mesh)), soft(mesh).sample(queries(mesh))
                for field in ("projections", "distances", "weights", "indices", "uvs", "geometry"):
                    np.testing.assert_array_equal(getattr(folded, field), getattr(flat, field))
                self.assertGreater(np.abs(folded.normals - flat.normals).max(), 0.01)
                folded = mesh.raycast(*rays(mesh), forward_only=False)
                flat   = soft(mesh).raycast(*rays(mesh), forward_only=False)
                for field in ("projections", "distances", "weights", "indices", "uvs", "geometry", "hit"):
                    np.testing.assert_array_equal(getattr(folded, field), getattr(flat, field))
                self.assertGreater(np.abs(folded.normals - flat.normals).max(), 0.01)

    def test_the_occluded_flag_follows_the_normal(self):
        """a ray grazing down onto the hard cube's top near an edge hits its
        front: the face's normal says so, the normal blended across the edge
        says it is a back face"""
        mesh = hard_cube()
        for method in self.METHODS:
            with self.subTest(method=method):
                hit = mesh.raycast(*GRAZE, method=method)
                np.testing.assert_array_equal(hit.normals, [[0.0, 0.0, 1.0]])
                self.assertTrue(bool(hit.occluded[0]))
                self.assertFalse(bool(mesh.raycast(*GRAZE, method=method, hard_edges=False).occluded[0]))

    def test_the_stored_normals_are_not_read(self):
        mesh = hard_cube()
        mesh.set_normals(hard_edges=[])  # every edge soft: one normal a vertex, leaning
        for method in self.METHODS:
            with self.subTest(method=method):
                found = mesh.sample(queries(mesh), method=method)
                np.testing.assert_allclose(found.normals, mesh.get_face_normals()[found.indices], rtol=0.0, atol=1e-12)

    def test_the_fit_s_mesh_folds_the_normal_at_the_hard_edges_it_keeps(self):
        """after subdivide(method="catmull-clark-fit"), 1 and 2 steps, which
        holds the points given and keeps the halves of each hard edge: across
        a kept hard edge the normals part by the fold (11.7 degrees or more
        on the ball, 90 on the cylinder's rims), each face's own corner
        normals blended at the edge (measured 5.8e-5 degrees off); across a
        soft edge they meet (2.7e-4 degrees apart at most); every normal is
        the blend of its face's corner normals, at unit length;
        hard_edges=False meets everywhere (8.1e-4 degrees at most)"""
        centred        = cylinder()
        centred.points = np.asarray(centred.points) - [0.0, 0.0, 1.0]  # across_edges aims from the origin
        for label, mesh, fold in (("ball", ball(), 10.0), ("cylinder", centred, 89.0)):
            for steps in (1, 2):
                fitted = subdivided(mesh, steps, method=FIT, hard_edges=True)
                given  = np.asarray(mesh.points)
                self.assertLess(np.abs(np.asarray(fitted.points)[: len(given)] - given).max(), 1e-12)
                self.assertGreater(np.abs(np.asarray(fitted.points) - np.asarray(subdivided(mesh, steps, hard_edges=True).points)).max(), 1e-2)
                self.assertEqual(len(fitted.hard_edges), len(mesh.hard_edges) * 2**steps)
                for method in self.METHODS:
                    with self.subTest(label, steps=steps, method=method):
                        normals, hit, aimed, folds, hard = across_edges(fitted, method)
                        np.testing.assert_array_equal(hit, aimed)
                        angles = np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", normals[:, 0], normals[:, 1]), -1.0, 1.0)))
                        self.assertEqual(int(hard.sum()), len(fitted.hard_edges))
                        self.assertLess(angles[~hard].max(), 1e-3)
                        self.assertGreater(angles[hard].min(), fold)
                        np.testing.assert_allclose(angles[hard], folds[hard], rtol=0.0, atol=1e-3)
                        normals, hit, aimed, _, _ = across_edges(fitted, method, hard_edges=False)
                        np.testing.assert_array_equal(hit, aimed)
                        angles = np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", normals[:, 0], normals[:, 1]), -1.0, 1.0)))
                        self.assertLess(angles.max(), 2e-3)
                        found = fitted.sample(queries(fitted, count=400), method=method)
                        hits  = fitted.raycast(*rays(fitted, count=400), method=method, forward_only=False)
                        on    = hits.hit
                        self.assertGreater(int(on.sum()), 300)
                        np.testing.assert_allclose(found.normals, blended(fitted, found), rtol=0.0, atol=1e-15)
                        np.testing.assert_allclose(hits.normals[on], blended(fitted, hits)[on], rtol=0.0, atol=1e-15)
                        for normals in (found.normals, hits.normals[on]):
                            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, rtol=0.0, atol=1e-15)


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
                    still = subdivided(grid(hard), 3, method=method, hard_edges=True)
                    moved = subdivided(grid(hard, nudge=1e-6), 3, method=method, hard_edges=True)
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
                        subdivided(mesh, 3, method=method, hard_edges=True).points, subdivided(soft(mesh), 3, method=method).points, rtol=0.0, atol=1e-12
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
                        folded = np.asarray(subdivided(mesh, 3, method=method, hard_edges=True).points)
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
                # by default they follow the mesh without its hard edges, as
                # the mesh subdivides; with hard_edges=True they follow them
                plain = MorphData(offsets=offsets, indices=ids, name="t", mesh_uuid=mesh.uuid)
                plain.subdivide(mesh, 2, method=method)
                for field in ("offsets", "indices"):
                    np.testing.assert_array_equal(getattr(plain, field), getattr(morphs[1], field))
                folded = MorphData(offsets=offsets, indices=ids, name="t", mesh_uuid=mesh.uuid)
                folded.subdivide(mesh, 2, method=method, hard_edges=True)
                count = subdivided(mesh, 2, method=method, hard_edges=True).point_count
                dense = np.zeros((2, count, 3))
                for at, morph in enumerate((folded, morphs[1])):
                    dense[at][np.asarray(morph.indices)] = np.asarray(morph.offsets)
                if method != "bilinear":
                    self.assertGreater(np.abs(dense[0] - dense[1]).max(), 1e-6)


# --- materials ---


def mixed_cube() -> MeshData:
    """the cube, three of its faces cut into two triangles each: triangles
    and quads, every face flat; its 12 edges hard, the cuts soft"""
    whole = hard_cube()
    faces = []
    for face, (a, b, c, d) in enumerate(np.asarray(whole.indices).reshape(-1, 4).tolist()):
        faces += [[a, b, c], [a, c, d]] if face % 2 == 0 else [[a, b, c, d]]
    mesh            = make(whole.points, faces)
    mesh.hard_edges = whole.hard_edges
    return mesh


def mixed_sheet() -> MeshData:
    """the bent open sheet, every third quad cut into two triangles: open
    borders, triangles and quads; a run of hard edges reaching the border"""
    whole = sheet((((0, 2), (1, 2)), ((1, 2), (2, 2)), ((2, 2), (3, 2)), ((3, 2), (3, 3))))
    faces = []
    for face, (a, b, c, d) in enumerate(np.asarray(whole.indices).reshape(-1, 4).tolist()):
        faces += [[a, b, c], [a, c, d]] if face % 3 == 0 else [[a, b, c, d]]
    mesh            = make(whole.points, faces)
    mesh.hard_edges = whole.hard_edges
    return mesh


def made_of(mesh: MeshData, steps: int, method: str, hard_edges: bool, **options) -> np.ndarray:
    """the face of ``mesh`` each face of ``mesh.subdivide(steps, method,
    hard_edges=hard_edges, **options)`` is made of, found apart from how a
    material counts them: under Catmull-Clark, fitted or not, by the one
    face point each face made holds (the highest point it names), a pass at
    a time; under the cuts by the face of ``mesh`` the middle of each face
    of the bilinear cut lies on, the faces of the meshes here being flat"""
    after = subdivided(mesh, steps, method=method, hard_edges=hard_edges, **options)
    if method in ("catmull-clark", FIT):
        held, origin = mesh.copy(), np.arange(mesh.face_count)
        for _ in range(steps):
            first = len(held.points) + len(held.e2v)  # the face points come after the points and the edges' middles
            held.subdivide(1, hard_edges=hard_edges, **options)
            origin = origin[np.asarray(held.indices).reshape(-1, 4).max(axis=1) - first]
    else:
        held    = subdivided(mesh, steps, method="bilinear", hard_edges=hard_edges)
        counts  = np.asarray(held.counts)
        middles = np.add.reduceat(np.asarray(held.points)[np.asarray(held.indices)], np.cumsum(counts) - counts)
        found   = mesh.sample(middles / counts[:, None], method="bilinear")
        np.testing.assert_array_less(np.asarray(found.distances), 1e-9)
        origin = np.asarray(found.indices)
    # those faces are the faces of the mesh subdivided as asked
    np.testing.assert_array_equal(held.indices, after.indices)
    np.testing.assert_array_equal(held.counts, after.counts)
    return origin


class TestMaterials(unittest.TestCase):
    """a material takes the mesh's call, keep_borders, keep_edges and
    hard_edges with it: they move the points made and never the faces, so
    its faces are the same whatever they are, and the same as without them;
    keep_borders and keep_edges are refused where the mesh refuses them"""

    METHODS = ("catmull-clark", "bilinear", "bezier", "gregory")

    # Catmull-Clark's options, each True and False: neither first
    KEEPS = tuple({"keep_borders": borders, "keep_edges": edges} for borders in (False, True) for edges in (False, True))

    @staticmethod
    def meshes() -> tuple:
        return (
            ("cylinder", cylinder()),
            ("mixed cube", mixed_cube()),
            ("cylinder holding none", soft(cylinder())),
            ("mixed cube holding none", soft(mixed_cube())),
        )

    @staticmethod
    def open_and_closed() -> tuple:
        return (
            ("open sheet", mixed_sheet()),
            ("open sheet holding none", soft(mixed_sheet())),
            ("closed mixed cube", mixed_cube()),
            ("closed mixed cube holding none", soft(mixed_cube())),
        )

    @staticmethod
    def some(mesh: MeshData) -> np.ndarray:
        """some of the mesh's triangles and some of its quads"""
        return np.array([face for face in range(mesh.face_count) if face % 4 in (0, 1)], dtype=np.int32)

    @staticmethod
    def others(mesh: MeshData) -> np.ndarray:
        """two faces of every three: triangles and quads on the meshes of
        open_and_closed, where some() picks the sheet's triangles alone"""
        return np.array([face for face in range(mesh.face_count) if face % 3 != 1], dtype=np.int32)

    def test_keep_borders_and_keep_edges_move_points_never_faces(self):
        """Catmull-Clark with keep_borders and keep_edges makes the faces and
        the hard edges it makes with neither, and on the open sheet other
        points: the options here do act"""
        for label, mesh in self.open_and_closed():
            self.assertEqual(bool(np.any(np.asarray(mesh.e2f) < 0)), label.startswith("open"))
            for steps in (1, 2):
                for hard_edges in (True, False):
                    plain = subdivided(mesh, steps, hard_edges=hard_edges)
                    for options in self.KEEPS[1:]:
                        with self.subTest(label, steps=steps, hard_edges=hard_edges, **options):
                            kept = subdivided(mesh, steps, hard_edges=hard_edges, **options)
                            np.testing.assert_array_equal(kept.indices, plain.indices)
                            np.testing.assert_array_equal(kept.counts, plain.counts)
                            if plain.hard_edges is None:
                                self.assertIsNone(kept.hard_edges)
                            else:
                                np.testing.assert_array_equal(kept.hard_edges, plain.hard_edges)
                            if label.startswith("open"):
                                moved = np.abs(np.asarray(kept.points) - np.asarray(plain.points)).max()
                                self.assertGreater(moved, 1e-3)

    def test_keep_borders_and_keep_edges_change_no_material_face(self):
        """Catmull-Clark: a material's faces with keep_borders and keep_edges,
        each True and False, are its faces without them, alone and through a
        MaterialList, and the faces made of the faces it covered once the
        mesh has run the same call"""
        for label, mesh in self.open_and_closed():
            covered = self.others(mesh)
            self.assertEqual(set(np.asarray(mesh.counts)[covered].tolist()), {3, 4})
            for steps in (1, 2):
                without = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)
                without.subdivide(mesh, steps)
                for hard_edges in (True, False):
                    for options in self.KEEPS:
                        with self.subTest(label, steps=steps, hard_edges=hard_edges, **options):
                            material = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)
                            listed   = MaterialList([MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)])
                            material.subdivide(mesh, steps, hard_edges=hard_edges, **options)
                            listed.subdivide(mesh, steps, hard_edges=hard_edges, **options)
                            origin = made_of(mesh, steps, "catmull-clark", hard_edges, **options)
                            np.testing.assert_array_equal(material.faces,  without.faces)
                            np.testing.assert_array_equal(listed[0].faces, without.faces)
                            np.testing.assert_array_equal(material.faces,  np.flatnonzero(np.isin(origin, covered)))

    def test_keep_borders_and_keep_edges_refused_where_the_mesh_refuses_them(self):
        """bilinear, Bezier and Gregory take neither: a material refuses
        either with the mesh's own error, at any steps as the mesh does,
        alone and through a MaterialList, its faces left as they were"""
        mesh    = mixed_sheet()
        covered = self.others(mesh)
        for method in self.METHODS[1:]:
            for options in self.KEEPS[1:]:
                for steps in (0, 1, 2):
                    with self.subTest(method=method, steps=steps, **options):
                        with self.assertRaises(ValueError) as refused:
                            subdivided(mesh, steps, method=method, **options)
                        material = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)
                        listed = MaterialList(
                            [
                                MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered),
                                MaterialData(name="all", mesh_uuid=mesh.uuid),
                            ]
                        )
                        for held in (material, listed):
                            with self.assertRaises(ValueError) as caught:
                                held.subdivide(mesh, steps, method=method, **options)
                            self.assertEqual(str(caught.exception), str(refused.exception))
                        np.testing.assert_array_equal(material.faces, covered)
                        np.testing.assert_array_equal(listed[0].faces, covered)
                        self.assertIsNone(listed[1].faces)

    def test_the_fit_takes_catmull_clark_s_faces(self):
        """method="catmull-clark-fit" with keep_borders, hard_edges False and
        True: a material's faces, alone and through a MaterialList, are the
        ones Catmull-Clark gives it, the faces made of the faces it covered
        once the mesh has run the same call, which makes Catmull-Clark's
        faces through the points given"""
        for label, mesh in self.open_and_closed():
            covered = self.others(mesh)
            given   = np.asarray(mesh.points)
            for steps in (1, 2):
                for hard_edges in (False, True):
                    with self.subTest(label, steps=steps, hard_edges=hard_edges):
                        plain    = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)
                        material = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)
                        listed   = MaterialList([MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)])
                        plain.subdivide(mesh, steps, keep_borders=True, hard_edges=hard_edges)
                        material.subdivide(mesh, steps, method=FIT, keep_borders=True, hard_edges=hard_edges)
                        listed.subdivide(mesh, steps, method=FIT, keep_borders=True, hard_edges=hard_edges)
                        origin = made_of(mesh, steps, FIT, hard_edges, keep_borders=True)
                        np.testing.assert_array_equal(material.faces,  plain.faces)
                        np.testing.assert_array_equal(listed[0].faces, plain.faces)
                        np.testing.assert_array_equal(material.faces,  np.flatnonzero(np.isin(origin, covered)))
                        after = subdivided(mesh, steps, method=FIT, keep_borders=True, hard_edges=hard_edges)
                        self.assertLess(np.abs(np.asarray(after.points)[: len(given)] - given).max(), 1e-12)
                        if not hard_edges or mesh.hard_edges is None:
                            self.assertIsNone(after.hard_edges)

    def test_the_fit_refuses_keep_edges_as_the_mesh_does(self):
        """keep_edges leaves every corner where it is, so the fit has nothing
        to fit: a material refuses the two with the mesh's own error, at any
        steps, alone and through a MaterialList, its faces left as they
        were"""
        mesh    = mixed_sheet()
        covered = self.others(mesh)
        for keep_borders in (False, True):
            for steps in (0, 1, 2):
                with self.subTest(keep_borders=keep_borders, steps=steps):
                    with self.assertRaises(ValueError) as refused:
                        subdivided(mesh, steps, method=FIT, keep_borders=keep_borders, keep_edges=True)
                    self.assertIn("nothing to fit", str(refused.exception))
                    material = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)
                    listed = MaterialList(
                        [
                            MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered),
                            MaterialData(name="all", mesh_uuid=mesh.uuid),
                        ]
                    )
                    for held in (material, listed):
                        with self.assertRaises(ValueError) as caught:
                            held.subdivide(mesh, steps, method=FIT, keep_borders=keep_borders, keep_edges=True)
                        self.assertEqual(str(caught.exception), str(refused.exception))
                    np.testing.assert_array_equal(material.faces, covered)
                    np.testing.assert_array_equal(listed[0].faces, covered)
                    self.assertIsNone(listed[1].faces)

    def test_the_mesh_moves_points_never_faces(self):
        """with hard_edges True and False a mesh holding hard edges makes the
        same faces, and other points: the hard edges here do act"""
        for label, mesh in self.meshes()[:2]:
            for method in self.METHODS:
                for steps in (1, 2):
                    with self.subTest(label, method=method, steps=steps):
                        folded = subdivided(mesh, steps, method=method, hard_edges=True)
                        off    = subdivided(mesh, steps, method=method, hard_edges=False)
                        np.testing.assert_array_equal(folded.indices, off.indices)
                        np.testing.assert_array_equal(folded.counts, off.counts)
                        if method != "bilinear":
                            self.assertGreater(np.abs(np.asarray(folded.points) - np.asarray(off.points)).max(), 1e-3)

    def test_a_material_covers_the_faces_made_of_its_faces(self):
        for label, mesh in self.meshes():
            covered = self.some(mesh)
            self.assertEqual(set(np.asarray(mesh.counts)[covered].tolist()), {3, 4})
            for method in self.METHODS:
                for steps in (1, 2):
                    with self.subTest(label, method=method, steps=steps):
                        without = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)
                        without.subdivide(mesh, steps, method=method)
                        for hard_edges in (True, False):
                            material = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)
                            material.subdivide(mesh, steps, method=method, hard_edges=hard_edges)
                            np.testing.assert_array_equal(material.faces, without.faces)
                            origin = made_of(mesh, steps, method, hard_edges)
                            np.testing.assert_array_equal(material.faces, np.flatnonzero(np.isin(origin, covered)))

    def test_through_the_list(self):
        """the records of the mesh follow it, one covering the whole mesh
        still does, and one of another mesh is left alone"""
        for label, mesh in self.meshes():
            covered = self.some(mesh)
            rest    = np.setdiff1d(np.arange(mesh.face_count), covered).astype(np.int32)
            for method in self.METHODS:
                for steps in (1, 2):
                    for hard_edges in (True, False):
                        with self.subTest(label, method=method, steps=steps, hard_edges=hard_edges):
                            held = MaterialList(
                                [
                                    MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered),
                                    MaterialData(name="rest", mesh_uuid=mesh.uuid, faces=rest),
                                    MaterialData(name="all", mesh_uuid=mesh.uuid),
                                    MaterialData(name="elsewhere", mesh_uuid=cube().uuid, faces=np.array([0, 1], dtype=np.int32)),
                                ]
                            )
                            held.subdivide(mesh, steps, method=method, hard_edges=hard_edges)
                            origin = made_of(mesh, steps, method, hard_edges)
                            np.testing.assert_array_equal(held[0].faces, np.flatnonzero(np.isin(origin, covered)))
                            np.testing.assert_array_equal(held[1].faces, np.flatnonzero(np.isin(origin, rest)))
                            self.assertIsNone(held[2].faces)
                            np.testing.assert_array_equal(held[3].faces, [0, 1])
                            without = MaterialList([MaterialData(name="some", mesh_uuid=mesh.uuid, faces=covered)])
                            without.subdivide(mesh, steps, method=method)
                            np.testing.assert_array_equal(held[0].faces, without[0].faces)

    def test_every_follower_takes_hard_edges_last(self):
        """as the mesh's subdivide (a UV set's is the mesh's): last, False
        by default"""
        for kind in (MaterialData, MaterialList, SkinData, SkinList, MorphData, MorphList, MeshData, UVData):
            with self.subTest(kind.__name__):
                last = list(inspect.signature(kind.subdivide).parameters.values())[-1]
                self.assertEqual((last.name, last.default), ("hard_edges", False))

    def test_every_follower_takes_keep_borders_and_keep_edges(self):
        """after the mesh, the mesh's steps, method, keep_borders and
        keep_edges, in its order and with its defaults"""

        def leading(kind, skip: int) -> list:
            parameters = list(inspect.signature(kind.subdivide).parameters.values())[skip : skip + 4]
            return [(parameter.name, parameter.default) for parameter in parameters]

        taken = leading(MeshData, 1)  # after self
        self.assertEqual([name for name, _ in taken], ["steps", "method", "keep_borders", "keep_edges"])
        for kind in (MaterialData, MaterialList, SkinData, SkinList, MorphData, MorphList):
            with self.subTest(kind.__name__):
                self.assertEqual(leading(kind, 2), taken)  # after self and the mesh


# --- subdivide's default ---


def assert_same_bits(test: unittest.TestCase, got, expected) -> None:
    got, expected = np.asarray(got), np.asarray(expected)
    test.assertEqual((got.dtype, got.shape), (expected.dtype, expected.shape))
    test.assertEqual(got.tobytes(), expected.tobytes())


class TestSubdivideDefault(unittest.TestCase):
    """subdivide keeps a mesh's hard edges only when asked: called without
    hard_edges, it gives what hard_edges=False gives, bit for bit, and drops
    them; a skin, a target and a material called first alike"""

    METHODS = ("catmull-clark", "catmull-clark-fit", "bilinear", "bezier", "gregory")

    @staticmethod
    def meshes() -> tuple:
        return (("cylinder", cylinder()), ("open sheet", mixed_sheet()))

    def test_the_mesh_drops_its_hard_edges(self):
        """and hard_edges=True keeps them: the hard edges here do act"""
        for label, mesh in self.meshes():
            for method in self.METHODS:
                for steps in (1, 2):
                    with self.subTest(label, method=method, steps=steps):
                        plain = mesh.copy()
                        plain.subdivide(steps, method)
                        off = subdivided(mesh, steps, method=method, hard_edges=False)
                        for field in ("points", "indices", "counts"):
                            assert_same_bits(self, getattr(plain, field), getattr(off, field))
                        self.assertIsNone(plain.hard_edges)
                        folded = subdivided(mesh, steps, method=method, hard_edges=True)
                        self.assertIsNotNone(folded.hard_edges)
                        if method != "bilinear":
                            self.assertGreater(np.abs(np.asarray(folded.points) - np.asarray(plain.points)).max(), 1e-3)

    def test_a_skin_a_target_and_a_material_called_first(self):
        """alone and through their lists"""
        for label, mesh in self.meshes():
            rng     = np.random.default_rng(10)
            weights = rng.random((mesh.point_count, 3))
            weights /= weights.sum(axis=1, keepdims=True)
            offsets = rng.normal(size=(mesh.point_count, 3)) * 0.1
            ids     = np.arange(mesh.point_count, dtype=np.int32)
            faces   = np.arange(0, mesh.face_count, 3, dtype=np.int32)

            def records() -> tuple:
                def skin():
                    return SkinData(weights=weights.copy(), influences=["a", "b", "c"], mesh_uuid=mesh.uuid)

                def morph():
                    return MorphData(offsets=offsets.copy(), indices=ids.copy(), name="t", mesh_uuid=mesh.uuid)

                def material():
                    return MaterialData(name="some", mesh_uuid=mesh.uuid, faces=faces.copy())

                return skin(), SkinList([skin()]), morph(), MorphList([morph()]), material(), MaterialList([material()])

            def arrays(held: tuple) -> list:
                skin, skins, morph, morphs, material, materials = held
                return [
                    skin.weights, skins[0].weights, morph.indices, morph.offsets, morphs[0].indices, morphs[0].offsets,
                    material.faces, materials[0].faces,
                ]

            for method in self.METHODS:
                for steps in (1, 2):
                    with self.subTest(label, method=method, steps=steps):
                        plain, off = records(), records()
                        for record in plain:
                            record.subdivide(mesh, steps, method)
                        for record in off:
                            record.subdivide(mesh, steps, method, hard_edges=False)
                        for got, expected in zip(arrays(plain), arrays(off)):
                            assert_same_bits(self, got, expected)
                        self.assertEqual(len(plain[0].weights), subdivided(mesh, steps, method=method).point_count)

    def test_hard_edges_true_still_folds(self):
        self.assertLess(off_cube(subdivided(hard_cube(), 2, hard_edges=True).points), 1e-12)
        self.assertGreater(off_cube(subdivided(hard_cube(), 2).points), 0.3)


if __name__ == "__main__":
    unittest.main()
