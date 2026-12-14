"""MeshData.subdivide(method="catmull-clark-fit"): the subdivided mesh passes
through the points given, found in one solve.

Where each of a mesh's points lands after ``steps`` Catmull-Clark passes is a
fixed blend of its points, set by the faces and the options alone:
``_fit_rows`` builds it, a sparse (n, n) matrix, the first n rows of what
``_subdivide_rows`` makes of the identity. The fit solves that blend for the
points that land on the ones given, then subdivides them once. Where the
solve fails, or its result misses by more than ``tolerance``, the loop the
fit used before runs instead, as it was.

The fit is a method, ``SubdivisionMethod.CATMULL_CLARK_FIT``, no flag: it
refuses ``keep_edges`` (which leaves every corner where it is, so there is
nothing to fit) and n-gons. The records that follow a mesh take it by their
``method``: a skin's weights and a material's faces as plain Catmull-Clark
has them, a blend shape target as the moved mesh fitted less the mesh fitted.
"""

import inspect
import unittest
from unittest import mock

import numpy as np
from cgmath.geometry.material import MaterialData, MaterialList
from cgmath.geometry.mesh import MeshData, SubdivisionMethod, UVData, _fit_rows, _subdivide_rows
from cgmath.geometry.morph_target import MorphData, MorphList
from cgmath.geometry.skin_weights import SkinData, SkinList

FIT = "catmull-clark-fit"


def make(points, faces, cls=MeshData) -> MeshData:
    return cls(
        points  = np.asarray(points, dtype=np.float64),
        indices = np.concatenate([np.asarray(face, dtype=np.int32) for face in faces]),
        counts  = np.array([len(face) for face in faces], dtype=np.int32),
    )


def bumped(mesh: MeshData, amount: float = 0.1, seed: int = 7) -> MeshData:
    """the mesh, each point pushed by up to ``amount`` along each axis"""
    rng         = np.random.default_rng(seed)
    mesh.points = mesh.points + amount * rng.uniform(-1.0, 1.0, size=mesh.points.shape)
    return mesh


def cube() -> MeshData:
    """a cube of side 2 about the origin, six quads facing out"""
    points = [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    return make(points, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])


def ball() -> MeshData:
    """the cube subdivided twice and bumped: 98 points, vertices of three
    edges and of four"""
    mesh = cube()
    mesh.subdivide(2)
    return bumped(mesh)


def ball_with_a_loop() -> MeshData:
    """the ball with a loop of hard edges around it: each of its vertices on
    two hard edges"""
    mesh = cube()
    mesh.subdivide(2)
    pairs           = np.asarray(mesh.e2v)
    flat            = np.abs(np.asarray(mesh.points)[pairs][:, :, 2]).max(axis=1) < 1e-9
    mesh.hard_edges = pairs[flat]
    return bumped(mesh)


def hard_cube() -> MeshData:
    """the cube with every edge hard, subdivided once and bumped: the halves
    of its 12 edges hard, each corner on three, each middle of an edge on two"""
    mesh            = cube()
    mesh.hard_edges = mesh.e2v
    mesh.subdivide(1, hard_edges=True)
    return bumped(mesh)


def sheet(nx: int = 6, ny: int = 4) -> MeshData:
    """an open grid of nx x ny quads, bent and bumped; (i, j) is point i * (ny + 1) + j"""
    xs, ys = np.meshgrid(np.arange(nx + 1, dtype=np.float64), np.arange(ny + 1, dtype=np.float64), indexing="ij")
    points = np.stack([xs.ravel(), ys.ravel(), 0.3 * np.sin(xs.ravel()) * np.cos(ys.ravel())], axis=1)
    faces = [[i * (ny + 1) + j, (i + 1) * (ny + 1) + j, (i + 1) * (ny + 1) + j + 1, i * (ny + 1) + j + 1]
             for i in range(nx) for j in range(ny)]
    return bumped(make(points, faces))


def hard_sheet() -> MeshData:
    """the sheet with a hard line across it, border to border, a hard border
    edge, and a lone hard edge inside (its two ends each on one hard edge)"""
    mesh            = sheet()
    ny              = 4
    line            = [[2 * (ny + 1) + j, 2 * (ny + 1) + j + 1] for j in range(ny)]
    mesh.hard_edges = line + [[0, 1], [4 * (ny + 1) + 1, 4 * (ny + 1) + 2]]
    return mesh


def triangles(mesh: MeshData, every: int = 1) -> MeshData:
    """every ``every``-th quad of the mesh cut into two triangles, its hard edges kept"""
    faces = []
    for k, (a, b, c, d) in enumerate(np.asarray(mesh.indices).reshape(-1, 4).tolist()):
        faces += [[a, b, c], [a, c, d]] if k % every == 0 else [[a, b, c, d]]
    cut            = make(mesh.points, faces)
    cut.hard_edges = mesh.hard_edges
    return cut


def cylinder(sides: int = 7) -> MeshData:
    """a closed tube of quads, each cap a fan of triangles about a point of
    ``sides`` edges; both rims hard"""
    turns  = np.arange(sides) * 2.0 * np.pi / sides
    ring   = np.stack([np.cos(turns), np.sin(turns)], axis=1)
    points = [[x, y, 0.0] for x, y in ring] + [[x, y, 2.0] for x, y in ring] + [[0.0, 0.0, -0.3], [0.0, 0.0, 2.3]]
    faces, rims = [], []
    for i in range(sides):
        j = (i + 1) % sides
        faces += [[i, j, sides + j, sides + i], [2 * sides, j, i], [2 * sides + 1, sides + i, sides + j]]
        rims  += [[i, j], [sides + i, sides + j]]
    mesh            = bumped(make(points, faces), 0.05)
    mesh.hard_edges = rims
    return mesh


def uv_sheet() -> UVData:
    """a UV set: the sheet flattened to 2D"""
    mesh = sheet(4, 3)
    return make(mesh.points[:, :2] / 6.0, np.asarray(mesh.indices).reshape(-1, 4), UVData)


def cases():
    """(name, mesh): every kind of mesh and point fit takes"""
    return [
        ("ball", ball()),
        ("ball with a loop", ball_with_a_loop()),
        ("hard cube", hard_cube()),
        ("sheet", sheet()),
        ("hard sheet", hard_sheet()),
        ("triangles", triangles(hard_sheet())),
        ("mixed", triangles(sheet(), every=2)),
        ("cylinder", cylinder()),
        ("uv sheet", uv_sheet()),
    ]


def options(mesh: MeshData):
    """each keep_borders and hard_edges a fit takes on the mesh"""
    for keep_borders in (False, True):
        for hard_edges in (True, False) if mesh.hard_edges is not None else (True,):
            yield keep_borders, hard_edges


def size(mesh: MeshData) -> float:
    points = np.asarray(mesh.points)
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def fitted(mesh: MeshData, steps: int, **kwargs) -> MeshData:
    held = mesh.copy()
    held.subdivide(steps, method=FIT, **kwargs)
    return held


def plain(mesh: MeshData, steps: int, **kwargs) -> MeshData:
    held = mesh.copy()
    held.subdivide(steps, **kwargs)
    return held


def pentagon() -> MeshData:
    return make([[0, 0, 0], [1, 0, 0], [2, 1, 0], [1, 2, 0], [0, 1, 0]], [[0, 1, 2, 3, 4]])


def miss(mesh: MeshData, result: MeshData) -> float:
    """how far the subdivided mesh's own points are from the points given, at worst"""
    return float(np.linalg.norm(np.asarray(result.points)[: mesh.point_count] - mesh.points, axis=1).max())


def loop_fit(mesh, steps, keep_borders=False, tolerance=0.001, iterations=10000, damping=0.5, hard_edges=False):
    """the fit as it was before the solve, its loop as written then: the subdivided copy it ends with"""
    mesh     = mesh.copy()
    points   = mesh.points.copy()
    max_peak = np.inf
    for _ in range(iterations):
        proxy = mesh.copy()
        proxy.subdivide(steps, keep_borders=keep_borders, hard_edges=hard_edges)
        delta = points - proxy.points[: points.shape[0]]
        mag   = np.einsum("...i,...i", delta, delta) ** 0.5
        peak  = mag.max()
        if peak < tolerance or peak >= max_peak:
            break
        max_peak = peak
        mesh.points += delta * damping
    return proxy


def three_on_an_edge() -> MeshData:
    """three quads on one edge, and a quad on each of their far edges: an
    edge of three faces, which a pass after the first does not keep as it was"""
    points = [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1], [-1, 0, 0], [-1, 0, 1], [0, 1, 0], [0, 1, 1],
              [2, 0, 0], [2, 0, 1], [-2, 0, 0], [-2, 0, 1], [0, 2, 0], [0, 2, 1]]
    faces = [[0, 2, 3, 1], [0, 1, 5, 4], [0, 6, 7, 1], [2, 8, 9, 3], [4, 5, 11, 10], [6, 12, 13, 7]]
    return bumped(make(np.asarray(points, dtype=np.float64), faces), 0.05)


class TestRows(unittest.TestCase):
    """the sparse blend is the dense one the kernel makes"""

    def test_the_meshes_hold_every_kind_of_vertex(self):
        # hard edges at a vertex: two (a crease), three (a corner), one (a dart)
        kinds = set()
        for name, mesh in cases():
            if mesh.hard_edges is None:
                continue
            hard  = np.zeros(len(mesh.e2v), dtype=bool)
            pairs = {tuple(sorted(pair)) for pair in np.asarray(mesh.hard_edges).tolist()}
            for e, pair in enumerate(np.asarray(mesh.e2v).tolist()):
                hard[e] = tuple(sorted(pair)) in pairs
            v2e = np.asarray(mesh.v2e)
            on  = np.where(v2e >= 0, hard[np.maximum(v2e, 0)], False).sum(axis=1)
            kinds.update(int(k) for k in on)
        self.assertTrue({1, 2, 3} <= kinds)
        # irregular vertices: of three edges (the balls) and of seven (the cylinder's caps)
        self.assertIn(3, (np.asarray(ball().v2e) >= 0).sum(axis=1))
        self.assertIn(7, (np.asarray(cylinder().v2e) >= 0).sum(axis=1))

    def test_the_rows_are_the_dense_rows(self):
        for name, mesh in cases():
            n = mesh.point_count
            for keep_borders, hard_edges in options(mesh):
                for steps in (1, 2, 3):
                    with self.subTest(mesh=name, keep_borders=keep_borders, hard_edges=hard_edges, steps=steps):
                        dense = _subdivide_rows(
                            mesh, np.eye(n), steps, SubdivisionMethod.CATMULL_CLARK, keep_borders, False, hard_edges
                        )[:n]
                        rows, held = _fit_rows(mesh, steps, keep_borders, hard_edges)
                        self.assertTrue(held)
                        self.assertEqual(rows.shape, (n, n))
                        self.assertLess(np.abs(rows.toarray() - dense).max(), 1e-14)

    def test_the_rows_stay_sparse(self):
        # a vertex's row holds the points of its faces, whatever the passes
        mesh = ball()
        for steps in (1, 3, 6):
            rows, _ = _fit_rows(mesh, steps)
            self.assertLessEqual(rows.getnnz(axis=1).max(), 1 + 3 * 4)

    def test_no_pass_is_the_identity(self):
        rows, held = _fit_rows(ball(), 0)
        self.assertTrue(held)
        self.assertEqual(np.abs(rows.toarray() - np.eye(98)).max(), 0.0)

    def test_an_edge_of_three_faces(self):
        # the first pass reads the mesh as the kernel does; past it, the
        # rows are not to be trusted
        mesh  = three_on_an_edge()
        n     = mesh.point_count
        dense = _subdivide_rows(mesh, np.eye(n), 1, SubdivisionMethod.CATMULL_CLARK)[:n]
        rows, held = _fit_rows(mesh, 1)
        self.assertTrue(held)
        self.assertLess(np.abs(rows.toarray() - dense).max(), 1e-14)
        self.assertFalse(_fit_rows(mesh, 2)[1])


class TestFit(unittest.TestCase):
    """the subdivided mesh holds the points given"""

    def test_the_subdivided_mesh_holds_the_points_given(self):
        for name, mesh in cases():
            for keep_borders, hard_edges in options(mesh):
                for steps in (1, 2, 3):
                    with self.subTest(mesh=name, keep_borders=keep_borders, hard_edges=hard_edges, steps=steps):
                        result = fitted(mesh, steps, keep_borders=keep_borders, hard_edges=hard_edges)
                        self.assertLess(miss(mesh, result), 1e-12 * size(mesh))

    def test_the_faces_and_hard_edges_are_a_subdivide_s(self):
        for name, mesh in cases():
            for keep_borders, hard_edges in options(mesh):
                with self.subTest(mesh=name, keep_borders=keep_borders, hard_edges=hard_edges):
                    result = fitted(mesh, 2, keep_borders=keep_borders, hard_edges=hard_edges)
                    plain  = mesh.copy()
                    plain.subdivide(2, keep_borders=keep_borders, hard_edges=hard_edges)
                    self.assertTrue(np.array_equal(result.indices, plain.indices))
                    self.assertTrue(np.array_equal(result.counts, plain.counts))
                    self.assertEqual(result.point_count, plain.point_count)
                    if plain.hard_edges is None:
                        self.assertIsNone(result.hard_edges)
                    else:
                        self.assertTrue(np.array_equal(result.hard_edges, plain.hard_edges))

    def test_it_is_the_surface_the_loop_finds(self):
        # the loop run to 1e-12 lands on the same mesh
        for name, mesh in cases():
            with self.subTest(mesh=name):
                result = fitted(mesh, 2, hard_edges=True)
                loop   = loop_fit(mesh, 2, tolerance=1e-12, hard_edges=True)
                self.assertLess(np.abs(result.points - loop.points).max(), 1e-10 * size(mesh))

    def test_the_normals_and_colours_are_dropped(self):
        mesh = ball()
        mesh.set_normals()
        mesh.colors = np.ones((mesh.point_count, 4))
        result      = fitted(mesh, 1)
        self.assertIsNone(result.normals)
        self.assertIsNone(result.normal_indices)
        self.assertIsNone(result.colors)
        self.assertIsNone(result.color_indices)

    def test_no_pass_keeps_the_points(self):
        mesh   = ball()
        result = fitted(mesh, 0)
        self.assertEqual(np.abs(result.points - mesh.points).max(), 0.0)

    def test_a_hard_edge_that_is_no_edge_raises_and_changes_nothing(self):
        mesh            = ball()
        mesh.hard_edges = [[0, mesh.point_count - 1]]
        before          = mesh.points.copy()
        with self.assertRaises(RuntimeError):
            mesh.subdivide(1, method=FIT, hard_edges=True)
        self.assertTrue(np.array_equal(mesh.points, before))
        self.assertEqual(mesh.face_count, 96)


class TestMethod(unittest.TestCase):
    """the fit is a method, not a flag"""

    def test_its_spellings(self):
        mesh = ball()
        want = fitted(mesh, 1)
        for spelled in (SubdivisionMethod.CATMULL_CLARK_FIT, "Catmull_Clark_Fit", "CATMULL CLARK FIT"):
            with self.subTest(spelled=spelled):
                self.assertIs(SubdivisionMethod(spelled), SubdivisionMethod.CATMULL_CLARK_FIT)
                held = mesh.copy()
                held.subdivide(1, method=spelled)
                self.assertTrue(np.array_equal(held.points, want.points))

    def test_there_is_no_fit_argument(self):
        # fit=... is an unknown keyword, refused as any is, the mesh left as it was
        parameters = list(inspect.signature(MeshData.subdivide).parameters)
        self.assertEqual(
            parameters,
            ["self", "steps", "method", "keep_borders", "keep_edges", "tolerance", "iterations", "damping", "hard_edges"],
        )
        for value in (True, False):
            with self.subTest(fit=value):
                mesh = ball()
                with self.assertRaises(TypeError) as caught:
                    mesh.subdivide(1, fit=value)
                self.assertIn("fit", str(caught.exception))
                self.assertEqual(mesh.face_count, 96)

    def test_keep_edges_refused(self):
        # keep_edges leaves every corner where it is: there is nothing to fit
        for steps in (0, 1):
            with self.subTest(steps=steps):
                mesh   = ball()
                before = mesh.points.copy()
                with self.assertRaises(ValueError) as caught:
                    mesh.subdivide(steps, method=FIT, keep_edges=True)
                self.assertEqual(
                    str(caught.exception),
                    "subdivide(method='catmull-clark-fit') takes no keep_edges: keep_edges leaves every corner where it "
                    "is, so there is nothing to fit",
                )
                self.assertTrue(np.array_equal(mesh.points, before))
                self.assertEqual(mesh.face_count, 96)

    def test_ngons_refused(self):
        # as Catmull-Clark refuses them
        for method in ("catmull-clark", FIT):
            with self.subTest(method=method):
                mesh = pentagon()
                with self.assertRaises(NotImplementedError) as caught:
                    mesh.subdivide(1, method=method)
                self.assertIn("n-gon", str(caught.exception))
                self.assertEqual(mesh.point_count, 5)

    def test_the_other_methods_read_no_fit_option(self):
        # tolerance, iterations and damping are the fit's alone
        mesh  = ball_with_a_loop()
        loose = dict(tolerance=-1.0, iterations=0, damping=9.0)
        for method, options in (("catmull-clark", {}), ("catmull-clark", dict(keep_edges=True)), ("bilinear", {}),
                                ("bezier", {}), ("gregory", {})):
            with self.subTest(method=method, **options):
                want = plain(mesh, 2, method=method, hard_edges=True, **options)
                held = plain(mesh, 2, method=method, hard_edges=True, **options, **loose)
                self.assertTrue(np.array_equal(held.points, want.points))


def moved_by(mesh: MeshData, morph: MorphData) -> MeshData:
    """a copy of the mesh, its points moved by the target"""
    moved  = mesh.copy()
    points = np.array(moved.points, dtype=np.float64)
    points[np.asarray(morph.indices)] += np.asarray(morph.offsets)
    moved.points = points
    return moved


def target(mesh: MeshData, count: int, seed: int = 3) -> MorphData:
    """a target moving ``count`` of the mesh's points, picked at random"""
    rng     = np.random.default_rng(seed)
    indices = np.sort(rng.choice(mesh.point_count, size=count, replace=False)).astype(np.int32)
    offsets = 0.2 * rng.uniform(-1.0, 1.0, size=(count, 3))
    return MorphData(name="t", indices=indices, offsets=offsets, mesh_uuid=mesh.uuid)


class TestFollowers(unittest.TestCase):
    """a skin, targets, materials and a UV set follow the fit by its method"""

    def test_a_skin_blends_as_catmull_clark(self):
        # the fit moves the points, not the weights: bit for bit plain Catmull-Clark's
        for name, mesh in (("ball with a loop", ball_with_a_loop()), ("hard sheet", hard_sheet()), ("mixed", triangles(sheet(), 2))):
            rng     = np.random.default_rng(5)
            weights = rng.random((mesh.point_count, 3))
            weights /= weights.sum(axis=1, keepdims=True)
            for keep_borders, hard_edges in options(mesh):
                for steps in (0, 1, 2):
                    for keep_size in (False, True):
                        with self.subTest(mesh=name, keep_borders=keep_borders, hard_edges=hard_edges, steps=steps,
                                          keep_size=keep_size):
                            held = {}
                            for method in ("catmull-clark", FIT):
                                skin = SkinData(weights=weights.copy(), influences=["a", "b", "c"], mesh_uuid=mesh.uuid)
                                SkinList([skin]).subdivide(mesh, steps, method=method, keep_borders=keep_borders,
                                                           keep_size=keep_size, hard_edges=hard_edges)
                                held[method] = np.asarray(skin.weights)
                            self.assertTrue(np.array_equal(held[FIT], held["catmull-clark"]))

    def test_a_material_s_faces_are_catmull_clark_s(self):
        mesh = triangles(sheet(), 2)
        for steps in (0, 1, 2):
            with self.subTest(steps=steps):
                held = {}
                for method in ("catmull-clark", FIT):
                    material = MaterialData(name="m", mesh_uuid=mesh.uuid, faces=np.array([0, 3, 5], dtype=np.int32))
                    MaterialList([material]).subdivide(mesh, steps, method=method)
                    held[method] = np.asarray(material.faces)
                self.assertTrue(np.array_equal(held[FIT], held["catmull-clark"]))
                self.assertEqual(held[FIT].size, 3 if steps == 0 else (4 + 3 + 3) * 4 ** (steps - 1))

    def test_a_target_is_the_moved_mesh_fitted(self):
        # (mesh + target) fitted is (mesh fitted) + (target subdivided), by
        # the solve on each, or the loop on each (an edge of three faces at 2 steps)
        meshes = (("ball", ball()), ("sheet", sheet()), ("ball with a loop", ball_with_a_loop()),
                  ("three on an edge", three_on_an_edge()))
        for name, mesh in meshes:
            for keep_borders in (False, True):
                for steps in (1, 2):
                    for count in (1, max(1, mesh.point_count // 20)):
                        with self.subTest(mesh=name, keep_borders=keep_borders, steps=steps, count=count):
                            morph = target(mesh, count)
                            moved = fitted(moved_by(mesh, morph), steps, keep_borders=keep_borders, hard_edges=True)
                            MorphList([morph]).subdivide(mesh, steps, method=FIT, keep_borders=keep_borders, hard_edges=True)
                            rest = fitted(mesh, steps, keep_borders=keep_borders, hard_edges=True)
                            self.assertLess(np.abs(moved_by(rest, morph).points - moved.points).max(), 1e-12)

    def test_a_target_of_one_point_moves_points_far_from_it(self):
        # the fit is found from every point given: a target that moves one
        # point moves more points than plain Catmull-Clark's does
        mesh  = ball()
        one   = target(mesh, 1)
        near  = one.copy()
        moved = fitted(moved_by(mesh, one), 1)
        one.subdivide(mesh, 1, method=FIT)
        near.subdivide(mesh, 1)
        rest = fitted(mesh, 1)
        self.assertGreater(len(one.indices), 2 * len(near.indices))
        self.assertLess(np.abs(moved_by(rest, one).points - moved.points).max(), 1e-12)

    def test_a_uv_set_is_fitted_in_2d(self):
        uv     = uv_sheet()
        result = fitted(uv, 2)
        self.assertEqual(np.asarray(result.points).shape[1], 2)
        self.assertLess(miss(uv, result), 1e-12 * size(uv))

    def test_the_followers_refuse_what_the_mesh_refuses(self):
        # keep_edges with the fit, and n-gons, at no pass too: before anything changes
        mesh    = ball()
        ngon    = pentagon()
        weights = np.eye(mesh.point_count)[:, :3]
        for steps in (0, 1):
            skin     = SkinData(weights=weights.copy(), influences=["a", "b", "c"])
            morph    = MorphData(name="t", indices=np.array([0], dtype=np.int32), offsets=[[0.0, 0.0, 1.0]])
            material = MaterialData(name="m", faces=np.array([0], dtype=np.int32))
            for label, call, error in (
                ("skin, keep_edges", lambda: skin.subdivide(mesh, steps, method=FIT, keep_edges=True), ValueError),
                ("target, keep_edges", lambda: morph.subdivide(mesh, steps, method=FIT, keep_edges=True), ValueError),
                ("material, keep_edges", lambda: material.subdivide(mesh, steps, method=FIT, keep_edges=True), ValueError),
                ("skin, n-gon", lambda: skin.subdivide(ngon, steps, method=FIT), NotImplementedError),
                ("target, n-gon", lambda: morph.subdivide(ngon, steps, method=FIT), NotImplementedError),
                ("material, n-gon", lambda: material.subdivide(ngon, steps, method=FIT), NotImplementedError),
            ):
                with self.subTest(label, steps=steps):
                    with self.assertRaises(error) as caught:
                        call()
                    if error is ValueError:
                        self.assertIn("nothing to fit", str(caught.exception))
            self.assertTrue(np.array_equal(skin.weights, weights))
            self.assertTrue(np.array_equal(morph.indices, [0]))
            self.assertTrue(np.array_equal(material.faces, [0]))


class TestFallback(unittest.TestCase):
    """where the solve fails, the loop runs as it was, from the points given"""

    def assertTheLoop(self, mesh, result, steps, **kwargs):
        loop = loop_fit(mesh, steps, **kwargs)
        self.assertTrue(np.array_equal(result.points, loop.points))
        self.assertTrue(np.array_equal(result.indices, loop.indices))
        self.assertTrue(np.array_equal(result.counts, loop.counts))
        if loop.hard_edges is None:
            self.assertIsNone(result.hard_edges)
        else:
            self.assertTrue(np.array_equal(result.hard_edges, loop.hard_edges))

    def test_a_solve_that_fails(self):
        for name, mesh in (("ball with a loop", ball_with_a_loop()), ("hard sheet", hard_sheet()), ("uv sheet", uv_sheet())):
            for keep_borders, hard_edges in options(mesh):
                with self.subTest(mesh=name, keep_borders=keep_borders, hard_edges=hard_edges):
                    with mock.patch("scipy.sparse.linalg.splu", side_effect=RuntimeError("Factor is exactly singular")):
                        result = fitted(mesh, 2, keep_borders=keep_borders, hard_edges=hard_edges)
                    self.assertTheLoop(mesh, result, 2, keep_borders=keep_borders, hard_edges=hard_edges)

    def test_an_answer_not_finite(self):
        class Factor:
            def solve(self, points):
                return np.full(points.shape, np.nan)

        mesh = ball()
        with mock.patch("scipy.sparse.linalg.splu", return_value=Factor()):
            result = fitted(mesh, 1, tolerance=0.01, damping=0.6)
        self.assertTheLoop(mesh, result, 1, tolerance=0.01, damping=0.6)

    def test_a_miss_over_the_tolerance(self):
        # no answer is within a tolerance below 0: the loop, iterations times
        mesh   = ball()
        result = fitted(mesh, 1, tolerance=-1.0, iterations=7)
        self.assertTheLoop(mesh, result, 1, tolerance=-1.0, iterations=7)

    def test_points_no_points_land_on(self):
        # each of the cube's points is on three edges and keeps no weight of
        # its own: a checkerboard of +1 and -1 lands on 0, so a bumped cube's
        # points are not all reached, and the loop gets as close as it can
        mesh = bumped(cube(), 0.05)
        self.assertTheLoop(mesh, fitted(mesh, 1), 1)

    def test_faces_the_solve_can_not_follow(self):
        mesh = three_on_an_edge()
        self.assertTheLoop(mesh, fitted(mesh, 2), 2)
        self.assertLess(miss(mesh, fitted(mesh, 1)), 1e-12 * size(mesh))


if __name__ == "__main__":
    unittest.main()
