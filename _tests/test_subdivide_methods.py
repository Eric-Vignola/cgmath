"""What MeshData.subdivide's steps count and where it places the points it
makes: SubdivisionMethod.

CATMULL_CLARK (the default) takes ``steps`` passes toward the limit surface.
BILINEAR and BEZIER take one pass that cuts each edge ``steps`` times: a
quad becomes (steps + 1)^2 quads, a triangle (steps + 1)^2 triangles and an
n-gon a fan of triangles about its centroid, each cut as a triangle. Every
point made is on the surface MeshData.sample finds points on with the same
method: the bilinear patches, or the PN Quad bicubic Bezier patches the
vertex normals curve. The records that follow a mesh (a skin, blend shape
targets, materials) take the same method and refuse what the mesh refuses.
"""

import inspect
import unittest

import numpy as np
from cgmath.geometry import (
    MaterialData,
    MaterialList,
    MeshData,
    MorphData,
    MorphList,
    SkinData,
    SkinList,
    SubdivisionMethod,
    UVData,
)
from cgmath.geometry.mesh import SampleMethod
from cgmath.geometry.utils.main import bezier_evaluate

# the sampler stops once a step moves (u, v) less than its tolerance, 1e-8
# of the face: a point on the surface is found within about that of it
ON_SURFACE = 1e-7


def box() -> MeshData:
    """a unit cube of six quads"""
    return MeshData(
        points=[
            [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5],
        ],
        indices = [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4],
        counts  = [4, 4, 4, 4, 4, 4],
    )


def ball() -> MeshData:
    """the cube cut into 96 quads, its points pushed onto the unit sphere:
    its vertex normals point away from the centre, so its Bezier patches bow
    out toward the sphere"""
    mesh = box()
    mesh.subdivide(3, method="bilinear")
    points      = np.asarray(mesh.points, dtype=float)
    mesh.points = points / np.linalg.norm(points, axis=1, keepdims=True)
    return mesh


def grid(size: int = 4, height: float = 0.3) -> MeshData:
    """a size x size grid of quads, bent along both axes"""
    side   = np.arange(size + 1, dtype=float)
    points = np.array([[x, height * np.sin(x) * np.cos(z), z] for z in side for x in side])
    row    = size + 1
    quads  = [[r * row + c, r * row + c + 1, (r + 1) * row + c + 1, (r + 1) * row + c] for r in range(size) for c in range(size)]
    return MeshData(points=points, indices=np.array(quads).ravel(), counts=np.full(size * size, 4))


def mixed(height: float = 0.3) -> MeshData:
    """the bent grid with every other quad cut into two triangles"""
    mesh    = grid(height=height)
    corners = np.asarray(mesh.indices).reshape(-1, 4)
    faces   = []
    for face, (a, b, c, d) in enumerate(corners.tolist()):
        faces.extend([[a, b, c], [a, c, d]] if face % 2 else [[a, b, c, d]])
    return MeshData(points=mesh.points, indices=np.concatenate(faces), counts=np.array([len(f) for f in faces]))


def pentagon() -> MeshData:
    """one bent five-sided face"""
    turns  = np.linspace(0.0, 2.0 * np.pi, 6)[:-1]
    points = np.stack([np.cos(turns), np.sin(turns), 0.1 * np.sin(3.0 * turns)], axis=1)
    return MeshData(points=points, indices=np.arange(5), counts=np.array([5]))


def subdivided(mesh: MeshData, steps: int, **options) -> MeshData:
    held = mesh.copy()
    held.subdivide(steps, **options)
    return held


def faces_of(mesh: MeshData) -> list:
    counts = np.asarray(mesh.counts)
    starts = np.cumsum(counts) - counts
    return [np.asarray(mesh.indices)[start : start + count] for start, count in zip(starts, counts)]


def edge_uses(mesh: MeshData) -> dict:
    """each edge, by its two points, and the way each face that holds it runs along it"""
    uses = {}
    for face in faces_of(mesh):
        for a, b in zip(face.tolist(), np.roll(face, -1).tolist()):
            uses.setdefault((min(a, b), max(a, b)), []).append((a, b))
    return uses


def face_normals(mesh: MeshData) -> np.ndarray:
    """each face's Newell normal, unit length"""
    points  = np.asarray(mesh.points, dtype=float)
    normals = []
    for face in faces_of(mesh):
        here, there = points[face], points[np.roll(face, -1)]
        normals.append(np.cross(here, there).sum(axis=0))
    normals = np.array(normals)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def same_points(one: np.ndarray, two: np.ndarray) -> bool:
    one, two = (np.unique(np.round(np.asarray(p, dtype=float), 9), axis=0) for p in (one, two))
    return one.shape == two.shape and np.allclose(one, two, atol=1e-9)


class TestSubdivisionMethod(unittest.TestCase):
    def test_values(self):
        self.assertEqual(
            [m.value for m in SubdivisionMethod], ["catmull-clark", "catmull-clark-fit", "bilinear", "bezier", "gregory"]
        )
        default = inspect.signature(MeshData.subdivide).parameters["method"].default
        self.assertIs(default, SubdivisionMethod.CATMULL_CLARK)

    def test_spellings(self):
        """the value in any case, with "_" or " " for its "-"; an unknown one refused"""
        for spelled in ("catmull-clark", "Catmull_Clark", "CATMULL CLARK", " catmull-clark "):
            self.assertIs(SubdivisionMethod(spelled), SubdivisionMethod.CATMULL_CLARK)
        self.assertIs(SubdivisionMethod("Bezier"), SubdivisionMethod.BEZIER)
        with self.assertRaises(ValueError):
            box().subdivide(1, method="loop")

    def test_catmull_clark_is_the_default(self):
        np.testing.assert_array_equal(subdivided(box(), 2).points, subdivided(box(), 2, method="catmull-clark").points)

    def test_what_steps_count(self):
        """Catmull-Clark's steps are passes, each a quad into four; the cuts'
        are the lines across a quad each way, in one pass"""
        for steps, passes, cuts in ((1, 24, 24), (2, 96, 54), (3, 384, 96)):
            with self.subTest(steps=steps):
                self.assertEqual(len(subdivided(box(), steps).counts), passes)
                for method in ("bilinear", "bezier"):
                    self.assertEqual(len(subdivided(box(), steps, method=method).counts), cuts)

    def test_options_of_catmull_clark_refused(self):
        """keep_borders and keep_edges are Catmull-Clark's: refused with the
        other two, the mesh left as it was"""
        for method in ("bilinear", "bezier"):
            for option in ("keep_borders", "keep_edges"):
                with self.subTest(method=method, option=option):
                    mesh = box()
                    with self.assertRaises(ValueError) as caught:
                        mesh.subdivide(1, method=method, **{option: True})
                    self.assertIn(option, str(caught.exception))
                    self.assertEqual(len(mesh.points), 8)

    def test_bilinear_and_bezier_cut_alike(self):
        """the same faces, the points in the same order, the mesh's own first"""
        for mesh in (box(), mixed()):
            for steps in (1, 2, 3):
                with self.subTest(faces=len(mesh.counts), steps=steps):
                    bilinear = subdivided(mesh, steps, method="bilinear")
                    bezier   = subdivided(mesh, steps, method="bezier")
                    np.testing.assert_array_equal(bezier.indices, bilinear.indices)
                    np.testing.assert_array_equal(bezier.counts, bilinear.counts)
                    self.assertEqual(len(bezier.points), len(bilinear.points))

    def test_no_steps(self):
        for method in SubdivisionMethod:
            with self.subTest(method=method):
                held = subdivided(grid(), 0, method=method)
                np.testing.assert_array_equal(held.points, grid().points)
                np.testing.assert_array_equal(held.indices, grid().indices)


class TestCuts(unittest.TestCase):
    """the faces a pass of cuts makes, whichever patches place the points"""

    def test_counts(self):
        """a triangle or a quad makes (steps + 1)^2 faces of its own corners,
        an n-gon of k corners k (steps + 1)^2 triangles; the points are the
        mesh's, steps a edge, then each face's own"""
        for steps in (1, 2, 3, 5):
            m, inner = steps + 1, steps * (steps - 1) // 2
            for mesh, sides, faces, points in (
                (subdivided(box(), 0), 4, 6 * m * m, 8 + 12 * steps + 6 * steps * steps),
                (MeshData(points=np.eye(3), indices=[0, 1, 2], counts=[3]), 3, m * m, 3 + 3 * steps + inner),
                (pentagon(), 3, 5 * m * m, 5 + 5 * steps + 1 + 5 * steps + 5 * inner),
            ):
                with self.subTest(steps=steps, corners=int(mesh.counts[0])):
                    held = subdivided(mesh, steps, method="bilinear")
                    np.testing.assert_array_equal(held.counts, np.full(faces, sides))
                    self.assertEqual(len(held.points), points)
                    np.testing.assert_array_equal(np.unique(held.indices), np.arange(points))

    def test_watertight(self):
        """each edge cut once: a closed mesh stays closed, each edge held by
        two faces running along it opposite ways, and an open one keeps its
        border, cut steps times"""
        for steps in (1, 2, 3, 4):
            for mesh, border in ((box(), 0), (ball(), 0), (mixed(), 16)):
                with self.subTest(steps=steps, faces=len(mesh.counts)):
                    uses = edge_uses(subdivided(mesh, steps, method="bilinear"))
                    self.assertEqual(sum(len(use) == 1 for use in uses.values()), border * (steps + 1))
                    for use in uses.values():
                        self.assertLessEqual(len(use), 2)
                        if len(use) == 2:
                            self.assertNotEqual(use[0], use[1])

    def test_winding(self):
        """the faces made of a face face the way it does"""
        for mesh in (mixed(height=0.0), pentagon()):
            for steps in (1, 2, 3):
                with self.subTest(faces=len(mesh.counts), steps=steps):
                    pieces = np.where(np.isin(mesh.counts, (3, 4)), 1, mesh.counts) * (steps + 1) ** 2
                    parent = np.repeat(face_normals(mesh), pieces, axis=0)
                    made   = face_normals(subdivided(mesh, steps, method="bilinear"))
                    self.assertGreater(np.einsum("ij,ij->i", made, parent).min(), 0.9)

    def test_faces_made_where_the_face_was(self):
        """face f's faces come together, after those of the faces before it"""
        mesh   = mixed()
        held   = subdivided(mesh, 2, method="bilinear")
        made   = faces_of(held)
        points = np.asarray(held.points)
        start  = 0
        for face in faces_of(mesh):
            corners = set(face.tolist())
            mine    = made[start : start + 9]
            start += 9
            # each corner of the face is a corner of one face made of it
            self.assertEqual(corners, corners & set(np.concatenate(mine).tolist()))
            centre = np.asarray(mesh.points)[face].mean(axis=0)
            self.assertLess(np.linalg.norm(points[np.concatenate(mine)] - centre, axis=1).max(), 1.5)

    def test_two_calls_of_one_are_one_of_three(self):
        """a face cut again cuts the same: the bilinear points of two calls of
        1 are those of one of 3, the faces numbered apart"""
        for mesh in (box(), mixed()):
            with self.subTest(faces=len(mesh.counts)):
                twice = subdivided(subdivided(mesh, 1, method="bilinear"), 1, method="bilinear")
                once  = subdivided(mesh, 3, method="bilinear")
                self.assertEqual(len(twice.counts), len(once.counts))
                self.assertTrue(same_points(twice.points, once.points))


class TestBilinear(unittest.TestCase):
    def test_on_the_bilinear_patches(self):
        """every point is on the surface the mesh had, its own points where they were"""
        for mesh in (grid(), mixed(), ball()):
            for steps in (1, 2, 3, 4):
                with self.subTest(faces=len(mesh.counts), steps=steps):
                    held = subdivided(mesh, steps, method=SubdivisionMethod.BILINEAR)
                    np.testing.assert_array_equal(held.points[: len(mesh.points)], mesh.points)
                    self.assertLess(mesh.sample(held.points).distances.max(), 1e-12)

    def test_a_quad_cut_evenly(self):
        """(u, v) at the thirds: the patch of (3u, 3v, 3uv)"""
        quad   = MeshData(points=[[0, 0, 0], [3, 0, 0], [3, 3, 3], [0, 3, 0]], indices=[0, 1, 2, 3], counts=[4])
        held   = subdivided(quad, 2, method="bilinear")
        thirds = [(a, b, a * b / 3.0) for a in range(4) for b in range(4)]
        self.assertTrue(same_points(held.points, thirds))

    def test_one_cut_of_quads_is_catmull_clark_with_its_edges_kept(self):
        """2^k - 1 cuts of quads place the points k Catmull-Clark passes with
        keep_edges do"""
        for mesh in (box(), grid()):
            for passes in (1, 2):
                with self.subTest(faces=len(mesh.counts), passes=passes):
                    cut  = subdivided(mesh, 2**passes - 1, method="bilinear")
                    kept = subdivided(mesh, passes, keep_edges=True)
                    self.assertTrue(same_points(cut.points, kept.points))

    def test_a_triangle_cut_into_triangles(self):
        """cuts parallel to each side, at even steps too, where no quads
        alone could fill it: points at each barycentric (i, j) / 3"""
        triangle = MeshData(points=[[0, 0, 0], [3, 0, 0], [0, 3, 3]], indices=[0, 1, 2], counts=[3])
        held     = subdivided(triangle, 2, method="bilinear")
        np.testing.assert_array_equal(held.counts, np.full(9, 3))
        self.assertTrue(same_points(held.points, [(i, j, j) for i in range(4) for j in range(4 - i)]))
        points = np.asarray(held.points)
        areas  = [np.linalg.norm(np.cross(points[b] - points[a], points[c] - points[a])) for a, b, c in faces_of(held)]
        np.testing.assert_allclose(areas, np.full(9, areas[0]))

    def test_ngons_fanned(self):
        """an n-gon is a fan of triangles about its centroid, each cut as a
        triangle: its centroid is the first point of its own, after the
        cuts of its edges, and the faces made cover the fan"""
        mesh = pentagon()
        held = subdivided(mesh, 2, method="bilinear")
        np.testing.assert_allclose(held.points[5 + 5 * 2], mesh.points.mean(axis=0), atol=1e-12)

        def area(points, faces):
            points = np.asarray(points)
            return sum(np.linalg.norm(np.cross(points[f[1]] - points[f[0]], points[f[2]] - points[f[0]])) for f in faces)

        centre = len(mesh.points)
        fan    = [(t, (t + 1) % 5, centre) for t in range(5)]
        whole  = area(np.vstack([mesh.points, mesh.points.mean(axis=0)]), fan)
        self.assertAlmostEqual(area(held.points, faces_of(held)), whole, places=12)

    def test_uvs(self):
        """a UV set is cut as its mesh, face for face"""
        mesh = mixed()
        uv   = UVData(points=np.asarray(mesh.points)[:, [0, 2]], indices=mesh.indices, counts=mesh.counts)
        for steps in (1, 2):
            with self.subTest(steps=steps):
                held = subdivided(mesh, steps, method="bilinear")
                cut  = uv.copy()
                cut.subdivide(steps, method="bilinear")
                np.testing.assert_array_equal(cut.indices, held.indices)
                np.testing.assert_allclose(cut.points, np.asarray(held.points)[:, [0, 2]], atol=1e-12)


class TestBezier(unittest.TestCase):
    def test_on_the_bezier_patches(self):
        """every point is on the PN Quad surface of the mesh before the edit,
        and off its bilinear one where that curves"""
        for mesh in (box(), grid(), mixed()):
            for steps in (1, 2, 3):
                with self.subTest(faces=len(mesh.counts), steps=steps):
                    held = subdivided(mesh, steps, method="bezier")
                    np.testing.assert_array_equal(held.points[: len(mesh.points)], mesh.points)
                    self.assertLess(mesh.sample(held.points, method=SampleMethod.BEZIER).distances.max(), ON_SURFACE)
                    self.assertGreater(mesh.sample(held.points, method=SampleMethod.BILINEAR).distances.max(), 1e-3)

    def test_finer_cuts_of_one_surface(self):
        """1 cut's points are among 3 cuts': the one surface, cut finer"""
        for mesh in (ball(), mixed()):
            with self.subTest(faces=len(mesh.counts)):
                one     = np.asarray(subdivided(mesh, 1, method="bezier").points)
                three   = np.asarray(subdivided(mesh, 3, method="bezier").points)
                nearest = np.linalg.norm(one[:, None, :] - three[None, :, :], axis=2).min(axis=1)
                self.assertLess(nearest.max(), 1e-12)

    def test_a_second_call_curves_anew(self):
        """a second call curves the patches of the subdivided mesh, by its own
        normals: not the points one call of 3 makes"""
        mesh  = ball()
        twice = subdivided(subdivided(mesh, 1, method="bezier"), 1, method="bezier")
        once  = subdivided(mesh, 3, method="bezier")
        self.assertEqual(len(twice.points), len(once.points))
        self.assertFalse(same_points(twice.points, once.points))

    def test_curves_toward_the_sphere(self):
        """points on the unit sphere: Bezier's points made come far closer to
        it than the bilinear patches' or Catmull-Clark's of as many faces"""
        def off(held):
            return np.abs(np.linalg.norm(held.points, axis=1) - 1.0).max()

        mesh   = ball()
        bezier = off(subdivided(mesh, 3, method="bezier"))
        self.assertLess(bezier, 0.25 * off(subdivided(mesh, 3, method="bilinear")))
        self.assertLess(bezier, 0.25 * off(subdivided(mesh, 2)))

    def test_flat_is_bilinear(self):
        """on a flat grid of squares the patches do not curve"""
        flat = grid(height=0.0)
        for steps in (2, 3):
            with self.subTest(steps=steps):
                np.testing.assert_allclose(
                    subdivided(flat, steps, method="bezier").points,
                    subdivided(flat, steps, method="bilinear").points,
                    atol=1e-12,
                )

    def test_shared_edges(self):
        """a point made on an edge is on the curve both faces of the edge
        have: face 0 = [0, 1, 4, 3] holds edge 1-4 at u = 1, face 1 = [1, 2,
        5, 4] at u = 0, each from v = 0 at point 1 to v = 1 at point 4"""
        mesh    = grid(2)
        held    = subdivided(mesh, 3, method="bezier")
        normals = mesh.get_vertex_normals(angle_weighted=True, area_weighted=False)
        along   = np.array([0.25, 0.5, 0.75])
        for face, u in ((0, 1.0), (1, 0.0)):
            with self.subTest(face=face):
                geometry = np.repeat(np.asarray(mesh.geometry)[[face]], 3, axis=0)
                curve    = bezier_evaluate(mesh.points, normals, geometry, np.stack([np.full(3, u), along], axis=1))
                nearest  = np.linalg.norm(held.points[None, :, :] - curve[:, None, :], axis=2).min(axis=1)
                self.assertLess(nearest.max(), 1e-12)

    def test_ngons_refused(self):
        mesh = pentagon()
        with self.assertRaises(NotImplementedError) as caught:
            mesh.subdivide(1, method="bezier")
        self.assertIn("method='bilinear'", str(caught.exception))
        self.assertEqual(len(mesh.points), 5)

    def test_uvs_cut_as_bilinear(self):
        """a UV set has no normals to curve by"""
        uv = UVData(points=[[0, 0], [1, 0], [1, 1.5], [0, 1]], indices=[0, 1, 2, 3], counts=[4])
        bezier, bilinear = uv.copy(), uv.copy()
        bezier.subdivide(2, method="bezier")
        bilinear.subdivide(2, method="bilinear")
        np.testing.assert_array_equal(bezier.points, bilinear.points)

    def test_normals_dropped(self):
        mesh         = grid()
        mesh.normals = mesh.get_vertex_normals()
        mesh.subdivide(1, method="bezier")
        self.assertIsNone(mesh.normals)


class TestFollowers(unittest.TestCase):
    """a skin, targets and materials of the mesh take the method too"""

    def test_skin(self):
        """a weight has no normal to curve by: bilinear and Bezier both blend
        the weights as the bilinear patches blend the points"""
        for mesh, methods in ((mixed(), ("bilinear", "bezier")), (pentagon(), ("bilinear",))):
            rng     = np.random.default_rng(5)
            weights = rng.random((len(mesh.points), 3))
            weights /= weights.sum(axis=1, keepdims=True)
            as_points        = mesh.copy()
            as_points.points = weights
            as_points.subdivide(2, method="bilinear")
            for method in methods:
                with self.subTest(faces=len(mesh.counts), method=method):
                    skin = SkinData(weights=weights.copy(), influences=["a", "b", "c"], mesh_uuid=mesh.uuid)
                    SkinList([skin]).subdivide(mesh, 2, method=method)
                    np.testing.assert_allclose(skin.weights, as_points.points, atol=1e-12)
                    np.testing.assert_allclose(np.asarray(skin.weights).sum(axis=1), 1.0, atol=1e-12)
                    kept = SkinData(weights=weights.copy(), influences=["a", "b", "c"])
                    kept.subdivide(mesh, 2, method=method, keep_size=True)
                    np.testing.assert_allclose(kept.weights, weights, atol=1e-12)

    def test_target_under_bezier(self):
        """the subdivided mesh moved by the target is the moved mesh
        subdivided; the target moves the points around the one it moves, as
        moving that one turns its neighbours' normals, and no other"""
        mesh   = grid(8)
        centre = 4 * 9 + 4
        morph  = MorphData(offsets=[[0.0, 0.5, 0.0]], indices=np.array([centre], dtype=np.int32), name="up", mesh_uuid=mesh.uuid)
        moved  = mesh.copy()
        points = np.array(moved.points)
        points[centre] += [0.0, 0.5, 0.0]
        moved.points = points
        MorphList([morph]).subdivide(mesh, 3, method="bezier")
        mesh.subdivide(3, method="bezier")
        moved.subdivide(3, method="bezier")
        points = np.array(mesh.points)
        points[np.asarray(morph.indices)] += np.asarray(morph.offsets)
        np.testing.assert_allclose(points, moved.points, atol=1e-12)
        reach = np.abs(np.asarray(mesh.points)[np.asarray(morph.indices)][:, [0, 2]] - 4.0).max()
        self.assertLess(reach, 2.0)
        self.assertLess(len(morph.indices), len(mesh.points) // 3)

    def test_materials(self):
        """a face's faces made are its material's: a triangle's and a quad's
        (steps + 1)^2 each"""
        mesh = mixed()  # quad, triangle, triangle, quad, ...
        held = MaterialData(name="some", mesh_uuid=mesh.uuid, faces=np.array([1, 3], dtype=np.int32))
        held.subdivide(mesh, 2, method="bilinear")
        np.testing.assert_array_equal(held.faces, np.r_[9:18, 27:36])

    def test_materials_with_ngons(self):
        """bilinear fans n-gons, so their materials split too; the methods
        that refuse n-gons refuse them on the materials, which then stay"""
        mesh = pentagon()
        held = MaterialList([MaterialData(name="all", mesh_uuid=mesh.uuid, faces=np.array([0], dtype=np.int32))])
        for method in ("catmull-clark", "bezier"):
            with self.subTest(method=method):
                with self.assertRaises(NotImplementedError):
                    held.subdivide(mesh, 1, method=method)
                np.testing.assert_array_equal(held[0].faces, [0])
        held.subdivide(mesh, 2, method="bilinear")
        mesh.subdivide(2, method="bilinear")
        np.testing.assert_array_equal(held[0].faces, np.arange(len(mesh.counts)))

    def test_refused_before_the_mesh(self):
        """a record called first refuses what the mesh would, and is left as it was"""
        mesh  = pentagon()
        skin  = SkinData(weights=np.eye(5), influences=list("abcde"))
        morph = MorphData(offsets=[[0.0, 0.0, 1.0]], indices=np.array([0], dtype=np.int32), name="lift")
        for call in (
            lambda: skin.subdivide(mesh, 1, method="bezier"),
            lambda: skin.subdivide(mesh, 1, method="bilinear", keep_edges=True),
            lambda: morph.subdivide(mesh, 1, method="bezier"),
            lambda: morph.subdivide(mesh, 1),
        ):
            with self.assertRaises((NotImplementedError, ValueError)):
                call()
        np.testing.assert_array_equal(skin.weights, np.eye(5))
        np.testing.assert_array_equal(morph.indices, [0])


if __name__ == "__main__":
    unittest.main()
