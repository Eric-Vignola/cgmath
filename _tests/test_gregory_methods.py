"""SampleMethod.GREGORY and SubdivisionMethod.GREGORY through every public
function and method that takes a sample or a subdivision method.

GREGORY places a point on a face's Gregory patch: a patch on the edge curves
the PN Quad bicubic patch of BEZIER has, whose tangent plane along an edge is
the one the face across the edge has there, where two BEZIER patches meet at
an angle. It passes through the mesh's points as BEZIER does and differs from
it inside the faces alone. ``bezier_evaluate(..., method="gregory")`` gives
the point of a face's patch at a (u, v): each test calls a method with
GREGORY, as the string or as the enum, and holds what it returns against that
surface, or against the same call with BEZIER where the two must agree. The
last class walks the package for every function that takes such a method, so
one added later fails there until it is listed and called here.
"""

import importlib
import inspect
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from cgmath._tests.test_imports import _iter_modules
from cgmath._tests.test_roundtrip import assert_same, FORMATS
from cgmath.geometry import MaterialData, MaterialList, MorphData, MorphList, SkinData, SkinList
from cgmath.geometry._bilinear_surface import _quad_geometry
from cgmath.geometry._bilinear_surface import raycast as raycast_patches
from cgmath.geometry._bilinear_surface import sample as sample_patches
from cgmath.geometry.map import MapData
from cgmath.geometry.mesh import _cut_faces, MeshData, SampleMethod, SubdivisionMethod, UVData
from cgmath.geometry.resample import MeshDataResampler, ResampleMode
from cgmath.geometry.robust_skinweights_transfer_bilinear import RobustBilinearSkinTransferOptions
from cgmath.geometry.utils import compute_centroids, compute_samples
from cgmath.geometry.utils.main import bezier_evaluate, bezier_raycast, bezier_vectors, bilinear_sample
from cgmath.render import _tiles, look_at, render, Scene
from cgmath.render.raytracer import _generate_camera_rays, _resolve_fit_padding, _scene_uses_bezier
from cgmath.render.scene import _resolve_turntable_fit_padding
from scipy.spatial import cKDTree

# PIL is optional: only the turntable, which writes its frames, needs it
try:
    from PIL import Image
except ImportError:
    Image = None

# the sampler stops once a step moves (u, v) less than its tolerance, 1e-8
# of the face: a point on the surface is found within about that of it
ON_SURFACE = 1e-7

# where a quad's corners are in (u, v); a triangle is a quad whose last
# corner is its third, so its last side runs from (0, 1) to (0, 0)
CORNER_UV = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

# the fields a sample holds, and a raycast, which adds whether each ray hit
SAMPLE_FIELDS  = ("projections", "distances", "weights", "indices", "normals", "occluded", "uvs", "geometry")
RAYCAST_FIELDS = SAMPLE_FIELDS + ("hit",)

# the view the frames are rendered from, at 64 x 64 and one sample a pixel
CAMERA = look_at((1.6, 1.2, 2.2), (0.0, 0.0, 0.0))
SIZE   = (64, 64)


def box() -> MeshData:
    """a unit cube of six quads, each facing out"""
    return MeshData(
        points=[
            [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5],
        ],
        indices = [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4],
        counts  = [4, 4, 4, 4, 4, 4],
    )


def ball(cuts: int = 1) -> MeshData:
    """the cube with each edge cut ``cuts`` times, its points pushed onto the
    unit sphere: 24 quads at 1 cut, 54 at 2, 96 at 3"""
    mesh = box()
    mesh.subdivide(cuts, method="bilinear")
    points      = np.asarray(mesh.points, dtype=float)
    mesh.points = points / np.linalg.norm(points, axis=1, keepdims=True)
    return mesh


def sheet(cells: int = 4, low: float = 0.0, high: float = 4.0, height: float = 0.3, lift: float = 0.0) -> MeshData:
    """cells x cells quads over [low, high] in X and Z, bent along both and
    raised by ``lift``"""
    side   = np.linspace(low, high, cells + 1)
    points = np.array([[x, height * np.sin(x) * np.cos(z) + lift, z] for z in side for x in side])
    row    = cells + 1
    quads  = [[r * row + c, r * row + c + 1, (r + 1) * row + c + 1, (r + 1) * row + c] for r in range(cells) for c in range(cells)]
    return MeshData(points=points, indices=np.array(quads).ravel(), counts=np.full(cells * cells, 4))


def with_triangles(mesh: MeshData) -> MeshData:
    """a mesh of quads with every other quad cut into two triangles"""
    faces = []
    for face, (a, b, c, d) in enumerate(np.asarray(mesh.indices).reshape(-1, 4).tolist()):
        faces.extend([[a, b, c], [a, c, d]] if face % 2 else [[a, b, c, d]])
    return MeshData(points=mesh.points, indices=np.concatenate(faces), counts=np.array([len(f) for f in faces]))


def pentagon() -> MeshData:
    """one bent five-sided face"""
    turns  = np.linspace(0.0, 2.0 * np.pi, 6)[:-1]
    points = np.stack([np.cos(turns), np.sin(turns), 0.1 * np.sin(3.0 * turns)], axis=1)
    return MeshData(points=points, indices=np.arange(5), counts=np.array([5]))


def turned(mesh: MeshData, scale: float = 1.1, angle: float = 0.4) -> MeshData:
    """the mesh turned about Z and scaled about the origin"""
    cos, sin = np.cos(angle), np.sin(angle)
    mesh.points = scale * np.asarray(mesh.points) @ np.array([[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]])
    return mesh


def subdivided(mesh: MeshData, steps: int, **options) -> MeshData:
    held = mesh.copy()
    held.subdivide(steps, **options)
    return held


def faces_of(mesh: MeshData) -> list:
    counts = np.asarray(mesh.counts)
    starts = np.cumsum(counts) - counts
    return [np.asarray(mesh.indices)[start : start + count] for start, count in zip(starts, counts)]


def edge_count(mesh: MeshData) -> int:
    edges = set()
    for face in faces_of(mesh):
        for a, b in zip(face.tolist(), np.roll(face, -1).tolist()):
            edges.add((min(a, b), max(a, b)))
    return len(edges)


def curve_normals(mesh: MeshData) -> np.ndarray:
    """the vertex normals the curved methods curve the patches by"""
    return mesh.get_vertex_normals(angle_weighted=True, area_weighted=False)


def on_patches(mesh: MeshData, faces, uvs, method="gregory") -> np.ndarray:
    """the point of each face's patch at its (u, v)"""
    return bezier_evaluate(mesh.points, curve_normals(mesh), _quad_geometry(mesh.geometry)[faces], uvs, method=method)


def surface(mesh: MeshData, method="gregory", side: int = 33) -> np.ndarray:
    """every face's patch at a side x side grid of (u, v)"""
    step  = np.linspace(0.0, 1.0, side)
    uv    = np.array([(u, v) for u in step for v in step])
    faces = np.repeat(np.arange(mesh.face_count), len(uv))
    return on_patches(mesh, faces, np.tile(uv, (mesh.face_count, 1)), method)


def gap(one: np.ndarray, two: np.ndarray) -> float:
    """how far the point of ``one`` farthest from every point of ``two`` is from the nearest"""
    return float(cKDTree(np.asarray(two, dtype=float)).query(np.asarray(one, dtype=float))[0].max())


def around(count: int, seed: int, low: float = 0.6, high: float = 1.5) -> np.ndarray:
    """points about the unit ball, from inside it to outside"""
    rng    = np.random.default_rng(seed)
    points = rng.standard_normal((count, 3))
    return points / np.linalg.norm(points, axis=1, keepdims=True) * rng.uniform(low, high, (count, 1))


def rays(count: int, seed: int, reach: float) -> tuple:
    """rays from three units out, each aimed at a point of the cube of half
    side ``reach`` about the origin; the directions are not unit length"""
    rng     = np.random.default_rng(seed)
    origins = rng.standard_normal((count, 3))
    origins = 3.0 * origins / np.linalg.norm(origins, axis=1, keepdims=True)
    return origins, rng.uniform(-reach, reach, (count, 3)) - origins


def joins(mesh: MeshData, method, along=(0.25, 0.5, 0.75)) -> tuple:
    """each edge two faces hold, read from both at the places ``along`` it:
    how far apart the two faces' points are, and the angle in degrees between
    their normals, an edge a row"""
    geometry = _quad_geometry(mesh.geometry)
    normals  = curve_normals(mesh)
    sides    = {}
    for face, corners in enumerate(geometry.tolist()):
        count = 3 if corners[3] < 0 else 4
        for slot in range(count):
            a, b = corners[slot], corners[(slot + 1) % count]
            start, end = CORNER_UV[slot], CORNER_UV[(slot + 1) % 4]
            if count == 3 and slot == 2:
                start, end = CORNER_UV[3], CORNER_UV[0]
            sides.setdefault((min(a, b), max(a, b)), []).append((face, a, start, end))
    apart, angles = [], []
    for (low, _), held in sides.items():
        if len(held) != 2:
            continue
        points, facing = [], []
        for face, first, start, end in held:
            steps   = np.array(along) if first == low else 1.0 - np.array(along)
            uv      = start[None] + steps[:, None] * (end - start)[None]
            corners = np.repeat(geometry[[face]], len(steps), axis=0)
            points.append(bezier_evaluate(mesh.points, normals, corners, uv, method=method))
            du, dv = bezier_vectors(mesh.points, normals, corners, uv, method=method)
            normal = np.cross(du, dv)
            facing.append(normal / np.linalg.norm(normal, axis=1, keepdims=True))
        apart.append(np.linalg.norm(points[0] - points[1], axis=1))
        angles.append(np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", facing[0], facing[1]), -1.0, 1.0))))
    return np.array(apart), np.array(angles)


def planar_uvs(mesh: MeshData, size: float = 4.0) -> UVData:
    """one UV a vertex: x and z over ``size``"""
    return UVData(
        name    = "map1",
        indices = mesh.indices.copy(),
        counts  = mesh.counts.copy(),
        points  = np.ascontiguousarray(mesh.points[:, [0, 2]]) / size,
    )


def face_shells(mesh: MeshData) -> UVData:
    """a UV shell a face of a mesh of quads: each the unit square, moved 2 along u a face"""
    points = np.concatenate([CORNER_UV + [2.0 * face, 0.0] for face in range(mesh.face_count)])
    return UVData(name="map1", indices=np.arange(4 * mesh.face_count), counts=mesh.counts.copy(), points=points)


def tube(sides: int, rings: int, radius: float = 1.0, turn: float = 0.0) -> tuple:
    """an open tube 2 high and its UVs, one shell wrapped round it and cut
    where the angle is ``turn``: u the angle from there over a full turn, v
    the height over 2"""
    angles  = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False) + turn
    heights = np.linspace(0.0, 2.0, rings + 1)
    points  = np.array([[radius * np.cos(a), y, radius * np.sin(a)] for y in heights for a in angles])
    uvs     = np.array([[k / sides, y / 2.0] for y in heights for k in range(sides + 1)])
    quads, uv_quads = [], []
    for r in range(rings):
        for k in range(sides):
            quads.append([r * sides + k, r * sides + (k + 1) % sides, (r + 1) * sides + (k + 1) % sides, (r + 1) * sides + k])
            row = sides + 1
            uv_quads.append([r * row + k, r * row + k + 1, (r + 1) * row + k + 1, (r + 1) * row + k])
    mesh = MeshData(indices=np.ravel(quads), counts=np.full(len(quads), 4), points=points)
    return mesh, UVData(name="map1", indices=np.ravel(uv_quads), counts=np.full(len(quads), 4), points=uvs)


def dense(morph: MorphData, count: int) -> np.ndarray:
    """a target's offsets, a row a point"""
    offsets                            = np.zeros((count, 3))
    offsets[np.asarray(morph.indices)] = np.asarray(morph.offsets)
    return offsets


def assert_same_data(one, two, fields=SAMPLE_FIELDS) -> None:
    """two samples, or two raycasts, hold the same arrays"""
    for field in fields:
        np.testing.assert_array_equal(getattr(one, field), getattr(two, field), err_msg=field)


class TestNames(unittest.TestCase):
    def test_the_enums_hold_gregory(self):
        self.assertEqual(SampleMethod.GREGORY.value, "gregory")
        self.assertEqual(SubdivisionMethod.GREGORY.value, "gregory")
        self.assertIs(SampleMethod("gregory"), SampleMethod.GREGORY)
        for spelled in ("gregory", "Gregory", " GREGORY "):
            self.assertIs(SubdivisionMethod(spelled), SubdivisionMethod.GREGORY)

    def test_an_unknown_method_is_refused(self):
        mesh = ball()
        for call in (
            lambda: mesh.sample(mesh.points, method="cubic"),
            lambda: mesh.raycast(mesh.points, mesh.points, method="cubic"),
            lambda: mesh.subdivide(1, method="cubic"),
        ):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(mesh.face_count, 24)


class TestSample(unittest.TestCase):
    """MeshData.sample(points, method=GREGORY): the closest point of the
    Gregory patches"""

    @staticmethod
    def meshes() -> tuple:
        return (("quads", ball()), ("quads and triangles", with_triangles(ball())))

    def test_projections_are_on_the_gregory_patches(self):
        """a projection is the point of the Gregory patch of the face found,
        at the (u, v) found, and the distance is the distance to it"""
        for (label, mesh), method in zip(self.meshes(), ("gregory", SampleMethod.GREGORY)):
            with self.subTest(mesh=label, method=method):
                queries = around(200, seed=0)
                found   = mesh.sample(queries, method=method)
                np.testing.assert_allclose(found.projections, on_patches(mesh, found.indices, found.uvs), atol=1e-12)
                np.testing.assert_allclose(found.distances, np.linalg.norm(queries - found.projections, axis=1), atol=1e-12)
                np.testing.assert_array_equal(found.geometry, _quad_geometry(mesh.geometry)[found.indices])
                np.testing.assert_allclose(np.asarray(found.weights).sum(axis=1), 1.0, atol=1e-12)

    def test_no_point_of_the_surface_is_closer(self):
        """every face's patch at a 33 x 33 grid: none of those points is
        closer to a query than the point found, and one is nearly as close"""
        for label, mesh in self.meshes():
            with self.subTest(mesh=label):
                queries = around(200, seed=1)
                found   = mesh.sample(queries, method="gregory")
                nearest = cKDTree(surface(mesh)).query(queries)[0]
                self.assertGreater((nearest - found.distances).min(), -ON_SURFACE)
                self.assertLess((nearest - found.distances).max(), 0.05)

    def test_a_point_of_the_surface_is_found_on_it(self):
        """points of the Gregory patches, inside the faces: found where they
        are with GREGORY, and off the BEZIER and the BILINEAR patches"""
        for label, mesh in self.meshes():
            with self.subTest(mesh=label):
                rng    = np.random.default_rng(2)
                faces  = rng.integers(0, mesh.face_count, 100)
                uvs    = rng.uniform(0.2, 0.8, (100, 2))
                points = on_patches(mesh, faces, uvs)
                found  = mesh.sample(points, method=SampleMethod.GREGORY)
                self.assertLess(found.distances.max(), ON_SURFACE)
                np.testing.assert_array_equal(found.indices, faces)
                np.testing.assert_allclose(found.uvs, uvs, atol=1e-6)
                self.assertGreater(mesh.sample(points, method="bezier").distances.max(), 1e-3)
                self.assertGreater(mesh.sample(points).distances.max(), 1e-2)

    def test_the_string_the_enum_and_a_mesh(self):
        """the string "gregory" is SampleMethod.GREGORY, a mesh given is its
        points, and the points found are not BEZIER's"""
        mesh  = with_triangles(ball())
        other = turned(ball(2))
        named = mesh.sample(other.points, method="gregory")
        assert_same_data(named, mesh.sample(other.points, method=SampleMethod.GREGORY))
        assert_same_data(named, mesh.sample(other, method=SampleMethod.GREGORY))
        bezier = mesh.sample(other.points, method="bezier")
        self.assertGreater(np.abs(named.projections - bezier.projections).max(), 1e-4)

    def test_a_query_on_a_vertex(self):
        """the patches pass through the mesh's points: each is found where it is"""
        mesh  = ball()
        found = mesh.sample(mesh.points, method="gregory")
        np.testing.assert_array_equal(found.projections, mesh.points)
        np.testing.assert_array_equal(found.distances, 0.0)
        np.testing.assert_allclose(on_patches(mesh, found.indices, found.uvs), mesh.points, atol=1e-12)

    def test_a_uv_set_has_no_normals_to_curve_by(self):
        """a 2D mesh is sampled on its flat patches, whatever the method"""
        uv      = planar_uvs(with_triangles(sheet()))
        queries = np.random.default_rng(15).uniform(0.05, 0.95, (50, 2))
        flat    = uv.sample(queries)
        self.assertLess(flat.distances.max(), 1e-12)
        assert_same_data(uv.sample(queries, method="gregory"), flat)
        assert_same_data(uv.sample(queries, method=SampleMethod.GREGORY), flat)


class TestRaycast(unittest.TestCase):
    """MeshData.raycast(origins, directions, method=GREGORY): the hits on
    the Gregory patches, by the BVH of their control points above 64 faces"""

    def test_hits_are_on_the_gregory_patches(self):
        """a hit is on its ray, at its distance, and is the point of the
        Gregory patch of the face hit at the (u, v) of the hit"""
        meshes = (
            ("a cube", box(), "gregory"),
            ("24 quads and triangles", with_triangles(ball()), SampleMethod.GREGORY),
            ("96 quads", ball(3), "gregory"),
            ("144 quads and triangles", with_triangles(ball(3)), SampleMethod.GREGORY),
        )
        for label, mesh, method in meshes:
            with self.subTest(mesh=label):
                origins, directions = rays(200, seed=3, reach=0.25)
                hits = mesh.raycast(origins, directions, method=method)
                self.assertTrue(hits.hit.all())
                unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
                np.testing.assert_allclose(hits.projections, origins + hits.distances[:, None] * unit, atol=1e-12)
                np.testing.assert_allclose(hits.projections, on_patches(mesh, hits.indices, hits.uvs), atol=1e-9)
                # close to the BEZIER hits, and not them
                apart = np.linalg.norm(hits.projections - mesh.raycast(origins, directions, method="bezier").projections, axis=1)
                self.assertGreater(apart.max(), 1e-5)
                self.assertLess(apart.max(), 0.2)

    def test_a_bvh_gives_the_hits_of_no_bvh(self):
        """above 64 faces the rays are cast through bvh_gregory: the same
        hits and misses as the scan of every face"""
        for label, mesh in (("96 quads", ball(3)), ("144 quads and triangles", with_triangles(ball(3)))):
            with self.subTest(mesh=label):
                origins, directions = rays(400, seed=4, reach=1.3)
                normals = curve_normals(mesh)
                through = mesh.raycast(origins, directions, method=SampleMethod.GREGORY)
                self.assertIsNotNone(mesh._bvh_gregory)
                self.assertIsNone(mesh._bvh_bezier)
                scanned = raycast_patches(
                    mesh.points,
                    mesh.points,
                    mesh.geometry,
                    origins,
                    directions,
                    normals         = normals,
                    surface_normals = normals,
                    bvh             = None,
                    method          = "gregory",
                )
                self.assertTrue(0 < through.hit.sum() < len(origins))
                assert_same_data(through, scanned, RAYCAST_FIELDS)

    def test_bvh_gregory(self):
        """None at 64 faces or fewer, built once above, apart from bvh_bezier,
        and dropped with the other caches"""
        self.assertEqual(sheet(8).face_count, 64)
        self.assertIsNone(sheet(8).bvh_gregory)
        self.assertIsNone(ball().bvh_gregory)

        mesh = sheet(9)
        self.assertEqual(mesh.face_count, 81)
        built = mesh.bvh_gregory
        self.assertIsNotNone(built)
        self.assertIs(mesh.bvh_gregory, built)
        self.assertIsNone(mesh._bvh_bezier)
        bezier = mesh.bvh_bezier
        self.assertIsNot(bezier, built)
        self.assertIs(mesh.bvh_gregory, built)
        # the boxes of the sheet's Gregory control points are not those of its Bezier ones
        self.assertEqual(built.node_aabb_min.shape, bezier.node_aabb_min.shape)
        self.assertGreater(np.abs(built.node_aabb_min - bezier.node_aabb_min).max(), 1e-5)
        mesh.reset_cached_data()
        self.assertIsNone(mesh._bvh_gregory)
        self.assertIsNot(mesh.bvh_gregory, built)

    def test_forward_only_and_twosided(self):
        for label, mesh in (("24 quads", ball()), ("96 quads", ball(3))):
            with self.subTest(mesh=label):
                centre = np.zeros((1, 3))
                out    = np.array([[1.0, 0.2, 0.1]])
                # from inside, a ray meets the back of a face
                self.assertTrue(mesh.raycast(centre, out, method="gregory").hit[0])
                self.assertFalse(mesh.raycast(centre, out, method="gregory", twosided=False).hit[0])
                self.assertTrue(mesh.raycast(3.0 * out, -out, method="gregory", twosided=False).hit[0])
                # from outside, pointing away: only the backward cast hits, at the near side
                self.assertFalse(mesh.raycast(3.0 * out, out, method=SampleMethod.GREGORY).hit[0])
                behind = mesh.raycast(3.0 * out, out, method=SampleMethod.GREGORY, forward_only=False)
                self.assertTrue(behind.hit[0])
                self.assertGreater(behind.distances[0], 0.0)
                np.testing.assert_allclose(behind.projections, on_patches(mesh, behind.indices, behind.uvs), atol=1e-9)
                self.assertGreater(behind.projections[0] @ out[0], 0.9)

    def test_a_mesh_as_the_origins(self):
        """a mesh given casts from its points along its vertex normals"""
        mesh         = ball(3)
        inner        = ball(2)
        inner.points = 0.5 * inner.points
        hits         = mesh.raycast(inner, method="gregory")
        self.assertTrue(hits.hit.all())
        assert_same_data(
            hits, mesh.raycast(inner.points, inner.get_vertex_normals(), method=SampleMethod.GREGORY), RAYCAST_FIELDS
        )
        np.testing.assert_allclose(hits.projections, on_patches(mesh, hits.indices, hits.uvs), atol=1e-9)


class TestSubdivide(unittest.TestCase):
    """MeshData.subdivide(steps, method=GREGORY): cut as BILINEAR cuts, the
    points made on the Gregory patches"""

    def test_points_made_are_where_the_patches_have_them(self):
        """the mesh's own points stay, and each point made is the point of
        the Gregory patch of the face it is made on, where it is made"""
        for label, mesh in (("a cube", box()), ("24 quads", ball()), ("quads and triangles", with_triangles(sheet()))):
            for steps, method in ((1, "gregory"), (2, SubdivisionMethod.GREGORY), (3, "Gregory")):
                with self.subTest(mesh=label, steps=steps):
                    _, _, _, face, uv = _cut_faces(mesh, steps)
                    held = subdivided(mesh, steps, method=method)
                    own  = len(mesh.points)
                    np.testing.assert_array_equal(held.points[:own], mesh.points)
                    made = bezier_evaluate(
                        mesh.points, curve_normals(mesh), _quad_geometry(mesh.geometry)[face], uv, method=SampleMethod.GREGORY
                    )
                    np.testing.assert_allclose(held.points[own:], made, atol=1e-12)
                    self.assertLess(mesh.sample(held.points, method=SampleMethod.GREGORY).distances.max(), ON_SURFACE)

    def test_a_quad_is_cut_at_even_steps_of_its_patch(self):
        """the points of a mesh of quads are its faces' patches at each
        (a, b) / (steps + 1), and no other"""
        for label, mesh in (("a cube", box()), ("24 quads", ball()), ("a sheet", sheet())):
            for steps in (1, 2, 3):
                with self.subTest(mesh=label, steps=steps):
                    step     = np.arange(steps + 2) / (steps + 1)
                    uv       = np.array([(u, v) for u in step for v in step])
                    faces    = np.repeat(np.arange(mesh.face_count), len(uv))
                    expected = on_patches(mesh, faces, np.tile(uv, (mesh.face_count, 1)))
                    held     = subdivided(mesh, steps, method="gregory")
                    self.assertLess(gap(held.points, expected), 1e-12)
                    self.assertLess(gap(expected, held.points), 1e-12)

    def test_bezier_on_the_edges_and_not_inside(self):
        """the faces BILINEAR and BEZIER make; the points made on the mesh's
        edges where BEZIER has them, as the two share their edge curves; the
        points made inside the faces elsewhere"""
        for label, mesh in (("a cube", box()), ("24 quads", ball()), ("quads and triangles", with_triangles(ball()))):
            for steps in (1, 2, 3):
                with self.subTest(mesh=label, steps=steps):
                    gregory  = subdivided(mesh, steps, method=SubdivisionMethod.GREGORY)
                    bezier   = subdivided(mesh, steps, method=SubdivisionMethod.BEZIER)
                    bilinear = subdivided(mesh, steps, method=SubdivisionMethod.BILINEAR)
                    for other in (bezier, bilinear):
                        np.testing.assert_array_equal(gregory.indices, other.indices)
                        np.testing.assert_array_equal(gregory.counts, other.counts)
                    edges = len(mesh.points) + edge_count(mesh) * steps
                    np.testing.assert_allclose(gregory.points[:edges], bezier.points[:edges], atol=1e-12)
                    apart = np.linalg.norm(gregory.points[edges:] - bezier.points[edges:], axis=1)
                    self.assertGreater(apart.max(), 1e-3)
                    if label == "a cube":
                        # at most about 4% of an edge on the cube of 8 points
                        self.assertGreater(apart.max(), 0.03)
                        self.assertLess(apart.max(), 0.05)

    def test_finer_cuts_of_one_surface(self):
        """1 cut's points are among 3 cuts': the one surface, cut finer"""
        for label, mesh in (("24 quads", ball()), ("quads and triangles", with_triangles(sheet()))):
            with self.subTest(mesh=label):
                one   = subdivided(mesh, 1, method="gregory").points
                three = subdivided(mesh, 3, method="gregory").points
                self.assertLess(gap(one, three), 1e-12)

    def test_curves_toward_the_sphere(self):
        """points on the unit sphere: the points GREGORY makes come far
        closer to it than the bilinear patches' of as many faces"""
        def off(held):
            return np.abs(np.linalg.norm(held.points, axis=1) - 1.0).max()

        mesh = ball(3)
        self.assertLess(off(subdivided(mesh, 3, method="gregory")), 0.25 * off(subdivided(mesh, 3, method="bilinear")))

    def test_flat_is_bilinear(self):
        """on a flat grid of squares the patches do not curve"""
        flat = sheet(height=0.0)
        for steps in (2, 3):
            with self.subTest(steps=steps):
                np.testing.assert_allclose(
                    subdivided(flat, steps, method="gregory").points,
                    subdivided(flat, steps, method="bilinear").points,
                    atol=1e-12,
                )

    def test_no_steps(self):
        held = subdivided(sheet(), 0, method=SubdivisionMethod.GREGORY)
        np.testing.assert_array_equal(held.points, sheet().points)
        np.testing.assert_array_equal(held.indices, sheet().indices)

    def test_ngons_refused(self):
        for method in ("gregory", SubdivisionMethod.GREGORY):
            with self.subTest(method=method):
                mesh = pentagon()
                with self.assertRaises(NotImplementedError) as caught:
                    mesh.subdivide(1, method=method)
                self.assertIn("method='gregory'",  str(caught.exception))
                self.assertIn("Gregory patch",     str(caught.exception))
                self.assertIn("method='bilinear'", str(caught.exception))
                self.assertEqual(len(mesh.points), 5)

    def test_options_of_catmull_clark_refused(self):
        """keep_borders, keep_edges and fit are refused as BEZIER refuses
        them, the mesh left as it was"""
        for option in ("keep_borders", "keep_edges", "fit"):
            with self.subTest(option=option):
                mesh = box()
                with self.assertRaises(ValueError) as caught:
                    mesh.subdivide(1, method="gregory", **{option: True})
                self.assertIn(option, str(caught.exception))
                self.assertIn("'gregory'", str(caught.exception))
                self.assertEqual(len(mesh.points), 8)
                with self.assertRaises(ValueError) as bezier:
                    box().subdivide(1, method="bezier", **{option: True})
                self.assertEqual(str(caught.exception), str(bezier.exception).replace("bezier", "gregory"))

    def test_uvs_cut_as_bilinear(self):
        """a UV set has no normals to curve by: cut as BILINEAR cuts it, and
        as its mesh is cut, face for face"""
        uv = UVData(points=[[0, 0], [1, 0], [1, 1.5], [0, 1]], indices=[0, 1, 2, 3], counts=[4])
        gregory, bilinear = uv.copy(), uv.copy()
        gregory.subdivide(2, method="gregory")
        bilinear.subdivide(2, method="bilinear")
        np.testing.assert_array_equal(gregory.points, bilinear.points)
        np.testing.assert_array_equal(gregory.indices, bilinear.indices)

        mesh    = with_triangles(sheet())
        of_mesh = UVData(points=np.asarray(mesh.points)[:, [0, 2]], indices=mesh.indices, counts=mesh.counts)
        flat    = of_mesh.copy()
        of_mesh.subdivide(2, method=SubdivisionMethod.GREGORY)
        flat.subdivide(2, method=SubdivisionMethod.BILINEAR)
        np.testing.assert_array_equal(of_mesh.points, flat.points)
        np.testing.assert_array_equal(of_mesh.indices, subdivided(mesh, 2, method="gregory").indices)

    def test_normals_dropped(self):
        mesh         = sheet()
        mesh.normals = mesh.get_vertex_normals()
        mesh.subdivide(1, method="gregory")
        self.assertIsNone(mesh.normals)


class TestFollowers(unittest.TestCase):
    """a skin, targets and materials of the mesh take GREGORY too"""

    def test_skins(self):
        """a weight has no normal to curve by: SkinData and SkinList cut the
        weights as BEZIER does, which is as the bilinear patches blend them"""
        mesh    = with_triangles(sheet())
        weights = np.random.default_rng(5).random((len(mesh.points), 3))
        weights /= weights.sum(axis=1, keepdims=True)
        as_points        = mesh.copy()
        as_points.points = weights
        as_points.subdivide(2, method="bilinear")

        def skin():
            return SkinData(weights=weights.copy(), influences=["a", "b", "c"], mesh_uuid=mesh.uuid)

        bezier = skin()
        bezier.subdivide(mesh, 2, method="bezier")
        for method in ("gregory", SubdivisionMethod.GREGORY):
            with self.subTest(method=method):
                alone, listed, kept = skin(), skin(), skin()
                alone.subdivide(mesh, 2, method=method)
                SkinList([listed]).subdivide(mesh, 2, method=method)
                for held in (alone, listed):
                    np.testing.assert_array_equal(held.weights, bezier.weights)
                    np.testing.assert_allclose(held.weights, as_points.points, atol=1e-12)
                    self.assertEqual(len(held.weights), len(subdivided(mesh, 2, method=method).points))
                SkinList([kept]).subdivide(mesh, 2, method=method, keep_size=True)
                np.testing.assert_allclose(kept.weights, weights, atol=1e-12)

    def test_targets(self):
        """the subdivided mesh moved by the subdivided target is the moved
        mesh subdivided, by MorphData and by MorphList; the target is not
        the one BEZIER makes, and moves the points around the one it moved"""
        centre = 4 * 9 + 4
        made   = {}
        for label, method in (("data", "gregory"), ("list", SubdivisionMethod.GREGORY), ("bezier", "bezier")):
            with self.subTest(call=label):
                mesh = sheet(8, high=8.0)
                morph = MorphData(
                    offsets=[[0.0, 0.5, 0.0]], indices=np.array([centre], dtype=np.int32), name="up", mesh_uuid=mesh.uuid
                )
                moved  = mesh.copy()
                points = np.array(moved.points)
                points[centre] += [0.0, 0.5, 0.0]
                moved.points = points
                if label == "data":
                    morph.subdivide(mesh, 3, method=method)
                else:
                    MorphList([morph]).subdivide(mesh, 3, method=method)
                mesh.subdivide(3, method=method)
                moved.subdivide(3, method=method)
                points = np.array(mesh.points)
                points[np.asarray(morph.indices)] += np.asarray(morph.offsets)
                np.testing.assert_allclose(points, moved.points, atol=1e-12)
                self.assertGreater(len(morph.indices), 1)
                self.assertLess(len(morph.indices), len(mesh.points) // 3)
                made[label] = dense(morph, len(mesh.points))
        np.testing.assert_array_equal(made["data"], made["list"])
        self.assertGreater(np.abs(made["data"] - made["bezier"]).max(), 1e-3)

    def test_materials(self):
        """a face's faces made are its material's, as under BEZIER: a
        triangle's and a quad's (steps + 1)^2 each"""
        mesh = with_triangles(sheet())  # quad, triangle, triangle, quad, ...

        def material():
            return MaterialData(name="some", mesh_uuid=mesh.uuid, faces=np.array([1, 3], dtype=np.int32))

        bezier = material()
        bezier.subdivide(mesh, 2, method="bezier")
        for method in ("gregory", SubdivisionMethod.GREGORY):
            with self.subTest(method=method):
                alone  = material()
                listed = MaterialList([material()])
                alone.subdivide(mesh, 2, method=method)
                listed.subdivide(mesh, 2, method=method)
                for held in (alone, listed[0]):
                    np.testing.assert_array_equal(held.faces, bezier.faces)
                    np.testing.assert_array_equal(held.faces, np.r_[9:18, 27:36])
                self.assertEqual(len(subdivided(mesh, 2, method=method).counts), 9 * len(mesh.counts))

    def test_ngons_refused_before_the_mesh(self):
        """a record called first refuses what the mesh would, and is left as it was"""
        mesh     = pentagon()
        skin     = SkinData(weights=np.eye(5), influences=list("abcde"), mesh_uuid=mesh.uuid)
        morph    = MorphData(offsets=[[0.0, 0.0, 1.0]], indices=np.array([0], dtype=np.int32), name="lift", mesh_uuid=mesh.uuid)
        material = MaterialData(name="all", mesh_uuid=mesh.uuid, faces=np.array([0], dtype=np.int32))
        for call in (
            lambda: skin.subdivide(mesh, 1, method="gregory"),
            lambda: SkinList([skin]).subdivide(mesh, 1, method=SubdivisionMethod.GREGORY),
            lambda: morph.subdivide(mesh, 1, method="gregory"),
            lambda: MorphList([morph]).subdivide(mesh, 1, method=SubdivisionMethod.GREGORY),
            lambda: material.subdivide(mesh, 1, method="gregory"),
            lambda: MaterialList([material]).subdivide(mesh, 1, method=SubdivisionMethod.GREGORY),
        ):
            with self.assertRaises(NotImplementedError) as caught:
                call()
            self.assertIn("method='gregory'", str(caught.exception))
        with self.assertRaises(ValueError):
            skin.subdivide(box(), 1, method="gregory", keep_edges=True)
        np.testing.assert_array_equal(skin.weights,   np.eye(5))
        np.testing.assert_array_equal(morph.indices,  [0])
        np.testing.assert_array_equal(material.faces, [0])


class TestResampler(unittest.TestCase):
    """MeshDataResampler with GREGORY: a ball of 24 quads read from a finer
    one, turned and a tenth larger"""

    def setUp(self):
        super().setUp()
        self.src       = ball()
        self.dst       = turned(ball(2))
        self.resampler = MeshDataResampler(self.src, self.dst)
        height         = (self.src.points[:, 2] + 1.0) / 2.0
        self.skin      = SkinData(weights=np.column_stack([1.0 - height, height]), influences=["a", "b"])

    def test_get_sample_data(self):
        """the closest points are MeshData.sample's with GREGORY, kept apart
        from BEZIER's; with raycast each is where its vertex's normal ray
        meets the Gregory patches"""
        r       = self.resampler
        closest = r.get_sample_data(ResampleMode.SPATIAL, "gregory")
        self.assertIs(r.get_sample_data(ResampleMode.SPATIAL, SampleMethod.GREGORY), closest)
        self.assertIsNot(r.get_sample_data(ResampleMode.SPATIAL, SampleMethod.BEZIER), closest)
        self.assertIsNot(r.get_sample_data(ResampleMode.SPATIAL), closest)
        assert_same_data(closest, self.src.sample(self.dst, method=SampleMethod.GREGORY))

        hit = r.get_sample_data(ResampleMode.SPATIAL, SampleMethod.GREGORY, raycast=True)
        self.assertIsNot(hit, closest)
        self.assertIs(r.get_sample_data(ResampleMode.SPATIAL, "gregory", raycast=True), hit)
        self.assertIsNot(r.get_sample_data(ResampleMode.SPATIAL, "bezier", raycast=True), hit)
        np.testing.assert_allclose(hit.projections, on_patches(self.src, hit.indices, hit.uvs), atol=1e-9)
        directions = self.dst.get_vertex_normals(angle_weighted=True, area_weighted=True)
        self.assertLess(np.abs(np.cross(hit.projections - self.dst.points, directions)).max(), 1e-9)
        self.assertGreater(np.abs(hit.projections - closest.projections).max(), 1e-3)

    def test_resample_mesh(self):
        """the points are on the source's Gregory patches, where the lookup
        found them, and off its BEZIER ones"""
        for raycast in (False, True):
            for method in ("gregory", SampleMethod.GREGORY):
                with self.subTest(raycast=raycast, method=method):
                    out  = self.resampler.resample_mesh(method=method, raycast=raycast)
                    data = self.resampler.get_sample_data(ResampleMode.SPATIAL, method, raycast=raycast)
                    np.testing.assert_allclose(out.points, on_patches(self.src, data.indices, data.uvs), atol=1e-12)
                    self.assertLess(self.src.sample(out.points, method="gregory").distances.max(), ON_SURFACE)
                    self.assertGreater(self.src.sample(out.points, method="bezier").distances.max(), 1e-3)
                    np.testing.assert_array_equal(out.indices, self.dst.indices)
                    np.testing.assert_array_equal(out.counts, self.dst.counts)

    def test_resample_mesh_of_a_posed_source(self):
        """a mesh given is read on its own Gregory patches, where the lookup
        found each point on the source's"""
        posed  = self.src.copy()
        points = np.array(posed.points)
        points[0] *= 1.3
        posed.points = points
        data         = self.resampler.get_sample_data(ResampleMode.SPATIAL, "gregory")
        out          = self.resampler.resample_mesh(posed, method="gregory")
        np.testing.assert_allclose(out.points, on_patches(posed, data.indices, data.uvs), atol=1e-12)
        self.assertGreater(np.abs(out.points - self.resampler.resample_mesh(method="gregory").points).max(), 1e-2)

    def test_resample_mesh_keeps_its_offset(self):
        """maintain_offset moves each point off its Gregory patch along the
        patch's own normal there (bezier_vectors with GREGORY)"""
        data = self.resampler.get_sample_data(ResampleMode.SPATIAL, "gregory")
        out  = self.resampler.resample_mesh(method=SampleMethod.GREGORY, maintain_offset=True)
        du, dv = bezier_vectors(
            self.src.points, curve_normals(self.src), data.geometry, data.uvs, method=SampleMethod.GREGORY
        )
        normals = np.cross(du, dv)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        offsets  = np.einsum("ij,ij->i", self.dst.points - data.projections, data.normals)
        expected = on_patches(self.src, data.indices, data.uvs) + offsets[:, None] * normals
        np.testing.assert_allclose(out.points, expected, atol=1e-12)
        # the destination stands a tenth off the source: it comes back nearly where it was
        self.assertLess(np.abs(out.points - self.dst.points).max(), 0.03)

    def test_resample_skin_weights(self):
        """the weights are read where the GREGORY lookup found each vertex,
        closest point or ray"""
        for raycast in (False, True):
            for method in ("gregory", SampleMethod.GREGORY):
                with self.subTest(raycast=raycast, method=method):
                    out  = self.resampler.resample_skin_weights(self.skin.copy(), method=method, raycast=raycast)
                    data = self.resampler.get_sample_data(ResampleMode.SPATIAL, "gregory", raycast=raycast)
                    np.testing.assert_array_equal(out.weights, data(self.skin.weights))
                    np.testing.assert_allclose(out.weights.sum(axis=1), 1.0, atol=1e-12)
                    bezier = self.resampler.resample_skin_weights(self.skin.copy(), method="bezier", raycast=raycast)
                    self.assertGreater(np.abs(out.weights - bezier.weights).max(), 1e-5)

        compact = self.resampler.resample_skin_weights(self.skin.to_compact_skin_data(), method="gregory")
        plain   = self.resampler.resample_skin_weights(self.skin.copy(), method="gregory")
        np.testing.assert_allclose(compact.to_skin_data().weights, plain.weights, atol=1e-12)

    def test_resample_skin_weights_robust(self):
        """ROBUST_BILINEAR takes its matches from the GREGORY lookup"""
        options = RobustBilinearSkinTransferOptions(search_radius=1.0)
        robust = self.resampler.resample_skin_weights(
            self.skin.copy(), mode=ResampleMode.ROBUST_BILINEAR, method=SampleMethod.GREGORY, options=options
        )
        plain = self.resampler.resample_skin_weights(self.skin.copy(), method="gregory")
        np.testing.assert_allclose(robust.weights.sum(axis=1), 1.0, atol=1e-9)
        np.testing.assert_allclose(robust.weights, plain.weights, atol=1e-9)

    def ramp(self) -> MapData:
        """a map of the source: a value a vertex, from 0.1 to 0.9"""
        values = SkinData(weights=np.linspace(0.1, 0.9, self.src.point_count)[:, None].copy(), influences=["ramp"])
        return MapData.from_skin_data(values, mesh_data=self.src, name="wrinkle", component_type="v")

    def test_resample_map(self):
        """a map is resampled as the one-influence skin it is: a map of the
        destination, by the lookup GREGORY makes, closest point or ray"""
        held = self.ramp()
        for raycast in (False, True):
            for method in ("gregory", SampleMethod.GREGORY):
                with self.subTest(raycast=raycast, method=method):
                    with mock.patch.object(
                        MeshDataResampler, "get_sample_data", autospec=True, side_effect=MeshDataResampler.get_sample_data
                    ) as lookup:
                        out = self.resampler.resample_map(held, method=method, raycast=raycast)
                    self.assertEqual(lookup.call_count, 1)
                    self.assertEqual(lookup.call_args.args[1:], (ResampleMode.SPATIAL, SampleMethod.GREGORY))
                    self.assertEqual(lookup.call_args.kwargs["raycast"], raycast)
                    self.assertIsInstance(out, MapData)
                    self.assertEqual(out.name, "wrinkle")
                    self.assertEqual(out.component_type, "v")
                    skin  = self.resampler.resample_skin_weights(held.to_skin_data(self.src), method=method, raycast=raycast)
                    again = MapData.from_skin_data(skin, mesh_data=self.dst, name="wrinkle", component_type="v")
                    np.testing.assert_array_equal(out.indices, again.indices)
                    np.testing.assert_array_equal(out.values, again.values)

    def test_uv_mode_refuses_gregory_for_weights(self):
        """the UV lookup is flat and a weight has no normal: GREGORY would be
        BILINEAR there, and is refused by its name, for a skin and for a map"""
        src, dst = sheet(4), sheet(6)
        resampler = MeshDataResampler(src, dst, src_uv=planar_uvs(src), dst_uv=planar_uvs(dst))
        skin      = SkinData(weights=np.column_stack([src.points[:, 0] / 4.0, 1.0 - src.points[:, 0] / 4.0]), influences=["a", "b"])
        mask      = SkinData(weights=skin.weights[:, :1].copy(), influences=["mask"])
        held      = MapData.from_skin_data(mask, mesh_data=src, name="wrinkle", component_type="v")
        for method in ("gregory", SampleMethod.GREGORY):
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, r"SampleMethod\.GREGORY has no effect"):
                    resampler.resample_skin_weights(skin.copy(), mode=ResampleMode.UV, method=method)
                with self.assertRaisesRegex(ValueError, r"SampleMethod\.GREGORY has no effect"):
                    resampler.resample_skin_weights(skin.to_compact_skin_data(), mode=ResampleMode.UV, method=method)
                with self.assertRaisesRegex(ValueError, r"SampleMethod\.GREGORY has no effect"):
                    resampler.resample_map(held, method=method, mode=ResampleMode.UV)
        # the other pairs still run
        self.assertEqual(resampler.resample_skin_weights(skin.copy(), mode=ResampleMode.UV).weights.shape, (dst.point_count, 2))
        self.assertEqual(resampler.resample_map(held, mode=ResampleMode.UV).name, "wrinkle")

    def test_uv_mode_takes_gregory_for_points(self):
        """in UV mode the lookup is BILINEAR's, shared, and a mesh or a
        target is still read on the Gregory patches there"""
        src, dst = sheet(4), sheet(6)
        resampler = MeshDataResampler(src, dst, src_uv=planar_uvs(src), dst_uv=planar_uvs(dst))
        data      = resampler.get_sample_data(ResampleMode.UV, "gregory")
        self.assertIs(data, resampler.get_sample_data(ResampleMode.UV, SampleMethod.BILINEAR))
        out      = resampler.resample_mesh(mode=ResampleMode.UV, method=SampleMethod.GREGORY)
        expected = bezier_evaluate(src.points, curve_normals(src), data.geometry, data.uvs, method="gregory")
        np.testing.assert_allclose(out.points, expected, atol=1e-12)
        self.assertGreater(np.abs(out.points - resampler.resample_mesh(mode=ResampleMode.UV).points).max(), 1e-3)

        posed = sheet(4, height=0.6)
        morph = resampler.resample_morph_target(
            MorphData.from_mesh_data(src, posed), mode=ResampleMode.UV, method="gregory", use_neighbors=False
        )
        moved = resampler.resample_mesh(posed, mode=ResampleMode.UV, method="gregory")
        np.testing.assert_allclose(dense(morph, dst.point_count), moved.points - out.points, atol=1e-12)

    def test_resample_morph_target(self):
        """a target that moves nothing moves nothing, one that moves every
        point alike moves every destination point so, and any target is the
        posed source's Gregory patches less the source's"""
        count  = self.src.point_count
        step   = np.array([0.3, -0.2, 0.5])
        zero   = MorphData(name="zero", offsets=np.zeros((count, 3)), indices=np.arange(count))
        slide  = MorphData(name="slide", offsets=np.tile(step, (count, 1)), indices=np.arange(count))
        posed  = self.src.copy()
        points = np.array(posed.points)
        points[0] *= 1.3
        posed.points = points
        poke         = MorphData.from_mesh_data(self.src, posed)
        for raycast in (False, True):
            for method in ("gregory", SampleMethod.GREGORY):
                with self.subTest(raycast=raycast, method=method):
                    out = self.resampler.resample_morph_target(zero, method=method, raycast=raycast)
                    self.assertEqual(out.indices.size, 0)
                    self.assertEqual(np.asarray(out.offsets).shape, (0, 3))

                    out = self.resampler.resample_morph_target(slide, method=method, raycast=raycast)
                    np.testing.assert_array_equal(out.indices, np.arange(self.dst.point_count))
                    np.testing.assert_allclose(out.offsets, np.tile(step, (self.dst.point_count, 1)), atol=1e-12)

                    out   = self.resampler.resample_morph_target(poke, method=method, raycast=raycast, use_neighbors=False)
                    moved = self.resampler.resample_mesh(posed, method=method, raycast=raycast)
                    rest  = self.resampler.resample_mesh(method=method, raycast=raycast)
                    np.testing.assert_allclose(dense(out, self.dst.point_count), moved.points - rest.points, atol=1e-12)
                    bezier = self.resampler.resample_morph_target(poke, method="bezier", raycast=raycast, use_neighbors=False)
                    self.assertGreater(
                        np.abs(dense(out, self.dst.point_count) - dense(bezier, self.dst.point_count)).max(), 1e-3
                    )

    def test_resample_morph_target_of_a_mesh(self):
        """a posed mesh in, the posed destination out: its points plus the GREGORY offsets"""
        posed        = self.src.copy()
        posed.points = self.src.points + [0.3, -0.2, 0.5]
        out          = self.resampler.resample_morph_target(posed, method=SampleMethod.GREGORY)
        self.assertIsInstance(out, MeshData)
        np.testing.assert_allclose(out.points, self.dst.points + [0.3, -0.2, 0.5], atol=1e-12)

    def test_resample_uv_onto_the_source_itself(self):
        """a mesh onto itself gets its own UVs back, as with BEZIER"""
        src = sheet(6)
        uv  = planar_uvs(src)
        for raycast in (False, True):
            for method in ("gregory", SampleMethod.GREGORY):
                with self.subTest(raycast=raycast, method=method):
                    gregory = MeshDataResampler(src, src, src_uv=uv).resample_uv(method=method, raycast=raycast)
                    bezier  = MeshDataResampler(src, src, src_uv=uv).resample_uv(method=SampleMethod.BEZIER, raycast=raycast)
                    np.testing.assert_array_equal(gregory.counts, src.counts)
                    np.testing.assert_allclose(gregory.points[gregory.indices], bezier.points[bezier.indices], atol=1e-9)
                    np.testing.assert_allclose(gregory.points[gregory.indices], uv.points[uv.indices], atol=1e-9)

    def test_resample_uv_onto_another_mesh(self):
        """a UV set for the destination, a UV a corner, read where
        MeshData.sample finds each vertex on the Gregory patches: near the
        BEZIER and the BILINEAR ones, and neither"""
        src      = sheet(6)
        uv       = planar_uvs(src)
        dst      = sheet(7, low=0.3, high=3.7, lift=0.05)
        found    = src.sample(dst, method="gregory")
        expected = compute_samples(uv.points, found.weights, uv.geometry[found.indices])
        for method in ("gregory", SampleMethod.GREGORY):
            with self.subTest(method=method):
                out = MeshDataResampler(src, dst, src_uv=uv).resample_uv(method=method)
                self.assertIsInstance(out, UVData)
                self.assertEqual(out.name, "map1")
                np.testing.assert_array_equal(out.counts, dst.counts)
                self.assertEqual(out.indices.size, dst.indices.size)
                np.testing.assert_allclose(out.points[out.indices], expected[dst.indices], atol=1e-9)
        for raycast in (False, True):
            with self.subTest(raycast=raycast):
                resampler = MeshDataResampler(src, dst, src_uv=uv)
                gregory, bezier, bilinear = (
                    resampler.resample_uv(method=method, raycast=raycast)
                    for method in (SampleMethod.GREGORY, SampleMethod.BEZIER, SampleMethod.BILINEAR)
                )
                np.testing.assert_array_equal(gregory.counts, dst.counts)
                to_bezier   = np.abs(gregory.points[gregory.indices] - bezier.points[bezier.indices]).max()
                to_bilinear = np.abs(gregory.points[gregory.indices] - bilinear.points[bilinear.indices]).max()
                self.assertGreater(to_bezier, 1e-6)
                self.assertLess(to_bezier, to_bilinear)
                self.assertLess(to_bilinear, 0.01)

    def test_resample_uv_reads_a_stray_corner_off_its_shell(self):
        """a UV shell a source face: a corner whose vertex lands on another
        face than its own face's reads that face's shell, at the nearest
        point of its Gregory patch; the others read where their vertex lands"""
        src_uv = face_shells(self.src)
        dst    = turned(ball(2), scale=0.95)
        uv     = MeshDataResampler(self.src, dst, src_uv=src_uv).resample_uv(method=SampleMethod.GREGORY)

        shell  = np.zeros(self.src.face_count, dtype=np.int64)
        for number, faces in enumerate(src_uv.shell_faces):
            shell[faces] = number
        found     = self.src.sample(dst, method="gregory")
        centroids = dst.points[dst.geometry].mean(axis=1)
        wanted    = np.repeat(shell[self.src.sample(centroids).indices], dst.counts)
        landed    = found.indices[dst.indices]
        stray     = shell[landed] != wanted
        self.assertTrue(0 < stray.sum() < stray.size)

        read = compute_samples(src_uv.points, found.weights[dst.indices], src_uv.geometry[landed])
        np.testing.assert_allclose(uv.points[uv.indices][~stray], read[~stray], atol=1e-9)
        normals = curve_normals(self.src)
        for corner in np.flatnonzero(stray):
            faces = src_uv.shell_faces[wanted[corner]]
            point = found.projections[dst.indices[corner]][None]
            near  = sample_patches(point, self.src.points, self.src.geometry[faces], surface_normals=normals, method="gregory")
            want  = compute_samples(src_uv.points, near.weights, src_uv.geometry[faces][near.indices])
            self.assertLess(np.abs(uv.points[uv.indices[corner]] - want[0]).max(), 1e-9)

    def test_resample_uv_splits_at_a_cut(self):
        """a tube unwrapped flat, one shell cut down one side: with GREGORY a
        face across the cut reads its far corners on its own side of it, on
        the Gregory patches, so no face stretches over the atlas"""
        src, src_uv = tube(12, 6)
        dst, _ = tube(16, 9, radius=1.05, turn=0.1)
        corner = dst.points[dst.indices]
        angle  = np.mod(np.arctan2(corner[:, 2], corner[:, 0]), 2.0 * np.pi) / (2.0 * np.pi)
        centre = dst.points[dst.geometry].mean(axis=1)
        side   = np.repeat(np.mod(np.arctan2(centre[:, 2], centre[:, 0]), 2.0 * np.pi) / (2.0 * np.pi), 4)
        want   = np.where(np.abs(angle - side) > 0.5, np.round(side), angle)
        for raycast in (False, True):
            for method in ("gregory", SampleMethod.GREGORY):
                with self.subTest(raycast=raycast, method=method):
                    resampler = MeshDataResampler(src, dst, src_uv=src_uv)
                    with mock.patch.object(
                        MeshDataResampler,
                        "_project_onto_each",
                        autospec    = True,
                        side_effect = MeshDataResampler._project_onto_each,
                    ) as beside:
                        uv = resampler.resample_uv(method=method, raycast=raycast)
                    # the corners past the cut are read again, on the Gregory patches
                    self.assertGreater(beside.call_count, 0)
                    for call in beside.call_args_list:
                        self.assertIs(call.args[-1], SampleMethod.GREGORY)
                    held = uv.points[uv.geometry][..., 0]
                    self.assertEqual(int(np.sum(np.ptp(held, axis=1) > 0.5)), 0)
                    self.assertGreater(uv.point_count, dst.point_count)
                    self.assertLess(np.abs(uv.points[uv.indices][:, 0] - want).max(), 0.01)

        twin, _ = tube(12, 6, radius=1.01)
        back = MeshDataResampler(src, twin, src_uv=src_uv).resample_uv(method="gregory")
        np.testing.assert_allclose(back.points[back.indices], src_uv.points[src_uv.indices], atol=1e-9)
        self.assertEqual(back.point_count, src_uv.point_count)


class TestRender(unittest.TestCase):
    """cgmath.render with sample_method GREGORY: the function, a list of
    entries, and a Scene"""

    def test_a_scene_holds_the_value(self):
        """a Scene keeps GREGORY as "gregory", however it is given, and
        hands it to every mesh it renders"""
        by_attribute               = Scene("c")
        by_attribute.sample_method = SampleMethod.GREGORY
        scenes = (
            Scene("a", sample_method="gregory"),
            Scene("b", sample_method=SampleMethod.GREGORY),
            by_attribute,
            Scene("d").configure(sample_method=SampleMethod.GREGORY),
            Scene("e").configure(sample_method="gregory"),
        )
        for scene in scenes:
            with self.subTest(scene=scene.name):
                self.assertEqual(scene.sample_method, "gregory")
                scene.add(box())
                self.assertEqual([entry["sample_method"] for entry in scene._render_inputs().entries], ["gregory"])

    def test_the_frame_shows_the_gregory_patches(self):
        """a pixel's depth is the distance along its ray to the Gregory
        patches, as MeshData.raycast finds it, and NaN where the ray misses"""
        for label, mesh in (("a cube", box()), ("96 quads", ball(3))):
            for method in ("gregory", SampleMethod.GREGORY):
                with self.subTest(mesh=label, method=method):
                    frame = render(
                        mesh          = mesh,
                        sample_method = method,
                        camera_matrix = CAMERA,
                        angle_of_view = 35.0,
                        resolution    = SIZE,
                        return_depth  = True,
                    )
                    origins, directions = _generate_camera_rays(CAMERA, 35.0, SIZE[0], SIZE[1])
                    hits = mesh.raycast(origins, directions, method="gregory")
                    self.assertTrue(0 < hits.hit.sum() < hits.hit.size)
                    np.testing.assert_array_equal(~np.isnan(frame.depth), hits.hit.reshape(SIZE[1], SIZE[0]))
                    np.testing.assert_allclose(frame.depth, hits.distances.reshape(SIZE[1], SIZE[0]), atol=1e-12)
                    np.testing.assert_array_equal(frame.array[..., 3] > 0, hits.hit.reshape(SIZE[1], SIZE[0]))

    def test_a_scene_renders_between_bilinear_and_bezier(self):
        """a cube of 8 points: the GREGORY frame is not the BILINEAR one, and
        is near the BEZIER one without being it, in its pixels and its depth"""
        frames, depths = {}, {}
        for method in ("bilinear", "bezier", "gregory"):
            scene = Scene(method, sample_method=method, resolution=SIZE, samples_per_pixel=1).add(box())
            frame = scene.render(camera_matrix=CAMERA, return_depth=True)
            self.assertEqual(frame.array.shape, (SIZE[1], SIZE[0], 4))
            frames[method] = frame.array.astype(np.int64)
            depths[method] = frame.depth

        def pixels(one, two):
            return np.abs(frames[one] - frames[two])

        def depth(one, two):
            both = ~np.isnan(depths[one]) & ~np.isnan(depths[two])
            return np.abs(depths[one] - depths[two])[both]

        self.assertGreater(int((pixels("gregory", "bilinear").max(axis=2) > 0).sum()), 500)
        self.assertGreater(int((pixels("gregory", "bezier").max(axis=2) > 0).sum()), 0)
        self.assertLess(pixels("gregory", "bezier").mean(), 0.5 * pixels("gregory", "bilinear").mean())
        self.assertGreater(depth("gregory", "bezier").max(), 1e-3)
        self.assertLess(depth("gregory", "bezier").mean(), 0.5 * depth("gregory", "bilinear").mean())
        # the curved patches bow out of the cube: more of the frame is covered
        covered = {method: int((~np.isnan(held)).sum()) for method, held in depths.items()}
        self.assertGreater(covered["gregory"], 1.1 * covered["bilinear"])
        self.assertLess(abs(covered["gregory"] - covered["bezier"]), 0.1 * covered["bezier"])

    def test_an_entry_names_its_own_method(self):
        """an entry's sample_method wins over the call's, and an unknown one
        is refused"""
        options = {"camera_matrix": CAMERA, "resolution": SIZE}
        alone   = render(mesh=box(), sample_method=SampleMethod.GREGORY, **options)
        entry   = render(scene=[{"mesh": box(), "sample_method": "gregory"}], sample_method="bilinear", **options)
        named   = render(scene=[{"mesh": box(), "sample_method": SampleMethod.GREGORY}], **options)
        np.testing.assert_array_equal(entry.array, alone.array)
        np.testing.assert_array_equal(named.array, alone.array)
        self.assertFalse(np.array_equal(alone.array, render(mesh=box(), **options).array))
        self.assertFalse(np.array_equal(alone.array, render(mesh=box(), sample_method="bezier", **options).array))
        with self.assertRaises(ValueError):
            render(mesh=box(), sample_method="cubic", **options)

    def test_the_render_casts_as_raycast(self):
        """the bands cast their rays through the arrays the render prepares:
        the hits MeshData.raycast gives, bit for bit, by the Gregory BVH
        above 64 faces"""
        for label, mesh in (("a cube", box()), ("96 quads", ball(3)), ("144 quads and triangles", with_triangles(ball(3)))):
            for twosided, method in ((True, "gregory"), (False, SampleMethod.GREGORY)):
                with self.subTest(mesh=label, twosided=twosided):
                    origins, directions = rays(300, seed=6, reach=1.2)
                    entry = {
                        "mesh":          mesh,
                        "uv":            None,
                        "sample_method": method,
                        "twosided":      twosided,
                        "world_matrix":  np.eye(4),
                    }
                    prep = _tiles._prepare(entry)
                    hit, hits = _tiles._cast_hits(prep, origins, directions)
                    ref = mesh.raycast(origins, directions, method="gregory", forward_only=True, twosided=twosided)
                    np.testing.assert_array_equal(hit, ref.hit)
                    self.assertTrue(0 < hit.sum() < hit.size)
                    wanted = (ref.indices[hit], ref.weights[hit], ref.projections[hit], ref.normals[hit], ref.distances[hit])
                    for got, want in zip(hits, wanted):
                        self.assertEqual(got.tobytes(), want.tobytes())
                    self.assertIs(prep.bvh, mesh.bvh_gregory)
                    self.assertEqual(prep.bvh is None, mesh.face_count <= 64)

    def test_a_saved_scene_keeps_gregory(self):
        """every format saves "gregory", and the scene loaded renders the
        frame the scene saved does"""
        scene = Scene("o", sample_method=SampleMethod.GREGORY, resolution=(16, 16), samples_per_pixel=1)
        scene.add(box())
        shown = scene.render().array.copy()
        self.assertFalse(np.array_equal(shown, scene.copy().configure(sample_method="bezier").render().array))
        with tempfile.TemporaryDirectory() as tmp:
            for ext in FORMATS:
                path = scene.save(os.path.join(tmp, f"o.{ext}"))
                for mode in (ext, None):
                    with self.subTest(format=ext, mode=mode):
                        loaded = Scene.load(path, mode=mode)
                        self.assertEqual(loaded.sample_method, "gregory")
                        assert_same(self, scene, loaded, f"o.{ext}")
                        np.testing.assert_array_equal(loaded.render().array, shown)
        self.assertEqual(scene.copy().sample_method, "gregory")

    def test_a_change_to_gregory_drops_the_kept_frame(self):
        """the frame kept is the frame of the scene's settings: BEZIER's is
        not kept once the scene samples with GREGORY"""
        scene = Scene("s", sample_method="bezier", resolution=(16, 16), samples_per_pixel=1).add(box())
        kept  = scene.render().array.copy()
        self.assertIsNotNone(scene.frame)
        scene.sample_method = SampleMethod.GREGORY
        self.assertIsNone(scene.frame)
        self.assertFalse(np.array_equal(scene.render().array, kept))

    def test_autofit_leaves_the_margin_bezier_has(self):
        """the Gregory patches bow out of the mesh's points as the Bezier
        ones do: autofit leaves the same margin of 1.15 around them"""
        for given in ("gregory", "GREGORY", "Gregory", SampleMethod.GREGORY):
            with self.subTest(given=given):
                self.assertTrue(_scene_uses_bezier([{"sample_method": given}]))
                self.assertTrue(_scene_uses_bezier([{"sample_method": "bilinear"}, {"sample_method": given}]))
                self.assertAlmostEqual(_resolve_fit_padding(None, [{"sample_method": given}]), 1.15)
                self.assertEqual(_resolve_fit_padding(1.0, [{"sample_method": given}]), 1.0)
                self.assertEqual(_resolve_fit_padding(2.5, [{"sample_method": given}]), 2.5)
        scene = Scene("s", sample_method="gregory").add(box())
        self.assertTrue(_scene_uses_bezier(scene._render_inputs().entries))

        def by_the_function(method, **options) -> float:
            frame = render(mesh=box(), sample_method=method, resolution=(32, 32), **options)
            return float(np.linalg.norm(frame.camera_matrix[:3, 3]))

        def by_a_scene(method) -> float:
            held = Scene("s", sample_method=method, resolution=(32, 32), samples_per_pixel=1).add(box())
            return float(np.linalg.norm(held.render(default_light=False).camera_matrix[:3, 3]))

        for distance in (by_the_function, by_a_scene):
            with self.subTest(distance=distance.__name__):
                # the cube is about the origin, so the camera stands 1.15 times as far
                np.testing.assert_allclose(distance("gregory"), 1.15 * distance("bilinear"), rtol=1e-9)
                np.testing.assert_allclose(distance(SampleMethod.GREGORY), distance("bezier"), rtol=1e-12)
        np.testing.assert_allclose(by_the_function("gregory", fit_padding=1.0), by_the_function("bilinear"), rtol=1e-9)

    def test_a_turntable_resolves_the_margin_too(self):
        for given in ("gregory", SampleMethod.GREGORY):
            with self.subTest(given=given):
                self.assertAlmostEqual(_resolve_turntable_fit_padding({}, Scene("s", sample_method=given)), 1.15)
                options = {"fit_padding": 1.4, "other": "untouched"}
                self.assertEqual(_resolve_turntable_fit_padding(options, Scene("s", sample_method=given)), 1.4)
                self.assertEqual(options, {"other": "untouched"})
                self.assertEqual(_resolve_turntable_fit_padding({"fit_padding": 1.0}, Scene("s", sample_method=given)), 1.0)

    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_a_turntable_leaves_the_margin_too(self):
        """the camera of a turntable orbits 1.15 times as far from a GREGORY
        scene as from a BILINEAR one, as far as from a BEZIER one"""
        far = {}
        with tempfile.TemporaryDirectory() as tmp:
            for method in ("bilinear", "bezier", "gregory"):
                scene = Scene(method, sample_method=method, resolution=(32, 32), samples_per_pixel=1).add(box())
                files = scene.turntable(os.path.join(tmp, method + ".{frame:03d}.png"), n_frames=2)
                self.assertEqual(len(files), 2)
                for path in files:
                    self.assertTrue(os.path.exists(path))
                far[method] = float(np.linalg.norm(scene.frame.camera_matrix[:3, 3]))
        np.testing.assert_allclose(far["gregory"], 1.15 * far["bilinear"], rtol=1e-9)
        np.testing.assert_allclose(far["gregory"], far["bezier"], rtol=1e-12)


class TestModuleFunctions(unittest.TestCase):
    """the functions under the methods: sample and raycast of
    _bilinear_surface, and the curved helpers of geometry.utils"""

    @staticmethod
    def meshes() -> tuple:
        return (("24 quads", ball()), ("quads and triangles", with_triangles(ball())), ("96 quads", ball(3)))

    def test_sample(self):
        """with the surface normals and "gregory", MeshData.sample's result
        with GREGORY; None and "bezier" are BEZIER; with no surface normals
        the method is not read"""
        for label, mesh in self.meshes():
            with self.subTest(mesh=label):
                queries = around(100, seed=7)
                normals = curve_normals(mesh)

                def sample(**options):
                    return sample_patches(queries, mesh.points, mesh.geometry, normals=normals, **options)

                gregory = mesh.sample(queries, method="gregory")
                bezier  = mesh.sample(queries, method="bezier")
                assert_same_data(sample(surface_normals=normals, method="gregory"), gregory)
                assert_same_data(sample(surface_normals=normals, method=SampleMethod.GREGORY), gregory)
                assert_same_data(sample(surface_normals=normals), bezier)
                assert_same_data(sample(surface_normals=normals, method=None), bezier)
                assert_same_data(sample(surface_normals=normals, method="bezier"), bezier)
                assert_same_data(sample(method="gregory"), mesh.sample(queries))
                self.assertGreater(np.abs(gregory.projections - bezier.projections).max(), 1e-5)

    def test_raycast(self):
        """as sample: MeshData.raycast's result with GREGORY, by the scan of
        every face and by the mesh's Gregory BVH"""
        for label, mesh in self.meshes():
            with self.subTest(mesh=label):
                origins, directions = rays(200, seed=8, reach=1.2)
                normals = curve_normals(mesh)

                def cast(**options):
                    return raycast_patches(mesh.points, mesh.points, mesh.geometry, origins, directions, normals=normals, **options)

                gregory = mesh.raycast(origins, directions, method="gregory")
                bezier  = mesh.raycast(origins, directions, method="bezier")
                self.assertTrue(0 < gregory.hit.sum() < len(origins))
                for bvh in (None, mesh.bvh_gregory):
                    assert_same_data(cast(surface_normals=normals, method="gregory", bvh=bvh), gregory, RAYCAST_FIELDS)
                    assert_same_data(cast(surface_normals=normals, method=SampleMethod.GREGORY, bvh=bvh), gregory, RAYCAST_FIELDS)
                for bvh in (None, mesh.bvh_bezier):
                    assert_same_data(cast(surface_normals=normals, bvh=bvh), bezier, RAYCAST_FIELDS)
                    assert_same_data(cast(surface_normals=normals, method=None, bvh=bvh), bezier, RAYCAST_FIELDS)
                    assert_same_data(cast(surface_normals=normals, method="bezier", bvh=bvh), bezier, RAYCAST_FIELDS)
                assert_same_data(cast(method="gregory"), mesh.raycast(origins, directions), RAYCAST_FIELDS)
                both = gregory.hit & bezier.hit
                self.assertGreater(np.abs(gregory.projections - bezier.projections)[both].max(), 1e-5)

    def test_bilinear_sample(self):
        """the sampler under sample: with the normals and "gregory", the
        closest points of the Gregory patches"""
        mesh     = with_triangles(ball())
        queries  = around(100, seed=9)
        geometry = _quad_geometry(mesh.geometry)
        centroids, radiuses = compute_centroids(mesh.points, geometry, return_radiuses=True)
        found = mesh.sample(queries, method="gregory")
        for method in ("gregory", SampleMethod.GREGORY):
            with self.subTest(method=method):
                projections, squared, weights, uvs, faces = bilinear_sample(
                    queries, mesh.points, geometry, centroids, radiuses, 100.0, normals=curve_normals(mesh), method=method
                )
                np.testing.assert_array_equal(faces,       found.indices)
                np.testing.assert_array_equal(uvs,         found.uvs)
                np.testing.assert_array_equal(projections, found.projections)
                np.testing.assert_allclose(squared**0.5, found.distances, atol=1e-12)
                np.testing.assert_array_equal(weights, found.weights)

    def test_the_helpers_take_the_string_and_the_enum(self):
        """bezier_evaluate, bezier_vectors and bezier_raycast: "gregory" in
        any case, SampleMethod.GREGORY and SubdivisionMethod.GREGORY are one
        method, and not the default one, BEZIER"""
        mesh     = with_triangles(ball())
        normals  = curve_normals(mesh)
        geometry = _quad_geometry(mesh.geometry)
        rng      = np.random.default_rng(10)
        faces    = rng.integers(0, mesh.face_count, 60)
        uvs      = rng.uniform(0.1, 0.9, (60, 2))
        origins, directions = rays(60, seed=11, reach=0.25)
        calls = {
            "bezier_evaluate": lambda **options: (bezier_evaluate(mesh.points, normals, geometry[faces], uvs, **options),),
            "bezier_vectors":  lambda **options: bezier_vectors(mesh.points, normals, geometry[faces], uvs, **options),
            "bezier_raycast":  lambda **options: bezier_raycast(mesh.points, geometry, normals, origins, directions, **options),
        }
        for name, call in calls.items():
            with self.subTest(helper=name):
                named = call(method="gregory")
                for method in ("Gregory", "GREGORY", SampleMethod.GREGORY, SubdivisionMethod.GREGORY):
                    for one, two in zip(named, call(method=method)):
                        np.testing.assert_array_equal(one, two)
                default = call()
                for method in ("bezier", SampleMethod.BEZIER):
                    for one, two in zip(default, call(method=method)):
                        np.testing.assert_array_equal(one, two)
                self.assertGreater(max(np.abs(one - two).max() for one, two in zip(named[:2], default[:2])), 1e-5)

        distances, hit_uvs, hit_faces = calls["bezier_raycast"](method=SampleMethod.GREGORY)
        hits = mesh.raycast(origins, directions, method="gregory")
        self.assertTrue(hits.hit.all())
        np.testing.assert_array_equal(distances, hits.distances)
        np.testing.assert_array_equal(hit_uvs,   hits.uvs)
        np.testing.assert_array_equal(hit_faces, hits.indices)

    def test_an_unknown_method_is_refused(self):
        """a curved patch is "bezier" or "gregory": any other name, the name
        of the flat patches too, raises ValueError"""
        mesh     = ball()
        normals  = curve_normals(mesh)
        geometry = _quad_geometry(mesh.geometry)
        uvs      = np.full((mesh.face_count, 2), 0.5)
        queries  = around(10, seed=12)
        origins, directions = rays(10, seed=13, reach=0.25)
        centroids, radiuses = compute_centroids(mesh.points, geometry, return_radiuses=True)
        for method in ("bilinear", "cubic", "catmull-clark", SampleMethod.BILINEAR):
            calls = {
                "bezier_evaluate": lambda: bezier_evaluate(mesh.points, normals, geometry, uvs, method=method),
                "bezier_vectors":  lambda: bezier_vectors(mesh.points, normals, geometry, uvs, method=method),
                "bezier_raycast":  lambda: bezier_raycast(mesh.points, geometry, normals, origins, directions, method=method),
                "bilinear_sample": lambda: bilinear_sample(
                    queries, mesh.points, geometry, centroids, radiuses, 100.0, normals=normals, method=method
                ),
                "sample": lambda: sample_patches(queries, mesh.points, mesh.geometry, surface_normals=normals, method=method),
                "raycast": lambda: raycast_patches(
                    mesh.points, mesh.points, mesh.geometry, origins, directions, surface_normals=normals, method=method
                ),
            }
            for name, call in calls.items():
                with self.subTest(helper=name, method=method):
                    with self.assertRaises(ValueError):
                        call()

    def test_the_patches_pass_through_the_points(self):
        """bezier_evaluate with GREGORY at a face's corners gives the mesh's points"""
        for label, mesh in (("a cube", box()), ("24 quads", ball()), ("a sheet", sheet())):
            with self.subTest(mesh=label):
                geometry = _quad_geometry(mesh.geometry)
                for slot, uv in enumerate(CORNER_UV):
                    at = on_patches(mesh, np.arange(mesh.face_count), np.tile(uv, (mesh.face_count, 1)), SampleMethod.GREGORY)
                    np.testing.assert_allclose(at, mesh.points[geometry[:, slot]], atol=1e-12)

    def test_vectors_are_the_slopes_of_the_patch(self):
        """bezier_vectors with GREGORY gives how the point bezier_evaluate
        gives moves with u and with v"""
        for label, mesh in (("24 quads", ball()), ("quads and triangles", with_triangles(sheet()))):
            with self.subTest(mesh=label):
                rng     = np.random.default_rng(14)
                faces   = rng.integers(0, mesh.face_count, 80)
                uvs     = rng.uniform(0.05, 0.95, (80, 2))
                step    = 1e-6
                normals = curve_normals(mesh)
                du, dv = bezier_vectors(mesh.points, normals, _quad_geometry(mesh.geometry)[faces], uvs, method="gregory")
                along_u = (on_patches(mesh, faces, uvs + [step, 0.0]) - on_patches(mesh, faces, uvs - [step, 0.0])) / (2.0 * step)
                along_v = (on_patches(mesh, faces, uvs + [0.0, step]) - on_patches(mesh, faces, uvs - [0.0, step])) / (2.0 * step)
                np.testing.assert_allclose(du, along_u, atol=1e-7)
                np.testing.assert_allclose(dv, along_v, atol=1e-7)

    def test_neighbours_share_a_tangent_plane(self):
        """along an edge two faces hold, their Gregory patches share the
        points and the normal, where their Bezier patches share the points
        and meet at an angle: 46 degrees at the middle of a cube's edge"""
        meshes = (
            ("a cube", box()),
            ("24 quads", ball()),
            ("a sheet", sheet()),
            ("quads and triangles", with_triangles(ball())),
        )
        for label, mesh in meshes:
            with self.subTest(mesh=label):
                apart, angles = joins(mesh, SampleMethod.GREGORY)
                self.assertGreater(len(angles), 0)
                self.assertLess(apart.max(), 1e-12)
                self.assertLess(angles.max(), 1e-4)
                apart, angles = joins(mesh, "bezier")
                self.assertLess(apart.max(), 1e-12)
                self.assertGreater(angles.max(), 0.5)
                if label == "a cube":
                    np.testing.assert_allclose(angles[:, 1], 46.4, atol=0.1)


# every public function and method of the package that takes a sample or a
# subdivision method, and the test of this file that calls it with GREGORY
CALLED_WITH_GREGORY = {
    "cgmath.geometry._bilinear_surface.raycast": "TestModuleFunctions.test_raycast",
    "cgmath.geometry._bilinear_surface.sample": "TestModuleFunctions.test_sample",
    "cgmath.geometry.material.MaterialData.subdivide": "TestFollowers.test_materials",
    "cgmath.geometry.material.MaterialList.subdivide": "TestFollowers.test_materials",
    "cgmath.geometry.mesh.MeshData.raycast": "TestRaycast.test_hits_are_on_the_gregory_patches",
    "cgmath.geometry.mesh.MeshData.sample": "TestSample.test_projections_are_on_the_gregory_patches",
    "cgmath.geometry.mesh.MeshData.subdivide": "TestSubdivide.test_points_made_are_where_the_patches_have_them",
    "cgmath.geometry.morph_target.MorphData.subdivide": "TestFollowers.test_targets",
    "cgmath.geometry.morph_target.MorphList.subdivide": "TestFollowers.test_targets",
    "cgmath.geometry.resample.MeshDataResampler.get_sample_data": "TestResampler.test_get_sample_data",
    "cgmath.geometry.resample.MeshDataResampler.resample_map": "TestResampler.test_resample_map",
    "cgmath.geometry.resample.MeshDataResampler.resample_mesh": "TestResampler.test_resample_mesh",
    "cgmath.geometry.resample.MeshDataResampler.resample_morph_target": "TestResampler.test_resample_morph_target",
    "cgmath.geometry.resample.MeshDataResampler.resample_skin_weights": "TestResampler.test_resample_skin_weights",
    "cgmath.geometry.resample.MeshDataResampler.resample_uv": "TestResampler.test_resample_uv_onto_another_mesh",
    "cgmath.geometry.skin_weights.SkinData.subdivide": "TestFollowers.test_skins",
    "cgmath.geometry.skin_weights.SkinList.subdivide": "TestFollowers.test_skins",
    "cgmath.geometry.utils.main.bezier_evaluate": "TestModuleFunctions.test_the_helpers_take_the_string_and_the_enum",
    "cgmath.geometry.utils.main.bezier_raycast": "TestModuleFunctions.test_the_helpers_take_the_string_and_the_enum",
    "cgmath.geometry.utils.main.bezier_vectors": "TestModuleFunctions.test_the_helpers_take_the_string_and_the_enum",
    "cgmath.geometry.utils.main.bilinear_sample": "TestModuleFunctions.test_bilinear_sample",
    "cgmath.render.raytracer.render": "TestRender.test_the_frame_shows_the_gregory_patches",
    "cgmath.render.scene.Scene.__init__": "TestRender.test_a_scene_holds_the_value",
}


def takes_a_patch_method(function) -> bool:
    """True for a function with a ``method`` or a ``sample_method`` whose
    default is a SampleMethod or a SubdivisionMethod, the value of one as a
    string (a Scene's "bilinear", a curved helper's "bezier"), or None (the
    functions under MeshData.sample and MeshData.raycast)"""
    values = {member.value for member in SampleMethod} | {member.value for member in SubdivisionMethod}
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    for name in ("method", "sample_method"):
        if name not in parameters:
            continue
        default = parameters[name].default
        if default is None or isinstance(default, (SampleMethod, SubdivisionMethod)):
            return True
        if isinstance(default, str) and default in values:
            return True
    return False


def public_functions():
    """every function a module of the package defines and every method its
    classes define, by qualified name, tests and private names left out (a
    class's ``__init__`` is public)"""
    for name in _iter_modules():
        module = importlib.import_module(name)
        for key, held in vars(module).items():
            if getattr(held, "__module__", None) != name:
                continue
            if inspect.isfunction(held):
                found = [(key, held)]
            elif inspect.isclass(held):
                found = [(f"{key}.{inner}", getattr(value, "__func__", value)) for inner, value in vars(held).items()]
            else:
                continue
            for path, function in found:
                private = any(part.startswith("_") and part != "__init__" for part in path.split("."))
                if inspect.isfunction(function) and not private:
                    yield f"{name}.{path}", function


class TestInventory(unittest.TestCase):
    """every public function that takes a sample or a subdivision method is
    called with GREGORY by a test of this file"""

    def test_every_method_taking_function_is_listed(self):
        """a function that takes such a method and is not in
        CALLED_WITH_GREGORY is one added since: call it here with GREGORY,
        then list it with the test that does"""
        found = sorted(name for name, function in public_functions() if takes_a_patch_method(function))
        self.assertEqual(found, sorted(CALLED_WITH_GREGORY))

    def test_every_listed_test_is_here(self):
        for name, test in CALLED_WITH_GREGORY.items():
            with self.subTest(function=name):
                case, method = test.split(".")
                self.assertTrue(callable(getattr(globals()[case], method, None)), test)


if __name__ == "__main__":
    unittest.main()
