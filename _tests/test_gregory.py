"""Gregory patches: the faces of a mesh joined with no crease.

``SampleMethod.GREGORY`` curves each face by the vertex normals as BEZIER
does, on the same edge curves, and makes each inner control point twice,
once from each of the two edges that meet at its corner. Two faces that
share an edge then share one tangent plane at every point of it, where two
Bezier patches share it at the edge's two vertices only. These tests hold
the patch itself: its builder, its two evaluators, and what the solvers
read of it.
"""

import unittest

import numpy as np
from cgmath.geometry.mesh import MeshData
from cgmath.geometry.utils._numba._bilinear import (
    _bezier_evaluate,
    _bezier_vectors,
    _compute_all_gregory_cps,
    _compute_all_pn_quad_cps,
    _compute_bezier_face_aabbs,
    _compute_bezier_face_bounds,
    _compute_gregory_cps_single,
    _eval_bezier_second,
    _eval_bezier_surface,
    _gregory_weight,
)

# where a face's side k, from its corner k to its corner k + 1, is in (u, v)
SIDES = (
    lambda t: (t, 0.0 * t),
    lambda t: (1.0 + 0.0 * t, t),
    lambda t: (1.0 - t, 1.0 + 0.0 * t),
    lambda t: (0.0 * t, 1.0 - t),
)

PHI         = (1.0 + 5.0**0.5) / 2.0
CUBE_POINTS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
CUBE_QUADS  = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
ICOSAHEDRON = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
]


def torus(rings: int = 8, sides: int = 6, major: float = 2.0, minor: float = 0.8) -> tuple:
    """a torus of quads: its points and its faces"""
    points, faces = [], []
    for i in range(rings):
        a = 2.0 * np.pi * i / rings
        for j in range(sides):
            b = 2.0 * np.pi * j / sides
            points.append([(major + minor * np.cos(b)) * np.cos(a), minor * np.sin(b), (major + minor * np.cos(b)) * np.sin(a)])
    for i in range(rings):
        for j in range(sides):
            faces.append([i * sides + j, i * sides + (j + 1) % sides, ((i + 1) % rings) * sides + (j + 1) % sides, ((i + 1) % rings) * sides + j])
    return np.array(points), faces


def meshes() -> dict:
    """{name: (points, faces)}: quads, triangles and both, regular and not"""
    random     = CUBE_POINTS + np.random.default_rng(7).uniform(-0.3, 0.3, CUBE_POINTS.shape)
    octahedron = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    icosahedron = np.array(
        [[-1, PHI, 0], [1, PHI, 0], [-1, -PHI, 0], [1, -PHI, 0], [0, -1, PHI], [0, 1, PHI], [0, -1, -PHI], [0, 1, -PHI],
         [PHI, 0, -1], [PHI, 0, 1], [-PHI, 0, -1], [-PHI, 0, 1]], dtype=np.float64,
    )
    return {
        "cube": (CUBE_POINTS, CUBE_QUADS),
        "box": (CUBE_POINTS * np.array([2.0, 1.0, 0.5]), CUBE_QUADS),
        "cube, corners moved": (random, CUBE_QUADS),
        "torus": torus(),
        "octahedron": (octahedron, [[4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0], [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3]]),
        "tetrahedron": (np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64), [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]),
        "icosahedron": (icosahedron, ICOSAHEDRON),
        "cube, two faces as triangles": (CUBE_POINTS, CUBE_QUADS[:4] + [[0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]),
    }


def prepared(points, faces) -> tuple:
    """(points, vertex normals, faces 4 wide with -1 for a triangle), as the kernels take them"""
    counts   = np.array([len(face) for face in faces])
    mesh     = MeshData(points=points, indices=np.concatenate([np.asarray(face) for face in faces]), counts=counts)
    normals  = mesh.get_vertex_normals(angle_weighted=True, area_weighted=False)
    geometry = np.full((len(faces), 4), -1, dtype=np.int32)
    for at, face in enumerate(faces):
        geometry[at, : len(face)] = face
    return np.ascontiguousarray(points, dtype=np.float64), np.ascontiguousarray(normals, dtype=np.float64), geometry


def shared_sides(geometry) -> list:
    """[((face, side, forward), (face, side, forward))] for every edge two faces share"""
    held = {}
    for f, face in enumerate(geometry):
        corners = [int(c) for c in face if c >= 0]
        ring    = corners if len(corners) == 4 else corners + [corners[2]]
        for k in range(4):
            a, b = ring[k], ring[(k + 1) % 4]
            if a != b:
                held.setdefault((min(a, b), max(a, b)), []).append((f, k, a < b))
    return [tuple(pair) for pair in held.values() if len(pair) == 2]


def along(points, normals, geometry, side, t, gregory: bool) -> tuple:
    """a face's points and unit normals at ``t`` along one of its sides"""
    face, k, forward = side
    u, v = SIDES[k](t if forward else 1.0 - t)
    rows = np.repeat(geometry[face : face + 1], len(t), axis=0)
    at   = np.ascontiguousarray(np.stack([u, v], axis=1))
    P    = _bezier_evaluate(points, normals, rows, at, gregory)
    U, V = _bezier_vectors(points, normals, rows, at, gregory)
    N = np.cross(U, V)
    return P, N / np.linalg.norm(N, axis=1, keepdims=True)


def crease(points, normals, geometry, gregory: bool) -> tuple:
    """(largest angle in degrees between two faces' normals along a shared edge, largest gap between their points)"""
    t     = np.linspace(0.0, 1.0, 51)[1:-1]
    angle = gap = 0.0
    for first, second in shared_sides(geometry):
        P0, N0 = along(points, normals, geometry, first, t, gregory)
        P1, N1 = along(points, normals, geometry, second, t, gregory)
        cos   = np.clip(np.einsum("ij,ij->i", N0, N1), -1.0, 1.0)
        angle = max(angle, float(np.degrees(np.arccos(cos)).max()))
        gap   = max(gap, float(np.abs(P0 - P1).max()))
    return angle, gap


class TestJoins(unittest.TestCase):
    """two faces that share an edge share its points and its tangent planes"""

    def test_no_crease_and_no_tear(self):
        for name, (points, faces) in meshes().items():
            with self.subTest(mesh=name):
                points, normals, geometry = prepared(points, faces)
                angle, gap = crease(points, normals, geometry, True)
                self.assertLess(angle, 1e-4)
                self.assertLess(gap, 1e-12)

    def test_bezier_creases_on_the_same_meshes(self):
        """what the Gregory patch is for: the Bezier patches of these meshes
        meet at 16 degrees and more"""
        for name, (points, faces) in meshes().items():
            with self.subTest(mesh=name):
                points, normals, geometry = prepared(points, faces)
                angle, gap = crease(points, normals, geometry, False)
                self.assertGreater(angle, 16.0)
                self.assertLess(gap, 1e-12)

    def test_the_cube(self):
        """a cube's Bezier faces meet at 46.4 degrees at the middle of an edge"""
        points, normals, geometry = prepared(CUBE_POINTS, CUBE_QUADS)
        self.assertAlmostEqual(crease(points, normals, geometry, False)[0], 46.397, places=2)
        self.assertLess(crease(points, normals, geometry, True)[0], 1e-4)

    def test_the_edge_curves_are_the_bezier_ones(self):
        for name, (points, faces) in meshes().items():
            with self.subTest(mesh=name):
                points, normals, geometry = prepared(points, faces)
                t = np.linspace(0.0, 1.0, 21)
                for face in range(len(geometry)):
                    for k in range(4):
                        gregory = along(points, normals, geometry, (face, k, True), t, True)[0]
                        bezier  = along(points, normals, geometry, (face, k, True), t, False)[0]
                        np.testing.assert_allclose(gregory, bezier, rtol=0.0, atol=1e-13)

    def test_a_vertex_keeps_its_normal(self):
        """at a face's corner the patch's normal is the vertex's, a triangle's
        collapsed corner included"""
        for name, (points, faces) in meshes().items():
            with self.subTest(mesh=name):
                points, normals, geometry = prepared(points, faces)
                for face, row in enumerate(geometry):
                    places = [(1e-6, 1e-6, row[0]), (1.0 - 1e-6, 1e-6, row[1]), (0.5, 1.0 - 1e-5, row[2])]
                    if row[3] >= 0:
                        places = places[:2] + [(1.0 - 1e-6, 1.0 - 1e-6, row[2]), (1e-6, 1.0 - 1e-6, row[3])]
                    for u, v, vertex in places:
                        at = np.array([[u, v]])
                        U, V = _bezier_vectors(points, normals, geometry[face : face + 1], at, True)
                        normal = np.cross(U[0], V[0])
                        normal /= np.linalg.norm(normal)
                        self.assertGreater(abs(float(normal @ normals[vertex])), 1.0 - 1e-6)


class TestControlPoints(unittest.TestCase):
    """the 20 control points of a face"""

    def test_shape_and_the_shared_grid(self):
        points, normals, geometry = prepared(*meshes()["cube, corners moved"])
        gregory = _compute_all_gregory_cps(geometry, points, normals)
        bezier  = _compute_all_pn_quad_cps(geometry, points, normals)
        self.assertEqual(gregory.shape, (len(geometry), 5, 4, 3))
        self.assertEqual(bezier.shape, (len(geometry), 4, 4, 3))
        inner           = np.zeros((4, 4), dtype=bool)
        inner[1:3, 1:3] = True
        np.testing.assert_array_equal(gregory[:, :4][:, ~inner], bezier[:, ~inner])
        self.assertTrue(np.all(np.isfinite(gregory)))

    def test_a_triangle_collapsed_side_takes_its_neighbours(self):
        """the side with no length has no rule: its two inner points are the
        ones the sides next to it make"""
        points, normals, geometry = prepared(*meshes()["icosahedron"])
        for cp in _compute_all_gregory_cps(geometry, points, normals):
            np.testing.assert_array_equal(cp[1, 2], cp[4, 2])
            np.testing.assert_array_equal(cp[2, 2], cp[4, 3])

    def test_a_face_with_no_size(self):
        """every corner at one point: the Coons points stay, all finite"""
        point  = np.array([1.0, 2.0, 3.0])
        normal = np.array([0.0, 0.0, 1.0])
        cp     = np.empty((5, 4, 3))
        _compute_gregory_cps_single(point, point, point, point, normal, normal, normal, normal, cp)
        np.testing.assert_allclose(cp, np.broadcast_to(point, (5, 4, 3)), rtol=0.0, atol=1e-14)
        np.testing.assert_array_equal(cp[4], [cp[1, 1], cp[2, 1], cp[1, 2], cp[2, 2]])

    def test_a_normal_along_an_edge(self):
        """an edge whose end normal runs along it has no tangent there, so no
        rule: the patch is still finite"""
        points  = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        normals = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        cp      = np.empty((5, 4, 3))
        _compute_gregory_cps_single(points[0], points[1], points[2], points[3], normals[0], normals[1], normals[2], normals[3], cp)
        self.assertTrue(np.all(np.isfinite(cp)))
        self.assertTrue(np.all(np.isfinite(np.array(_eval_bezier_surface(cp, 0.3, 0.6)))))

    def test_bounds_hold_the_patch(self):
        """a Gregory patch lies inside the box of its 20 control points and
        the sphere made around them"""
        rng = np.random.default_rng(5)
        for name, (points, faces) in meshes().items():
            with self.subTest(mesh=name):
                points, normals, geometry = prepared(points, faces)
                cps = _compute_all_gregory_cps(geometry, points, normals)
                low, high = _compute_bezier_face_aabbs(cps)
                centres, radii_sq = _compute_bezier_face_bounds(cps)
                for face, cp in enumerate(cps):
                    for u, v in rng.uniform(0.0, 1.0, (60, 2)):
                        point = np.array(_eval_bezier_surface(cp, u, v)[:3])
                        self.assertTrue(np.all(point >= low[face]) and np.all(point <= high[face]))
                        self.assertLessEqual(float(((point - centres[face]) ** 2).sum()), radii_sq[face] * (1.0 + 1e-12))


class TestEvaluators(unittest.TestCase):
    """the point, its first derivatives and its second ones"""

    def patches(self):
        for name in ("cube, corners moved", "torus", "icosahedron"):
            points, normals, geometry = prepared(*meshes()[name])
            yield from _compute_all_gregory_cps(geometry, points, normals)

    def test_first_derivatives(self):
        h = 1e-6
        for cp in self.patches():
            size = np.abs(cp).max()
            for u in (0.01, 0.2, 0.5, 0.8, 0.99):
                for v in (0.01, 0.3, 0.5, 0.7, 0.99):
                    got = np.array(_eval_bezier_surface(cp, u, v))
                    du  = (np.array(_eval_bezier_surface(cp, u + h, v)[:3]) - np.array(_eval_bezier_surface(cp, u - h, v)[:3])) / (2 * h)
                    dv  = (np.array(_eval_bezier_surface(cp, u, v + h)[:3]) - np.array(_eval_bezier_surface(cp, u, v - h)[:3])) / (2 * h)
                    np.testing.assert_allclose(got[3:6], du, rtol=0.0, atol=1e-7 * size)
                    np.testing.assert_allclose(got[6:9], dv, rtol=0.0, atol=1e-7 * size)

    def test_second_derivatives(self):
        h = 1e-6
        for cp in self.patches():
            size = np.abs(cp).max()
            for u in (0.05, 0.2, 0.5, 0.8, 0.95):
                for v in (0.05, 0.3, 0.5, 0.7, 0.95):
                    got = np.array(_eval_bezier_second(cp, u, v))
                    up, um = np.array(_eval_bezier_surface(cp, u + h, v)), np.array(_eval_bezier_surface(cp, u - h, v))
                    vp, vm = np.array(_eval_bezier_surface(cp, u, v + h)), np.array(_eval_bezier_surface(cp, u, v - h))
                    np.testing.assert_allclose(got[:3],  (up[3:6] - um[3:6]) / (2 * h), rtol=0.0, atol=1e-5 * size)
                    np.testing.assert_allclose(got[3:6], (vp[3:6] - vm[3:6]) / (2 * h), rtol=0.0, atol=1e-5 * size)
                    np.testing.assert_allclose(got[6:9], (vp[6:9] - vm[6:9]) / (2 * h), rtol=0.0, atol=1e-5 * size)

    def test_equal_inner_points_make_the_bezier_patch(self):
        """a patch whose inner points are the same in both places is the
        bicubic Bezier patch of its grid: point and derivatives"""
        points, normals, geometry = prepared(*meshes()["torus"])
        for bezier in _compute_all_pn_quad_cps(geometry, points, normals)[:6]:
            cp     = np.empty((5, 4, 3))
            cp[:4] = bezier
            cp[4]  = [bezier[1, 1], bezier[2, 1], bezier[1, 2], bezier[2, 2]]
            for u, v in ((0.0, 0.0), (0.25, 0.6), (1.0, 0.4), (0.9, 1.0), (1.0, 1.0)):
                np.testing.assert_allclose(_eval_bezier_surface(cp, u, v), _eval_bezier_surface(bezier, u, v), rtol=0.0, atol=1e-13)
                np.testing.assert_allclose(_eval_bezier_second(cp, u, v), _eval_bezier_second(bezier, u, v), rtol=0.0, atol=1e-12)

    def test_corners_and_outside_the_face(self):
        """the corners, where both distances are zero, and places outside the
        face, which the ray solver visits, are finite; a corner is its point"""
        for cp in self.patches():
            for u, v, corner in ((0.0, 0.0, cp[0, 0]), (1.0, 0.0, cp[3, 0]), (1.0, 1.0, cp[3, 3]), (0.0, 1.0, cp[0, 3])):
                np.testing.assert_allclose(_eval_bezier_surface(cp, u, v)[:3], corner, rtol=0.0, atol=1e-13)
                self.assertTrue(np.all(np.isfinite(np.array(_eval_bezier_second(cp, u, v)))))
            for u, v in ((-0.2, 0.5), (1.3, -0.1), (0.5, 1.4), (-0.3, -0.3), (2.0, 2.0)):
                self.assertTrue(np.all(np.isfinite(np.array(_eval_bezier_surface(cp, u, v)))))
                self.assertTrue(np.all(np.isfinite(np.array(_eval_bezier_second(cp, u, v)))))

    def test_weight(self):
        """the blend of an inner point's two places: all of one on its edge
        along u, all of the other on its edge along v, held at the border
        outside the face"""
        self.assertEqual(_gregory_weight(1, 1, 0.3, 0.0)[:2],   (0, 1.0))
        self.assertEqual(_gregory_weight(1, 1, 0.0, 0.3)[:2],   (0, 0.0))
        self.assertEqual(_gregory_weight(2, 1, 0.3, 0.0)[:2],   (1, 1.0))
        self.assertEqual(_gregory_weight(2, 1, 1.0, 0.3)[:2],   (1, 0.0))
        self.assertEqual(_gregory_weight(1, 2, 0.3, 1.0)[:2],   (2, 1.0))
        self.assertEqual(_gregory_weight(2, 2, 1.0, 0.3)[:2],   (3, 0.0))
        self.assertEqual(_gregory_weight(1, 1, 0.25, 0.75)[:2], (0, 0.25))
        self.assertEqual(_gregory_weight(1, 1, 0.0, 0.0),       (0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0))
        # outside: the distance is held, and no longer moves with the coordinate
        self.assertEqual(_gregory_weight(1, 1, -0.5, 0.5), (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        inside = _gregory_weight(1, 1, 1.0, 0.5)
        beyond = _gregory_weight(1, 1, 1.5, 0.5)
        self.assertEqual(beyond[1], inside[1])
        self.assertEqual(beyond[2], 0.0)


if __name__ == "__main__":
    unittest.main()
