"""
MeshDataResampler.resample_map: a painted map's values are read where the
lookup found each destination point, blended by the weights of that spot,
with nothing normalised or clamped; a subset keeps the points its members
reach.
"""

import unittest

import numpy as np
from cgmath.geometry.map import GeomSubsetData, MapData
from cgmath.geometry.mesh import MeshData, UVData
from cgmath.geometry.resample import MeshDataResampler, ResampleMode, SpatialSkinTransferOptions
from cgmath.geometry.robust_skinweights_transfer_bilinear import RobustBilinearSkinTransferOptions

METHODS = ("bilinear", "bezier", "gregory")


def sheet(cells: int = 4, height: float = 0.0) -> MeshData:
    """cells x cells quads over [0, cells] in X and Z, bent by ``height``"""
    side   = np.arange(cells + 1, dtype=np.float64)
    points = np.array([[x, height * np.sin(x) * np.cos(z), z] for z in side for x in side])
    row    = cells + 1
    quads  = [[r * row + c, (r + 1) * row + c, (r + 1) * row + c + 1, r * row + c + 1] for r in range(cells) for c in range(cells)]
    return MeshData(points=points, indices=np.array(quads).ravel(), counts=np.full(cells * cells, 4))


def bumpy_ball(cuts: int = 2) -> MeshData:
    """a cube cut ``cuts`` times along each edge, pushed onto a bumpy ball"""
    mesh = MeshData(
        points=[
            [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5],
        ],
        indices = [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4],
        counts  = [4, 4, 4, 4, 4, 4],
    )
    mesh.subdivide(cuts, method="bilinear")
    points      = np.asarray(mesh.points, dtype=np.float64)
    points      = points / np.linalg.norm(points, axis=1, keepdims=True)
    bumps       = 1.0 + 0.1 * np.sin(3.0 * points[:, 0]) * np.cos(2.0 * points[:, 1])
    mesh.points = points * bumps[:, None]
    return mesh


def with_triangles(mesh: MeshData) -> MeshData:
    """a mesh of quads with every other quad cut into two triangles"""
    faces = []
    for face, (a, b, c, d) in enumerate(np.asarray(mesh.indices).reshape(-1, 4).tolist()):
        faces.extend([[a, b, c], [a, c, d]] if face % 2 else [[a, b, c, d]])
    return MeshData(points=mesh.points, indices=np.concatenate(faces), counts=np.array([len(f) for f in faces]))


def finer(mesh: MeshData) -> MeshData:
    """the mesh with each face cut in four, flat: the same surface, more points"""
    held = mesh.copy()
    held.subdivide(1, method="bilinear")
    return held


def planar_uvs(mesh: MeshData) -> UVData:
    """one UV a point: its x and z"""
    return UVData(name="map1", indices=mesh.indices.copy(), counts=mesh.counts.copy(), points=np.ascontiguousarray(mesh.points[:, [0, 2]]) / 4.0)


def painting(mesh: MeshData) -> np.ndarray:
    """a value a point, from about -0.1 to 1.1"""
    p = np.asarray(mesh.points)
    return 0.5 + 0.5 * np.sin(2.0 * p[:, 0]) * np.cos(1.5 * p[:, 2]) + 0.1 * p[:, 1]


def every_point(mesh: MeshData, values: np.ndarray, default_value: float = 0.0) -> MapData:
    return MapData(name="wrinkle", indices=np.arange(mesh.point_count, dtype=np.int32), values=values, default_value=default_value)


def blended(data, values: np.ndarray) -> np.ndarray:
    """each destination point's lookup weights times the source values it reads"""
    real = data.geometry >= 0
    return np.einsum("ij,ij->i", np.where(real, data.weights, 0.0), np.where(real, values[data.geometry], 0.0))


class TestValues(unittest.TestCase):
    """a map's value at a destination point is the blend, by the lookup's
    weights, of the source values"""

    def test_the_painted_values_come_back(self):
        """a sheet painted 0, 0.25 .. 1 across each row, onto the same sheet:
        each value back where it was, not 1.0 everywhere"""
        src     = sheet()
        painted = src.points[:, 0] / 4.0
        held    = every_point(src, painted)
        for raycast in (False, True):
            with self.subTest(raycast=raycast):
                out = MeshDataResampler(src, sheet()).resample_map(held, raycast=raycast)
                np.testing.assert_allclose(out.to_dense_array(25), painted, atol=1e-12)
                # the left edge, painted 0, is the default: it is not listed
                np.testing.assert_array_equal(out.indices, np.flatnonzero(painted != 0.0))

    def test_identical_meshes(self):
        """a bumpy ball and a mesh holding triangles, onto themselves"""
        for name, src in (("ball", bumpy_ball()), ("triangles", with_triangles(sheet(height=0.3)))):
            resampler = MeshDataResampler(src, src.copy())
            values    = painting(src)
            for method in METHODS:
                for raycast in (False, True):
                    with self.subTest(mesh=name, method=method, raycast=raycast):
                        out = resampler.resample_map(every_point(src, values), method=method, raycast=raycast)
                        np.testing.assert_allclose(out.to_dense_array(src.point_count), values, atol=1e-12)

    def test_a_finer_destination(self):
        """each value is the hit's weights times the source values, for each
        method, closest point or ray, and stays within the painted range"""
        src       = bumpy_ball()
        dst       = finer(src)
        resampler = MeshDataResampler(src, dst)
        values    = painting(src)
        for method in METHODS:
            for raycast in (False, True):
                with self.subTest(method=method, raycast=raycast):
                    out  = resampler.resample_map(every_point(src, values), method=method, raycast=raycast)
                    data = resampler.get_sample_data(ResampleMode.SPATIAL, method, raycast=raycast)
                    back = out.to_dense_array(dst.point_count)
                    np.testing.assert_allclose(back, blended(data, values), atol=1e-12)
                    self.assertGreaterEqual(back.min(), values.min() - 1e-12)
                    self.assertLessEqual(back.max(), values.max() + 1e-12)

    def test_a_map_listing_some_points(self):
        """an unlisted source point holds the default; a destination point is
        listed when its value differs from the default"""
        src       = bumpy_ball()
        dst       = finer(src)
        resampler = MeshDataResampler(src, dst)
        some      = np.array([0, 5, 9, 17, 30], dtype=np.int32)
        held      = MapData(name="tension", indices=some, values=np.array([0.0, 0.2, 1.0, 0.9, 0.4]), default_value=0.4, categories=["face"])
        dense     = held.to_dense_array(src.point_count)
        out       = resampler.resample_map(held)
        data      = resampler.get_sample_data(ResampleMode.SPATIAL)
        np.testing.assert_allclose(out.to_dense_array(dst.point_count), blended(data, dense), atol=1e-12)
        self.assertEqual(out.default_value, 0.4)
        self.assertEqual(out.categories, ["face"])
        self.assertEqual((out.name, out.component_type), ("tension", "v"))
        # point 30 is listed at the default: only the points reading 0, 5, 9 or 17 are listed
        reads = blended(data, np.isin(np.arange(src.point_count), some[:4]).astype(np.float64)) != 0.0
        np.testing.assert_array_equal(out.indices, np.flatnonzero(reads))
        self.assertLess(len(out.indices), dst.point_count)

    def test_zeros_and_values_outside_0_to_1(self):
        """a map of zeros comes back empty; nothing clamps or normalises"""
        src       = sheet(height=0.3)
        dst       = finer(src)
        resampler = MeshDataResampler(src, dst)
        out       = resampler.resample_map(every_point(src, np.zeros(src.point_count)))
        self.assertEqual(len(out.indices), 0)
        np.testing.assert_array_equal(out.to_dense_array(dst.point_count), 0.0)

        wide = np.linspace(-3.0, 4.0, src.point_count)
        out  = resampler.resample_map(every_point(src, wide))
        back = out.to_dense_array(dst.point_count)
        np.testing.assert_allclose(back, blended(resampler.get_sample_data(ResampleMode.SPATIAL), wide), atol=1e-12)
        self.assertAlmostEqual(back.min(), -3.0, delta=1e-12)
        self.assertAlmostEqual(back.max(), 4.0, delta=1e-12)

    def test_the_map_given_is_left_as_it_was(self):
        src  = sheet()
        held = every_point(src, src.points[:, 0] / 4.0)
        kept = held.copy()
        MeshDataResampler(src, finer(src)).resample_map(held)
        np.testing.assert_array_equal(held.values, kept.values)
        np.testing.assert_array_equal(held.indices, kept.indices)

    def test_uv_mode(self):
        """a UV set on both meshes: the values are read through the UV lookup"""
        src = sheet(height=0.3)
        for name, dst in (("same", src.copy()), ("finer", finer(src))):
            with self.subTest(dst=name):
                resampler = MeshDataResampler(src, dst, src_uv=planar_uvs(src), dst_uv=planar_uvs(dst))
                values    = painting(src)
                out       = resampler.resample_map(every_point(src, values), mode=ResampleMode.UV)
                data      = resampler.get_sample_data(ResampleMode.UV)
                np.testing.assert_allclose(out.to_dense_array(dst.point_count), blended(data, values), atol=1e-12)
                if name == "same":
                    np.testing.assert_allclose(out.to_dense_array(dst.point_count), values, atol=1e-12)


class TestRefused(unittest.TestCase):
    """what applies to a skin and not to a map is refused before any lookup"""

    def setUp(self):
        super().setUp()
        self.src       = sheet()
        self.resampler = MeshDataResampler(self.src, finer(self.src), src_uv=planar_uvs(self.src), dst_uv=planar_uvs(finer(self.src)))
        self.held      = every_point(self.src, self.src.points[:, 0] / 4.0)

    def test_robust_mode(self):
        with self.assertRaisesRegex(NotImplementedError, "Robust resampling for maps"):
            self.resampler.resample_map(self.held, mode=ResampleMode.ROBUST_BILINEAR)
        with self.assertRaisesRegex(NotImplementedError, "Robust resampling for maps"):
            self.resampler.resample_map(self.held, mode=ResampleMode.ROBUST_BILINEAR, options=RobustBilinearSkinTransferOptions())

    def test_options(self):
        with self.assertRaisesRegex(ValueError, "takes no options"):
            self.resampler.resample_map(self.held, options=SpatialSkinTransferOptions(max_influences=1))
        self.assertEqual(self.resampler.resample_map(self.held, options=None).name, "wrinkle")

    def test_curved_methods_and_rays_in_uv_mode(self):
        for method in ("bezier", "gregory"):
            with self.assertRaisesRegex(ValueError, "has no effect on skin weights or maps"):
                self.resampler.resample_map(self.held, mode=ResampleMode.UV, method=method)
        with self.assertRaisesRegex(ValueError, "raycast needs"):
            self.resampler.resample_map(self.held, mode=ResampleMode.UV, raycast=True)

    def test_a_map_of_faces(self):
        held = MapData(name="f", indices=np.array([0, 1], dtype=np.int32), values=np.array([0.2, 0.4]), component_type="f")
        with self.assertRaisesRegex(NotImplementedError, "maps of points"):
            self.resampler.resample_map(held)


class TestSubsets(unittest.TestCase):
    """a subset's members' points read 1 and the others 0; a destination
    point is a member where that blend is not 0, a face or an edge when any
    of its points is (GeomSubsetData.from_skin_data)"""

    def setUp(self):
        super().setUp()
        self.src = sheet()

    def expected(self, resampler, subset):
        members         = subset.to_skin_data(self.src)
        members.weights = resampler.get_sample_data(ResampleMode.SPATIAL)(members.weights)
        return GeomSubsetData.from_skin_data(members, mesh_data=resampler.dst_mesh, component_type=subset.component_type, name="x")

    def test_points_onto_the_same_mesh(self):
        subset = GeomSubsetData(name="cap", indices=np.array([6, 7, 11, 12], dtype=np.int32), category="head")
        out    = MeshDataResampler(self.src, sheet()).resample_map(subset)
        np.testing.assert_array_equal(out.indices, subset.indices)
        self.assertEqual((out.name, out.component_type, out.category), ("cap", "v", "head"))

    def test_each_component_type(self):
        for typ, idx in (("v", [6, 7, 11, 12]), ("f", [5]), ("e", [12])):
            for name, dst in (("same", sheet()), ("finer", finer(self.src))):
                with self.subTest(component_type=typ, dst=name):
                    resampler = MeshDataResampler(self.src, dst)
                    subset    = GeomSubsetData(name="cap", indices=np.array(idx, dtype=np.int32), component_type=typ)
                    out       = resampler.resample_map(subset)
                    np.testing.assert_array_equal(out.indices, self.expected(resampler, subset).indices)
                    self.assertEqual(out.component_type, typ)
                    count = {"v": dst.point_count, "f": dst.face_count, "e": len(dst.e2v)}[typ]
                    self.assertLess(len(out.indices), count)

    def test_a_face_brings_the_faces_round_it(self):
        """from_skin_data takes a face when any of its points is a member, so
        one face in the middle comes back with the 8 round it"""
        subset = GeomSubsetData(name="cap", indices=np.array([5], dtype=np.int32), component_type="f")
        out    = MeshDataResampler(self.src, sheet()).resample_map(subset)
        np.testing.assert_array_equal(out.indices, [0, 1, 2, 4, 5, 6, 8, 9, 10])


if __name__ == "__main__":
    unittest.main()
