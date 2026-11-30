"""Tests for BILINEAR vs BEZIER surface fitting in MeshDataResampler.

Covers:
    - String-to-enum coercion of the ``method`` parameter
    - ``bezier_evaluate`` producing positions on the Bezier surface
    - ``bezier_vectors`` producing PN Quad tangent vectors
    - ``resample_mesh`` yielding different results for BILINEAR vs BEZIER
    - ``MeshData.sample()`` working with meshes that have face-varying normals
    - ``resample_morph_target`` reading BEZIER offsets off curved patches, in
      SPATIAL and UV mode
    - ``resample_skin_weights`` / ``resample_map`` refusing BEZIER in UV mode
"""

import unittest

import numpy as np
from cgmath.geometry.map import MapData
from cgmath.geometry.mesh import MeshData, SampleMethod, UVData
from cgmath.geometry.morph_target import MorphData
from cgmath.geometry.resample import MeshDataResampler, ResampleMode
from cgmath.geometry.skin_weights import SkinData
from cgmath.geometry.utils.main import (
    bezier_evaluate,
    bezier_vectors,
    bilinear_vectors,
)



def _make_two_quad_mesh(center_height: float = 0.0) -> MeshData:
    """Two quads sharing a center edge.  ``center_height`` lifts verts 2,3.

    Vertex layout (top view, Y up):

        0 --- 2 --- 4
        |     |     |
        1 --- 3 --- 5

    Face 0: [0, 1, 3, 2]
    Face 1: [2, 3, 5, 4]
    """
    points = np.array([
        [-0.5,  0.0,  1.0],
        [ 0.5,  0.0,  1.0],
        [-0.5,  center_height,  0.0],
        [ 0.5,  center_height,  0.0],
        [-0.5,  0.0, -1.0],
        [ 0.5,  0.0, -1.0],
    ], dtype=np.float64)

    indices = np.array([0, 1, 3, 2, 2, 3, 5, 4], dtype=np.int32)
    counts  = np.array([4, 4], dtype=np.int32)
    return MeshData(indices=indices, counts=counts, points=points)


def _make_subdivided_box() -> MeshData:
    """A 4x4 grid of quads (5x5 = 25 vertices) covering the same area as the two-quad deformer."""
    nz, nx = 4, 4
    zs     = np.linspace(1.0, -1.0, nz + 1)
    xs     = np.linspace(-0.5, 0.5, nx + 1)
    points = []
    for z in zs:
        for x in xs:
            points.append([x, 0.0, z])
    points = np.array(points, dtype=np.float64)

    indices_list = []
    counts_list  = []
    for j in range(nz):
        for i in range(nx):
            v0 = j * (nx + 1) + i
            v1 = v0 + 1
            v2 = v0 + (nx + 1) + 1
            v3 = v0 + (nx + 1)
            indices_list.extend([v0, v1, v2, v3])
            counts_list.append(4)

    return MeshData(
        indices = np.array(indices_list, dtype=np.int32),
        counts  = np.array(counts_list, dtype=np.int32),
        points  = points,
    )


class TestBezierResample(unittest.TestCase):
    """Tests for the BEZIER surface fitting path in MeshDataResampler."""

    def setUp(self):
        super().setUp()
        self.original  = _make_two_quad_mesh(center_height=0.0)
        self.deformed  = _make_two_quad_mesh(center_height=0.75)
        self.mesh      = _make_subdivided_box()
        self.resampler = MeshDataResampler(self.original, self.mesh)

    # ---- string coercion ------------------------------------------------

    def test_method_string_coercion(self):
        """Passing method as string should produce the same result as the enum."""
        result_str = self.resampler.resample_mesh(
            mesh_data=self.deformed, method="bezier",
        )
        result_enum = self.resampler.resample_mesh(
            mesh_data=self.deformed, method=SampleMethod.BEZIER,
        )
        np.testing.assert_allclose(result_str.points, result_enum.points)

    def test_method_string_bilinear(self):
        """String 'bilinear' should match SampleMethod.BILINEAR."""
        result_str = self.resampler.resample_mesh(
            mesh_data=self.deformed, method="bilinear",
        )
        result_enum = self.resampler.resample_mesh(
            mesh_data=self.deformed, method=SampleMethod.BILINEAR,
        )
        np.testing.assert_allclose(result_str.points, result_enum.points)

    # ---- bilinear vs bezier differ --------------------------------------

    def test_resample_mesh_bilinear_vs_bezier_differ(self):
        """BILINEAR and BEZIER must produce different positions on a wedge deformer."""
        bilinear = self.resampler.resample_mesh(
            mesh_data=self.deformed, method=SampleMethod.BILINEAR,
        )
        bezier = self.resampler.resample_mesh(
            mesh_data=self.deformed, method=SampleMethod.BEZIER,
        )
        self.assertFalse(
            np.allclose(bilinear.points, bezier.points, atol=1e-6),
            "BILINEAR and BEZIER should produce different results on a wedge deformer.",
        )

    def test_resample_mesh_with_offset_bilinear_vs_bezier_differ(self):
        """With maintain_offset=True the difference should also be present."""
        bilinear = self.resampler.resample_mesh(
            mesh_data=self.deformed, maintain_offset=True, method=SampleMethod.BILINEAR,
        )
        bezier = self.resampler.resample_mesh(
            mesh_data=self.deformed, maintain_offset=True, method=SampleMethod.BEZIER,
        )
        self.assertFalse(
            np.allclose(bilinear.points, bezier.points, atol=1e-6),
            "BILINEAR and BEZIER with maintain_offset should differ on a wedge deformer.",
        )

    # ---- bezier_evaluate vs bilinear interpolation ----------------------

    def test_bezier_evaluate_differs_from_bilinear(self):
        """bezier_evaluate at interior (u,v) on a curved face must differ from bilinear."""
        sample_data = self.original.sample(self.mesh)
        source_normals = self.deformed.get_vertex_normals(
            angle_weighted=True, area_weighted=False,
        )

        bilinear_pts = sample_data(self.deformed.points)
        bezier_pts = bezier_evaluate(
            self.deformed.points,
            source_normals,
            sample_data.geometry,
            sample_data.uvs,
        )
        self.assertFalse(
            np.allclose(bilinear_pts, bezier_pts, atol=1e-6),
            "bezier_evaluate should produce different positions than bilinear interpolation.",
        )

    # ---- bezier_vectors vs bilinear_vectors -----------------------------

    def test_bezier_vectors_differ_from_bilinear(self):
        """Bezier tangent vectors should differ from bilinear on a curved mesh."""
        sample_data = self.original.sample(self.mesh)
        source_normals = self.deformed.get_vertex_normals(
            angle_weighted=True, area_weighted=False,
        )
        U_bl, V_bl = bilinear_vectors(
            self.deformed.points, sample_data.geometry, sample_data.uvs,
        )
        U_bz, V_bz = bezier_vectors(
            self.deformed.points, source_normals, sample_data.geometry, sample_data.uvs,
        )
        normals_bl = np.cross(U_bl, V_bl)
        normals_bz = np.cross(U_bz, V_bz)
        self.assertFalse(
            np.allclose(normals_bl, normals_bz, atol=1e-6),
            "Bezier surface normals should differ from bilinear surface normals.",
        )

    # ---- MeshData.sample() with face-varying normals --------------------

    def test_sample_with_face_varying_normals(self):
        """MeshData.sample() must not crash when the mesh carries face-varying normals."""
        mesh_with_normals                = self.original.copy()
        n                                = np.array([[0, 1, 0]] * 6, dtype=np.float64)
        ni                               = np.array([0, 1, 2, 3, 3, 2, 4, 5], dtype=np.int32)
        mesh_with_normals.normals        = n
        mesh_with_normals.normal_indices = ni

        sample_data = mesh_with_normals.sample(self.mesh)
        self.assertEqual(sample_data.projections.shape[0], self.mesh.point_count)

    # ---- topology preservation ------------------------------------------

    def test_bezier_resample_preserves_topology(self):
        """Bezier-resampled mesh should keep the destination topology."""
        result = self.resampler.resample_mesh(
            mesh_data=self.deformed, method=SampleMethod.BEZIER,
        )
        self.assertEqual(result.point_count, self.mesh.point_count)
        self.assertEqual(result.face_count, self.mesh.face_count)
        self.assertTrue(result.valid)

    # ---- flat mesh: bilinear == bezier ----------------------------------

    def test_flat_mesh_bilinear_equals_bezier(self):
        """On a flat (undeformed) source mesh, BILINEAR and BEZIER should agree."""
        bilinear = self.resampler.resample_mesh(
            mesh_data=self.original, method=SampleMethod.BILINEAR,
        )
        bezier = self.resampler.resample_mesh(
            mesh_data=self.original, method=SampleMethod.BEZIER,
        )
        np.testing.assert_allclose(
            bilinear.points, bezier.points, atol=1e-10,
            err_msg="On a flat mesh BILINEAR and BEZIER should produce identical results.",
        )


def _make_grid(n: int) -> MeshData:
    """An n x n grid of quads over the two-quad mesh's domain, in XZ."""
    zs     = np.linspace(1.0, -1.0, n + 1)
    xs     = np.linspace(-0.5, 0.5, n + 1)
    points = np.array([[x, 0.0, z] for z in zs for x in xs], dtype=np.float64)
    indices = []
    for j in range(n):
        for i in range(n):
            v0 = j * (n + 1) + i
            indices += [v0, v0 + 1, v0 + n + 2, v0 + n + 1]
    return MeshData(
        indices = np.array(indices, dtype=np.int32),
        counts  = np.full(n * n, 4, dtype=np.int32),
        points  = points,
    )


def _planar_uvs(mesh: MeshData) -> UVData:
    """One UV per vertex: x and z, scaled into the unit square."""
    return UVData(
        name    = "map1",
        indices = mesh.indices.copy(),
        counts  = mesh.counts.copy(),
        points  = np.ascontiguousarray(mesh.points[:, [0, 2]]) * 0.5 + 0.5,
    )


def _dense(morph: MorphData, count: int) -> np.ndarray:
    dense                = np.zeros((count, 3))
    dense[morph.indices] = morph.offsets
    return dense


class TestBezierMorphTarget(unittest.TestCase):
    """BEZIER morphs: the posed source's curved surface minus the rest one's."""

    def setUp(self):
        super().setUp()
        self.rest   = _make_two_quad_mesh(center_height=0.0)
        self.posed  = _make_two_quad_mesh(center_height=0.75)
        self.dst    = _make_grid(4)
        self.morph  = MorphData.from_mesh_data(self.rest, self.posed)
        self.resampler = MeshDataResampler(
            self.rest, self.dst,
            src_uv=_planar_uvs(self.rest), dst_uv=_planar_uvs(self.dst),
        )

    def _offsets(self, mode, method, resampler=None, morph=None):
        resampler = resampler or self.resampler
        out = resampler.resample_morph_target(
            morph or self.morph, mode=mode, method=method, use_neighbors=False
        )
        return _dense(out, resampler.dst_mesh.point_count)

    def test_offsets_are_curved_surface_difference(self):
        """Both modes: offsets == resample_mesh(posed) - resample_mesh(rest), BEZIER."""
        for mode in (ResampleMode.SPATIAL, ResampleMode.UV):
            with self.subTest(mode=mode.name):
                offsets = self._offsets(mode, SampleMethod.BEZIER)
                moved = self.resampler.resample_mesh(self.posed, mode=mode, method="bezier")
                rest  = self.resampler.resample_mesh(mode=mode, method="bezier")
                np.testing.assert_allclose(offsets, moved.points - rest.points, atol=1e-12)

    def test_uv_bilinear_and_bezier_differ(self):
        """The wedge's quarter row: 0.375 on flat patches, 0.46875 on curved ones."""
        quarter_row = [5, 6, 7, 8, 9]
        flat   = self._offsets(ResampleMode.UV, SampleMethod.BILINEAR)
        curved = self._offsets(ResampleMode.UV, "bezier")
        np.testing.assert_allclose(flat[quarter_row, 1], 0.375, atol=1e-12)
        np.testing.assert_allclose(curved[quarter_row, 1], 0.46875, atol=1e-12)
        # the centre row sits on the moved vertices' edge: the same either way
        np.testing.assert_allclose(curved[10:15, 1], 0.75, atol=1e-12)

    def test_bilinear_offsets_unchanged(self):
        """BILINEAR still interpolates the offsets across flat patches."""
        for mode in (ResampleMode.SPATIAL, ResampleMode.UV):
            with self.subTest(mode=mode.name):
                sample_data = self.resampler.get_sample_data(mode, SampleMethod.BILINEAR)
                dense_src   = _dense(self.morph, self.rest.point_count)
                np.testing.assert_allclose(
                    self._offsets(mode, SampleMethod.BILINEAR), sample_data(dense_src)
                )

    def test_vertex_on_curved_rest_lands_on_curved_posed(self):
        """A destination vertex on the curved rest surface follows the curved posed one."""
        rest  = _make_two_quad_mesh(center_height=0.75)
        posed = _make_two_quad_mesh(center_height=1.25)
        on_curve  = MeshDataResampler(rest, _make_grid(6)).resample_mesh(method="bezier")
        resampler = MeshDataResampler(rest, on_curve)
        morph     = MorphData.from_mesh_data(rest, posed)

        target = resampler.resample_mesh(posed, method="bezier").points
        curved = on_curve.points + self._offsets(ResampleMode.SPATIAL, "bezier", resampler, morph)
        flat   = on_curve.points + self._offsets(ResampleMode.SPATIAL, "bilinear", resampler, morph)
        np.testing.assert_allclose(curved, target, atol=1e-6)
        self.assertGreater(np.abs(flat - target).max(), 1e-3)

    def test_mesh_input_returns_posed_destination(self):
        """A posed MeshData in, the posed destination out: dst + BEZIER offsets."""
        for mode in (ResampleMode.SPATIAL, ResampleMode.UV):
            with self.subTest(mode=mode.name):
                out = self.resampler.resample_morph_target(
                    self.posed, mode=mode, method="bezier", use_neighbors=False
                )
                self.assertIsInstance(out, MeshData)
                np.testing.assert_allclose(
                    out.points, self.dst.points + self._offsets(mode, "bezier")
                )

    def test_unmoved_faces_get_exact_zeros(self):
        """Faces whose corners and normals did not change get no offset at all."""
        src       = _make_subdivided_box()
        dst       = _make_grid(8)
        resampler = MeshDataResampler(src, dst, src_uv=_planar_uvs(src), dst_uv=_planar_uvs(dst))
        offsets   = np.zeros_like(src.points)
        offsets[0] = [0.0, 0.4, 0.0]  # corner vertex at x=-0.5, z=1
        poke      = MorphData(name="poke", offsets=offsets, indices=np.arange(src.point_count))

        far = dst.points[:, 2] < -0.01  # beyond the faces around vertex 0's ring
        for mode in (ResampleMode.SPATIAL, ResampleMode.UV):
            with self.subTest(mode=mode.name):
                dense = self._offsets(mode, "bezier", resampler, poke)
                self.assertTrue(np.all(dense[far] == 0.0))
                self.assertGreater(np.abs(dense).max(), 0.1)

        zero = MorphData(name="zero", offsets=np.zeros_like(src.points), indices=np.arange(src.point_count))
        out  = resampler.resample_morph_target(zero, mode=ResampleMode.UV, method="bezier")
        self.assertEqual(out.indices.size, 0)

    def test_source_mesh_is_untouched(self):
        """The posed surface is built on a private copy of the source."""
        points  = self.rest.points.copy()
        normals = self.rest.get_vertex_normals(angle_weighted=True, area_weighted=False).copy()
        for mode in (ResampleMode.SPATIAL, ResampleMode.UV):
            self._offsets(mode, "bezier")
        np.testing.assert_array_equal(self.rest.points, points)
        np.testing.assert_array_equal(
            self.rest.get_vertex_normals(angle_weighted=True, area_weighted=False), normals
        )

    def test_uv_lookup_shared_by_both_methods(self):
        """In UV mode BILINEAR and BEZIER share one cached lookup."""
        self.assertIs(
            self.resampler.get_sample_data(ResampleMode.UV, "bezier"),
            self.resampler.get_sample_data(ResampleMode.UV, SampleMethod.BILINEAR),
        )
        self.assertIsNot(
            self.resampler.get_sample_data(ResampleMode.SPATIAL, "bezier"),
            self.resampler.get_sample_data(ResampleMode.SPATIAL, SampleMethod.BILINEAR),
        )


class TestBezierSkinUVMode(unittest.TestCase):
    """Skins and maps take BILINEAR only in UV mode."""

    def setUp(self):
        super().setUp()
        self.src = _make_two_quad_mesh(center_height=0.75)
        self.dst = _make_grid(4)
        self.resampler = MeshDataResampler(
            self.src, self.dst,
            src_uv=_planar_uvs(self.src), dst_uv=_planar_uvs(self.dst),
        )
        t = self.src.points[:, 2] * 0.5 + 0.5
        self.skin = SkinData(weights=np.column_stack([1.0 - t, t]), influences=["a", "b"])

    def test_uv_bezier_refused(self):
        for method in (SampleMethod.BEZIER, "bezier"):
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, "BEZIER has no effect"):
                    self.resampler.resample_skin_weights(
                        self.skin.copy(), mode=ResampleMode.UV, method=method
                    )

    def test_uv_bezier_refused_for_compact_skin(self):
        with self.assertRaisesRegex(ValueError, "BEZIER has no effect"):
            self.resampler.resample_skin_weights(
                self.skin.to_compact_skin_data(), mode=ResampleMode.UV, method="bezier"
            )

    def test_uv_bezier_refused_for_maps(self):
        mask     = SkinData(weights=self.skin.weights[:, :1].copy(), influences=["mask"])
        map_data = MapData.from_skin_data(mask, mesh_data=self.src, name="wrinkle", component_type="v")
        with self.assertRaisesRegex(ValueError, "BEZIER has no effect"):
            self.resampler.resample_map(map_data, method="bezier", mode=ResampleMode.UV)
        out = self.resampler.resample_map(map_data, mode=ResampleMode.UV)
        self.assertEqual(out.name, "wrinkle")

    def test_other_pairs_still_run(self):
        uv      = self.resampler.resample_skin_weights(self.skin.copy(), mode=ResampleMode.UV)
        spatial = self.resampler.resample_skin_weights(
            self.skin.copy(), mode=ResampleMode.SPATIAL, method="bezier"
        )
        for skin in (uv, spatial):
            self.assertEqual(skin.weights.shape, (self.dst.point_count, 2))
            np.testing.assert_allclose(skin.weights.sum(axis=1), 1.0)
