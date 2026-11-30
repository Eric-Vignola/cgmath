"""Tests for the raycast lookup of MeshDataResampler (``raycast=True``).

A flat source grid in the XZ plane and a destination tilted above it
(y = 1 + x / 2): each destination vertex's normal ray meets the source at
x + y / 2, where its closest point is straight below it.
"""

import unittest

import numpy as np
from cgmath.geometry.mesh import MeshData, SampleMethod, UVData
from cgmath.geometry.morph_target import MorphData
from cgmath.geometry.resample import MeshDataResampler, ResampleMode
from cgmath.geometry.robust_skinweights_transfer_bilinear import RobustBilinearSkinTransferOptions
from cgmath.geometry.skin_weights import SkinData


def _grid(xs, zs, up: bool, height=None) -> MeshData:
    """A quad grid over xs x zs, its faces' normals +Y with `up`, else -Y.
    `height` maps x to y (flat at 0 by default)."""
    nx, nz = len(xs), len(zs)
    points = np.array(
        [[x, 0.0 if height is None else height(x), z] for z in zs for x in xs], dtype=np.float64
    )
    indices = []
    for j in range(nz - 1):
        for i in range(nx - 1):
            v0 = j * nx + i
            quad = [v0, v0 + 1, v0 + nx + 1, v0 + nx]  # winds to -Y seen from above
            indices += quad[::-1] if up else quad
    return MeshData(
        indices = np.array(indices, dtype=np.int32),
        counts  = np.full((nx - 1) * (nz - 1), 4, dtype=np.int32),
        points  = points,
    )


def _source(up: bool = True, x_max: float = 2.0) -> MeshData:
    return _grid(np.linspace(-2.0, x_max, 5), np.linspace(-2.0, 2.0, 5), up)


def _destination(up: bool = True) -> MeshData:
    return _grid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], up, height=lambda x: 1.0 + 0.5 * x)


def _hits(dst: MeshData) -> np.ndarray:
    """Where each destination vertex's normal line meets y = 0."""
    x, y, z = dst.points.T
    return np.column_stack([x + 0.5 * y, np.zeros_like(x), z])


def _below(dst: MeshData) -> np.ndarray:
    """Each destination vertex's closest point on the source: straight below."""
    out       = dst.points.copy()
    out[:, 1] = 0.0
    return out


class TestRaycastLookup(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.src = _source()
        self.dst = _destination()
        self.resampler = MeshDataResampler(self.src, self.dst)

    def test_setup(self):
        """The source faces +Y, the destination's normals point up and away from it."""
        self.assertTrue(np.all(self.src.get_vertex_normals()[:, 1] > 0.99))
        self.assertTrue(np.all(self.dst.get_vertex_normals()[:, 1] > 0.8))

    def test_mesh_lands_where_rays_hit(self):
        for method in (SampleMethod.BILINEAR, SampleMethod.BEZIER):
            with self.subTest(method=method.name):
                out = self.resampler.resample_mesh(method=method, raycast=True)
                np.testing.assert_allclose(out.points, _hits(self.dst), atol=1e-9)
                closest = self.resampler.resample_mesh(method=method)
                np.testing.assert_allclose(closest.points, _below(self.dst), atol=1e-9)

    def test_forward_only(self):
        """The normals point away from the source: forward rays all miss and
        take the closest point; both ways, the backward rays hit."""
        forward = self.resampler.resample_mesh(raycast=True, forward_only=True)
        np.testing.assert_allclose(forward.points, _below(self.dst), atol=1e-9)
        both = self.resampler.resample_mesh(raycast=True, forward_only=False)
        np.testing.assert_allclose(both.points, _hits(self.dst), atol=1e-9)

        # with the destination facing the source, forward rays hit
        facing = MeshDataResampler(self.src, _destination(up=False))
        out    = facing.resample_mesh(raycast=True, forward_only=True)
        np.testing.assert_allclose(out.points, _hits(facing.dst_mesh), atol=1e-9)

    def test_twosided(self):
        """A source facing away from the rays is hit only with twosided."""
        away = MeshDataResampler(_source(up=False), self.dst)
        np.testing.assert_allclose(away.resample_mesh(raycast=True).points, _hits(self.dst), atol=1e-9)
        one_sided = away.resample_mesh(raycast=True, twosided=False)
        np.testing.assert_allclose(one_sided.points, _below(self.dst), atol=1e-9)
        facing = self.resampler.resample_mesh(raycast=True, twosided=False)
        np.testing.assert_allclose(facing.points, _hits(self.dst), atol=1e-9)

    def test_miss_takes_closest_point(self):
        """The source stops at x 1.5: the rays of the x 1 column (hitting at
        1.75) miss and take the closest point; the others hit."""
        short = MeshDataResampler(_source(x_max=1.5), self.dst)
        out   = short.resample_mesh(raycast=True)
        edge  = self.dst.points[:, 0] > 0.5
        np.testing.assert_allclose(out.points[~edge], _hits(self.dst)[~edge], atol=1e-9)
        np.testing.assert_allclose(out.points[edge], _below(self.dst)[edge], atol=1e-9)

    def test_maintain_offset(self):
        """The kept offset runs along the source normal: each vertex keeps its height."""
        out = self.resampler.resample_mesh(raycast=True, maintain_offset=True, orient_offset=False)
        np.testing.assert_allclose(out.points[:, [0, 2]], _hits(self.dst)[:, [0, 2]], atol=1e-9)
        np.testing.assert_allclose(out.points[:, 1], self.dst.points[:, 1], atol=1e-9)

    def test_skin_weights_follow_rays(self):
        """A weight ramp in x reads at the hit's x."""
        t    = (self.src.points[:, 0] + 2.0) / 4.0
        skin = SkinData(weights=np.column_stack([1.0 - t, t]), influences=["a", "b"])
        out  = self.resampler.resample_skin_weights(skin, raycast=True)
        np.testing.assert_allclose(out.weights[:, 1], (_hits(self.dst)[:, 0] + 2.0) / 4.0, atol=1e-9)

        # the destination stands up to 1.7 away: a search radius of the whole box
        options = RobustBilinearSkinTransferOptions(search_radius=1.0)
        robust  = self.resampler.resample_skin_weights(
            skin.copy(), mode=ResampleMode.ROBUST_BILINEAR, options=options, raycast=True
        )
        np.testing.assert_allclose(robust.weights.sum(axis=1), 1.0, atol=1e-9)

    def test_morph_offsets_follow_rays(self):
        """An offset of x up Y reads at the hit's x."""
        offsets       = np.zeros_like(self.src.points)
        offsets[:, 1] = self.src.points[:, 0] + 3.0  # never zero, so nothing is pruned
        morph = MorphData(name="ramp", offsets=offsets, indices=np.arange(self.src.point_count))
        out   = self.resampler.resample_morph_target(morph, raycast=True, use_neighbors=False)
        dense = np.zeros((self.dst.point_count, 3))
        dense[out.indices] = out.offsets
        np.testing.assert_allclose(dense[:, 1], _hits(self.dst)[:, 0] + 3.0, atol=1e-9)

        curved = self.resampler.resample_morph_target(morph, method="bezier", raycast=True)
        self.assertEqual(curved.offsets.shape[1], 3)

    def test_cached_per_ray_settings(self):
        r       = self.resampler
        closest = r.get_sample_data(ResampleMode.SPATIAL)
        rays    = r.get_sample_data(ResampleMode.SPATIAL, raycast=True)
        self.assertIsNot(rays, closest)
        self.assertIs(r.get_sample_data(ResampleMode.SPATIAL, raycast=True), rays)
        self.assertIsNot(r.get_sample_data(ResampleMode.SPATIAL, raycast=True, forward_only=True), rays)
        self.assertIsNot(r.get_sample_data(ResampleMode.SPATIAL, "bezier", raycast=True), rays)

    def test_uv_mode_refused(self):
        uvs = lambda mesh: UVData(  # noqa: E731
            name="map1", indices=mesh.indices.copy(), counts=mesh.counts.copy(),
            points=np.ascontiguousarray(mesh.points[:, [0, 2]]) * 0.25 + 0.5,
        )
        r       = MeshDataResampler(self.src, self.dst, src_uv=uvs(self.src), dst_uv=uvs(self.dst))
        skin    = SkinData(weights=np.full((self.src.point_count, 1), 2.0), influences=["a"])
        morph   = MorphData(name="m", offsets=np.ones((1, 3)), indices=np.array([0]))
        uv      = ResampleMode.UV
        for call in (
            lambda: r.resample_mesh(mode=uv, raycast=True),
            lambda: r.resample_morph_target(morph, mode=uv, raycast=True),
            lambda: r.resample_skin_weights(skin, mode=uv, raycast=True),
            lambda: r.get_sample_data(uv, raycast=True),
        ):
            with self.assertRaisesRegex(ValueError, "raycast needs ResampleMode.SPATIAL"):
                call()
        np.testing.assert_array_equal(skin.weights, 2.0)  # refused before normalize()


if __name__ == "__main__":
    unittest.main()
