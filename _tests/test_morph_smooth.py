"""Tests for MorphData.smooth and MorphList.smooth on a 7 x 7 vertex grid."""

import unittest

import numpy as np
from cgmath.geometry.mesh import MeshData
from cgmath.geometry.morph_target import MorphData, MorphList

SIDE   = 7
CENTRE = (SIDE // 2) * SIDE + SIDE // 2  # vertex 24


def _grid() -> MeshData:
    points  = np.array([[x, 0.0, z] for z in range(SIDE) for x in range(SIDE)], dtype=np.float64)
    indices = []
    for j in range(SIDE - 1):
        for i in range(SIDE - 1):
            v0 = j * SIDE + i
            indices += [v0, v0 + 1, v0 + SIDE + 1, v0 + SIDE]
    return MeshData(
        indices = np.array(indices, dtype=np.int32),
        counts  = np.full((SIDE - 1) ** 2, 4, dtype=np.int32),
        points  = points,
    )


def _ring(vertex: int, radius: int) -> np.ndarray:
    """The vertices within `radius` grid steps of `vertex` (a square)."""
    x, z = vertex % SIDE, vertex // SIDE
    return np.array(
        [zz * SIDE + xx for zz in range(z - radius, z + radius + 1) for xx in range(x - radius, x + radius + 1)]
    )


def _dense(morph: MorphData) -> np.ndarray:
    out                = np.zeros((SIDE * SIDE, 3))
    out[morph.indices] = morph.offsets
    return out


class TestMorphSmooth(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.neighbors = _grid().get_edge_vertex_neighbors()
        self.poke      = MorphData(name="poke", indices=np.array([CENTRE]), offsets=np.array([[0.0, 1.0, 0.0]]))
        block          = _ring(CENTRE, 1)  # a lifted 3 x 3 plateau
        self.plateau   = MorphData(name="plateau", indices=block, offsets=np.tile([0.0, 1.0, 0.0], (block.size, 1)))

    def test_every_vertex_spreads_a_ring_a_pass(self):
        morph = self.poke.copy()
        morph.smooth(self.neighbors, iterations=1)
        self.assertEqual(sorted(morph.indices), sorted([CENTRE, CENTRE - 1, CENTRE + 1, CENTRE - SIDE, CENTRE + SIDE]))
        self.assertAlmostEqual(_dense(morph)[CENTRE, 1], 0.5)  # halfway to its neighbours' 0

        morph.smooth(self.neighbors, iterations=2)
        self.assertTrue(set(morph.indices) <= set(_ring(CENTRE, 3)))
        self.assertGreater(morph.indices.size, 5)
        self.assertLess(_dense(morph)[CENTRE, 1], 0.5)

    def test_face_neighbors_reach_the_diagonals(self):
        """Over face neighbours one pass reaches the eight vertices around the
        poke, diagonals too; over edge neighbours only four."""
        morph = self.poke.copy()
        morph.smooth(_grid().get_face_vertex_neighbors(), iterations=1)
        self.assertEqual(sorted(morph.indices), sorted(_ring(CENTRE, 1)))
        self.assertAlmostEqual(_dense(morph)[CENTRE, 1], 0.5)
        np.testing.assert_allclose(_dense(morph)[CENTRE + SIDE + 1, 1], 0.5 / 8)

    def test_moved_vertices_only(self):
        """Smoothing the plateau's own vertices softens its border inward and
        moves nothing outside it."""
        morph = self.plateau.copy()
        morph.smooth(self.neighbors, indices=morph.indices, iterations=3)
        self.assertEqual(sorted(morph.indices), sorted(self.plateau.indices))
        lift = _dense(morph)[:, 1]
        self.assertTrue(np.all(lift[_ring(CENTRE, 1)] < 1.0))
        self.assertGreater(lift[CENTRE], lift[CENTRE - SIDE - 1])  # the middle stays highest
        np.testing.assert_array_equal(np.delete(lift, _ring(CENTRE, 1)), 0.0)

    def test_receptions(self):
        """1 moves an offset all the way to its neighbours' average: the poke's
        centre drops to 0 in one pass, its neighbours each take a quarter."""
        morph = self.poke.copy()
        morph.smooth(self.neighbors, iterations=1, receptions=1.0)
        lift = _dense(morph)[:, 1]
        self.assertEqual(lift[CENTRE], 0.0)
        np.testing.assert_allclose(lift[[CENTRE - 1, CENTRE + 1, CENTRE - SIDE, CENTRE + SIDE]], 0.25)
        self.assertNotIn(CENTRE, morph.indices)  # a zero is left out

    def test_per_vertex_iterations(self):
        """A per-vertex count of 0 leaves that vertex as it is."""
        counts         = np.full(SIDE * SIDE, 2)
        counts[CENTRE] = 0
        morph          = self.poke.copy()
        morph.smooth(self.neighbors, iterations=counts)
        self.assertEqual(_dense(morph)[CENTRE, 1], 1.0)
        self.assertGreater(morph.indices.size, 1)

    def test_zero_iterations_and_empty(self):
        morph = self.plateau.copy()
        morph.smooth(self.neighbors, iterations=0)
        np.testing.assert_array_equal(_dense(morph), _dense(self.plateau))

        empty = MorphData(name="empty", indices=np.empty(0, dtype=np.int32), offsets=np.empty((0, 3)))
        empty.smooth(self.neighbors, iterations=3)
        self.assertEqual(empty.indices.size, 0)

    def test_keeps_its_other_fields(self):
        morph = MorphData(
            name="poke", indices=np.array([CENTRE]), offsets=np.array([[0.0, 1.0, 0.0]]),
            mesh_uuid="abc", weight=0.5, at=0.5, deformer="face",
        )
        morph.smooth(self.neighbors)
        self.assertEqual((morph.name, morph.mesh_uuid, morph.weight, morph.at, morph.deformer), ("poke", "abc", 0.5, 0.5, "face"))
        self.assertEqual(morph.indices.dtype, np.int32)

    def test_out_of_range(self):
        short = self.neighbors[: CENTRE]
        with self.assertRaisesRegex(ValueError, "moves vertex 24"):
            self.poke.copy().smooth(short)
        with self.assertRaisesRegex(ValueError, "vertex 99 is past"):
            self.poke.copy().smooth(self.neighbors, indices=[99])

    def test_list(self):
        shapes = MorphList([self.poke.copy(), self.plateau.copy()])
        shapes.smooth(self.neighbors, iterations=1)
        alone = self.plateau.copy()
        alone.smooth(self.neighbors, iterations=1)
        np.testing.assert_array_equal(_dense(shapes[1]), _dense(alone))
        self.assertEqual(shapes[0].indices.size, 5)


if __name__ == "__main__":
    unittest.main()
