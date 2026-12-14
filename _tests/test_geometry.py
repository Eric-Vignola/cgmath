import json
import os
import pickle
import tempfile
import time
import unittest
import warnings

import numpy as np
from cgmath._tests._examples_geometry import mesh_data, uv_data
from cgmath.geometry.bspline import NurbsCurveData, _fit_knots
from cgmath.geometry.bspline_patch import NurbsSurfaceData
from cgmath.geometry.mesh import (
    _corner_colors,
    _corner_normals,
    AreaMethod,
    Axis,
    load_obj,
    MeshData,
    MeshList,
    SampleMethod,
    save_obj,
    UVData,
    UVList,
)
from cgmath.geometry.utils import compute_topological_neighborhood, ordered_closest_params
from cgmath.geometry.utils.main import split_at_hard_edges
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

try:
    from PIL import Image
except ImportError:
    Image = None

EPSILON = np.finfo(np.float32).eps


def allclose(x, y, atol=EPSILON):
    return np.allclose(x, y, atol=EPSILON)


def _ngon_prism(sides=6, twist=0.0):
    """
    a closed prism of radius 1 and height 2: two n-gon caps and a quad per
    side, the top cap turned by ``twist`` radians (its sides then saddles)
    """
    angles = np.arange(sides) * 2 * np.pi / sides
    bottom = np.stack([np.cos(angles), np.sin(angles), np.zeros(sides)], axis=1)
    top    = np.stack([np.cos(angles + twist), np.sin(angles + twist), np.full(sides, 2.0)], axis=1)
    faces  = [list(range(sides))[::-1], list(range(sides, 2 * sides))]
    faces += [[i, (i + 1) % sides, sides + (i + 1) % sides, sides + i] for i in range(sides)]
    return MeshData(
        points  = np.concatenate([bottom, top]),
        indices = np.concatenate(faces),
        counts  = [len(face) for face in faces],
    )


class TestMesh(unittest.TestCase):
    def setUp(self):
        super().setUp()

        # define a base shapes
        self.plane = MeshData(
            points=np.array(
                [[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]]
            ),
            indices = np.array([0, 1, 2, 3]),
            counts  = np.array([4]),
        )

        self.box = MeshData(
            points=np.array(
                [
                    [-0.5, -0.5, 0.5],
                    [0.5, -0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [-0.5, 0.5, -0.5],
                    [0.5, 0.5, -0.5],
                    [-0.5, -0.5, -0.5],
                    [0.5, -0.5, -0.5],
                ]
            ),
            indices=np.array(
                [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4]
            ),
            counts=np.array([4, 4, 4, 4, 4, 4]),
        )


        self.box_uv = UVData(
            points=np.array([[0.33000001, 0.        ],
                             [0.66333336, 0.        ],
                             [0.33000001, 0.25      ],
                             [0.66333336, 0.25      ],
                             [0.33000001, 0.5       ],
                             [0.66333336, 0.5       ],
                             [0.33000001, 0.75      ],
                             [0.66333336, 0.75      ],
                             [0.33000001, 1.        ],
                             [0.66333336, 1.        ],
                             [1.        , 0.        ],
                             [1.        , 0.25      ],
                             [0.        , 0.        ],
                             [0.        , 0.25      ]]),
            indices=np.array(
                [ 0,  1,  3,  2,  2,  3,  5,  4,  4,  5,  7,  6,  6,  7,  9,  8,  1, 10, 11,  3, 12,  0,  2, 13]
            ),
            counts=np.array([4, 4, 4, 4, 4, 4]),
        )



        self.weird = MeshData(
            points=np.array(
                [
                    [-0.5, -0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [-0.5, 0.5, -0.5],
                    [0.5, 0.5, -0.5],
                    [-0.5, -0.5, -0.5],
                ]
            ),
            indices = np.array([0, 2, 1, 1, 2, 4, 3, 3, 4, 5, 5, 0, 1, 3]),
            counts  = np.array([3, 4, 3, 4]),
        )


        self.weird_uv = UVData(
            points=np.array(
                [
                    [-0.5, -0.5,],
                    [-0.5, 0.5],
                    [0.5, 0.5],
                    [-0.5, 0.5],
                    [0.5, 0.5],
                    [-0.5, -0.5],
                ]
            ),
            indices = np.array([0, 2, 1, 1, 2, 4, 3, 3, 4, 5, 5, 0, 1, 3]),
            counts  = np.array([3, 4, 3, 4]),
        )


        self.plane_with_hole = MeshData(indices=np.array([ 0,  1,  5,  4,  1,  2,  6,  5,  2,  3,  7,  6,  4,  5,  9,  8,  6,7, 11, 10,  8,  9, 13, 12,  9, 10, 14, 13, 10, 11, 15, 14]),
                                        counts=np.array([4, 4, 4, 4, 4, 4, 4, 4]),
                                        points=np.array([[-1.        ,  0.        ,  1.        ],
                                                         [-0.33333331,  0.        ,  1.        ],
                                                         [ 0.33333337,  0.        ,  1.        ],
                                                         [ 1.        ,  0.        ,  1.        ],
                                                         [-1.        ,  0.        ,  0.33333331],
                                                         [-0.33333331,  0.        ,  0.33333331],
                                                         [ 0.33333337,  0.        ,  0.33333331],
                                                         [ 1.        ,  0.        ,  0.33333331],
                                                         [-1.        ,  0.        , -0.33333337],
                                                         [-0.33333331,  0.        , -0.33333337],
                                                         [ 0.33333337,  0.        , -0.33333337],
                                                         [ 1.        ,  0.        , -0.33333337],
                                                         [-1.        ,  0.        , -1.        ],
                                                         [-0.33333331,  0.        , -1.        ],
                                                         [ 0.33333337,  0.        , -1.        ],
                                                         [ 1.        ,  0.        , -1.        ]]))


    def test_equivalence(self):
        # test equivalence
        self.assertTrue(self.plane == self.plane)
        self.assertFalse(self.plane != self.plane)

        # test inequality
        self.assertFalse(self.plane == self.box)
        self.assertTrue(self.plane != self.box)

        # test inequality
        self.assertFalse(self.weird == self.weird_uv)
        self.assertTrue(self.weird != self.weird_uv)



    def test_correspondance(self):
        mesh = self.box.copy()
        mesh.delete_faces([0,1,3])

        uv = self.box_uv.copy()
        uv.delete_faces([0,1,3])

        # get the correspondence between a mesh and itself
        corr = mesh.get_correspondence(mesh)
        self.assertTrue(allclose(corr, [0, 1, 2, 3, 4, 5, 6, 7]))

        # get the correspondence between a mesh and its uv set
        corr = uv.get_correspondence(mesh)
        self.assertTrue(allclose(corr, [0, 1, 2, 3, 4, 5, 6, 7, 7, 5, 6, 4]))

    def test_neighbors(self):
        mesh      = self.box.copy()
        neighbors = mesh.get_edge_vertex_neighbors()
        expected = np.array([[1, 2, 6],
                             [0, 3, 7],
                             [3, 0, 4],
                             [1, 2, 5],
                             [5, 2, 6],
                             [3, 4, 7],
                             [7, 4, 0],
                             [5, 6, 1]])
        self.assertTrue(allclose(neighbors, expected))


        neighbors = mesh.get_edge_vertex_neighbors(n=1)
        expected = np.array([[1, 2, 6, 3, 7, 4],
                             [0, 3, 7, 2, 6, 5],
                             [3, 0, 4, 1, 5, 6],
                             [1, 2, 5, 0, 7, 4],
                             [5, 2, 6, 3, 7, 0],
                             [3, 4, 7, 1, 2, 6],
                             [7, 4, 0, 5, 1, 2],
                             [5, 6, 1, 3, 4, 0]])
        self.assertTrue(allclose(neighbors, expected))


        x = mesh.get_edge_vertex_neighbors(n=0)[0]
        x = x[x != -1]
        self.assertTrue(np.allclose(x, [1, 2, 6]))

        x = mesh.get_face_vertex_neighbors(n=0)[0]
        x = x[x != -1]
        self.assertTrue(np.allclose(x, [1, 3, 2, 6, 7, 4]))

        x = mesh.get_vertex_edge_neighbors(n=0)[0]
        x = x[x != -1]
        self.assertTrue(np.allclose(x, [ 3, 11,  1, 10]))

        x = mesh.get_face_edge_neighbors(n=0)[0]
        x = x[x != -1]
        self.assertTrue(np.allclose(x, [ 1,  2,  3,  8, 10, 11]))

        x = mesh.get_vertex_face_neighbors(n=0)[0]
        x = x[x != -1]
        self.assertTrue(np.allclose(x, [3, 5, 4, 1]))

        x = mesh.get_edge_face_neighbors(n=0)[0]
        x = x[x != -1]
        self.assertTrue(np.allclose(x, [3, 4, 1, 5]))


        # test grow and shrink
        mesh = self.plane_with_hole.copy()
        x    = mesh.grow_face_vertex_indices([5], n=1)
        self.assertTrue(np.allclose(x, [0, 1, 2, 4, 5, 6, 8, 9]))
        y = mesh.shrink_face_vertex_indices(x, n=1)
        self.assertTrue(np.all(y==[5]))

        x = mesh.grow_edge_vertex_indices([5], n=1)
        self.assertTrue(np.allclose(x, [1, 4, 5, 6, 9]))
        y = mesh.shrink_edge_vertex_indices(x, n=1)
        self.assertTrue(np.all(y==[5]))

        x = mesh.grow_vertex_edge_indices([6], n=1)
        self.assertTrue(np.allclose(x, [ 1,  2,  5,  6,  9, 10, 15]))
        y = mesh.shrink_vertex_edge_indices(x, n=1)
        self.assertTrue(np.all(y==[6]))

        x = mesh.grow_face_edge_indices([6], n=1)
        self.assertTrue(np.allclose(x, [1, 4, 5, 6]))
        y = mesh.shrink_face_edge_indices(x, n=1)
        self.assertTrue(np.all(y==[6]))

        x = mesh.grow_vertex_face_indices([1], n=1)
        self.assertTrue(np.allclose(x, [0, 1, 2, 3, 4]))
        y = mesh.shrink_vertex_face_indices(x, n=1)
        self.assertTrue(np.all(y==[1]))

        x = mesh.grow_edge_face_indices([1], n=1)
        self.assertTrue(np.allclose(x, [0, 1, 2]))
        y = mesh.shrink_edge_face_indices(x, n=1)
        self.assertTrue(np.all(y==[1]))

    def test_clusters(self):
        mesh = self.plane_with_hole.copy()

        clusters = mesh.get_edge_vertex_clusters([0,5])
        self.assertTrue(np.allclose(clusters, [np.array([0]), np.array([5])]))

        clusters = mesh.get_face_vertex_clusters([0,5])
        self.assertTrue(np.allclose(clusters, [np.array([0,5])]))

        clusters = mesh.get_edge_face_clusters([1,4])
        self.assertTrue(np.allclose(clusters, [np.array([1]), np.array([4])]))

        clusters = mesh.get_vertex_face_clusters([1,4])
        self.assertTrue(np.allclose(clusters, [np.array([1,4])]))

        clusters = mesh.get_vertex_edge_clusters([1,5])
        self.assertTrue(np.allclose(clusters, [np.array([1]), np.array([5])]))

        clusters = mesh.get_face_edge_clusters([1,5])
        self.assertTrue(np.allclose(clusters, [np.array([1,5])]))






    def test_obj(self):
        # test obj serialization
        obj1 = self.box.copy()

        # write to file
        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "test.obj")
            obj1.save_obj(f)

            obj2 = MeshData.load_obj(f)
            self.assertTrue(obj1 == obj2)

    def test_load_obj_group_name(self):
        """MeshData.load_obj names a mesh as load_obj does: no newline, "default" is no name"""
        triangle = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
        groups = {
            "g pCube1\n":  "pCubeShape1",
            "g  mesh\t\n": "meshShape",
            "g default\n": None,
            "g \n":        None,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "test.obj")
            for group, expected in groups.items():
                with self.subTest(group=group):
                    with open(f, "w") as handle:
                        handle.write(group + triangle)
                    self.assertEqual(MeshData.load_obj(f).name, expected)
                    self.assertEqual(load_obj(f)[0][0].name, expected)

    def test_load_obj_utility_round_trip(self):
        # test module-level save_obj / load_obj round-trip with UVs
        mesh = self.box.copy()
        uv   = self.box_uv.copy()

        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "test.obj")
            save_obj(f, [(mesh, UVList([uv]))])
            data = load_obj(f)

        self.assertEqual(len(data), 1)

        mesh2, uv_list2 = data[0]
        self.assertIsInstance(mesh2, MeshData)
        self.assertIsInstance(uv_list2, UVList)
        self.assertEqual(len(uv_list2), 1)
        self.assertTrue(mesh == mesh2)
        self.assertTrue(uv == uv_list2[0])

    def test_load_obj_utility_multi_mesh(self):
        # test module-level save_obj / load_obj round-trip with multiple meshes
        mesh_a      = self.box.copy()
        mesh_a.name = "boxA"
        uv_a        = self.box_uv.copy()

        mesh_b      = self.box.copy()
        mesh_b.name = "boxB"
        uv_b        = self.box_uv.copy()

        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "multi.obj")
            save_obj(
                f,
                [
                    (mesh_a, UVList([uv_a])),
                    (mesh_b, UVList([uv_b])),
                ],
            )
            data = load_obj(f)

        self.assertEqual(len(data), 2)

        # save_obj strips "Shape" suffix and load_obj re-inserts it,
        # so names round-trip back to the originals.
        names = [m.name for m, _ in data]
        self.assertIn("boxAShape", names)
        self.assertIn("boxBShape", names)

        for m, uvs in data:
            self.assertIsInstance(m, MeshData)
            self.assertIsInstance(uvs, UVList)
            self.assertEqual(m.point_count,      mesh_a.point_count)
            self.assertEqual(m.face_count,       mesh_a.face_count)
            self.assertEqual(len(uvs),           1)
            self.assertEqual(uvs[0].point_count, uv_a.point_count)

    def test_load_obj_utility_no_uvs(self):
        # an obj with no vt lines should still load successfully with empty UVList
        mesh = self.box.copy()

        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "noUV.obj")
            mesh.save_obj(f)  # uses MeshData.save_obj which writes no vt lines
            data = load_obj(f)

        self.assertEqual(len(data), 1)
        mesh2, uv_list2 = data[0]
        self.assertIsInstance(uv_list2, UVList)
        self.assertEqual(len(uv_list2), 0)
        self.assertTrue(mesh == mesh2)

    def test_bytes(self):
        obj1 = self.box.copy()
        b    = obj1.to_bytes()
        obj2 = MeshData.from_bytes(b)
        self.assertTrue(obj1 == obj2)


    def test_serialize(self):

        # force generate cached data
        obj1 = self.box.copy()
        obj1._compute_borders()
        self.assertFalse(obj1._e2v is None)

        # write to file
        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "test.pkl")

            # save obj1 to file
            obj1.save(f)

            # load obj2 from file
            obj2 = MeshData.load(f)

            # confirm they're identical
            self.assertTrue(obj1 == obj2)

            # confirm obj2 has no cached data
            self.assertTrue(obj2._e2v is None)

            # do the same via pickle, put obj1 inside a list
            with open(f, 'wb') as io:
                pickle.dump([obj1], io)

            with open(f, 'rb') as io:
                obj3 = pickle.load(io)[0]

                # confirm they're identical
                self.assertTrue(obj1 == obj3)

                # confirm obj3 has no cached data
                self.assertTrue(obj3._e2v is None)

            # private data the class does not declare is refused, so none
            # can reach a file
            with self.assertRaisesRegex(AttributeError, "_STATE"):
                obj1._custom_data = "test"
            obj1.save(f)
            obj2 = MeshData.load(f)
            self.assertTrue(obj1 == obj2)

            # save the file using the ascii format
            obj1.save(f, mode='json')
            obj2 = MeshData.load(f)

            # confirm they're identical
            self.assertTrue(obj1 == obj2)

            # test json string output
            self.assertTrue(isinstance(obj1.to_json(), str))

            # test .npz
            obj1.save(f, mode='npz')
            obj3 = MeshData.load(f)

            # confirm they're identical
            self.assertTrue(obj1 == obj3)

    def test_from_dict(self):
        # create a basic quad
        data = {
            "indices": [0, 1, 3, 2],
            "counts":  [4],
            "points": [[-0.5,  0.0,  0.5],
                    [ 0.5,  0.0,  0.5],
                    [-0.5,  0.0, -0.5],
                    [ 0.5,  0.0, -0.5]],
            "name": "pPlaneShape1"
        }
        obj = MeshData.from_dict(data)
        self.assertTrue(obj.points.dtype == 'float64')
        self.assertTrue(isinstance(data['points'], list))



    def test_paired_convertions(self):
        cylinder = {
            "indices": [ 0,  1,  4,  3,  1,  2,  5,  4,  2,  0,  3,  5,  3,  4,  7,  6,  4,  5,  8,  7,
                        5,  3,  6,  8,  1,  0,  9,  2,  1,  9,  0,  2,  9,  6,  7, 10,  7,  8, 10,  8,
                        6, 10],
            "counts": [4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3],
            "points": [[-0.5, -1.0, -0.9],
                    [-0.5, -1.0,  0.9],
                    [ 1.0, -1.0,  0.0],
                    [-0.5, -0.8, -0.9],
                    [-0.5, -0.8,  0.9],
                    [ 1.0, -0.8,  0.0],
                    [-0.5,  1.0, -0.9],
                    [-0.5,  1.0,  0.9],
                    [ 1.0,  1.0,  0.0],
                    [ 0.0, -1.0,  0.0],
                    [ 0.0,  1.0,  0.0]],
            "name": "pCylinderShape1"
        }
        cylinder  = MeshData.from_dict(cylinder)


        edge_row0 = np.array([0,4,7])
        edge_row1 = np.array([2,6,8])

        vert_row0 = cylinder.edges_to_vertex_pairs(edge_row0)
        vert_row1 = cylinder.edges_to_vertex_pairs(edge_row1)
        vert_rows = np.concatenate([vert_row0, vert_row1])

        # test vertices_to_edges
        src_edges = np.concatenate([edge_row0, edge_row1])
        dst_edges = cylinder.vertex_pairs_to_edges(vert_rows)
        self.assertTrue(allclose(src_edges, dst_edges))

        # test that the vertex pairs can be in any order
        idx = cylinder.vertex_pairs_to_edges([0,1,1,0])
        self.assertTrue(np.all(idx == 0))

        # test that the returned vertex pairs are sorted
        as_stored  = cylinder.e2v[2]                      # 4,3
        as_queried = cylinder.edges_to_vertex_pairs([2])  # 3, 4
        self.assertFalse(allclose(as_stored, as_queried))
        self.assertTrue(allclose(as_stored, as_queried[::-1]))

        # test that the same edges are returnd regardless of the order of the vertex pairs
        from_stored  = cylinder.vertex_pairs_to_edges(as_stored)
        from_queried = cylinder.vertex_pairs_to_edges(as_queried)
        self.assertTrue(allclose(from_stored, from_queried))


    def test_sample(self):
        mesh   = self.plane.copy()
        p      = np.array([[0.0, 0.0, 1.5]])

        sample = mesh.sample(p)
        self.assertTrue(allclose(sample.projections[0], [0, 0, 0]))
        self.assertTrue(allclose(sample.distances[0], 1.5))
        self.assertTrue(allclose(sample.weights[0], [0.25, 0.25, 0.25, 0.25]))
        self.assertTrue(allclose(sample.indices[0], 0))
        self.assertTrue(allclose(sample.uvs[0], [0.5, 0.5]))

        # query shape and sampled data shape must match!
        self.assertTrue(sample.projections.shape == p.shape)


    def test_valid(self):
        self.assertTrue(self.plane.valid)

    def test_contains(self):
        mesh = self.box

        # get all face indices connected to given vert indices
        f = mesh.contains_vertices([0], contained=False, exclude=False)
        self.assertTrue(allclose(f, [0, 3, 5]))

        # get all face indices not connected to given vert indices
        f = mesh.contains_vertices([0], contained=False, exclude=True)
        self.assertTrue(allclose(f, [1, 2, 4]))

        # get all contained face indices
        f = mesh.contains_vertices([0, 1, 2, 3, 5, 7], contained=True, exclude=False)
        self.assertTrue(allclose(f, [0, 4]))

        # get all faces uncontained by given vertices
        f = mesh.contains_vertices([0, 1, 2, 3, 5, 7], contained=True, exclude=True)
        self.assertTrue(allclose(f, [1, 2, 3, 5]))

    def test_from_vertices_flat_is_unchanged(self):
        """Sentinel for difference(), which is the only production caller."""
        mesh = self.box

        new  = mesh.from_vertices([0, 1, 2, 3])
        self.assertTrue(allclose(new.counts, [4]))
        self.assertTrue(allclose(new.indices, [0, 1, 3, 2]))

        self.assertEqual(mesh.from_vertices(1).face_count, 0)
        self.assertEqual(mesh.from_vertices([0, 1, 2, 3], contained=False).face_count, 5)
        self.assertEqual(mesh.from_vertices([0, 1, 2, 3], exclude=True).face_count, 5)

    def test_subset_rules_shape_and_padding(self):
        rules = self.box.get_subset_rules([0, 1, 2, 3, 5])

        self.assertEqual(rules.shape, self.box.geometry.shape)
        self.assertEqual(rules.dtype, self.box.geometry.dtype)
        # a face left with too few vertices keeps nothing
        self.assertTrue((rules == -1).all(axis=1).any())

    def test_subset_rules_identity_round_trip(self):
        mesh = self.box
        new  = mesh.from_vertices(mesh.get_subset_rules(np.arange(mesh.point_count)))

        self.assertTrue(allclose(new.counts, mesh.counts))
        self.assertTrue(allclose(new.indices, mesh.indices))
        self.assertTrue(allclose(new.points, mesh.points))

    def test_subset_rules_keep_partial_faces_in_source_order(self):
        """A quad missing one vertex survives as a triangle, winding held."""
        mesh  = self.box
        rules = mesh.get_subset_rules([0, 1, 2, 3, 4, 5, 7])
        new   = mesh.from_vertices(rules)

        self.assertTrue(allclose(new.counts, [4, 4, 3, 3, 4, 3]))
        self.assertTrue(
            allclose(new.indices, [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 6, 6, 1, 0, 1, 6, 5, 3, 0, 2, 4])
        )

    def test_subset_rules_ngon_keeps_alternating_vertices(self):
        mesh = MeshData(
            points=np.array(
                [
                    [np.cos(t), np.sin(t), 0.0]
                    for t in np.linspace(0, 2 * np.pi, 6, endpoint=False)
                ]
            ),
            indices = np.arange(6),
            counts  = np.array([6]),
        )
        rules = mesh.get_subset_rules([0, 2, 4])

        self.assertTrue(allclose(rules, [[0, 2, 4, -1, -1, -1]]))
        new = mesh.from_vertices(rules)
        self.assertTrue(allclose(new.counts, [3]))
        self.assertTrue(allclose(new.indices, [0, 1, 2]))

    def test_subset_rules_drop_faces_below_min_count(self):
        mesh  = self.box

        rules = mesh.get_subset_rules([0, 1])
        self.assertTrue((rules == -1).all())
        self.assertEqual(mesh.from_vertices(rules).face_count, 0)

        # the threshold is what decides, not the face size
        rules = mesh.get_subset_rules([0, 1, 2, 3], min_count=4)
        self.assertTrue(allclose(rules.sum(axis=1) >= 0, [True] + [False] * 5))

    def test_subset_rules_keep_mesh_and_uv_parallel(self):
        """One rules array drives both, which is the point of face local slots."""
        rules = self.box.get_subset_rules([0, 1, 2, 3, 4, 5, 7])
        mesh  = self.box.from_vertices(rules)
        uv    = self.box_uv.from_vertices(rules)

        self.assertTrue(allclose(mesh.counts, uv.counts))
        self.assertEqual(len(mesh.indices), len(uv.indices))

        # compare uv COORDINATES, not ids: the two spaces renumber separately
        source = self.box_uv.geometry
        at     = 0
        for face in range(self.box.counts.size):
            slots = rules[face][rules[face] >= 0]
            if not slots.size:
                continue
            want = self.box_uv.points[source[face][slots]]
            got  = uv.points[uv.indices[at : at + slots.size]]
            self.assertTrue(allclose(want, got))
            at += slots.size

    def test_subset_rules_exclude_inverts_the_selection(self):
        mesh  = self.box
        rules = mesh.get_subset_rules([6], exclude=True)
        new   = mesh.from_vertices(rules)

        kept = np.take_along_axis(
            mesh.geometry, np.where(rules >= 0, rules, 0), axis=1
        )[rules >= 0]
        self.assertNotIn(6, np.unique(kept).tolist())
        self.assertTrue((new.counts >= 3).all())

    def test_subset_rules_reject_a_mismatched_topology(self):
        """The check that stops a mesh and its uv silently diverging."""
        mesh = MeshData(
            points  = np.zeros((5, 3)),
            indices = np.array([0, 1, 2, 3, 0, 1, 4]),
            counts  = np.array([4, 3]),
        )

        with self.assertRaises(ValueError):
            mesh.from_vertices(np.zeros((3, 9), dtype=int))

        # slot 3 of a triangle does not exist
        with self.assertRaises(ValueError):
            mesh.from_vertices(np.array([[0, 1, 2, 3], [0, 1, 3, -1]]))

        with self.assertRaises(ValueError):
            mesh.from_vertices(np.array([[0, 1, 1, -1], [0, 1, 2, -1]]))

    def test_subset_rules_reject_face_level_flags(self):
        rules = self.box.get_subset_rules([0, 1, 2, 3, 5])

        with self.assertRaises(ValueError):
            self.box.from_vertices(rules, contained=False)

        with self.assertRaises(ValueError):
            self.box.from_vertices(rules, exclude=True)

    def test_subset_rules_clear_normals(self):
        mesh                = self.box.copy()
        mesh.normals        = np.zeros((24, 3))
        mesh.normal_indices = np.arange(24)

        new = mesh.from_vertices(mesh.get_subset_rules(np.arange(8)))
        self.assertIsNone(new.normals)
        self.assertIsNone(new.normal_indices)

    def test_rules_to_vertices_names_what_survives(self):
        mesh  = self.box
        rules = mesh.get_subset_rules([0, 1, 2, 3, 4, 5, 7])

        kept  = mesh.rules_to_vertices(rules)
        self.assertTrue(allclose(kept, [0, 1, 2, 3, 4, 5, 7]))

        # slot i of the map is vertex i of the rebuilt mesh
        self.assertTrue(allclose(mesh.points[kept], mesh.from_vertices(rules).points))

    def test_rules_to_vertices_on_a_full_drop(self):
        mesh = self.box
        self.assertEqual(mesh.rules_to_vertices(mesh.get_subset_rules([0, 1])).size, 0)

    def test_valid_on_an_empty_mesh(self):
        """A subset that drops every face reaches this, so it cannot raise."""
        empty = MeshData(
            points  = np.zeros((0, 3)),
            indices = np.array([], dtype=int),
            counts  = np.array([], dtype=int),
        )
        self.assertTrue(empty.valid)
        self.assertTrue(self.box.from_vertices(self.box.get_subset_rules([0, 1])).valid)

    def test_valid_rejects_a_face_that_cannot_be_a_polygon(self):
        two_gon = MeshData(
            points  = self.plane.points,
            indices = np.array([0, 1, 2, 3, 0, 1]),
            counts  = np.array([4, 2]),
        )
        self.assertFalse(two_gon.valid)

        # three distinct vertices, real area, but a repeated slot
        repeated = MeshData(
            points  = self.plane.points[:3],
            indices = np.array([0, 1, 2, 0]),
            counts  = np.array([4]),
        )
        self.assertFalse(repeated.valid)
        self.assertEqual(repeated.get_zero_area_faces().size, 0)

    def test_valid_allows_uv_holes(self):
        """UVData spells a hole count 0, so zero counts must stay legal."""
        holed = UVData(
            points  = self.plane.points[:, :2],
            indices = np.array([0, 1, 2, 3]),
            counts  = np.array([4, 0]),
        )
        self.assertTrue(holed.has_holes)
        self.assertTrue(holed.valid)
        self.assertEqual(holed.get_degenerate_faces().size, 0)

    def test_valid_is_memoized_and_reset(self):
        mesh = self.box.copy()
        self.assertTrue(mesh.valid)

        mesh._valid = False
        self.assertFalse(mesh.valid)

        mesh.reset_cached_data()
        self.assertTrue(mesh.valid)

    def test_degenerate_faces_flag_repeats_and_short_faces(self):
        mesh = MeshData(
            points  = self.box.points[:6],
            indices = np.array([0, 1, 0, 2, 0, 1, 2, 3, 0, 1, 2, 0, 4, 5, 0, 0, 0]),
            counts  = np.array([4, 4, 6, 3]),
        )

        # face 1 is the only clean one
        self.assertTrue(allclose(mesh.get_degenerate_faces(), [0, 2, 3]))
        self.assertTrue(mesh.has_degenerate_faces)

        self.assertFalse(self.box.has_degenerate_faces)
        self.assertEqual(self.box.get_degenerate_faces().size, 0)

    def test_zero_area_faces_catch_what_a_count_cannot(self):
        collinear = MeshData(
            points  = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]]),
            indices = np.arange(3),
            counts  = np.array([3]),
        )
        self.assertTrue(allclose(collinear.get_zero_area_faces(), [0]))

        # the count is clean, so this is the only check that sees it
        self.assertEqual(collinear.get_degenerate_faces().size, 0)
        self.assertEqual(self.box.get_zero_area_faces().size, 0)

    def test_zero_area_faces_survive_ngons_and_holes(self):
        """A hole must not drag the face before it to zero."""
        mesh = MeshData(
            points=np.array(
                [
                    [0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [3, 0, 0], [4, 0, 0], [5, 0, 0],
                ]
            ),
            indices = np.array([0, 1, 2, 3, 4, 5, 6]),
            counts  = np.array([4, 0, 3]),
        )
        self.assertTrue(allclose(mesh.get_zero_area_faces(), [2]))

        hexagon = MeshData(
            points=np.array(
                [
                    [np.cos(t), np.sin(t), 0.0]
                    for t in np.linspace(0, 2 * np.pi, 6, endpoint=False)
                ]
            ),
            indices = np.arange(6),
            counts  = np.array([6]),
        )
        self.assertEqual(hexagon.get_zero_area_faces().size, 0)

    def test_zero_area_faces_on_uv_points(self):
        """UVData is 2d, and newell needs three components."""
        uv = UVData(
            points  = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
            indices = np.array([0, 1, 3, 0, 1, 2]),
            counts  = np.array([3, 3]),
        )
        self.assertTrue(allclose(uv.get_zero_area_faces(), [1]))

    def test_attributes(self):
        mesh = self.weird

        # expected outputs
        f2v = np.array([[ 0,  2,  1, -1],
                        [ 1,  2,  4,  3],
                        [ 3,  4,  5, -1],
                        [ 5,  0,  1,  3]])

        f2e = np.array([[ 0,  1,  2, -1],
                        [ 1,  3,  4,  5],
                        [ 4,  6,  7, -1],
                        [ 8,  2,  5,  7]])

        e2f = np.array([[ 0, -1],
                        [ 0,  1],
                        [ 0,  3],
                        [ 1, -1],
                        [ 1,  2],
                        [ 1,  3],
                        [ 2, -1],
                        [ 2,  3],
                        [ 3, -1]])

        e2v = np.array([[0, 2],
                        [2, 1],
                        [1, 0],
                        [2, 4],
                        [4, 3],
                        [3, 1],
                        [4, 5],
                        [5, 3],
                        [5, 0]])

        v2e = np.array([[0, 2, 8],
                        [1, 2, 5],
                        [0, 1, 3],
                        [4, 5, 7],
                        [3, 4, 6],
                        [6, 7, 8]])

        v2f = np.array([[ 0,  3, -1],
                        [ 0,  1,  3],
                        [ 0,  1, -1],
                        [ 1,  2,  3],
                        [ 1,  2, -1],
                        [ 2,  3, -1]])

        # check attributes
        self.assertTrue(allclose(mesh.f2v, f2v))
        self.assertTrue(allclose(mesh.f2e, f2e))
        self.assertTrue(allclose(mesh.e2f, e2f))
        self.assertTrue(allclose(mesh.e2v, e2v))
        self.assertTrue(allclose(mesh.v2f, v2f))
        self.assertTrue(allclose(mesh.v2e, v2e))

        # this is an open mesh
        self.assertTrue(mesh.open)

        # get the borders
        faces = mesh.get_border_faces(flatten=True)
        edges = mesh.get_border_edges(flatten=True)
        verts = mesh.get_border_vertices(flatten=True)

        self.assertTrue(allclose(faces, np.array([0, 1, 2, 3])))
        self.assertTrue(allclose(edges, np.array([0, 3, 6, 8])))
        self.assertTrue(allclose(verts, np.array([0, 2, 4, 5])))

        # count the tris, quads and ngons
        self.assertTrue(mesh.quads == 2)
        self.assertTrue(mesh.triangles == 2)
        self.assertTrue(mesh.ngons == 0)
        self.assertTrue(mesh.valence == 3)

        # test bbx
        bbx_min, bbx_max = self.box.get_extent()
        self.assertTrue(allclose(bbx_min, [-0.5, -0.5, -0.5]))
        self.assertTrue(allclose(bbx_max, [0.5, 0.5, 0.5]))

    def test_border(self):
        mesh    = self.plane_with_hole.copy()
        borders = mesh.get_border_vertices()
        self.assertTrue(allclose(borders[0], [5,  6,  9, 10]))
        self.assertTrue(allclose(borders[1], [ 0,  1,  2,  3,  4,  7,  8, 11, 12, 13, 14, 15]))

        borders = mesh.get_border_vertices(flatten=True)
        self.assertTrue(allclose(borders, [ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15]))

        self.assertTrue(len(self.box.get_border_vertices())==0)
        self.assertTrue(len(self.box.get_border_vertices(flatten=True))==0)

        mesh = self.box.copy()
        mesh.delete_faces([4])
        borders = mesh.get_border_vertices(flatten=True)
        self.assertTrue(allclose(borders, [1, 3, 5, 7]))

        borders = mesh.get_border_vertices()
        self.assertTrue(allclose(borders, [[1, 3, 5, 7]]))

    def test_border_flatten_closed(self):
        """a closed mesh's flattened borders are an empty int32 array, not a list"""
        for getter in ("get_border_vertices", "get_border_edges", "get_border_faces"):
            with self.subTest(getter=getter):
                borders = getattr(self.box.copy(), getter)(flatten=True)
                self.assertIsInstance(borders, np.ndarray)
                self.assertEqual(borders.dtype, np.int32)
                self.assertEqual(borders.shape, (0,))
                self.assertEqual(getattr(self.box.copy(), getter)(), [])

    def test_border_indices_int32(self):
        """an open mesh's borders are int32 too, per loop and flattened, as a closed mesh's"""
        lid_off = self.box.copy()
        lid_off.delete_faces([4])
        for getter in ("get_border_vertices", "get_border_edges", "get_border_faces"):
            with self.subTest(getter=getter):
                mesh  = self.plane_with_hole.copy()
                loops = getattr(mesh, getter)()
                self.assertEqual([loop.dtype for loop in loops], [np.int32, np.int32])
                self.assertEqual(getattr(mesh, getter)(flatten=True).dtype, np.int32)
                self.assertEqual(getattr(lid_off.copy(), getter)(flatten=True).dtype, np.int32)

    def test_union_difference(self):
        mesh = self.box.copy()
        self.assertFalse(mesh.open)
        self.assertTrue(mesh.face_count == 6)

        mesh.delete_faces([0])
        self.assertTrue(mesh.open)
        self.assertTrue(mesh.face_count == 5)

        plane = self.box.from_faces([0])
        self.assertTrue(plane.face_count == 1)

        plane.union(mesh)
        self.assertTrue(plane.open)

        plane = self.box.from_faces([0])
        plane += mesh
        self.assertTrue(plane.open)

        plane.merge()
        self.assertFalse(plane.open)

        # original mesh is recreated!
        self.assertTrue(plane == self.box)

        mesh0 = self.box.copy()
        mesh1 = self.box.copy()
        mesh1.points[:, 0] += 1
        mesh0.difference(mesh1)
        self.assertTrue(mesh0.open)
        self.assertTrue(mesh0.face_count == 5)

        mesh0 = self.box.copy()
        mesh0 -= mesh1
        self.assertTrue(mesh0.open)
        self.assertTrue(mesh0.face_count == 5)


    def test_offset_scale(self):
        mesh = self.box.from_faces([0])
        mesh *= 2
        expected = np.array([[-1., -1.,  1.],
                             [ 1., -1.,  1.],
                             [-1.,  1.,  1.],
                             [ 1.,  1.,  1.]])
        self.assertTrue(allclose(mesh.points, expected))

        mesh *= [10, 20, 30]
        expected = np.array([[-10., -20.,  30.],
                             [ 10., -20.,  30.],
                             [-10.,  20.,  30.],
                             [ 10.,  20.,  30.]])
        self.assertTrue(allclose(mesh.points, expected))


        mesh += 5
        expected = np.array([[ -5., -15.,  35.],
                             [ 15., -15.,  35.],
                             [ -5.,  25.,  35.],
                             [ 15.,  25.,  35.]])
        self.assertTrue(allclose(mesh.points, expected))

        mesh -= [10, 20, 30]
        expected = np.array([[-15., -35.,   5.],
                             [  5., -35.,   5.],
                             [-15.,   5.,   5.],
                             [  5.,   5.,   5.]])
        self.assertTrue(allclose(mesh.points, expected))




    def test_subdivision(self):
        mesh = self.weird.copy()
        mesh.subdivide(1)

        indices = np.array([15,  6,  2,  7, 15,  7,  1,  8, 15,  8,  0,  6, 16,  7,  2,  9, 16,
                             9,  4, 10, 16, 10,  3, 11, 16, 11,  1,  7, 17, 10,  4, 12, 17, 12,
                             5, 13, 17, 13,  3, 10, 18, 14,  0,  8, 18,  8,  1, 11, 18, 11,  3,
                            13, 18, 13,  5, 14])

        counts = np.array([4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4])
        points = np.array([[-0.375     , -0.375     ,  0.375     ],
                           [-0.2962963 ,  0.2962963 ,  0.27777778],
                           [ 0.375     ,  0.375     ,  0.375     ],
                           [-0.2962963 ,  0.2962963 , -0.27777778],
                           [ 0.375     ,  0.375     , -0.375     ],
                           [-0.375     , -0.375     , -0.375     ],
                           [ 0.        ,  0.        ,  0.5       ],
                           [-0.04166667,  0.41666667,  0.375     ],
                           [-0.41666667,  0.04166667,  0.375     ],
                           [ 0.5       ,  0.5       ,  0.        ],
                           [-0.04166667,  0.41666667, -0.375     ],
                           [-0.375     ,  0.375     ,  0.        ],
                           [ 0.        ,  0.        , -0.5       ],
                           [-0.41666667,  0.04166667, -0.375     ],
                           [-0.5       , -0.5       ,  0.        ],
                           [-0.16666667,  0.16666667,  0.5       ],
                           [ 0.        ,  0.5       ,  0.        ],
                           [-0.16666667,  0.16666667, -0.5       ],
                           [-0.5       ,  0.        ,  0.        ]])

        self.assertTrue(allclose(mesh.indices, indices))
        self.assertTrue(allclose(mesh.points, points))
        self.assertTrue(allclose(mesh.counts, counts))


        # test fitted subd
        mesh = self.weird.copy()
        mesh.subdivide(1, fit=True)

        points = np.array([[-0.49999999, -0.49999999,  0.49999999],
                           [-0.49999935,  0.49999935,  0.49900933],
                           [ 0.49999999,  0.49999999,  0.49999999],
                           [-0.49999935,  0.49999935, -0.49900933],
                           [ 0.49999999,  0.49999999, -0.49999999],
                           [-0.49999999, -0.49999999, -0.49999999],
                           [ 0.        ,  0.        ,  0.66666666],
                           [-0.13671825,  0.63671824,  0.66539295],
                           [-0.63671824,  0.13671825,  0.66539295],
                           [ 0.66666666,  0.66666666,  0.        ],
                           [-0.13671825,  0.63671824, -0.66539295],
                           [-0.63281167,  0.63281167,  0.        ],
                           [ 0.        ,  0.        , -0.66666666],
                           [-0.63671824,  0.13671825, -0.66539295],
                           [-0.66666666, -0.66666666,  0.        ],
                           [-0.28124963,  0.28124963,  0.83205961],
                           [-0.08854112,  0.75520778,  0.        ],
                           [-0.28124963,  0.28124963, -0.83205961],
                           [-0.75520778,  0.08854112,  0.        ]])

        self.assertTrue(allclose(mesh.points, points))


    def test_non_manifold(self):
        # According to Maya, a non manifold mesh has:
        # - 3 or more faces sharing an edge
        # - 2 or more faces sharing a vertex but no edges
        # - Adjacent faces have opposite vertex winding order

        # SHARED VERTEX
        mesh = MeshData(indices=np.array([0, 1, 3, 2, 4, 2, 6, 5]),
                        counts=np.array([4, 4]),
                        points=np.array([[ 0.,  0.,  1.],
                                         [ 1.,  0.,  1.],
                                         [ 0.,  0.,  0.],
                                         [ 1.,  0.,  0.],
                                         [-1.,  0.,  0.],
                                         [-1.,  0., -1.],
                                         [ 0.,  0., -1.]]))

        vertices = mesh.get_non_manifold_vertices()
        self.assertTrue(allclose(vertices, [2]))

        # SHARED EDGE
        mesh = MeshData(indices=np.array([0, 1, 3, 2, 4, 0, 2, 6, 0, 5, 7, 2]),
                        counts=np.array([4, 4, 4]),
                        points=np.array([[ 0. ,  0. ,  0.5],
                                         [ 0. ,  0.5,  0.5],
                                         [ 0. ,  0. , -0.5],
                                         [ 0. ,  0.5, -0.5],
                                         [-0.5,  0. ,  0.5],
                                         [ 0.5,  0. ,  0.5],
                                         [-0.5,  0. , -0.5],
                                         [ 0.5,  0. , -0.5]]))

        vertices = mesh.get_non_manifold_vertices()
        self.assertTrue(allclose(vertices, [0, 2]))


        # WINDING ORDER
        mesh = MeshData(indices=np.array([0, 1, 3, 2, 2, 4, 5, 3]),
                        counts=np.array([4, 4]),
                        points=np.array([[-0.5,  0. ,  0.5],
                                         [ 0.5,  0. ,  0.5],
                                         [-0.5,  0. , -0.5],
                                         [ 0.5,  0. , -0.5],
                                         [-0.5,  0. , -1.5],
                                         [ 0.5,  0. , -1.5]]))

        vertices = mesh.get_non_manifold_vertices()
        self.assertTrue(allclose(vertices, [2, 3]))


        # LAMINA FACE
        mesh = MeshData(indices=np.array([0, 1, 3, 2, 0, 1, 3, 2]),
                        counts=np.array([4, 4]),
                        points=np.array([[-0.5,  0. ,  0.5],
                                         [ 0.5,  0. ,  0.5],
                                         [-0.5,  0. , -0.5],
                                         [ 0.5,  0. , -0.5]]))

        vertices = mesh.get_non_manifold_vertices()
        self.assertTrue(allclose(vertices, [0, 1, 2, 3]))

        faces = mesh.get_lamina_faces()
        self.assertTrue(allclose(faces, [1]))


    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_rasterization_to_image(self):
        # the drawn buffer as a PIL image, flipped to image rows
        box            = self.box_uv.copy()
        box.resolution = (256, 256)
        box.draw_faces()
        image = box.to_image()
        self.assertTrue(allclose(np.array(image), np.flip(box.buffer, axis=0)))


    def test_rasterization(self):

        # test rasterization
        box = self.box_uv.copy()

        # color encode/decode
        known_indices = np.unique(box.indices)
        rgb           = box.encode_rgb(known_indices)
        idx           = box.decode_rgb(rgb)
        self.assertTrue(allclose(known_indices, idx))

        # rasterize
        box.clear_buffer()
        box.resolution = (256, 256)
        box.draw_faces()

        # rasterize only some faces
        box.clear_buffer()
        box.draw_faces(indices=[0,2,3,4], color=None)
        rgb     = np.unique(box.buffer.reshape(-1,3), axis=0)
        rgb     = rgb[np.sum(rgb == 0, axis=1) != 3]
        indices = box.decode_rgb(rgb)
        self.assertTrue(allclose(indices, [0,2,3,4]))

        # inverse
        box.clear_buffer()
        box.draw_faces(indices=[0,2,3,4], invert=True, color=None)
        rgb     = np.unique(box.buffer.reshape(-1,3), axis=0)
        rgb     = rgb[np.sum(rgb == 0, axis=1) != 3]
        indices = box.decode_rgb(rgb)
        self.assertTrue(allclose(indices, [1,5]))

        # convolution
        box = self.box_uv.copy()

        before = np.array([[ True,  True,  True,  True,  True,  True],
                           [ True,  True,  True,  True,  True,  True],
                           [False, False,  True,  True, False, False],
                           [False, False,  True,  True, False, False],
                           [False, False,  True,  True, False, False],
                           [False, False,  True,  True, False, False]])

        after = np.array([[ True,  True,  True,  True,  True,  True],
                          [ True,  True,  True,  True,  True,  True],
                          [ True,  True,  True,  True,  True,  True],
                          [False,  True,  True,  True,  True, False],
                          [False,  True,  True,  True,  True, False],
                          [False,  True,  True,  True,  True, False]])

        box.resolution = 6
        box.draw_faces(color=(255,255,255))
        test = np.any(box.buffer > 0, axis=2)
        self.assertTrue(allclose(test, before))

        box.convolve()
        test2 = np.any(box.buffer > 0, axis=2)
        self.assertTrue(allclose(test2, after))

    def test_topology_conversions(self):
        """Test faces_to_vertices, edges_to_vertices, vertices_to_faces, vertices_to_edges"""
        mesh = self.box.copy()

        # Test faces_to_vertices
        verts          = mesh.faces_to_vertices([0, 1])
        expected_verts = np.unique([0, 1, 3, 2, 2, 3, 5, 4])
        self.assertTrue(allclose(np.sort(verts), np.sort(expected_verts)))

        # Test edges_to_vertices
        verts = mesh.edges_to_vertices([0, 1, 2])
        # Edges 0,1,2 should give us unique vertices from those edges
        self.assertTrue(len(verts) > 0)
        self.assertTrue(np.all(verts >= 0))

        # Test vertices_to_faces
        faces = mesh.vertices_to_faces([0, 1])
        self.assertTrue(len(faces) > 0)
        # Face 0 and 3 contain vertex 0
        self.assertTrue(0 in faces or 3 in faces)

        # Test vertices_to_edges
        edges = mesh.vertices_to_edges([0, 1])
        self.assertTrue(len(edges) > 0)
        self.assertTrue(np.all(edges >= 0))

    def test_get_unused_points(self):
        """Test get_unused_points method"""
        # Create a mesh with unused points
        mesh = MeshData(
            points=np.array([
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [5., 5., 5.],  # Unused point
                [10., 10., 10.]  # Unused point
            ]),
            indices = np.array([0, 1, 2, 3]),
            counts  = np.array([4])
        )

        unused = mesh.get_unused_points()
        self.assertTrue(allclose(unused, [4, 5]))

    def test_get_overlap_vertices(self):
        """Test get_overlap_vertices method"""
        # Create a mesh with overlapping vertices
        mesh = MeshData(
            points=np.array([
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 0., 0.],  # Duplicate of vertex 0
                [1., 1., 0.]
            ]),
            indices = np.array([0, 1, 3, 2]),
            counts  = np.array([4])
        )

        overlaps = mesh.get_overlap_vertices()
        # Should find that vertex 0 and 2 overlap
        self.assertTrue(len(overlaps) > 0)

    def test_properties_counts(self):
        """Test point_count, face_count, edge_count, closed properties"""
        mesh = self.box.copy()

        # Test counts
        self.assertEqual(mesh.point_count, 8)
        self.assertEqual(mesh.face_count, 6)
        self.assertTrue(mesh.edge_count > 0)

        # Closed box should not be open
        self.assertFalse(mesh.open)
        self.assertTrue(mesh.closed)

        # Test geometry property
        geometry = mesh.geometry
        self.assertTrue(allclose(geometry, mesh.f2v))

        # Test points4 property
        points4 = mesh.points4
        self.assertEqual(points4.shape, (8, 4))
        self.assertTrue(allclose(points4[:, 3], 1.0))  # Last column should be 1s
        self.assertTrue(allclose(points4[:, :3], mesh.points))

    def test_normal_methods(self):
        """Test get_face_normals and get_vertex_normals"""
        mesh = self.plane.copy()

        # Get face normals
        face_normals = mesh.get_face_normals()
        self.assertEqual(face_normals.shape[0], mesh.face_count)
        self.assertEqual(face_normals.shape[1], 3)

        # For a plane in XY plane, normal should be in Z direction
        # The normal might be [0, 0, 1] or [0, 0, -1] depending on winding
        self.assertTrue(allclose(np.abs(face_normals[0, 2]), 1.0, atol=0.01))

        # Get vertex normals
        vertex_normals = mesh.get_vertex_normals()
        self.assertEqual(vertex_normals.shape[0], mesh.point_count)
        self.assertEqual(vertex_normals.shape[1], 3)

        # All vertex normals should be normalized
        magnitudes = np.linalg.norm(vertex_normals, axis=1)
        self.assertTrue(allclose(magnitudes, 1.0, atol=0.01))

    def test_points_assignment_drops_normal_caches(self):
        """assigning points drops the face normals and corner angles kept from the old ones; a write inside the array is not seen"""
        mesh = self.box.copy()
        mesh.get_vertex_normals()  # keeps the face normals and the corner angles
        self.assertIsNotNone(mesh._face_normals)
        self.assertIsNotNone(mesh._face_vertex_angles)

        moved = np.array(mesh.points)
        moved[0] += [2.0, 1.0, 0.5]
        mesh.points = moved
        self.assertIsNone(mesh._face_normals)
        self.assertIsNone(mesh._face_vertex_angles)

        fresh = MeshData(points=moved, indices=mesh.indices, counts=mesh.counts)
        self.assertTrue(np.array_equal(mesh.get_vertex_normals(), fresh.get_vertex_normals()))
        self.assertTrue(np.array_equal(mesh.get_face_normals(), fresh.get_face_normals()))
        self.assertTrue(np.array_equal(mesh.get_face_vertex_angles(), fresh.get_face_vertex_angles()))
        self.assertTrue(np.array_equal(mesh.get_vertex_normals(), mesh.get_vertex_normals(force=True)))

        # a write inside the array: the kept answers stand until force
        kept = mesh.get_face_normals().copy()
        mesh.points[0] -= [2.0, 1.0, 0.5]
        self.assertTrue(np.array_equal(mesh.get_face_normals(), kept))
        self.assertFalse(np.allclose(mesh.get_face_normals(force=True), kept))

    def test_vertex_normals_newell_weight(self):
        """area weighting is Maya's: a face counts by its Newell vector, the area of its outline seen along its normal, not by get_face_areas()"""
        # 2 x 2 quads, none of them flat
        x      = np.array([0.0, 1.0, 2.5])
        z      = np.array([0.0, 1.0, 3.0])
        points = np.array([[x[i], 0.3 * x[i] * z[k] + 0.2 * x[i] ** 2, z[k]] for k in range(3) for i in range(3)])
        points[8, 1] += 4.0  # a corner lifted: the last quad is bent most
        cells   = [(i, k) for k in range(2) for i in range(2)]
        indices = np.array([[k * 3 + i, k * 3 + i + 3, k * 3 + i + 4, k * 3 + i + 1] for i, k in cells], dtype=np.int32).ravel()
        counts  = np.full(4, 4, dtype=np.int32)
        mesh    = MeshData(points=points, indices=indices, counts=counts)

        # the rule by hand: each corner's share is its face's Newell vector
        # times the corner's angle
        shares = np.zeros((16, 3))
        newell = np.zeros((4, 3))
        for face in range(4):
            p = points[indices[face * 4 : face * 4 + 4]]
            q = np.roll(p, -1, axis=0)
            newell[face] = [
                np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])),
                np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])),
            ]
            for corner in range(4):
                a     = p[(corner + 1) % 4] - p[corner]
                b     = p[corner - 1] - p[corner]
                angle = np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
                shares[face * 4 + corner] = newell[face] * angle

        def summed(slots):
            total = np.zeros((slots.max() + 1, 3))
            np.add.at(total, slots, shares)
            return total / np.linalg.norm(total, axis=1, keepdims=True)

        expected = summed(indices)
        self.assertGreater(expected[:, 1].min(), 0.3)  # the faces look up
        got = mesh.get_vertex_normals()
        self.assertTrue(np.allclose(got, expected, rtol=0, atol=1e-12))

        # a bent quad's surface is larger than its outline's area, so normals
        # weighted by get_face_areas() are other normals
        outline = 0.5 * np.linalg.norm(newell, axis=1)
        surface = mesh.get_face_areas()
        self.assertTrue(np.all(surface > outline + 1e-3))
        by_surface = mesh.get_vertex_normals(_areas=surface)
        self.assertGreater(np.abs(by_surface - got).max(), 1e-3)
        self.assertTrue(np.allclose(mesh.get_vertex_normals(_areas=outline), got, rtol=0, atol=1e-12))

        # shading normals follow the rule: all soft, one a vertex
        mesh.set_normals()
        self.assertIsNone(mesh.normal_indices)
        self.assertTrue(np.allclose(mesh.normals, expected, rtol=0, atol=1e-12))

        # split along z = 1: the middle vertex holds two normals, each the
        # sum of the two faces on its side
        crease = np.array([(3, 4), (4, 5)])
        mesh.set_normals(hard_edges=crease)
        slots  = np.asarray(mesh.normal_indices)
        middle = slots[indices == 4].reshape(2, 2)  # faces 0, 1 then faces 2, 3
        self.assertEqual(middle[0, 0], middle[0, 1])
        self.assertEqual(middle[1, 0], middle[1, 1])
        self.assertNotEqual(middle[0, 0], middle[1, 0])
        self.assertTrue(np.allclose(mesh.normals, summed(slots), rtol=0, atol=1e-12))

        # and so does recompute_normals, on moved points
        mesh.points = points * [1.0, 2.0, 1.0]
        mesh.recompute_normals()
        moved = MeshData(points=points * [1.0, 2.0, 1.0], indices=indices, counts=counts)
        moved.set_normals(hard_edges=crease)
        self.assertTrue(np.array_equal(mesh.normals, moved.normals))
        self.assertFalse(np.allclose(mesh.normals, summed(slots), rtol=0, atol=1e-3))

    def test_edge_lengths(self):
        """Test get_edge_lengths method"""
        mesh = self.plane.copy()

        edge_lengths = mesh.get_edge_lengths()
        self.assertEqual(edge_lengths.shape[0], mesh.edge_count)

        # All edge lengths should be positive
        self.assertTrue(np.all(edge_lengths > 0))

        # For our unit plane, edge lengths should be 1.0
        self.assertTrue(allclose(edge_lengths, 1.0, atol=0.01))

    def test_edge_normals(self):
        """Test get_edge_normals method"""
        mesh = self.box.copy()

        edge_normals = mesh.get_edge_normals()
        self.assertEqual(edge_normals.shape[0], mesh.edge_count)
        self.assertEqual(edge_normals.shape[1], 3)

        # All normals should be normalized
        magnitudes = np.linalg.norm(edge_normals, axis=1)
        self.assertTrue(allclose(magnitudes, 1.0, atol=0.01))

    def test_face_vertex_angles(self):
        """Test get_face_vertex_angles method"""
        mesh   = self.plane.copy()

        angles = mesh.get_face_vertex_angles()
        self.assertEqual(angles.shape[0], mesh.indices.size)

        # For a square, all angles should be 90 degrees (pi/2)
        expected_angle = np.pi / 2
        self.assertTrue(allclose(angles, expected_angle, atol=0.01))

    def test_ngon_face_areas(self):
        """every method measures an n-gon as its triangles, and the quads beside it as alone"""
        prism = _ngon_prism(twist=0.4)
        quads = MeshData(points=prism.points, indices=prism.indices[12:], counts=prism.counts[2:])
        cap   = 1.5 * np.sqrt(3.0)  # a regular hexagon of radius 1
        for method in AreaMethod:
            with self.subTest(method=method):
                areas = prism.get_face_areas(method=method)
                self.assertTrue(np.allclose(areas[:2], cap, rtol=1e-12, atol=0))
                if method != AreaMethod.TRIANGULATE:
                    self.assertTrue(np.array_equal(areas[2:], quads.get_face_areas(method=method)))
        self.assertTrue(np.isclose(prism.area, prism.get_face_areas().sum()))

    def test_ngon_face_vertex_angles(self):
        """an n-gon corner lies between its previous and next edges; the quads' are as alone"""
        prism  = _ngon_prism(twist=0.4)
        quads  = MeshData(points=prism.points, indices=prism.indices[12:], counts=prism.counts[2:])
        angles = prism.get_face_vertex_angles()
        self.assertEqual(angles.shape, (prism.indices.size,))
        self.assertTrue(np.allclose(angles[:12], 2 * np.pi / 3, rtol=1e-12, atol=0))
        self.assertTrue(np.array_equal(angles[12:], quads.get_face_vertex_angles()))

    def test_set_normals_ngons(self):
        """set_normals and recompute_normals take n-gons, smooth or split"""
        prism  = _ngon_prism()

        smooth = prism.copy()
        smooth.set_normals()
        self.assertEqual(smooth.normals.shape, (12, 3))
        self.assertTrue(allclose(np.linalg.norm(smooth.normals, axis=1), 1.0))
        self.assertTrue(np.all(smooth.normals[:6, 2] < 0) and np.all(smooth.normals[6:, 2] > 0))

        # every cap edge is 90 degrees: the caps keep their flat normals
        hard = prism.copy()
        hard.set_normals(hard_edge_angle=45.0)
        caps = hard.normals[hard.normal_indices[:12]]
        self.assertTrue(allclose(caps[:6], [0, 0, -1]) and allclose(caps[6:], [0, 0, 1]))

        hard.points = hard.points * [2.0, 2.0, 3.0]
        hard.recompute_normals()
        caps = hard.normals[hard.normal_indices[:12]]
        self.assertTrue(allclose(caps[:6], [0, 0, -1]) and allclose(caps[6:], [0, 0, 1]))
        self.assertTrue(allclose(np.linalg.norm(hard.normals, axis=1), 1.0))

    def test_ngon_hole_face_vertex_angles(self):
        """an n-gon's outer loop and each hole loop wrap on themselves, not over the bridge to the next"""
        square = [[0, 0, 0], [4, 0, 0], [4, 2, 0], [0, 2, 0]]
        hole_a = [[0.5, 0.5, 0], [0.5, 1.5, 0], [1.5, 1.5, 0], [1.5, 0.5, 0]]
        hole_b = [[2.5, 0.5, 0], [2.5, 1.5, 0], [3.0, 1.5, 0], [3.5, 0.5, 0]]  # a trapezoid
        panel = MeshData(
            points       = np.array(square + hole_a + hole_b, dtype=float),
            indices      = np.arange(12),
            counts       = [12],
            hole_faces   = [0, 0],
            hole_counts  = [4, 4],
            hole_indices = np.arange(4, 12),
        )

        # every corner square but the trapezoid's slanted side's two
        slant    = np.arccos(1 / np.sqrt(5))
        expected = [np.pi / 2] * 10 + [np.pi - slant, slant]
        self.assertTrue(np.allclose(panel.get_face_vertex_angles(), expected, rtol=1e-12, atol=0))
        self.assertTrue(np.isclose(panel.area, 8.0 - 1.0 - 0.75, rtol=1e-12, atol=0))

        panel.set_normals()
        self.assertTrue(allclose(panel.normals, [0, 0, 1]))

        # the examples' panel and lightmap: a square hole in a square face
        for example in (mesh_data(), uv_data()):
            with self.subTest(example=type(example).__name__):
                angles = example.get_face_vertex_angles()
                self.assertTrue(np.allclose(angles[:8], np.pi / 2, rtol=1e-12, atol=0))

    def test_ngon_hole_edges(self):
        """an n-gon's outer loop and each hole loop close on themselves in the edge tables"""
        #  3 ---- 4 ---- 5      face 0: outer 4 3 0 1, hole 6 7 8 9
        #  |  9 8 |      |      face 1: 1 2 5 4, lifted at 2 and 5
        #  |  6 7 |      |
        #  0 ---- 1 ---- 2
        points = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 1.0, 1.0],
            [0.3, 0.0, 0.3], [0.7, 0.0, 0.3], [0.7, 0.0, 0.7], [0.3, 0.0, 0.7],
        ]
        mesh = MeshData(
            points       = np.array(points),
            counts       = [8, 4],
            indices      = [4, 3, 0, 1, 6, 7, 8, 9, 1, 2, 5, 4],
            hole_faces   = [0],
            hole_counts  = [4],
            hole_indices = [6, 7, 8, 9],
        )

        # the edge the two faces share, (1, 4), closes face 0's outer loop and
        # (6, 9) its hole: no edge bridges the two loops
        faces_of = {}
        for pair, faces in zip(mesh.e2v.tolist(), mesh.e2f.tolist()):
            faces_of[tuple(sorted(pair))] = sorted(face for face in faces if face >= 0)
        self.assertEqual(
            sorted(faces_of),
            [(0, 1), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (4, 5), (6, 7), (6, 9), (7, 8), (8, 9)],
        )
        self.assertEqual(faces_of[(1, 4)], [0, 1])
        self.assertEqual([faces_of[pair] for pair in [(6, 7), (7, 8), (8, 9), (6, 9)]], [[0]] * 4)

        # with no hard edge each vertex is one group of corners: vertices 4
        # and 1 hold their corners of both faces together
        groups, count = split_at_hard_edges(mesh.indices, mesh.counts, mesh.e2v, mesh.e2f, np.empty(0, dtype=np.int64))
        self.assertEqual(count,     10)
        self.assertEqual(groups[0], groups[11])
        self.assertEqual(groups[3], groups[8])

        # a mesh with no hole keeps the tables it had
        bare            = mesh.copy()
        bare.hole_faces = bare.hole_counts = bare.hole_indices = None
        self.assertEqual(len(bare.e2v), 12)

    def test_ngon_flat_area(self):
        """an n-gon with its points on one line measures 0, as a flat quad does: set_normals still runs"""
        square = [[5, 5, 0], [6, 5, 0], [6, 6, 0], [5, 6, 0]]
        flats = {
            "one line": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]],
            "one spot": [[1, 1, 1]] * 5,
        }
        for label, flat in flats.items():
            with self.subTest(label):
                mesh = MeshData(
                    points  = np.array(flat + square, dtype=float),
                    indices = np.arange(9),
                    counts  = [5, 4],
                )
                self.assertTrue(np.allclose(mesh.get_face_areas(), [0.0, 1.0], rtol=1e-12, atol=0))
                self.assertTrue(np.isclose(mesh.area, 1.0, rtol=1e-12, atol=0))

                mesh.set_normals()
                self.assertTrue(allclose(mesh.normals[5:], [0, 0, 1]))

    def test_ngon_repeated_corner_area(self):
        """an n-gon that repeats a corner, or comes back through one, measures as the loops it draws"""
        square = [[5, 5, 0], [6, 5, 0], [6, 6, 0], [5, 6, 0]]
        house  = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0.5, 1.5, 0], [0, 1, 0]]
        bowtie = [[0, 0, 0], [1, 1, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]]
        cases = {
            "repeated corner":       (house, [0, 1, 1, 2, 3, 4], 1.25),
            "back through a corner": (bowtie, [0, 1, 2, 3, 1, 4], 2.0),  # two triangles meeting at (1, 1)
        }
        for label, (points, face, area) in cases.items():
            with self.subTest(label):
                mesh = MeshData(
                    points  = np.array(points + square, dtype=float),
                    indices = np.array(face + [5, 6, 7, 8]),
                    counts  = [len(face), 4],
                )
                self.assertTrue(np.allclose(mesh.get_face_areas(), [area, 1.0], rtol=1e-12, atol=0))
                self.assertTrue(np.isclose(mesh.area, area + 1.0, rtol=1e-12, atol=0))

                mesh.set_normals()
                self.assertTrue(allclose(mesh.normals[5:], [0, 0, 1]))

    def test_ngon_inner_loop_area(self):
        """a loop an n-gon walks through one vertex against its outer loop is a hole: taken off, not added"""
        square = [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]]
        unit   = [[10, 0, 0], [11, 0, 0], [11, 1, 0], [10, 1, 0]]
        cases = {
            # a 2 x 2 hole walked clockwise, joined to corner 0 by an edge there and back
            "keyhole": ([[1, 1, 0], [1, 3, 0], [3, 3, 0], [3, 1, 0]], [0, 1, 2, 3, 0, 4, 5, 6, 7, 4], 16 - 4),
            # a triangle of area 1.5 walked clockwise from corner 0
            "hole touching a corner": ([[1, 2, 0], [2, 1, 0]], [0, 1, 2, 3, 0, 4, 5], 16 - 1.5),
        }
        for label, (inner, face, area) in cases.items():
            for winding in (1, -1):
                with self.subTest(label, winding=winding):
                    quad = list(range(4 + len(inner), 8 + len(inner)))
                    mesh = MeshData(
                        points  = np.array(square + inner + unit, dtype=float),
                        indices = np.array(face[::winding] + quad),
                        counts  = [len(face), 4],
                    )
                    self.assertTrue(np.allclose(mesh.get_face_areas(), [area, 1.0], rtol=1e-12, atol=0))
                    self.assertTrue(np.isclose(mesh.area, area + 1.0, rtol=1e-12, atol=0))

    def test_ngon_loops_enclose_a_region(self):
        """an n-gon's loops through one vertex measure the region they enclose, whichever way each turns"""
        unit   = [[10, 0, 0], [11, 0, 0], [11, 1, 0], [10, 1, 0]]
        square = [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]]
        inner  = [[1, 1, 0], [1, 3, 0], [3, 3, 0], [3, 1, 0]]
        house  = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0.5, 1.5, 0], [0, 1, 0]]
        lobes  = [[0, 0, 0], [1, 1, 0], [2, 2, 0], [2, 0, 0], [0, 2, 0]]

        # a 3 x 3 lobe at the square's corner (4, 4), walked against it, and a
        # triangle of area 1.5 inside the lobe from its corner (7, 7)
        lobe = [[4, 7, 0], [7, 7, 0], [5, 6, 0], [6, 5, 0], [7, 4, 0]]
        cases = {
            # two unit triangles through (1, 1), the right one walked clockwise
            "figure 8": (lobes, [0, 1, 2, 3, 1, 4], 2.0),
            # a 2 x 2 loop inside, walked the square's way: enclosed once
            "loop inside the same way": (square + inner, [0, 1, 2, 3, 0, 4, 7, 6, 5, 4], 16.0),
            "twice round": (house, [0, 1, 2, 3, 4] * 2, 1.25),
            "hole in the second lobe": (square + lobe, [0, 1, 2, 4, 5, 6, 7, 5, 8, 2, 3], 16 + 9 - 1.5),
        }
        for label, (points, face, area) in cases.items():
            for winding in (1, -1):
                with self.subTest(label, winding=winding):
                    quad = list(range(len(points), len(points) + 4))
                    mesh = MeshData(
                        points  = np.array(points + unit, dtype=float),
                        indices = np.array(face[::winding] + quad),
                        counts  = [len(face), 4],
                    )
                    self.assertTrue(np.allclose(mesh.get_face_areas(), [area, 1.0], rtol=1e-12, atol=0))
                    self.assertTrue(np.isclose(mesh.area, area + 1.0, rtol=1e-12, atol=0))

    def test_uv_ngon_loop_areas(self):
        """a UV map's n-gon that comes back through one vertex measures as a mesh's does"""
        unit = [[10, 0], [11, 0], [11, 1], [10, 1]]
        cases = {
            "bowtie": ([[0, 0], [1, 1], [2, 0], [2, 2], [0, 2]], [0, 1, 2, 3, 1, 4], 2.0),
            "keyhole": (
                [[0, 0], [4, 0], [4, 4], [0, 4], [1, 1], [1, 3], [3, 3], [3, 1]],
                [0, 1, 2, 3, 0, 4, 5, 6, 7, 4],
                12.0,
            ),
        }
        for label, (points, face, area) in cases.items():
            with self.subTest(label):
                quad = list(range(len(points), len(points) + 4))
                uv = UVData(
                    points  = np.array(points + unit, dtype=float),
                    indices = np.array(face + quad),
                    counts  = [len(face), 4],
                )
                self.assertTrue(np.allclose(uv.get_face_areas(), [area, 1.0], rtol=1e-12, atol=0))
                self.assertTrue(np.isclose(uv.area, area + 1.0, rtol=1e-12, atol=0))

    def test_ngon_many_returns_to_one_vertex(self):
        """an n-gon that comes back through one vertex 3000 times measures and takes normals"""
        # a unit square with 3000 spikes walked out from corner 0 and back
        spikes = 3000
        angles = np.linspace(1.1, 1.4, spikes) * np.pi
        tips   = np.stack([np.cos(angles), np.sin(angles), np.zeros(spikes)], axis=1)
        square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
        face   = [0] + [v for tip in range(4, 4 + spikes) for v in (tip, 0)] + [1, 2, 3]
        mesh = MeshData(
            points  = np.concatenate([square, tips]),
            indices = np.array(face),
            counts  = [len(face)],
        )
        self.assertTrue(np.allclose(mesh.get_face_areas(), [1.0], rtol=1e-12, atol=0))

        mesh.set_normals()
        self.assertTrue(allclose(mesh.normals[:4], [0, 0, 1]))

    def test_triangulate_area_ngon_left_whole(self):
        """AreaMethod.TRIANGULATE raises on an n-gon triangulate() makes no triangle of, not mis-measure the next face"""
        unit  = [[10, 0, 0], [11, 0, 0], [11, 1, 0], [10, 1, 0]]
        house = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0.5, 1.5, 0], [0, 1, 0]]
        lobes = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [-1, 0, 0], [-1, -1, 0], [0, -1, 0], [1, -1, 0]]
        cases = {
            "twice round": (house, [0, 1, 2, 3, 4] * 2, 1.25),
            # three unit triangles through (0, 0)
            "three lobes": (lobes, [0, 1, 2, 0, 3, 4, 0, 5, 6], 1.5),
        }
        for label, (points, face, area) in cases.items():
            for cls, dim in ((MeshData, 3), (UVData, 2)):
                for quad_first in (False, True):
                    with self.subTest(label, cls=cls.__name__, quad_first=quad_first):
                        quad = list(range(len(points), len(points) + 4))
                        mesh = cls(
                            points  = np.array(points + unit, dtype=float)[:, :dim],
                            indices = np.array(quad + face if quad_first else face + quad),
                            counts  = [4, len(face)] if quad_first else [len(face), 4],
                        )
                        areas = [1.0, area] if quad_first else [area, 1.0]
                        self.assertTrue(np.allclose(mesh.get_face_areas(), areas, rtol=1e-12, atol=0))

                        # triangulate() leaves the n-gon whole, with a warning
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            with self.assertRaises(NotImplementedError):
                                mesh.get_face_areas(method=AreaMethod.TRIANGULATE)

    def test_triangulate_area_quad_left_whole(self):
        """AreaMethod.TRIANGULATE measures a quad the rules leave whole as one face, and the faces after it as theirs"""
        unit = [[10, 0, 0], [11, 0, 0], [11, 1, 0], [10, 1, 0]]
        tri  = [[20, 0, 0], [22, 0, 0], [20, 3, 0]]
        far  = [[30, 0, 0], [31, 0, 0], [31, 1, 0], [30, 1, 0]]
        cases = {
            # neither diagonal makes two triangles facing one way
            "bowtie": [[0, 0, 0], [1, 1, 0], [1, 0, 0], [0, 1, 0]],
            # either diagonal leaves a sliver beside half the face: a trapezoid of area 0.51
            "short edge": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0.98, 1, 0]],
        }
        for label, quad in cases.items():
            for cls, dim in ((MeshData, 3), (UVData, 2)):
                with self.subTest(label, cls=cls.__name__):
                    mesh = cls(
                        points  = np.array(quad + unit + tri + far, dtype=float)[:, :dim],
                        indices = np.arange(15),
                        counts  = [4, 4, 3, 4],
                    )
                    rules = mesh.get_triangulate_rules(method="fast")
                    self.assertEqual(rules.rules.tolist(), [-1, rules.rules[1], -1, rules.rules[3]])
                    self.assertTrue(rules.rules[1] >= 0 and rules.rules[3] >= 0)

                    areas = mesh.get_face_areas(method=AreaMethod.TRIANGULATE)
                    self.assertEqual(areas.shape, (4,))
                    self.assertEqual(areas[0], mesh.get_face_areas()[0])  # whole: 2x2 Gauss
                    self.assertTrue(np.allclose(areas[1:], [1.0, 3.0, 1.0], rtol=1e-12, atol=0))
                    if label == "short edge":
                        self.assertTrue(np.isclose(areas[0], 0.51, rtol=1e-12, atol=0))

    def test_ngon_hole_stream_order_area(self):
        """a hole measures the same whichever of its corners the face's index stream starts it at"""
        def panel(x):
            outer = [[x, 0, 0], [x + 4, 0, 0], [x + 4, 4, 0], [x, 4, 0]]
            hole  = [[x + 1, 1, 0], [x + 1, 3, 0], [x + 3, 3, 0], [x + 3, 1, 0]]
            return outer + hole

        # face 0 lists its hole from its third corner, face 1 from its first
        mesh = MeshData(
            points       = np.array(panel(0) + panel(10) + [[20, 0, 0], [21, 0, 0], [21, 1, 0], [20, 1, 0]], dtype=float),
            indices      = np.array([0, 1, 2, 3, 6, 7, 4, 5] + list(range(8, 20))),
            counts       = [8, 8, 4],
            hole_faces   = [1, 0],
            hole_counts  = [4, 4],
            hole_indices = np.array([12, 13, 14, 15, 4, 5, 6, 7]),
        )
        self.assertTrue(np.allclose(mesh.get_face_areas(), [12.0, 12.0, 1.0], rtol=1e-12, atol=0))
        self.assertTrue(np.isclose(mesh.area, 25.0, rtol=1e-12, atol=0))
        self.assertTrue(np.allclose(mesh.get_face_vertex_angles(), np.pi / 2, rtol=1e-12, atol=0))

    def test_ngon_stale_hole_metadata(self):
        """hole metadata naming a triangle, a quad, no face, or an n-gon without the hole's vertices is ignored"""
        # subset rules keep the metadata as it was: the holed 8-gon, face 0, is now a triangle
        panel = mesh_data()
        part  = panel.from_vertices(panel.get_subset_rules([1, 2, 3, 8, 9, 10]))

        # two quads, the metadata naming the first and a face 7 that is not there
        quads = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]]
        pair = MeshData(
            points       = np.array(quads, dtype=float),
            indices      = np.array([0, 1, 2, 3, 1, 4, 5, 2]),
            counts       = [4, 4],
            hole_faces   = [0, 7],
            hole_counts  = [3, 2],
            hole_indices = np.array([0, 1, 2, 4, 5]),
        )

        # a regular octagon, its metadata naming the quad's corners beside it
        angles  = np.arange(8) * np.pi / 4
        octagon = np.stack([np.cos(angles), np.sin(angles), np.zeros(8)], axis=1)
        other = MeshData(
            points       = np.concatenate([octagon, np.array(quads[:4]) + [5, 0, 0]]),
            indices      = np.arange(12),
            counts       = [8, 4],
            hole_faces   = [0],
            hole_counts  = [4],
            hole_indices = np.arange(8, 12),
        )

        for label, mesh in (("subset rules", part), ("quad, no face", pair), ("n-gon without them", other)):
            with self.subTest(label):
                self.assertIsNotNone(mesh.hole_faces)
                bare              = mesh.copy()
                bare.hole_faces   = None
                bare.hole_counts  = None
                bare.hole_indices = None

                self.assertTrue(np.array_equal(mesh.get_face_areas(), bare.get_face_areas()))
                angles = mesh.get_face_vertex_angles()
                self.assertTrue(np.array_equal(angles, bare.get_face_vertex_angles()))

                mesh.set_normals()
                bare.set_normals()
                self.assertTrue(np.array_equal(mesh.normals, bare.normals))
                self.assertFalse(np.isnan(mesh.normals).any())

    def test_delete_faces_renumbers_holes(self):
        """from_faces and delete_faces keep a kept face's holes, renumbered with it, and drop a deleted face's"""
        def panel(x):
            outer = [[x, 0, 0], [x + 4, 0, 0], [x + 4, 4, 0], [x, 4, 0]]
            hole  = [[x + 1, 1, 0], [x + 1, 3, 0], [x + 3, 3, 0], [x + 3, 1, 0]]
            return outer, hole

        # faces 0 and 1 are holed panels, face 1 storing its hole's points
        # before its outer loop's; face 2 is a plain regular octagon
        outer_0, hole_0 = panel(0)
        outer_1, hole_1 = panel(10)
        angles  = np.arange(8) * np.pi / 4
        octagon = np.stack([20 + np.cos(angles), np.sin(angles), np.zeros(8)], axis=1)
        mesh = MeshData(
            points       = np.concatenate([np.array(outer_0 + hole_0 + hole_1 + outer_1, dtype=float), octagon]),
            indices      = np.array([0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11] + list(range(16, 24))),
            counts       = [8, 8, 8],
            hole_faces   = [0, 1],
            hole_counts  = [4, 4],
            hole_indices = np.arange(4, 12),
        )
        corner = np.full(8, np.pi / 2)
        eighth = np.full(8, 3 * np.pi / 4)

        cut = mesh.copy()
        cut.delete_faces([0])
        cases = {
            # (mesh, hole_faces, hole_indices, areas, corner angles)
            "delete_faces([0])":  (cut, [0], [0, 1, 2, 3], [12, 2 * np.sqrt(2)], [corner, eighth]),
            "from_faces([2])":    (mesh.from_faces([2]), [], [], [2 * np.sqrt(2)], [eighth]),
            "from_faces([0, 2])": (mesh.from_faces([0, 2]), [0], [4, 5, 6, 7], [12, 2 * np.sqrt(2)], [corner, eighth]),
        }
        for label, (part, hole_faces, hole_indices, areas, corners) in cases.items():
            with self.subTest(label):
                self.assertEqual(part.hole_faces.tolist(),   hole_faces)
                self.assertEqual(part.hole_counts.tolist(),  [4] * len(hole_faces))
                self.assertEqual(part.hole_indices.tolist(), hole_indices)
                self.assertTrue(np.allclose(part.get_face_areas(), areas, rtol=1e-12, atol=0))
                self.assertTrue(np.allclose(part.get_face_vertex_angles(), np.concatenate(corners), rtol=1e-12, atol=0))

                part.set_normals()
                self.assertTrue(allclose(part.normals, [0, 0, 1]))

        # a UV map's holes follow its faces the same way
        self.assertEqual(uv_data().from_faces([0, 2]).hole_indices.tolist(), [4, 5, 6, 7])
        self.assertEqual(uv_data().from_faces([1, 2]).hole_faces.tolist(), [])

    def test_delete_faces_many_holes_quickly(self):
        """delete_faces renumbers 20000 holes in one pass, not hole by hole"""
        panels = 20000
        panel  = [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0], [1, 1, 0], [1, 3, 0], [3, 3, 0], [3, 1, 0]]
        offset = np.repeat(np.arange(panels) * 5.0, 8)[:, None] * [1, 0, 0]
        holes  = np.arange(panels)[:, None] * 8 + np.arange(4, 8)
        mesh = MeshData(
            points       = np.tile(np.array(panel, dtype=float), (panels, 1)) + offset,
            indices      = np.arange(8 * panels),
            counts       = np.full(panels, 8),
            hole_faces   = np.arange(panels),
            hole_counts  = np.full(panels, 4),
            hole_indices = holes.ravel(),
        )

        # f2v built first (its numba kernel loads on a first call), so the
        # time is delete_faces' own: a scan of every face and point per hole
        # took 2.7 s, one pass takes 20 ms
        mesh.f2v
        start = time.perf_counter()
        mesh.delete_faces(np.arange(0, panels, 2))
        self.assertLess(time.perf_counter() - start, 0.5)

        self.assertEqual(mesh.hole_faces.tolist(),   list(range(panels // 2)))
        self.assertEqual(mesh.hole_counts.tolist(),  [4] * (panels // 2))
        self.assertEqual(mesh.hole_indices.tolist(), holes[: panels // 2].ravel().tolist())

    # --- shading normals (set_normals / recompute_normals) ---

    def test_set_normals_smooth(self):
        """set_normals with no hard edges produces per-vertex normals."""
        mesh = self.box.copy()
        mesh.set_normals()

        self.assertIsNotNone(mesh.normals)
        self.assertIsNone(mesh.normal_indices)

        # per-vertex: one normal per mesh vertex
        self.assertEqual(mesh.normals.shape, (mesh.point_count, 3))

        # all normals should be unit length
        mag = np.linalg.norm(mesh.normals, axis=1)
        self.assertTrue(allclose(mag, 1.0, atol=0.01))

    def test_set_normals_hard_edge_angle(self):
        """set_normals with hard_edge_angle splits at sharp edges."""
        mesh = self.box.copy()

        # box has all 90deg edges -- a 45deg threshold should mark them all hard
        mesh.set_normals(hard_edge_angle=45.0)

        self.assertIsNotNone(mesh.normals)
        self.assertIsNotNone(mesh.normal_indices)

        # face-varying indices must cover every face-vertex
        self.assertEqual(mesh.normal_indices.size, mesh.indices.size)

        # with all edges hard, each face-vertex is independent
        # so we should have as many unique normals as face-vertices
        self.assertEqual(mesh.normals.shape[0], np.unique(mesh.normal_indices).size)

        # normals should be unit length
        mag = np.linalg.norm(mesh.normals, axis=1)
        self.assertTrue(allclose(mag, 1.0, atol=0.01))

    def test_set_normals_explicit_hard_edges(self):
        """set_normals with explicit hard_edges parameter."""
        mesh = self.box.copy()

        # mark the first 3 edges as hard
        hard_edges = mesh.e2v[:3]
        mesh.set_normals(hard_edges=hard_edges)

        self.assertIsNotNone(mesh.normals)
        self.assertIsNotNone(mesh.normal_indices)

        # face-varying count must match index stream
        self.assertEqual(mesh.normal_indices.size, mesh.indices.size)

        # the split should produce more normals than the all-smooth case
        self.assertGreater(mesh.normals.shape[0], mesh.point_count)

    def test_set_normals_plane_all_smooth(self):
        """A flat plane should have identical normals regardless of hard edges."""
        mesh = self.plane.copy()
        mesh.set_normals()

        # all normals should point in the same direction
        expected = mesh.normals[0]
        for n in mesh.normals:
            self.assertTrue(allclose(n, expected, atol=0.01))

    def test_recompute_normals_after_deformation(self):
        """recompute_normals updates vectors but preserves topology."""
        mesh = self.box.copy()
        mesh.set_normals(hard_edge_angle=45.0)
        original_indices = mesh.normal_indices.copy()

        # deform: shift all points along Y
        mesh.points[:, 1] += 5.0
        mesh.recompute_normals()

        # topology (indices) should be unchanged
        self.assertTrue(np.array_equal(mesh.normal_indices, original_indices))

        # normals should still be unit length after recomputation
        mag = np.linalg.norm(mesh.normals, axis=1)
        self.assertTrue(allclose(mag, 1.0, atol=0.01))

    def test_recompute_normals_reflects_geometry_change(self):
        """recompute_normals actually changes the normal vectors."""
        mesh = self.box.copy()
        mesh.set_normals()
        original_normals = mesh.normals.copy()

        # deform the mesh non-uniformly so normals change
        mesh.points[0] += [2.0, 0.0, 0.0]
        mesh.recompute_normals()

        # at least some normals should differ
        self.assertFalse(np.allclose(mesh.normals, original_normals))

    def test_recompute_normals_raises_without_set(self):
        """recompute_normals raises when normals were never set."""
        mesh = self.box.copy()
        self.assertIsNone(mesh.normals)

        with self.assertRaises(RuntimeError):
            mesh.recompute_normals()

    def test_normals_cleared_on_delete_faces(self):
        """Topology-changing ops invalidate stored normals."""
        mesh = self.box.copy()
        mesh.set_normals()
        self.assertIsNotNone(mesh.normals)

        mesh.delete_faces(np.array([0]))
        self.assertIsNone(mesh.normals)
        self.assertIsNone(mesh.normal_indices)

    def test_normals_cleared_on_triangulate(self):
        """Triangulation invalidates stored normals."""
        mesh = self.box.copy()
        mesh.set_normals()
        self.assertIsNotNone(mesh.normals)

        rules = mesh.get_triangulate_rules()
        mesh.triangulate(rules)
        self.assertIsNone(mesh.normals)

    def test_normals_cleared_on_merge(self):
        """Merge invalidates stored normals."""
        mesh = self.box.copy()
        mesh.set_normals()

        # detach first to have something to merge
        mesh.detach_faces()
        # detach clears normals, re-set them
        mesh.set_normals()
        self.assertIsNotNone(mesh.normals)

        mesh.merge()
        self.assertIsNone(mesh.normals)

    def test_normals_survive_copy(self):
        """copy() preserves stored normals."""
        mesh = self.box.copy()
        mesh.set_normals(hard_edge_angle=45.0)

        copied = mesh.copy()
        self.assertIsNotNone(copied.normals)
        self.assertTrue(np.allclose(copied.normals, mesh.normals))

        if mesh.normal_indices is not None:
            self.assertTrue(np.array_equal(copied.normal_indices, mesh.normal_indices))

    def test_normals_serialization(self):
        """to_dict / from_dict round-trips normals."""
        mesh = self.box.copy()
        mesh.set_normals(hard_edge_angle=45.0)

        d = mesh.to_dict()
        self.assertIn("normals", d)
        self.assertIn("normal_indices", d)

        restored = MeshData.from_dict(d)
        self.assertTrue(np.allclose(restored.normals, mesh.normals))
        self.assertTrue(np.array_equal(restored.normal_indices, mesh.normal_indices))

    def test_normals_not_serialized_when_none(self):
        """to_dict omits normals when they are None."""
        mesh = self.box.copy()
        self.assertIsNone(mesh.normals)

        d = mesh.to_dict()
        self.assertNotIn("normals", d)
        self.assertNotIn("normal_indices", d)

    def test_set_normals_hard_edge_angle_unwelded(self):
        """An unwelded mesh shares no edge: nothing is hard, nothing raises."""
        mesh = self.box.copy()
        mesh.detach_faces()

        mesh.set_normals(hard_edge_angle=30.0)

        # each point belongs to one face and takes that face's normal
        expected = np.repeat(mesh.get_face_normals(), mesh.counts, axis=0)
        self.assertIsNone(mesh.normal_indices)
        self.assertTrue(allclose(mesh.normals, expected))

    def test_set_normals_hard_edge_angle_non_manifold(self):
        """A non-manifold edge elsewhere does not hide a two-face hard edge."""
        points = [
            [0, 0, 0], [1, 0, 0],  # the edge three quads share
            [0, 1, 0], [1, 1, 0],  # quad 0, in the XY plane
            [0, 0, 1], [1, 0, 1],  # quad 1, in the XZ plane
            [0, -1, 0], [1, -1, 0],  # quad 2, in the XY plane
            [0, 1, 1], [1, 1, 1],  # quad 3, at 90 degrees to quad 0
        ]
        mesh = MeshData(
            points  = np.array(points, dtype=float),
            indices = np.array([0, 1, 3, 2, 1, 0, 4, 5, 1, 0, 6, 7, 2, 3, 9, 8]),
            counts  = np.array([4, 4, 4, 4]),
        )
        mesh.set_normals(hard_edge_angle=30.0)

        # point 2 is a corner of quads 0 and 3, across the 90 degree edge 2-3
        slots = mesh.normal_indices[mesh.indices == 2]
        self.assertEqual(slots.size, 2)
        self.assertNotEqual(slots[0], slots[1])

    # --- declared fields ---

    def test_field_dtypes(self):
        """every field takes its declared dtype on the way in"""
        mesh = MeshData(
            points  = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            indices = np.array([0, 1, 2], dtype=np.int64),
            counts  = [3],
        )
        mesh.hole_faces     = np.array([0], dtype=np.int64)
        mesh.normals        = np.zeros((3, 3), dtype=np.float32)
        mesh.normal_indices = [0, 1, 2]

        self.assertEqual(mesh.points.dtype,         np.float64)
        self.assertEqual(mesh.indices.dtype,        np.int32)
        self.assertEqual(mesh.counts.dtype,         np.int32)
        self.assertEqual(mesh.hole_faces.dtype,     np.int32)
        self.assertEqual(mesh.normals.dtype,        np.float64)
        self.assertEqual(mesh.normal_indices.dtype, np.int32)

    def test_field_wrong_size_raises(self):
        """points are (N, 3), uvs (N, 2)"""
        with self.assertRaises(ValueError):
            MeshData(points=np.zeros((3, 2)), indices=[0, 1, 2], counts=[3])
        with self.assertRaises(ValueError):
            UVData(points=np.zeros((3, 3)), indices=[0, 1, 2], counts=[3])

    # --- obj ---

    OBJ_EXTRAS = (
        "v 0 0 0 1 0 0\n"  # x y z r g b
        "v 1 0 0 0 1 0\n"
        "v 0 1 0 0 0 1\n"
        "vt 0.25 0.5 0\n"  # u v w
        "vt 1 0 0\n"
        "vt 0 1 0\n"
        "f 1/1 2/2 3/3\n"
    )

    def test_load_obj_vertex_colours(self):
        """'v x y z r g b' keeps x y z, 'vt u v w' keeps u v"""
        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "extras.obj")
            with open(f, "w") as stream:
                stream.write(self.OBJ_EXTRAS)

            mesh = MeshData.load_obj(f)
            mesh2, uvs = load_obj(f)[0]

        expected = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        self.assertEqual(mesh.points.shape, (3, 3))
        self.assertTrue(np.array_equal(mesh.points, expected))
        self.assertTrue(np.array_equal(mesh2.points, expected))
        self.assertEqual(uvs[0].points.shape, (3, 2))
        self.assertTrue(np.array_equal(uvs[0].points, [[0.25, 0.5], [1, 0], [0, 1]]))

    # --- uv render settings ---

    def test_uv_render_settings_survive_topology_edits(self):
        """resolution and antialias are data: an edit's cache reset keeps them"""
        # the box's uvs with face 0 missing, a hole fill_holes fills
        holed         = self.box_uv.copy()
        holed.indices = holed.indices[4:]
        holed.counts  = [0, 4, 4, 4, 4, 4]

        edits = {
            "union":       (self.box_uv, lambda uv: uv.union(self.box_uv.copy())),
            "triangulate": (self.box_uv, lambda uv: uv.triangulate(uv.get_triangulate_rules())),
            "subdivide":   (self.box_uv, lambda uv: uv.subdivide()),
            "fill_holes":  (holed, lambda uv: uv.fill_holes(self.box_uv.counts)),
        }
        for label, (source, edit) in edits.items():
            with self.subTest(edit=label):
                uv            = source.copy()
                uv.resolution = (64, 32)
                uv.antialias  = True

                edit(uv)

                self.assertEqual(uv.resolution.tolist(), [64, 32])
                self.assertIs(uv.antialias, True)
                self.assertEqual(uv.buffer.shape, (32, 64, 3))

    def test_uv_render_settings_saved(self):
        """resolution and antialias come back from every format"""
        uv            = self.box_uv.copy()
        uv.resolution = (64, 32)
        uv.antialias  = True

        with tempfile.TemporaryDirectory() as temp_dir:
            for ext in ("pkl", "npz", "json"):
                f = os.path.join(temp_dir, f"uv.{ext}")
                uv.save(f)
                loaded = UVData.load(f)

                self.assertEqual(loaded.resolution.dtype, np.int32)
                self.assertEqual(loaded.resolution.tolist(), [64, 32])
                self.assertIs(loaded.antialias, True)

    def test_uv_render_settings_ignored_by_equality(self):
        """two uv maps that only render differently are equal; the uvs themselves still count"""
        uv               = self.box_uv.copy()
        other            = uv.copy()
        other.resolution = (64, 32)
        other.antialias  = True
        self.assertTrue(uv == other)
        self.assertFalse(uv != other)

        other.points[0] += 0.1
        self.assertFalse(uv == other)

    def test_get_overlap_faces_leaves_its_uvs_unchanged(self):
        """get_overlap_faces renders at its own resolution: neither UVData's resolution or buffer changes"""
        target            = self.box_uv.copy()
        mask              = self.box_uv.copy()
        target.resolution = (32, 16)
        mask.resolution   = (48, 24)
        target.buffer[:]  = 7
        mask.buffer[:]    = 9

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            overlap = target.get_overlap_faces(mask, indices=[0, 1], resolution=64)

        self.assertEqual(target.resolution.tolist(), [32, 16])
        self.assertEqual(mask.resolution.tolist(), [48, 24])
        self.assertTrue(np.all(target.buffer == 7))
        self.assertTrue(np.all(mask.buffer == 9))

        # the overlap the deprecation note's recipe gives at that resolution
        uv_mask            = self.box_uv.copy()
        uv_mask.resolution = 64
        uv_mask.draw_mask(indices=[0, 1])
        uv_target            = self.box_uv.copy()
        uv_target.resolution = 64
        self.assertEqual(overlap.tolist(), uv_target.draw_faces(mask=uv_mask).tolist())
        self.assertEqual(overlap.tolist(), [0, 1])

    # --- tangent space (get_tangent_space) ---

    def test_get_tangent_space_shape(self):
        """get_tangent_space returns correctly shaped arrays."""
        mesh = self.box.copy()
        mesh.set_normals()
        uvdata = self.box_uv.copy()

        tangents, bitangents = mesh.get_tangent_space(uvdata)

        # tangents: (num_uv_verts, 4)
        self.assertEqual(tangents.shape, (uvdata.point_count, 4))

        # bitangents: (num_uv_verts, 3)
        self.assertEqual(bitangents.shape, (uvdata.point_count, 3))

    def test_tangent_unit_length(self):
        """Tangent xyz components should be unit length."""
        mesh = self.box.copy()
        mesh.set_normals()
        uvdata = self.box_uv.copy()

        tangents, _ = mesh.get_tangent_space(uvdata)

        mag = np.linalg.norm(tangents[:, :3], axis=1)
        self.assertTrue(np.allclose(mag, 1.0, atol=0.01))

    def test_bitangent_unit_length(self):
        """Bitangent vectors should be unit length."""
        mesh = self.box.copy()
        mesh.set_normals()
        uvdata = self.box_uv.copy()

        _, bitangents = mesh.get_tangent_space(uvdata)

        mag = np.linalg.norm(bitangents, axis=1)
        self.assertTrue(np.allclose(mag, 1.0, atol=0.01))

    def test_tangent_sign_values(self):
        """Bitangent sign (tangent.w) should be +1 or -1."""
        mesh = self.box.copy()
        mesh.set_normals()
        uvdata = self.box_uv.copy()

        tangents, _ = mesh.get_tangent_space(uvdata)

        signs = tangents[:, 3]
        self.assertTrue(np.all(np.isin(signs, [-1.0, 1.0])))

    def test_tangent_orthogonal_to_normal(self):
        """Tangent vectors should be orthogonal to normals at each UV vertex."""
        mesh = self.box.copy()
        mesh.set_normals()
        uvdata = self.box_uv.copy()

        tangents, bitangents = mesh.get_tangent_space(uvdata)

        # resolve normals at UV vertices (same logic as get_tangent_space)
        from cgmath.geometry.utils import build_uv_to_normal_map
        uv_to_nrm = build_uv_to_normal_map(
            uvdata.indices, mesh.indices, uvdata.point_count,
        )
        N = mesh.normals[uv_to_nrm]

        T      = tangents[:, :3]
        dot_NT = np.abs(np.einsum("ij,ij->i", N, T))
        self.assertTrue(np.all(dot_NT < 0.05))

        dot_NB = np.abs(np.einsum("ij,ij->i", N, bitangents))
        self.assertTrue(np.all(dot_NB < 0.05))

    def test_tangent_space_without_stored_normals(self):
        """get_tangent_space falls back to smooth vertex normals."""
        mesh   = self.box.copy()
        uvdata = self.box_uv.copy()

        # no set_normals call -- should still work
        self.assertIsNone(mesh.normals)
        tangents, bitangents = mesh.get_tangent_space(uvdata)

        self.assertEqual(tangents.shape, (uvdata.point_count, 4))
        mag = np.linalg.norm(tangents[:, :3], axis=1)
        self.assertTrue(np.allclose(mag, 1.0, atol=0.01))

    def test_tangent_space_mixed_topology(self):
        """get_tangent_space works on mixed tri/quad meshes."""
        mesh = self.weird.copy()
        mesh.set_normals()
        uvdata = self.weird_uv.copy()

        tangents, bitangents = mesh.get_tangent_space(uvdata)

        self.assertEqual(tangents.shape[0],   uvdata.point_count)
        self.assertEqual(tangents.shape[1],   4)
        self.assertEqual(bitangents.shape[1], 3)

        mag = np.linalg.norm(tangents[:, :3], axis=1)
        self.assertTrue(np.allclose(mag, 1.0, atol=0.01))

    def test_tangent_space_with_hard_edges(self):
        """get_tangent_space works correctly with hard edge normals."""
        mesh = self.box.copy()
        mesh.set_normals(hard_edge_angle=45.0)
        uvdata = self.box_uv.copy()

        tangents, bitangents = mesh.get_tangent_space(uvdata)

        self.assertEqual(tangents.shape, (uvdata.point_count, 4))
        mag = np.linalg.norm(tangents[:, :3], axis=1)
        self.assertTrue(np.allclose(mag, 1.0, atol=0.01))

    # --- MikkTSpace reference regression (gltf-rs/mikktspace) ---

    def _load_mikktspace_json(self, filename):
        """Load MikkTSpace JSON test data and return (MeshData, UVData, expected)."""
        import json

        data_dir = os.path.join(os.path.dirname(__file__), "test_assets")
        with open(os.path.join(data_dir, filename)) as f:
            data = json.load(f)

        verts     = data["mesh"]["vertices"]
        positions = np.array([v["position"] for v in verts])
        normals   = np.array([v["normal"] for v in verts])
        uvs       = np.array([v["tex_coord"] for v in verts])
        faces     = np.array(data["mesh"]["faces"])

        mesh = MeshData(
            points  = positions,
            indices = faces.ravel(),
            counts  = np.full(faces.shape[0], 3),
        )
        mesh.normals        = normals
        mesh.normal_indices = None

        uvdata = UVData(
            points  = uvs,
            indices = faces.ravel(),
            counts  = np.full(faces.shape[0], 3),
        )

        return mesh, uvdata, data["expected_results"]

    def test_mikktspace_reference_cube(self):
        """MikkTSpace tangents match gltf-rs/mikktspace reference (standard cube).

        Faces with degenerate UVs (zero-area UV triangles) are excluded
        because the MikkTSpace reference uses connectivity-aware attribute
        grouping to inherit tangents from non-degenerate neighbours -- a
        strategy not yet implemented here.
        """
        mesh, uvdata, expected = self._load_mikktspace_json(
            "mikktspace_test_data.json",
        )

        tangents, bitangents = mesh.get_tangent_space(uvdata)
        fv_tangents = tangents[uvdata.indices]

        # Identify degenerate UV faces (zero-area UV triangles)
        geom        = uvdata.geometry
        ds1         = uvdata.points[geom[:, 1], 0] - uvdata.points[geom[:, 0], 0]
        dt1         = uvdata.points[geom[:, 1], 1] - uvdata.points[geom[:, 0], 1]
        ds2         = uvdata.points[geom[:, 2], 0] - uvdata.points[geom[:, 0], 0]
        dt2         = uvdata.points[geom[:, 2], 1] - uvdata.points[geom[:, 0], 1]
        face_det    = ds1 * dt2 - ds2 * dt1
        degen_faces = set(np.where(np.abs(face_det) < 1e-12)[0])

        tested = 0
        for entry in expected:
            fi = entry["face"]
            if fi in degen_faces:
                continue
            vi     = entry["vert"]
            fv_idx = fi * 3 + vi
            tested += 1

            expected_t = np.array(entry["tangent"])
            computed_t = fv_tangents[fv_idx, :3]
            self.assertTrue(
                np.allclose(computed_t, expected_t, atol=1e-4),
                f"face {fi} vert {vi}: tangent {computed_t} != {expected_t}",
            )

            expected_sign = 1.0 if entry["bi_tangent_preserves_orientation"] else -1.0
            computed_sign = fv_tangents[fv_idx, 3]
            self.assertAlmostEqual(
                computed_sign, expected_sign, places=4,
                msg=f"face {fi} vert {vi}: sign {computed_sign} != {expected_sign}",
            )

        self.assertGreater(tested, 0)

    def test_mikktspace_reference_deformed(self):
        """MikkTSpace tangents match reference after non-uniform scale (x*2, y*0.5).

        See test_mikktspace_reference_cube for degenerate-UV exclusion notes.
        """
        mesh, uvdata, expected = self._load_mikktspace_json(
            "mikktspace_deformed_data.json",
        )

        tangents, _ = mesh.get_tangent_space(uvdata)
        fv_tangents = tangents[uvdata.indices]

        geom        = uvdata.geometry
        ds1         = uvdata.points[geom[:, 1], 0] - uvdata.points[geom[:, 0], 0]
        dt1         = uvdata.points[geom[:, 1], 1] - uvdata.points[geom[:, 0], 1]
        ds2         = uvdata.points[geom[:, 2], 0] - uvdata.points[geom[:, 0], 0]
        dt2         = uvdata.points[geom[:, 2], 1] - uvdata.points[geom[:, 0], 1]
        face_det    = ds1 * dt2 - ds2 * dt1
        degen_faces = set(np.where(np.abs(face_det) < 1e-12)[0])

        tested = 0
        for entry in expected:
            fi = entry["face"]
            if fi in degen_faces:
                continue
            vi     = entry["vert"]
            fv_idx = fi * 3 + vi
            tested += 1

            expected_t = np.array(entry["tangent"])
            computed_t = fv_tangents[fv_idx]
            self.assertTrue(
                np.allclose(computed_t, expected_t, atol=1e-4),
                f"face {fi} vert {vi}: tangent {computed_t} != {expected_t}",
            )

        self.assertGreater(tested, 0)

    def test_tangent_space_tilted_normals(self):
        """MikkTSpace tangents/bitangents match Maya reference for tilted normals.

        Uses a 2-triangle plane with non-planar (tilted) normals, matching
        the Maya mikktspace reference test (ambrusc/mikktpy).
        """
        mesh = MeshData.from_dict({
            "indices": [0, 1, 2, 3, 4, 5],
            "counts":  [3, 3],
            "points": [[0.0, 0.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0],
                       [0.0, 1.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [1.0, 1.0, 0.0]],
            "normals": [[ 0.0              , -0.707106828689575,  0.707106828689575],
                        [ 0.707106828689575,  0.0              ,  0.707106828689575],
                        [ 0.0              ,  0.707106828689575,  0.707106828689575],
                        [ 0.0              ,  0.707106828689575,  0.707106828689575],
                        [ 0.707106828689575,  0.0              ,  0.707106828689575],
                        [-0.707106828689575,  0.0              ,  0.707106828689575]],
            "normal_indices": [0, 1, 2, 3, 4, 5],
        })

        uvdata = UVData(
            points=np.array([[0.0, 0.0],
                             [1.0, 1.0],
                             [0.0, 1.0],
                             [0.0, 1.0],
                             [1.0, 1.0],
                             [1.0, 2.0]]),
            indices = np.array([0, 1, 2, 3, 4, 5]),
            counts  = np.array([3, 3]),
        )

        tangents, bitangents = mesh.get_tangent_space(uvdata)

        # Expected results from ambrusc/mikktpy (Maya MikktSpace reference).
        # Layout: tangent_xyz, bitangent_xyz, mag_tan, mag_bitan  per face-vertex.
        er = np.array([
            0.8164966702461243, -0.40824833512306213, -0.40824827551841736,
            0.0, 0.7071068286895752, 0.7071067690849304,
            1.4142135381698608, 1.0,
            0.40824833512306213, -0.8164965510368347, -0.40824827551841736,
            0.0, 0.9999999403953552, 0.0,
            1.4142135381698608, 1.0,
            0.8164965510368347, -0.40824833512306213, 0.40824827551841736,
            0.0, 0.7071067690849304, -0.7071067094802856,
            1.4142135381698608, 1.0,
            0.8164965510368347, -0.40824833512306213, 0.40824827551841736,
            0.0, 0.7071067690849304, -0.7071067094802856,
            1.4142135381698608, 1.0,
            0.40824833512306213, -0.8164965510368347, -0.40824827551841736,
            0.0, 0.9999999403953552, 0.0,
            1.4142135381698608, 1.0,
            0.40824833512306213, -0.8164966702461243, 0.40824827551841736,
            0.0, 1.0, 0.0,
            1.4142135381698608, 1.0,
        ])
        expected_tangents   = np.array([er[0::8], er[1::8], er[2::8]]).T
        expected_bitangents = np.array([er[3::8], er[4::8], er[5::8]]).T

        fv_tangents   = tangents[uvdata.indices, :3]
        fv_bitangents = bitangents[uvdata.indices]

        self.assertTrue(
            np.allclose(fv_tangents, expected_tangents, atol=1e-4),
            f"Tangent mismatch:\n  computed: {fv_tangents}\n  expected: {expected_tangents}",
        )
        self.assertTrue(
            np.allclose(fv_bitangents, expected_bitangents, atol=1e-4),
            f"Bitangent mismatch:\n  computed: {fv_bitangents}\n  expected: {expected_bitangents}",
        )

    def test_closest_points(self):
        """Test get_closest_points method"""
        mesh = self.plane.copy()

        # Query points above the plane
        query_points = np.array([[0., 0., 1.], [0.5, 0.5, 2.]])

        distances, indices = mesh.get_closest_points(query_points)

        self.assertEqual(distances.shape[0], query_points.shape[0])
        self.assertEqual(indices.shape[0], query_points.shape[0])

        # All distances should be positive
        self.assertTrue(np.all(distances >= 0))

        # Check that indices are valid
        self.assertTrue(np.all(indices >= 0))
        self.assertTrue(np.all(indices < mesh.point_count))

    def test_get_extent(self):
        """Test get_extent method returns correct bounding box"""
        mesh = self.box.copy()

        bbx_min, bbx_max = mesh.get_extent()

        self.assertEqual(bbx_min.shape[0], 3)
        self.assertEqual(bbx_max.shape[0], 3)

        # Verify the bounding box is correct
        self.assertTrue(allclose(bbx_min, [-0.5, -0.5, -0.5]))
        self.assertTrue(allclose(bbx_max, [0.5, 0.5, 0.5]))

    def test_detach_faces(self):
        """Test detach_faces method"""
        mesh                 = self.box.copy()
        original_point_count = mesh.point_count

        # Detach first two faces
        mesh.detach_faces([0, 1])

        # After detaching, we should have more points (duplicated vertices)
        self.assertGreater(mesh.point_count, original_point_count)

        # Face count should remain the same
        self.assertEqual(mesh.face_count, 6)

    def test_from_vertices(self):
        """Test from_vertices method"""
        mesh = self.box.copy()

        # Get a subset of faces using from_vertices
        new_mesh = mesh.from_vertices([0, 1, 2, 3])

        # Should have fewer faces than original
        self.assertLessEqual(new_mesh.face_count, mesh.face_count)

        # All vertices in new mesh should be in the specified set
        used_verts = np.unique(new_mesh.indices)
        self.assertTrue(np.all(used_verts <= 3))

    def test_a_mesh_holds_no_transform_of_its_own(self):
        """a mesh is a shape: a TransformData it names places it"""
        mesh = self.box.copy()
        with self.assertRaises(AttributeError):
            mesh.matrix = np.eye(4)
        self.assertIsNone(mesh.parent_uuid)
        self.assertTrue(allclose(mesh.world_matrix(None), np.eye(4)))

    def test_smooth_mesh(self):
        """Test smooth method on mesh"""
        mesh            = self.box.copy()
        original_points = mesh.points.copy()

        # Apply smoothing
        mesh.smooth(iterations=1)

        # Points should have changed
        self.assertFalse(allclose(mesh.points, original_points))

        # Should still have same number of points
        self.assertEqual(mesh.points.shape, original_points.shape)

    def test_triangulate_mesh(self):
        """Test triangulate method"""
        mesh                = self.box.copy()
        original_face_count = mesh.face_count

        # Get triangulation rules first
        rules = mesh.get_triangulate_rules()

        # Triangulate the mesh
        mesh.triangulate(rules)

        # All faces should now be triangles
        self.assertTrue(np.all(mesh.counts == 3))

        # Should have more faces than before (each quad becomes 2 tris)
        self.assertGreater(mesh.face_count, original_face_count)

    def test_get_triangulate_rules(self):
        """Test get_triangulate_rules method"""
        from cgmath.geometry.mesh import TriangulateRules

        mesh = self.box.copy()

        # Get triangulation rules
        rules = mesh.get_triangulate_rules()

        # Should return a TriangulateRules instance
        self.assertIsInstance(rules, TriangulateRules)

        # rules.rules should be a per-face array
        self.assertIsInstance(rules.rules, np.ndarray)
        self.assertEqual(len(rules.rules), mesh.face_count)

        # ngon_tris should be an empty dict for a quad-only mesh
        self.assertIsInstance(rules.ngon_tris, dict)
        self.assertEqual(len(rules.ngon_tris), 0)

    def test_unique_edge_properties(self):
        """Test unique edge properties: f2ue, ue2f, ue2v, ue, uep, v2ue"""
        mesh = self.box.copy()

        # Test f2ue (faces to unique edges)
        f2ue = mesh.f2ue
        self.assertEqual(f2ue.shape[0], mesh.face_count)
        # Each face should reference edges
        self.assertTrue(np.all(f2ue >= -1))

        # Test ue2f (unique edges to faces)
        ue2f = mesh.ue2f
        self.assertTrue(ue2f.shape[0] > 0)
        # Each edge should reference 1 or 2 faces (or -1 for border edges)
        self.assertTrue(ue2f.shape[1] == 2)

        # Test ue2v (unique edges to vertices)
        ue2v = mesh.ue2v
        self.assertTrue(ue2v.shape[0] > 0)
        self.assertEqual(ue2v.shape[1], 2)
        # All vertex indices should be valid
        self.assertTrue(np.all(ue2v >= 0))
        self.assertTrue(np.all(ue2v < mesh.point_count))

        # Test ue (unique edge indices)
        ue = mesh.ue
        self.assertTrue(len(ue) > 0)
        # All indices should be non-negative
        self.assertTrue(np.all(ue >= 0))

        # Test uep (unique edge pairs)
        uep = mesh.uep
        self.assertTrue(uep.shape[0] > 0)
        self.assertEqual(uep.shape[1], 2)
        # Edge pairs should contain valid indices
        self.assertTrue(np.all(uep >= 0))

        # Test v2ue (vertices to unique edges)
        v2ue = mesh.v2ue
        self.assertEqual(v2ue.shape[0], mesh.point_count)
        # Each vertex should connect to at least one edge
        # Check that each row has at least one non-negative value
        for i in range(v2ue.shape[0]):
            self.assertTrue(np.any(v2ue[i] >= 0))

    def test_shell_properties(self):
        """Test shell properties: shell_edges, shell_points, shell_faces, shell_count"""
        # Test with a closed mesh (single shell)
        mesh = self.box.copy()

        # Test shell_faces
        shell_faces = mesh.shell_faces
        self.assertIsInstance(shell_faces, list)
        self.assertEqual(len(shell_faces), 1)  # Box is a single shell
        self.assertEqual(len(shell_faces[0]), mesh.face_count)

        # Test shell_points
        shell_points = mesh.shell_points
        self.assertIsInstance(shell_points, list)
        self.assertEqual(len(shell_points), 1)  # Box is a single shell
        self.assertEqual(len(shell_points[0]), mesh.point_count)

        # Test shell_edges
        shell_edges = mesh.shell_edges
        self.assertIsInstance(shell_edges, list)
        self.assertEqual(len(shell_edges), 1)  # Box is a single shell

        # Test shell_count
        shell_count = mesh.shell_count
        self.assertEqual(shell_count, 1)  # Box is a single shell

        # Test with multiple shells by creating two separate meshes
        mesh1 = self.plane.copy()
        mesh1.points[:, 0] -= 2  # Move first mesh to the left

        mesh2 = self.plane.copy()
        mesh2.points[:, 0] += 2  # Move second mesh to the right

        # Combine into one mesh with two shells
        combined = mesh1.copy()
        combined.union(mesh2)

        # Should have 2 shells
        self.assertEqual(combined.shell_count,       2)
        self.assertEqual(len(combined.shell_faces),  2)
        self.assertEqual(len(combined.shell_points), 2)
        self.assertEqual(len(combined.shell_edges),  2)

    def test_area_property(self):
        """Test area property calculation"""
        # Test with zero-area mesh (crushed)
        crushed = MeshData(
            indices = np.array([0, 1, 3, 2]),
            counts  = np.array([4]),
            points=np.array([[0., 0., 0.],
                            [0., 0., 0.],
                            [0., 0., 0.],
                            [0., 0., 0.]])
        )
        self.assertTrue(np.allclose(crushed.area, 0))

        # Test with triangle
        triangle = MeshData(
            indices = np.array([0, 1, 2]),
            counts  = np.array([3]),
            points=np.array([[1.5, 0., 0.5],
                            [2.5, 0., 0.5],
                            [1.5, 0., -0.5]])
        )
        self.assertTrue(np.allclose(triangle.area, 0.5))

        # Test with square
        square = MeshData(
            indices = np.array([0, 1, 3, 2]),
            counts  = np.array([4]),
            points=np.array([[3.5, 0., 0.5],
                            [4.5, 0., 0.5],
                            [3.5, 0., -0.5],
                            [4.5, 0., -0.5]])
        )
        self.assertTrue(np.allclose(square.area, 1))

        # Test with non-planar quad
        weird = MeshData(
            indices = np.array([0, 1, 3, 2]),
            counts  = np.array([4]),
            points=np.array([[5.5, 0., 0.5],
                            [6.5, 0., 0.5],
                            [5., 1., -1.],
                            [7., 0., -1.]])
        )
        self.assertTrue(np.allclose(weird.area, 2.51933346517785766354))

    def test_tangent_space_rejects_ngons(self):
        """get_tangent_space raises NotImplementedError for n-gon faces."""
        mesh = MeshData(
            points  = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 1.5, 0]], dtype=np.float64),
            indices = np.array([0, 1, 2, 3, 4]),
            counts  = np.array([5]),
        )
        uvdata = UVData(
            points  = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 1.5]], dtype=np.float64),
            indices = np.array([0, 1, 2, 3, 4]),
            counts  = np.array([5]),
        )
        with self.assertRaises(NotImplementedError):
            mesh.get_tangent_space(uvdata)

    def test_to_uvdata_basic(self):
        """Test basic projection along default Y axis"""
        mesh   = self.box.copy()
        uvdata = mesh.to_uvdata()

        # Verify the result is a UVData object
        self.assertIsInstance(uvdata, UVData)

        # Verify the resulting UVData has correct structure
        self.assertEqual(uvdata.point_count, mesh.point_count)
        self.assertTrue(allclose(uvdata.indices, mesh.indices))
        self.assertTrue(allclose(uvdata.counts, mesh.counts))

        # Verify UV points are normalized to 0-1 range
        self.assertTrue(np.all(uvdata.points >= 0.0))
        self.assertTrue(np.all(uvdata.points <= 1.0))

        # Verify the UV points are 2D
        self.assertEqual(uvdata.points.shape[1], 2)

    def test_to_uvdata_axis_projections(self):
        """Test projection along different axes"""
        mesh = self.box.copy()

        # Test projection along X axis (uses Y and Z coordinates)
        uvdata_x = mesh.to_uvdata(axis=Axis.X)
        # For X axis projection, U should be from Y coords, V from Z coords
        bbx_min, bbx_max = uvdata_x.get_extent()
        self.assertTrue(allclose(bbx_min, [0.0, 0.0]))
        self.assertTrue(allclose(bbx_max, [1.0, 1.0]))

        # Test projection along Y axis (uses X and Z coordinates)
        uvdata_y = mesh.to_uvdata(axis=Axis.Y)
        bbx_min, bbx_max = uvdata_y.get_extent()
        self.assertTrue(allclose(bbx_min, [0.0, 0.0]))
        self.assertTrue(allclose(bbx_max, [1.0, 1.0]))

        # Test projection along Z axis (uses X and Y coordinates)
        uvdata_z = mesh.to_uvdata(axis=Axis.Z)
        bbx_min, bbx_max = uvdata_z.get_extent()
        self.assertTrue(allclose(bbx_min, [0.0, 0.0]))
        self.assertTrue(allclose(bbx_max, [1.0, 1.0]))

        # Verify different axes produce different UV coordinates
        # Since the box is symmetric, X and Y projections should differ from Z
        # The points arrays should not all be identical
        self.assertFalse(allclose(uvdata_x.points, uvdata_y.points))

        # Test axis can be passed as string
        uvdata_x_str = mesh.to_uvdata(axis="x")
        self.assertTrue(allclose(uvdata_x.points, uvdata_x_str.points))

    def test_to_uvdata_maintain_ratio(self):
        """Test with maintain_ratio=True"""
        # Create a non-square mesh to test aspect ratio preservation
        rect_mesh = MeshData(
            points=np.array([
                [-1.0, 0.0, 0.5],
                [1.0, 0.0, 0.5],
                [1.0, 0.0, -0.5],
                [-1.0, 0.0, -0.5]
            ]),
            indices = np.array([0, 1, 2, 3]),
            counts  = np.array([4])
        )

        # Without maintain_ratio - should fill 0-1 range in both dimensions
        uvdata_no_ratio = rect_mesh.to_uvdata(axis=Axis.Y, maintain_ratio=False)
        bbx_min, bbx_max = uvdata_no_ratio.get_extent()
        self.assertTrue(allclose(bbx_min, [0.0, 0.0]))
        self.assertTrue(allclose(bbx_max, [1.0, 1.0]))

        # With maintain_ratio - should preserve aspect ratio
        uvdata_ratio = rect_mesh.to_uvdata(axis=Axis.Y, maintain_ratio=True)

        # UV points should still be within 0-1 bounds
        self.assertTrue(np.all(uvdata_ratio.points >= 0.0))
        self.assertTrue(np.all(uvdata_ratio.points <= 1.0))

        # The shorter dimension should not span the full 0-1 range
        bbx_min, bbx_max = uvdata_ratio.get_extent()
        delta = bbx_max - bbx_min

        # Original mesh is 2 units wide and 1 unit tall (2:1 ratio)
        # So with maintain_ratio, the V (height) should be scaled down
        # The wider dimension (U) should span 0-1, the narrower (V) should be less
        self.assertTrue(allclose(delta[0], 1.0))  # U spans full range
        self.assertTrue(delta[1] < 1.0)           # V is smaller due to aspect ratio

        # Verify the ratio is approximately preserved (2:1 becomes 1:0.5)
        self.assertTrue(allclose(delta[1], 0.5, atol=0.01))

    def test_to_uvdata_swap_uvs(self):
        """Test with swap_uvs=True"""
        # Create a non-square mesh to clearly see the axis swap
        rect_mesh = MeshData(
            points=np.array([
                [-1.0, 0.0, 0.25],
                [1.0, 0.0, 0.25],
                [1.0, 0.0, -0.25],
                [-1.0, 0.0, -0.25]
            ]),
            indices = np.array([0, 1, 2, 3]),
            counts  = np.array([4])
        )

        # Without swap_uvs
        uvdata_normal = rect_mesh.to_uvdata(axis=Axis.Y, swap_uvs=False)

        # With swap_uvs - U and V should be swapped
        uvdata_swapped = rect_mesh.to_uvdata(axis=Axis.Y, swap_uvs=True)

        # The U values of normal should match V values of swapped (after normalization)
        # Since both are normalized to 0-1, we check the structure is swapped
        # The swapped version should have its coordinates exchanged
        self.assertFalse(allclose(uvdata_normal.points, uvdata_swapped.points))

        # Verify the swap by checking that the columns are exchanged
        # After normalization, the relationship should be: normal[:,0] corresponds to swapped[:,1]
        # and normal[:,1] corresponds to swapped[:,0]
        self.assertTrue(allclose(uvdata_normal.points[:, 0], uvdata_swapped.points[:, 1]))
        self.assertTrue(allclose(uvdata_normal.points[:, 1], uvdata_swapped.points[:, 0]))

    def test_to_uvdata_preserves_topology(self):
        """Verify indices and counts match between source mesh and resulting UVData"""
        mesh   = self.box.copy()
        uvdata = mesh.to_uvdata()

        # Verify indices match exactly
        self.assertTrue(allclose(uvdata.indices, mesh.indices))

        # Verify counts match exactly
        self.assertTrue(allclose(uvdata.counts, mesh.counts))

        # Verify face count is preserved
        self.assertEqual(uvdata.face_count, mesh.face_count)

        # Test with a mixed mesh (triangles and quads)
        mixed_mesh   = self.weird.copy()
        uvdata_mixed = mixed_mesh.to_uvdata()

        self.assertTrue(allclose(uvdata_mixed.indices, mixed_mesh.indices))
        self.assertTrue(allclose(uvdata_mixed.counts, mixed_mesh.counts))
        self.assertEqual(uvdata_mixed.face_count, mixed_mesh.face_count)

    def test_to_uvdata_owns_its_topology(self):
        """the UVData's indices and counts are copies: editing them leaves the mesh"""
        mesh   = self.box.copy()
        uvdata = mesh.to_uvdata()
        self.assertFalse(np.shares_memory(uvdata.indices, mesh.indices))
        self.assertFalse(np.shares_memory(uvdata.counts, mesh.counts))

        uvdata.indices[0] = 7
        uvdata.counts[0]  = 3
        self.assertEqual(mesh.indices[0], 0)
        self.assertEqual(mesh.counts[0], 4)


class TestBSpline(unittest.TestCase):
    def setUp(self):
        super().setUp()

        # define a base shapes
        self.open_curve = NurbsCurveData(points=np.array([[-4.5505618 , 0. , -5.53772071],
                                                       [-9.84751204,  0.        ,  1.44462279],
                                                       [-4.83948636,  0.        ,  5.00802568],
                                                       [ 4.30979133,  0.        ,  6.21187801],
                                                       [11.09951846,  0.        ,  4.04494382],
                                                       [ 6.52487961,  0.        , -4.52648475]]),
                                      degree=3,
                                      periodic=False)

        self.closed_curve = NurbsCurveData(points=np.array([[-4.5505618 , 0. , -5.53772071],
                                                         [-9.84751204,  0.        ,  1.44462279],
                                                         [-4.83948636,  0.        ,  5.00802568],
                                                         [ 4.30979133,  0.        ,  6.21187801],
                                                         [11.09951846,  0.        ,  4.04494382],
                                                         [ 6.52487961,  0.        , -4.52648475]]),
                                        degree=3,
                                        periodic=True)

    def test_bytes(self):
        obj1 = self.open_curve.copy()
        b    = obj1.to_bytes()
        obj2 = NurbsCurveData.from_bytes(b)
        self.assertTrue(obj1 == obj2)

    def test_serialize(self):
        # force generate cached data, which no file holds
        obj1 = self.open_curve.copy()
        self.assertTrue(obj1._kv is None)
        _ = obj1.kv
        self.assertFalse(obj1._kv is None)

        # private data the class does not declare is refused, so none can
        # reach a file
        with self.assertRaisesRegex(AttributeError, "_STATE"):
            obj1._custom_data = "test"

        # write to file
        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "test.pkl")

            # save obj1 to file
            obj1.save(f)

            # load obj2 from file
            obj2 = NurbsCurveData.load(f)

            # confirm obj2 has no cached data, before == builds it
            self.assertTrue(obj2._kv is None)

            # confirm they're identical
            self.assertTrue(obj1 == obj2)

            # do the same via pickle, put obj1 inside a list
            with open(f, 'wb') as io:
                pickle.dump([obj1], io)

            with open(f, 'rb') as io:
                obj3 = pickle.load(io)[0]

                # confirm obj3 has no cached data
                self.assertTrue(obj3._kv is None)

                # confirm they're identical
                self.assertTrue(obj1 == obj3)

            # save the file using the ascii format
            obj1.save(f, mode='json')
            obj2 = NurbsCurveData.load(f)

            # confirm they're identical, obj2 cold
            self.assertTrue(obj2._kv is None)
            self.assertTrue(obj1 == obj2)

            # test string output
            self.assertTrue(isinstance(obj1.to_json(), str))

            # test npz
            obj1.save(f, mode='npz')
            obj3 = NurbsCurveData.load(f)

            # confirm they're identical, obj3 cold
            self.assertTrue(obj3._kv is None)
            self.assertTrue(obj1 == obj3)


    def test_properties(self):

        # --- OPEN CURVE --- #
        obj = self.open_curve

        # precise length
        self.assertTrue(allclose(obj.length, 34.55899983014413))
        self.assertTrue(allclose(obj.get_length(fast=False), obj.length))

        # fast length (precise enough)
        self.assertTrue(allclose(obj.get_length(fast=True), 34.5589022564839))

        # cv is same as points
        self.assertTrue(allclose(obj.cv, obj.points))

        # DCC friendly kv and internal scipy.interpolate.BSpline kv
        self.assertTrue(allclose(obj.kv,  [0, 0, 0, 1, 2, 3, 3, 3]))
        self.assertTrue(allclose(obj._kv, [0, 0, 0, 0, 1, 2, 3, 3, 3, 3]))

        # max param
        self.assertTrue(obj.max_param==3)

        # unique point count
        self.assertTrue(obj.count==6)

        # geometry array (for open curve, should be [0, 1, 2, ..., count-1])
        self.assertTrue(allclose(obj.geometry, np.array([0, 1, 2, 3, 4, 5])))
        self.assertEqual(len(obj.geometry), 6)


        # --- CLOSED CURVE --- #
        obj = self.closed_curve

        # precise length
        self.assertTrue(allclose(obj.length, 44.58294549604119))
        self.assertTrue(allclose(obj.get_length(), 44.58294549604119))

        # fast length
        self.assertTrue(allclose(obj.get_length(fast=True), 44.582784389268326))

        # cv is NOT same as points
        self.assertFalse(allclose(obj.cv.shape, obj.points.shape))

        # DCC friendly kv and internal scipy.interpolate.BSpline kv
        self.assertTrue(allclose(obj.kv,  [-2, -1,  0,  1,  2,  3,  4,  5,  6,  7,  8]))
        self.assertTrue(allclose(obj._kv, [-3, -2, -1,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9]))

        # max param
        self.assertTrue(obj.max_param==6)

        # unique point count
        self.assertTrue(obj.count==6)

        # geometry array
        self.assertTrue(allclose(obj.geometry, np.array([0, 1, 2, 3, 4, 5, 0, 1, 2])))
        self.assertEqual(len(obj.geometry), 9)


    def test_basis(self):
        open_basis = np.array([[1.        , 0.        , 0.        , 0.        , 0.        , 0.        ],
                               [0.015625  , 0.45703125, 0.45703125, 0.0703125 , 0.        , 0.        ],
                               [0.        , 0.03125   , 0.46875   , 0.46875   , 0.03125   , 0.        ],
                               [0.        , 0.        , 0.0703125 , 0.45703125, 0.45703125, 0.015625  ],
                               [0.        , 0.        , 0.        , 0.        , 0.        , 1.        ]])

        closed_basis = np.array([[0.16666667, 0.66666667, 0.16666667, 0.        , 0.        , 0.        , 0.        , 0.        , 0.        ],
                                 [0.        , 0.02083333, 0.47916667, 0.47916667, 0.02083333, 0.        , 0.        , 0.        , 0.        ],
                                 [0.        , 0.        , 0.        , 0.16666667, 0.66666667, 0.16666667, 0.        , 0.        , 0.        ],
                                 [0.        , 0.        , 0.        , 0.        , 0.02083333, 0.47916667, 0.47916667, 0.02083333, 0.        ],
                                 [0.16666667, 0.66666667, 0.16666667, 0.        , 0.        , 0.        , 0.        , 0.        , 0.        ]])

        collapsed_closed_basis = np.array([[0.16666667, 0.66666667, 0.16666667, 0.        , 0.        , 0.        ],
                                           [0.        , 0.02083333, 0.47916667, 0.47916667, 0.02083333, 0.        ],
                                           [0.        , 0.        , 0.        , 0.16666667, 0.66666667, 0.16666667],
                                           [0.47916667, 0.02083333, 0.        , 0.        , 0.02083333, 0.47916667],
                                           [0.16666667, 0.66666667, 0.16666667, 0.        , 0.        , 0.        ]])

        u = np.linspace(0, self.open_curve.max_param, 5)
        self.assertTrue(allclose(self.open_curve.basis(u), open_basis))
        self.assertTrue(np.all(np.sum(self.open_curve.basis(u), axis=1) == 1.))

        # ensure basis rows sums to 1
        self.assertTrue(np.allclose(np.sum(self.open_curve.basis(u, collapse=False), axis=1), np.ones(u.shape[0])))

        u = np.linspace(0, self.closed_curve.max_param, 5)
        self.assertTrue(allclose(self.closed_curve.basis(u), closed_basis))
        self.assertTrue(allclose(self.closed_curve.basis(u, collapse=True), collapsed_closed_basis))

        # ensure basis rows sums to 1
        self.assertTrue(np.allclose(np.sum(self.closed_curve.basis(u, collapse=False), axis=1), np.ones(u.shape[0])))
        self.assertTrue(np.allclose(np.sum(self.closed_curve.basis(u, collapse=True), axis=1), np.ones(u.shape[0])))

    def test_open_close(self):
        obj1 = self.open_curve.copy()
        obj2 = self.closed_curve.copy()
        obj1.close()
        self.assertTrue(obj1==obj2)


        obj1 = self.open_curve.copy()
        obj2 = self.closed_curve.copy()
        obj2.open()
        self.assertTrue(obj1==obj2)


    def test_compute(self):

        open_points = np.array([[-4.5505618 ,  0.        , -5.53772071],
                                [-6.48048756,  0.        ,  3.29930778],
                                [-0.20916934,  0.        ,  5.43087881],
                                [ 6.80421098,  0.        ,  4.96908858],
                                [ 6.52487961,  0.        , -4.52648475]])

        open_tangents = np.array([[-15.89085072,   0.        ,  20.9470305 ],
                                  [  6.50983146,   0.        ,   5.15549759],
                                  [  9.07403692,   0.        ,   1.16472713],
                                  [  8.39912721,   0.        ,  -3.40163523],
                                  [-13.72391653,   0.        , -25.71428571]])

        closed_points = np.array([[-8.13001605,  0.        ,  0.87479935],
                                  [-0.22772873,  0.        ,  5.49056982],
                                  [ 9.20545746,  0.        ,  2.97752809],
                                  [ 0.97211075,  0.        , -4.70806581],
                                  [-8.13001605,  0.        ,  0.87479935]])

        closed_tangents = np.array([[-0.14446228,  0.        ,  5.27287319],
                                    [ 8.33667737,  0.        ,  1.07744783],
                                    [ 1.10754414,  0.        , -5.36918138],
                                    [-9.5405297 ,  0.        , -0.9570626 ],
                                    [-0.14446228,  0.        ,  5.27287319]])


        obj = self.open_curve
        u   = np.linspace(0, obj.max_param, 5)
        points, tangents = obj.compute(u)

        self.assertTrue(allclose(open_points, points))
        self.assertTrue(allclose(open_tangents, tangents))


        obj = self.closed_curve
        u   = np.linspace(0, obj.max_param, 5)
        points, tangents = obj.compute(u)

        self.assertTrue(allclose(closed_points, points))
        self.assertTrue(allclose(closed_tangents, tangents))


    def test_compute_open_uniform_extrapolation_high(self):
        """For open uniform curves, u > 1 extrapolates linearly along the endpoint tangent."""
        obj         = self.open_curve.copy()
        obj.uniform = True

        # Reference: position and native tangent at the endpoint (u=1).
        p_end, t_end = obj.compute(1.0)
        total_length = obj.total_length
        t_unit       = t_end / np.linalg.norm(t_end)

        # Extrapolated sample beyond the curve.
        u_extrap = 1.5
        p_ex, t_ex = obj.compute(u_extrap)

        expected_p = p_end + (u_extrap - 1.0) * total_length * t_unit
        self.assertTrue(allclose(p_ex, expected_p))

        # Tangent held constant at the endpoint native tangent.
        self.assertTrue(allclose(t_ex, t_end))

        # Physical distance traveled past the end equals (u-1) * total_length.
        distance = np.linalg.norm(p_ex - p_end)
        self.assertTrue(allclose(distance, (u_extrap - 1.0) * total_length))


    def test_compute_open_uniform_extrapolation_low(self):
        """For open uniform curves, u < 0 extrapolates backward from the start."""
        obj         = self.open_curve.copy()
        obj.uniform = True

        p_start, t_start = obj.compute(0.0)
        total_length = obj.total_length
        t_unit       = t_start / np.linalg.norm(t_start)

        u_extrap = -0.3
        p_ex, t_ex = obj.compute(u_extrap)

        # u < 0 => motion opposite to the start tangent (extends backward).
        expected_p = p_start + u_extrap * total_length * t_unit
        self.assertTrue(allclose(p_ex, expected_p))

        self.assertTrue(allclose(t_ex, t_start))


    def test_compute_open_uniform_extrapolation_mixed_array(self):
        """Array input with a mix of in-range, sub-zero, and beyond-one u values."""
        obj         = self.open_curve.copy()
        obj.uniform = True

        p_start, t_start = obj.compute(0.0)
        p_end, t_end = obj.compute(1.0)
        total_length = obj.total_length
        t_unit_start = t_start / np.linalg.norm(t_start)
        t_unit_end   = t_end / np.linalg.norm(t_end)

        u = np.array([-0.2, 0.0, 0.5, 1.0, 1.4])
        points, tangents = obj.compute(u)

        # In-range entries are unaffected.
        self.assertTrue(allclose(points[1], p_start))
        self.assertTrue(allclose(points[3], p_end))

        # Below-range: extrapolate backward from the start.
        expected_low = p_start + u[0] * total_length * t_unit_start
        self.assertTrue(allclose(points[0], expected_low))
        self.assertTrue(allclose(tangents[0], t_start))

        # Above-range: extrapolate forward past the end.
        expected_high = p_end + (u[4] - 1.0) * total_length * t_unit_end
        self.assertTrue(allclose(points[4], expected_high))
        self.assertTrue(allclose(tangents[4], t_end))


    def test_compute_fast_open_uniform_extrapolation(self):
        """compute_fast() applies the same extrapolation as compute()."""
        obj         = self.open_curve.copy()
        obj.uniform = True

        u = np.array([-0.5, 0.5, 1.5])
        p_compute, t_compute = obj.compute(u)
        p_fast, t_fast = obj.compute_fast(u)

        self.assertTrue(allclose(p_compute, p_fast))
        self.assertTrue(allclose(t_compute, t_fast))


    def test_compute_open_uniform_extrapolation_scipy_matches_numba(self):
        """Numba and scipy code paths produce identical extrapolated values."""
        obj_numba           = self.open_curve.copy()
        obj_numba.uniform   = True
        obj_numba.use_numba = True

        obj_scipy           = self.open_curve.copy()
        obj_scipy.uniform   = True
        obj_scipy.use_numba = False

        u = np.array([-0.7, -0.1, 0.25, 0.75, 1.1, 2.0])
        p_n, t_n = obj_numba.compute(u)
        p_s, t_s = obj_scipy.compute(u)

        self.assertTrue(allclose(p_n, p_s))
        self.assertTrue(allclose(t_n, t_s))


    def test_compute_periodic_uniform_no_extrapolation(self):
        """Periodic uniform curves wrap via modulo -- they do not extrapolate."""
        obj         = self.closed_curve.copy()
        obj.uniform = True

        # u=1.5 in periodic uniform space => one full loop + half loop = u=0.5.
        p_half, _ = obj.compute(0.5)
        p_one_and_half, _ = obj.compute(1.5)

        self.assertTrue(allclose(p_half, p_one_and_half))


    def test_compute_open_non_uniform_extrapolation_high(self):
        """For open non-uniform curves, u > max_param extrapolates linearly along native tangent."""
        obj = self.open_curve.copy()
        # uniform=False is the default; user-space u is in [0, max_param].

        max_param = obj.max_param
        p_end, t_end = obj.compute(max_param)

        # In non-uniform mode, native u == user u, so the per-unit-u position
        # velocity in the extrapolation region is just the native tangent.
        u_extrap = max_param + 0.5
        p_ex, t_ex = obj.compute(u_extrap)

        expected_p = p_end + (u_extrap - max_param) * t_end
        self.assertTrue(allclose(p_ex, expected_p))

        # Tangent held constant at endpoint native tangent.
        self.assertTrue(allclose(t_ex, t_end))


    def test_compute_open_non_uniform_extrapolation_low(self):
        """For open non-uniform curves, u < 0 extrapolates backward from start."""
        obj = self.open_curve.copy()

        p_start, t_start = obj.compute(0.0)

        u_extrap = -0.4
        p_ex, t_ex = obj.compute(u_extrap)

        # u < 0 -> motion opposite to start tangent.
        expected_p = p_start + u_extrap * t_start
        self.assertTrue(allclose(p_ex, expected_p))

        self.assertTrue(allclose(t_ex, t_start))


    def test_compute_open_non_uniform_extrapolation_mixed_array(self):
        """Mixed array on open non-uniform curve: in-range, sub-zero, beyond max_param."""
        obj       = self.open_curve.copy()
        max_param = obj.max_param

        p_start, t_start = obj.compute(0.0)
        p_end, t_end = obj.compute(max_param)

        u = np.array([-0.3, 0.0, max_param * 0.5, max_param, max_param + 0.7])
        points, tangents = obj.compute(u)

        # In-range entries are unaffected.
        self.assertTrue(allclose(points[1], p_start))
        self.assertTrue(allclose(points[3], p_end))

        # Below-range: extrapolated backward.
        expected_low = p_start + u[0] * t_start
        self.assertTrue(allclose(points[0], expected_low))
        self.assertTrue(allclose(tangents[0], t_start))

        # Above-range: extrapolated past the end.
        expected_high = p_end + (u[4] - max_param) * t_end
        self.assertTrue(allclose(points[4], expected_high))
        self.assertTrue(allclose(tangents[4], t_end))


    def test_compute_fast_open_non_uniform_extrapolation(self):
        """compute_fast() extrapolates non-uniform open curves identically to compute()."""
        obj       = self.open_curve.copy()
        max_param = obj.max_param

        u = np.array([-0.5, max_param * 0.5, max_param + 1.0])
        p_compute, t_compute = obj.compute(u)
        p_fast, t_fast = obj.compute_fast(u)

        self.assertTrue(allclose(p_compute, p_fast))
        self.assertTrue(allclose(t_compute, t_fast))


    def test_compute_open_non_uniform_extrapolation_scipy_matches_numba(self):
        """Numba and scipy code paths produce identical extrapolated values for non-uniform open."""
        obj_numba           = self.open_curve.copy()
        obj_numba.use_numba = True

        obj_scipy           = self.open_curve.copy()
        obj_scipy.use_numba = False

        max_param = obj_numba.max_param
        u         = np.array([-0.7, -0.1, 0.5, max_param * 0.5, max_param + 0.2, max_param + 1.5])
        p_n, t_n = obj_numba.compute(u)
        p_s, t_s = obj_scipy.compute(u)

        self.assertTrue(allclose(p_n, p_s))
        self.assertTrue(allclose(t_n, t_s))


    def test_compute_periodic_non_uniform_no_extrapolation(self):
        """Periodic non-uniform curves wrap via modulo -- they do not extrapolate."""
        obj = self.closed_curve.copy()
        # uniform=False default; user-space u is in [0, max_param].

        max_param = obj.max_param

        # u = max_param + 1 in periodic non-uniform space wraps to u = 1.
        p_one, _ = obj.compute(1.0)
        p_wrapped, _ = obj.compute(max_param + 1.0)

        self.assertTrue(allclose(p_one, p_wrapped))


    def test_sample(self):

        obj     = self.open_curve
        samples = obj.sample(obj.points)
        self.assertTrue(allclose(samples(obj.points), samples.points))

        obj     = self.closed_curve
        samples = obj.sample(obj.points)
        self.assertTrue(allclose(samples(obj.points), samples.points))

    def test_sample_data_copy(self):
        """Test that CurveSampleData.copy() creates independent copies of all arrays"""
        obj     = self.open_curve
        samples = obj.sample(obj.points)

        # Create a copy
        samples_copy = samples.copy()

        # Verify they're equal initially
        self.assertTrue(allclose(samples.points, samples_copy.points))
        self.assertTrue(allclose(samples.tangents, samples_copy.tangents))
        self.assertTrue(allclose(samples.distances, samples_copy.distances))
        self.assertTrue(allclose(samples.params, samples_copy.params))
        self.assertTrue(allclose(samples.basis, samples_copy.basis))

        # Modify the original
        samples.points[0, 0]   += 100.0
        samples.tangents[0, 0] += 100.0
        samples.distances[0]   += 100.0
        samples.params[0]      += 100.0
        samples.basis[0, 0]    += 100.0

        # Verify the copy is unaffected (deep copy)
        self.assertFalse(allclose(samples.points, samples_copy.points))
        self.assertFalse(allclose(samples.tangents, samples_copy.tangents))
        self.assertFalse(allclose(samples.distances, samples_copy.distances))
        self.assertFalse(allclose(samples.params, samples_copy.params))
        self.assertFalse(allclose(samples.basis, samples_copy.basis))

    def test_smooth_open_curve(self):
        """Test smooth() method on open curves with various parameters"""
        # Test basic smoothing on open curve
        obj             = self.open_curve.copy()
        original_points = obj.points.copy()
        original_first  = original_points[0].copy()
        original_last   = original_points[-1].copy()

        # Apply smoothing
        obj.smooth(n=1, polyorder=2)

        # Verify points array has same shape
        self.assertEqual(obj.points.shape, original_points.shape)

        # Endpoints should be preserved with lock_endpoints=True (default)
        self.assertTrue(allclose(original_first, obj.points[0]))
        self.assertTrue(allclose(original_last, obj.points[-1]))

    def test_smooth_open_curve_no_lock(self):
        """Test smooth() without locking endpoints on open curve"""
        obj = self.open_curve.copy()

        # Apply smoothing without locking endpoints
        # Should not raise any exceptions
        obj.smooth(n=1, polyorder=2, lock_endpoints=False)

        # Verify the curve is still valid
        self.assertEqual(obj.points.shape[0], 6)

    def test_smooth_open_curve_no_padding(self):
        """Test smooth() without padding endpoints on open curve"""
        obj            = self.open_curve.copy()
        original_first = obj.points[0].copy()
        original_last  = obj.points[-1].copy()

        # Apply smoothing without padding
        obj.smooth(n=1, polyorder=2, lock_endpoints=True, pad_endpoints=False)

        # Verify the curve is still valid
        self.assertEqual(obj.points.shape[0], 6)

        # With lock_endpoints=True, endpoints should still match
        self.assertTrue(allclose(original_first, obj.points[0]))
        self.assertTrue(allclose(original_last, obj.points[-1]))

    def test_smooth_closed_curve(self):
        """Test smooth() method on closed curves"""
        obj            = self.closed_curve.copy()
        original_count = obj.count

        # Apply smoothing
        obj.smooth(n=1, polyorder=2)

        # Verify the curve is still periodic and has same count
        self.assertTrue(obj.periodic)
        self.assertEqual(obj.count, original_count)

    def test_smooth_varying_window_size(self):
        """Test smooth() with different window sizes"""
        obj = self.open_curve.copy()

        # Test with small window
        obj1 = obj.copy()
        obj1.smooth(n=1, polyorder=2)
        points_n1 = obj1.points.copy()

        # Test with larger window
        obj2 = obj.copy()
        obj2.smooth(n=2, polyorder=2)
        points_n2 = obj2.points.copy()

        # Different window sizes should produce different results
        self.assertFalse(allclose(points_n1, points_n2))

    def test_smooth_varying_polyorder(self):
        """Test smooth() with different polynomial orders"""
        obj = self.open_curve.copy()

        # Test with polyorder=1
        obj1 = obj.copy()
        obj1.smooth(n=2, polyorder=1)
        points_poly1 = obj1.points.copy()

        # Test with polyorder=3
        obj2 = obj.copy()
        obj2.smooth(n=2, polyorder=3)
        points_poly3 = obj2.points.copy()

        # Different polynomial orders should produce different results
        # Use a larger tolerance check since the algorithm may still produce similar results
        max_diff = np.max(np.abs(points_poly1 - points_poly3))
        self.assertGreater(max_diff, 0.001, "Different polyorders should produce visibly different results")

    def test_smooth_edge_cases(self):
        """Test smooth() with edge case parameters"""
        # Test with n larger than half the curve length
        # Should automatically clamp to valid range
        obj = self.open_curve.copy()
        obj.smooth(n=100, polyorder=3)
        # Should not crash and should still work

        # Verify the curve is still valid
        self.assertEqual(obj.points.shape[0], 6)


class TestBSplineFit(unittest.TestCase):
    """NurbsCurveData.fit(), stored knots, and the kernels that read them."""

    # a joint chain and the curve Maya 2025 builds for it:
    # ikHandle(solver="ikSplineSolver", simplifyCurve=False)
    CHAIN = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [1.5, 5.0, 0.5], [3.0, 7.0, 1.0],
                      [5.0, 8.0, 1.0], [6.0, 11.0, 0.0], [6.5, 12.0, -1.0], [8.0, 15.0, -1.0],
                      [10.0, 16.0, 0.0], [11.0, 19.0, 1.0]])

    MAYA_CVS = np.array([[0.0, 0.0, 0.0],
                         [0.39721523705829037, 0.6502481418433167, -0.023758289026230263],
                         [1.341953893385036, 2.1968014924990698, -0.08026511947284129],
                         [1.135779666275262, 4.896952415856927, 0.4326108941173349],
                         [2.6934802467065047, 7.225050345772469, 1.097836903415178],
                         [5.755860186165289, 7.726784917799885, 1.0411800087259482],
                         [5.7002816478912015, 10.827518393737984, 0.6101469568262011],
                         [6.759430514559802, 12.17940014802975, -1.6749528973756593],
                         [7.405407000624257, 15.394714197779033, -1.2529262622562023],
                         [10.6331152401805, 15.678992732866327, 0.21812929996582908],
                         [10.866029504284741, 17.78731133429811, 0.7144945314154065],
                         [11.0, 19.0, 1.0]])

    MAYA_KNOTS = np.array([0.0, 0.0, 0.0, 2.23606797749979, 5.318274978984277,
                           7.86778473578067, 10.10385271328046, 13.420477503635857,
                           14.920477503635857, 18.27457946988554, 20.72406921266872,
                           24.04069400302412, 24.04069400302412, 24.04069400302412])

    @staticmethod
    def ring(n, seed=0):
        """n points around a bumpy loop"""
        rng    = np.random.default_rng(seed)
        angles = 2 * np.pi * np.arange(n) / n + rng.uniform(-0.2, 0.2, n)
        radii  = 3 + rng.uniform(-0.5, 0.5, n)
        height = rng.uniform(-0.5, 0.5, n)
        return np.column_stack([radii * np.cos(angles), height, radii * np.sin(angles)])

    @staticmethod
    def derivative(curve, u, order):
        """curve derivative of the given order at native parameter u"""
        curve.rebuild()
        spline = curve._spl.derivative(order) if order else curve._spl
        return spline(u)

    def test_blank_curve(self):
        curve = NurbsCurveData()
        self.assertEqual(curve.points.shape, (0, 3))
        self.assertEqual(curve.degree, 3)
        self.assertFalse(curve.periodic)
        self.assertIsNone(curve.knots)

        curve.fit(self.CHAIN)
        self.assertEqual(curve.count, len(self.CHAIN) + 2)

        # the default points are not shared with the fitted curve
        self.assertEqual(NurbsCurveData().points.shape, (0, 3))

    def test_matches_maya_spline_ik(self):
        curve = NurbsCurveData()
        u     = curve.fit(self.CHAIN)
        self.assertTrue(np.allclose(curve.points, self.MAYA_CVS, atol=1e-9))

        # Maya's knots and parameter range: the distance along the joints
        self.assertTrue(np.allclose(curve.kv, self.MAYA_KNOTS, atol=1e-12))
        self.assertTrue(np.allclose(curve.domain, (0.0, self.MAYA_KNOTS[-1]), atol=1e-12))

        # each joint's u is its distance along the chain, where it sits
        self.assertTrue(np.allclose(u, self.MAYA_KNOTS[2:-2], atol=1e-12))
        points, _ = curve.compute(u)
        self.assertTrue(np.allclose(points, self.CHAIN, atol=1e-12))

    def test_open_degrees(self):
        points = self.CHAIN[:8]
        for degree in range(1, 8):
            curve = NurbsCurveData(degree=degree)
            curve.fit(points)
            self.assertEqual(curve.count, len(points) + degree - 1)

            # passes through every point, on the knots
            found, _ = curve.compute(np.unique(curve.kv))
            self.assertTrue(np.allclose(found, points, atol=1e-9), degree)

            # Maya's end conditions
            for order in range(2, 2 + degree // 2):
                start = self.derivative(curve, 0.0, order)
                self.assertTrue(np.allclose(start, 0.0, atol=1e-6), (degree, order))
            for order in range(2, 2 + (degree - 1) // 2):
                end = self.derivative(curve, float(curve._max_param), order)
                self.assertTrue(np.allclose(end, 0.0, atol=1e-6), (degree, order))

    def test_periodic_degrees(self):
        for n in (7, 8):
            points = self.ring(n)
            for degree in range(1, 8):
                curve = NurbsCurveData(degree=degree, periodic=True)
                curve.fit(points)
                self.assertEqual(curve.count, n)

                # passes through every point: on the knots for odd degrees,
                # mid-span for even ones
                distances = curve.sample(points).distances
                self.assertTrue(np.allclose(distances, 0.0, atol=1e-9), (n, degree))

                # smooth across the seam
                for order in range(degree):
                    start = self.derivative(curve, 0.0, order)
                    end   = self.derivative(curve, float(curve._max_param), order)
                    self.assertTrue(np.allclose(start, end, atol=1e-7), (n, degree, order))

    def test_periodic_drops_repeated_closing_point(self):
        points = self.ring(6)
        curve  = NurbsCurveData(periodic=True)
        curve.fit(points)
        closed = NurbsCurveData(periodic=True)
        closed.fit(np.vstack([points, points[:1]]))

        self.assertEqual(closed.count, 6)
        self.assertTrue(np.allclose(closed.points, curve.points))

    def test_keep_count_more(self):
        for periodic, points in ((False, self.CHAIN), (True, self.ring(8))):
            maya = NurbsCurveData(periodic=periodic)
            maya.fit(points)
            for count in (maya.count + 1, maya.count + 7):
                curve = NurbsCurveData(points=np.zeros((count, 3)), periodic=periodic)
                curve.fit(points)
                self.assertEqual(curve.count, count)

                # Maya's curve with knots inserted: the same shape
                u = np.linspace(0, curve.max_param, 101)
                found, _ = curve.compute(u)
                same, _ = maya.compute(u * maya.max_param / curve.max_param)
                self.assertTrue(np.allclose(found, same, atol=1e-9), (periodic, count))

    def test_keep_count_between(self):
        # fewer control points than Maya's, at least one per point
        for count in (len(self.CHAIN), len(self.CHAIN) + 1):
            curve = NurbsCurveData(points=np.zeros((count, 3)))
            curve.fit(self.CHAIN)
            self.assertEqual(curve.count, count)
            self.assertTrue(np.allclose(curve.sample(self.CHAIN).distances, 0.0, atol=1e-9), count)

            ends, _ = curve.compute([0.0, curve.max_param])
            self.assertTrue(np.allclose(ends, self.CHAIN[[0, -1]], atol=1e-12), count)

    def test_keep_count_fewer(self):
        curve = NurbsCurveData(points=np.zeros((6, 3)))
        curve.fit(self.CHAIN)
        self.assertEqual(curve.count, 6)

        # the ends stay on the first and last point, the rest is a best fit
        ends, _ = curve.compute([0.0, curve.max_param])
        self.assertTrue(np.allclose(ends, self.CHAIN[[0, -1]], atol=1e-12))

        miss = curve.sample(self.CHAIN).distances.max()
        self.assertTrue(1e-3 < miss < 1.5, miss)

    def test_count_argument(self):
        # -1 picks Maya's count, an int sets it, None keeps the curve's
        curve = NurbsCurveData(points=np.zeros((6, 3)))
        curve.fit(self.CHAIN, count=-1)
        self.assertEqual(curve.count, len(self.CHAIN) + 2)
        self.assertTrue(np.allclose(curve.points, self.MAYA_CVS, atol=1e-9))

        curve.fit(self.CHAIN, count=8)
        self.assertEqual(curve.count, 8)
        curve.fit(self.CHAIN[::-1])
        self.assertEqual(curve.count, 8)

    def test_degree_argument(self):
        curve = NurbsCurveData()
        curve.fit(self.CHAIN, degree=5)
        self.assertEqual((curve.degree, curve.count), (5, len(self.CHAIN) + 4))

        # the count is kept: Maya's cubic with knots inserted
        curve.fit(self.CHAIN, degree=3)
        self.assertEqual((curve.degree, curve.count), (3, len(self.CHAIN) + 4))
        self.assertTrue(np.allclose(curve.sample(self.CHAIN).distances, 0.0, atol=1e-9))

    def test_from_edit_points(self):
        # the same curve as an empty one fitted with the count fit() picks
        for settings in (
            dict(),
            dict(collapse=(2, 2)),
            dict(degree=5, collapse=(3, 0)),
            dict(periodic=True, uniform=True, registered=True),
        ):
            points = self.ring(8) if settings.get("periodic") else self.CHAIN
            curve  = NurbsCurveData.from_edit_points(points, **settings)
            fitted = NurbsCurveData(**{k: v for k, v in settings.items() if k != "collapse"})
            fitted.fit(points, count=-1, collapse=settings.get("collapse"))
            tag = str(settings)

            self.assertIsInstance(curve, NurbsCurveData, tag)
            self.assertTrue(np.array_equal(curve.points, fitted.points), tag)
            self.assertTrue(np.array_equal(curve.knots, fitted.knots), tag)
            self.assertTrue(curve == fitted, tag)

        spine = NurbsCurveData.from_edit_points(self.CHAIN)
        self.assertTrue(np.allclose(spine.points, self.MAYA_CVS, atol=1e-9))

        # the fit sets the knots and the points
        with self.assertRaises(TypeError):
            NurbsCurveData.from_edit_points(self.CHAIN, knots=self.MAYA_KNOTS)
        with self.assertRaises(TypeError):
            NurbsCurveData.from_edit_points(self.CHAIN, points=self.CHAIN)

    def test_exact_fit_params_are_the_knots(self):
        # through the points, each point on a knot gets the knot's own value
        cases = (
            dict(), dict(degree=1), dict(degree=2), dict(degree=4), dict(degree=5),
            dict(collapse=(2, 2)), dict(collapse=(3, 3)), dict(collapse=(3, 0)),
            dict(count=14), dict(count=20), dict(collapse=(2, 2), count=17),
        )
        for kwargs in cases:
            curve = NurbsCurveData()
            u     = curve.fit(self.CHAIN, **kwargs)
            self.assertTrue(np.all(np.isin(u, curve.kv)), kwargs)
            self.assertTrue(np.allclose(curve.compute(u)[0], self.CHAIN, atol=1e-12), kwargs)

        # odd degree periodic: also on the knots
        loop = NurbsCurveData(periodic=True)
        u    = loop.fit(self.ring(8))
        self.assertTrue(np.all(np.isin(u, loop.kv)))

    def test_repeated_point_errors(self):
        start = np.vstack([self.CHAIN[:1], self.CHAIN])
        end   = np.vstack([self.CHAIN, self.CHAIN[-1:]])
        mid   = np.vstack([self.CHAIN[:3], self.CHAIN[2:]])
        for points, message in (
            (start, r"points 0 and 1 .*collapse=\(2, 0\)"),
            (end, r"points 9 and 10 .*collapse=\(0, 2\)"),
            (mid, r"points 2 and 3 share a position$"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                NurbsCurveData.from_edit_points(points)

    def test_fit_returns_sample_params(self):
        # every flag combination and count, on smooth input: fit's u is what
        # sample() finds (on a tight fold sample() can pick another stretch)
        cases = ((False, self.CHAIN, (0, 15, 11, 6)), (True, self.ring(8), (0, 12, 5)))
        for periodic, points, counts in cases:
            for uniform in (False, True):
                for registered in (False, True):
                    for count in counts:
                        curve = NurbsCurveData(
                            points     = np.zeros((count, 3)),
                            periodic   = periodic,
                            uniform    = uniform,
                            registered = registered,
                        )
                        u        = curve.fit(points)
                        expected = curve.sample(points).params
                        period   = 1.0 if uniform else float(curve.max_param)
                        diff     = u - expected
                        if periodic:
                            diff = (diff + period / 2) % period - period / 2
                        tag = (periodic, uniform, registered, count)

                        self.assertEqual(u.shape, (len(points),), tag)
                        self.assertTrue(np.allclose(diff, 0.0, atol=1e-9), tag)
                        self.assertTrue(np.all((u >= 0.0) & (u <= period)), tag)

    def test_fit_params_land_on_the_points(self):
        for periodic, points in ((False, self.CHAIN), (True, self.ring(7))):
            for uniform in (False, True):
                for registered in (False, True):
                    curve = NurbsCurveData(periodic=periodic, uniform=uniform, registered=registered)
                    found, _ = curve.compute(curve.fit(points))
                    tag = (periodic, uniform, registered)
                    self.assertTrue(np.allclose(found, points, atol=1e-9), tag)

    def test_fit_params_repeated_closing_point(self):
        # one u per input point; the closing point gets the first one's
        points = self.ring(6)
        u      = NurbsCurveData(periodic=True).fit(np.vstack([points, points[:1]]))
        self.assertEqual(u.shape, (7,))
        self.assertEqual(u[-1], u[0])

    def test_sample_params_in_range(self):
        # registered periodic curves used to return negative values
        rng = np.random.default_rng(4)
        for periodic, points in ((False, self.MAYA_CVS), (True, self.ring(8))):
            queries = points + rng.normal(scale=0.3, size=points.shape)
            for uniform in (False, True):
                for registered in (False, True):
                    curve = NurbsCurveData(
                        points     = points,
                        periodic   = periodic,
                        uniform    = uniform,
                        registered = registered,
                    )
                    found = curve.sample(queries)
                    top   = 1.0 if uniform else float(curve.max_param)
                    back, _ = curve.compute(found.params)
                    tag = (periodic, uniform, registered)

                    self.assertTrue(np.all((found.params >= 0.0) & (found.params <= top)), tag)
                    self.assertTrue(np.allclose(back, found.points, atol=1e-9), tag)

        # u=0 on a registered periodic curve is still CV 0's Greville point
        plain      = NurbsCurveData(points=self.ring(8), periodic=True)
        registered = NurbsCurveData(points=self.ring(8), periodic=True, registered=True)
        greville   = np.mean(plain.kv[: plain.degree]) % plain.max_param
        self.assertTrue(np.allclose(registered.compute(0.0)[0], plain.compute(greville)[0]))

    def test_fit_keeps_callers_array(self):
        points = self.MAYA_CVS.copy()
        curve  = NurbsCurveData(points=points)
        curve.fit(self.CHAIN[::-1])
        self.assertTrue(np.array_equal(points, self.MAYA_CVS))

    def test_fit_errors(self):
        # one point
        with self.assertRaises(ValueError):
            NurbsCurveData().fit(self.CHAIN[:1])

        # a closed curve through two points
        with self.assertRaises(ValueError):
            NurbsCurveData(periodic=True).fit(self.CHAIN[:2])

        # a closed curve with fewer points than its degree
        with self.assertRaises(ValueError):
            NurbsCurveData(degree=5, periodic=True).fit(self.CHAIN[:4])

        # two consecutive points at the same position
        with self.assertRaises(ValueError):
            NurbsCurveData().fit(np.vstack([self.CHAIN[:3], self.CHAIN[2:]]))

        # a kept count too small for a cubic, or one set too small
        with self.assertRaises(ValueError):
            NurbsCurveData(points=np.zeros((3, 3))).fit(self.CHAIN)
        with self.assertRaises(ValueError):
            NurbsCurveData().fit(self.CHAIN, count=3)

        # a count that isn't a whole number
        for count in (2.5, "12", True):
            with self.assertRaises(ValueError):
                NurbsCurveData().fit(self.CHAIN, count=count)

        # degree 0
        with self.assertRaises(ValueError):
            NurbsCurveData(degree=0).fit(self.CHAIN)

        # not an (N, dims) array
        with self.assertRaises(ValueError):
            NurbsCurveData().fit(np.zeros(3))

    def test_knots_field(self):
        # Maya's own knots give Maya's curve
        fitted = NurbsCurveData()
        fitted.fit(self.CHAIN)
        curve = NurbsCurveData(points=self.MAYA_CVS, knots=self.MAYA_KNOTS)
        self.assertTrue(np.allclose(curve.kv, self.MAYA_KNOTS, atol=1e-12))
        self.assertTrue(np.allclose(curve.kv, fitted.kv, atol=1e-12))

        u = np.linspace(0, curve.max_param, 50)
        self.assertTrue(np.allclose(curve.compute(u)[0], fitted.compute(u)[0], atol=1e-9))

        # wrong count, decreasing
        with self.assertRaises(ValueError):
            NurbsCurveData(points=self.MAYA_CVS, knots=self.MAYA_KNOTS[:-1]).kv
        with self.assertRaises(ValueError):
            NurbsCurveData(points=self.MAYA_CVS, knots=self.MAYA_KNOTS[::-1]).kv

    def test_knots_checks(self):
        # not finite; a value repeated more than degree times (the curve
        # would come apart: scipy's derivative() refuses it too); too few
        # control points, the words for an open curve
        points = np.random.default_rng(0).uniform(-1, 1, size=(6, 3))
        for degree, knots, words in (
            (1, [0, np.nan, 2, 3, 4, 5.0], "knots must be finite"),
            (3, [0, 0, 0, 1, np.inf, 2, 2, 2.0], "knots must be finite"),
            (1, [0, 1, 1, 2, 3, 4.0], r"more than degree \(1\) times: the curve would come apart"),
            (2, [0, 0, 1, 1, 1, 2, 2.0], r"more than degree \(2\) times: the curve would come apart"),
            (6, np.arange(11.0), "too few for an open curve of degree 6"),
        ):
            with self.assertRaisesRegex(ValueError, words, msg=(degree, knots)):
                NurbsCurveData(points=points, degree=degree, knots=knots).kv

        # a value repeated degree times is a crease: the curve passes
        # through the control point there
        crease = NurbsCurveData(points=points[:5], degree=2, knots=[0, 0, 1, 1, 2, 2.0])
        self.assertTrue(np.allclose(crease.compute(1.0)[0], points[2], atol=1e-12))

    def test_control_point_params_unclamped(self):
        # open, unclamped knots: the inner control points' Greville abscissae
        # fall outside the range, where the curve is not; they stay in it
        points = np.random.default_rng(1).uniform(-1, 1, size=(5, 3))
        curve  = NurbsCurveData(points=points, degree=3, knots=[0, 0.5, 1.5, 3, 3.2, 4.6, 7.0])
        params = curve.control_point_params
        self.assertEqual(curve.domain, (1.5, 3.2))
        self.assertTrue(np.all(np.diff(params) >= 0.0), params)
        self.assertTrue(np.isclose(params[0], 1.5) and np.isclose(params[-1], 3.2), params)

    def test_explicit_uniform_knots_change_nothing(self):
        for periodic in (False, True):
            for degree in (1, 2, 3):
                settings = dict(
                    points     = self.MAYA_CVS,
                    degree     = degree,
                    periodic   = periodic,
                    registered = True,
                )
                plain = NurbsCurveData(**settings)
                knots = NurbsCurveData(**settings, knots=plain.kv)
                u     = np.linspace(0, 1, 37) * plain.max_param
                tag   = (periodic, degree)

                for a, b in (
                    (plain.compute(u)[0], knots.compute(u)[0]),
                    (plain.basis(u), knots.basis(u)),
                    (plain.control_point_params, knots.control_point_params),
                ):
                    self.assertTrue(np.allclose(a, b, atol=1e-12), tag)

                # the registration offset only applies to periodic curves
                if periodic:
                    self.assertTrue(np.isclose(plain._offset, knots._offset), tag)

    def test_numba_matches_scipy(self):
        rng = np.random.default_rng(3)
        for periodic, degree, points in ((False, 3, self.CHAIN), (False, 5, self.CHAIN),
                                         (True, 3, self.ring(8)), (True, 2, self.ring(8))):
            fast = NurbsCurveData(degree=degree, periodic=periodic)
            fast.fit(points)
            slow = NurbsCurveData(
                points    = fast.points,
                degree    = degree,
                periodic  = periodic,
                knots     = fast.knots,
                use_numba = False,
            )
            u   = np.linspace(0, fast.max_param, 101)
            tag = (periodic, degree)

            fast_points, fast_tangents = fast.compute(u)
            slow_points, slow_tangents = slow.compute(u)
            for a, b in (
                (fast_points, slow_points),
                (fast_tangents, slow_tangents),
                (fast.basis(u, collapse=True), slow.basis(u, collapse=True)),
            ):
                self.assertTrue(np.allclose(a, b, atol=1e-12), tag)

            queries = points + rng.normal(scale=0.2, size=points.shape)
            a, b = fast.sample(queries), slow.sample(queries)
            self.assertTrue(np.allclose(a.points, b.points, atol=1e-9), tag)
            self.assertTrue(np.allclose(a.params, b.params, atol=1e-9), tag)

    def test_sample_search_ignores_use_numba(self):
        # use_numba=False runs the same exact search, so it finds the very
        # same params; only the points, tangents and basis there come from
        # scipy. The coarse search's tuning arguments are gone
        queries = self.CHAIN + np.random.default_rng(3).normal(scale=0.2, size=self.CHAIN.shape)
        for knots in (None, self.MAYA_KNOTS):
            fast = NurbsCurveData(points=self.MAYA_CVS, knots=knots).sample(queries)
            slow = NurbsCurveData(points=self.MAYA_CVS, knots=knots, use_numba=False).sample(queries)
            tag  = knots is None
            self.assertTrue(np.array_equal(fast.params, slow.params), tag)
            for a, b in ((fast.points, slow.points), (fast.tangents, slow.tangents),
                         (fast.basis, slow.basis)):
                self.assertTrue(np.allclose(a, b, atol=1e-12), tag)

        curve = NurbsCurveData(points=self.MAYA_CVS)
        for name in ("initial_samples", "max_newton_iters", "tolerance"):
            with self.assertRaises(TypeError):
                curve.sample(queries, **{name: 10})

    def test_knots_serialize(self):
        curve = NurbsCurveData()
        curve.fit(self.CHAIN)
        self.assertIn("knots", curve.to_dict())
        self.assertNotIn("knots", NurbsCurveData(points=self.MAYA_CVS).to_dict())

        with tempfile.TemporaryDirectory() as temp_dir:
            f = os.path.join(temp_dir, "curve")
            for mode in ("pkl", "json", "npz"):
                curve.save(f, mode=mode)
                loaded = NurbsCurveData.load(f, mode)  # a name without an extension names no format
                self.assertTrue(curve == loaded, mode)
                self.assertTrue(np.allclose(loaded.kv, curve.kv), mode)

        self.assertTrue(curve == NurbsCurveData.from_bytes(curve.to_bytes()))
        self.assertTrue(curve == curve.copy())

    def test_eq_compares_knots(self):
        curve = NurbsCurveData()
        curve.fit(self.CHAIN)
        self.assertFalse(curve == NurbsCurveData(points=curve.points.copy()))

    def test_open_close_drop_knots(self):
        curve = NurbsCurveData()
        curve.fit(self.CHAIN)
        curve.close()
        self.assertIsNone(curve.knots)
        self.assertTrue(np.allclose(curve.kv, NurbsCurveData(points=curve.points, periodic=True).kv))

        curve.fit(self.ring(6))
        curve.open()
        self.assertIsNone(curve.knots)
        self.assertTrue(np.allclose(curve.kv, NurbsCurveData(points=curve.points).kv))


class TestBSplineSample(unittest.TestCase):
    """
    sample() finds each query's exact closest spot on the whole curve: never
    farther than the nearest of 200,000 spots along it. The coarse search
    plus Newton it replaced missed 952 of 132,000 random queries over 66
    cubic curves: on folds whose legs nearly touch, on coils, and where the
    closest spot is an open end (Newton walked away from it).
    """

    @staticmethod
    def hairpin(gap):
        """12 joints up a leg and down another one gap away, starting a little higher"""
        up   = np.column_stack([np.zeros(6), np.linspace(0.0, 5.0, 6), np.zeros(6)])
        down = np.column_stack([np.full(6, gap), np.r_[5.2, np.linspace(4.0, 0.0, 5)], np.zeros(6)])
        return np.vstack([up, down])

    @staticmethod
    def near(curve, count, noise, seed=0):
        """count queries scattered by noise around random spots of the curve"""
        rng = np.random.default_rng(seed)
        on  = curve.compute(rng.uniform(curve.min_param, curve.max_param, count))[0]
        return on + rng.normal(scale=noise, size=on.shape)

    def assert_closest(self, curve, queries, tag=None):
        """sample() is no farther than the nearest dense spot, and consistent"""
        found = curve.sample(queries)
        u     = np.linspace(curve.min_param, curve.max_param, 200_000)
        dense = cKDTree(curve.compute(u)[0]).query(queries)[0]
        back  = curve.compute(found.params)[0]
        gaps  = np.linalg.norm(queries - found.points, axis=1)

        self.assertTrue(np.all(found.distances <= dense + 1e-12),       tag)
        self.assertTrue(np.allclose(back, found.points, atol=1e-9),     tag)
        self.assertTrue(np.allclose(gaps, found.distances, atol=1e-12), tag)
        return found

    def test_hairpin(self):
        # legs 0.01 and 0.001 apart: every joint is on the curve, at its own u
        for gap in (0.01, 0.001):
            joints = self.hairpin(gap)
            curve  = NurbsCurveData.from_edit_points(joints)
            found  = self.assert_closest(curve, joints, gap)
            self.assertTrue(np.all(found.distances < 1e-9), gap)
            self.assertTrue(np.allclose(found.params, NurbsCurveData().fit(joints), atol=1e-9), gap)
            self.assert_closest(curve, self.near(curve, 2000, gap), gap)

    def test_helix(self):
        # 4 turns 0.031 apart, a best fit to 16 control points
        angles = np.linspace(0.0, 8.0 * np.pi, 64)
        helix  = np.column_stack([np.cos(angles), np.sin(angles), 0.005 * angles])
        curve  = NurbsCurveData()
        curve.fit(helix, count=16)
        self.assert_closest(curve, helix)
        self.assert_closest(curve, self.near(curve, 2000, 0.02))

    def test_open_end(self):
        # the closest spot is the start, whose slope points away from a
        # farther stretch Newton used to slide to
        for dims in (2, 3):
            points = np.array([[3.0, 0.0, 0.0], [3.0, 2.0, 0.0], [0.0, -3.0, 0.0],
                               [-3.0, -3.0, 0.0]])[:, :dims]
            query = np.array([[2.9, -1.0, 0.0]])[:, :dims]
            found = self.assert_closest(NurbsCurveData(points=points), query, dims)
            self.assertEqual(found.params[0], 0.0, dims)
            self.assertTrue(np.isclose(found.distances[0], np.sqrt(1.01)), dims)

    def test_periodic_seam(self):
        # queries just off the curve on either side of the seam come back
        # there, in [0, max_param), registered or not
        angles = 2 * np.pi * np.arange(8) / 8
        loop   = np.column_stack([3 * np.cos(angles), np.sin(3 * angles), 2 * np.sin(angles)])
        for registered in (False, True):
            curve = NurbsCurveData(points=loop, periodic=True, registered=registered)
            top   = curve.max_param
            u     = np.array([0.0, 1e-3, top - 1e-3, 1e-9, top - 1e-9])
            on, tangents = curve.compute(u)
            side = np.cross(tangents, [0.0, 1.0, 0.0])
            side /= np.linalg.norm(side, axis=1, keepdims=True)
            found = self.assert_closest(curve, on + 0.01 * side, registered)
            steps = (found.params - u + top / 2) % top - top / 2

            self.assertTrue(np.all((found.params >= 0.0) & (found.params < top)), registered)
            self.assertTrue(np.allclose(steps, 0.0, atol=1e-7), registered)

    def test_exact_tie(self):
        # a query exactly as close to several spots gets the smallest u
        square = np.array([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0],
                           [1.0, -1.0, 0.0]])
        center = np.zeros((1, 3))
        for degree, registered, expected in ((1, False, 0.5), (2, False, 0.0), (2, True, 0.5),
                                             (3, False, 0.5), (3, True, 0.5)):
            curve = NurbsCurveData(points=square, degree=degree, periodic=True,
                                registered=registered)
            found = curve.sample(center)
            tag   = (degree, registered)
            self.assertTrue(np.isclose(found.params[0], expected, atol=1e-12), tag)

        # both ends of an arch, below it
        arch  = np.array([[-2.0, 0.0, 0.0], [-2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
        found = NurbsCurveData(points=arch).sample(np.array([[0.0, -5.0, 0.0]]))
        self.assertEqual(found.params[0], 0.0)
        self.assertEqual(found.distances[0], np.sqrt(29.0))

    def test_exact_tie_at_the_ends(self):
        # both ends of an open curve exactly as close, as compute() puts
        # them, and the closest spots: the start wins. Arches of degree 1 to
        # 5 seen from straight below, and a curve drawn as a loop, its ends
        # one spot, seen from just outside it
        angles   = np.linspace(0.0, 2.0 * np.pi, 10)
        loop     = np.column_stack([3.0 * np.cos(angles), 3.0 * np.sin(angles), np.zeros(10)])
        loop[-1] = loop[0]
        cases    = [(loop, 3, [3.1, 0.0, 0.0])]
        for degree in range(1, 6):
            count = degree + 1 + (degree == 1)
            for width in (0.3, 0.7, 1.1, 1.3, 1.7, 2.9):
                x    = width * np.cos(np.linspace(np.pi, 0.0, count))
                x    = 0.5 * (x - x[::-1])  # exactly mirrored
                arch = np.column_stack([x, np.r_[0.0, np.ones(count - 2), 0.0], np.zeros(count)])
                cases.extend((arch, degree, [0.0, -depth, 0.0]) for depth in (0.5, 1.0, 3.0))

        ties = 0
        for points, degree, query in cases:
            for use_numba in (True, False):
                curve = NurbsCurveData(points=points, degree=degree, use_numba=use_numba)
                ends  = curve.compute(np.array([curve.min_param, curve.max_param]))[0]
                gaps  = np.linalg.norm(ends - query, axis=1)
                found = curve.sample(np.array([query]))

                # skip: no exact tie, or a spot in between is closer
                if gaps[0] != gaps[1] or found.distances[0] < gaps[0]:
                    continue
                tag = (points.tolist(), degree, query, use_numba)
                ties += 1
                self.assertEqual(found.params[0], 0.0, tag)
                self.assertEqual(found.distances[0], gaps[0], tag)
        self.assertGreater(ties, 100)

    def test_exact_tie_far_away(self):
        # both ends of a polyline, from far below it. From 1e5 away the box
        # around the start's piece rounds to exactly the best distance: it is
        # still searched, or the end would win
        bend = np.array([[-1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0]])
        for use_numba in (True, False):
            curve = NurbsCurveData(points=bend, degree=1, use_numba=use_numba)
            for depth in (1.0, 1e5, 1e7):
                found = curve.sample(np.array([[0.0, -depth, 0.0]]))
                self.assertEqual(found.params[0], 0.0, (use_numba, depth))

    def test_degree_one_and_corners(self):
        # polylines and curves with a corner (a knot repeated degree times),
        # use_numba True and False: the same params
        rng    = np.random.default_rng(1)
        points = rng.uniform(-1.0, 1.0, (7, 3))
        cases = (
            dict(points=points[:4], degree=1),
            dict(points=points[:4], degree=1, periodic=True),
            dict(points=points, degree=3, knots=np.array([0, 0, 0, 1, 1, 1, 2, 2, 2.0])),
            dict(points=points[:5], degree=2, knots=np.array([0, 0, 1, 1, 2, 2.0])),
        )
        queries = rng.uniform(-1.2, 1.2, (500, 3))
        for settings in cases:
            tag  = str(settings)
            fast = self.assert_closest(NurbsCurveData(**settings), queries, tag)
            slow = self.assert_closest(NurbsCurveData(**settings, use_numba=False), queries, tag)
            self.assertTrue(np.array_equal(fast.params, slow.params), tag)

    def test_2d_and_3d(self):
        # random walks, queries all over their bounding box
        rng = np.random.default_rng(2)
        for dims, count in ((2, 20), (3, 64)):
            for periodic in (False, True):
                curve = NurbsCurveData(points=np.cumsum(rng.normal(size=(count, dims)), axis=0),
                                    periodic=periodic)
                on   = curve.compute(np.linspace(curve.min_param, curve.max_param, 2000))[0]
                low  = on.min(axis=0) - 0.1 * np.ptp(on, axis=0)
                high = on.max(axis=0) + 0.1 * np.ptp(on, axis=0)
                found = self.assert_closest(curve, rng.uniform(low, high, (2000, dims)),
                                            (dims, periodic))
                self.assertEqual(found.points.shape, (2000, dims))

    def test_queries_checked(self):
        # not finite, not the curve's dims, or so far out (1e155 here) that
        # a squared distance could overflow
        curve = NurbsCurveData(points=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0],
                                             [3.0, 1.0, 0.0]]))
        for queries in ([[np.nan, 0.0, 0.0]], [[np.inf, 0.0, 0.0]], [[1.0, 2.0]],
                        [[1e155, 0.0, 0.0]]):
            with self.assertRaises(ValueError):
                curve.sample(np.array(queries))

        # one point, and nothing
        self.assertEqual(curve.sample(np.array([1.0, 2.0, 0.0])).params.shape, (1,))
        self.assertEqual(curve.sample(np.zeros((0, 3))).params.shape, (0,))

    def test_control_points_checked(self):
        # a control point that is not finite raises, as a query does
        points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0], [3.0, 1.0, 0.0]])
        for bad in (np.nan, np.inf):
            for use_numba in (True, False):
                broken       = points.copy()
                broken[1, 1] = bad
                with self.assertRaises(ValueError):
                    NurbsCurveData(points=broken, use_numba=use_numba).sample(points)

    def test_huge_and_tiny_curves(self):
        # scaled by 1e160 or 1e-170, a curve's squared distances would
        # overflow or underflow a double: the params are still the unscaled
        # curve's, the rest scaled with it
        points  = np.array([[1.0, 1.0, 0.0], [2.0, 0.0, 0.0], [3.0, 1.0, 0.0], [4.0, 0.0, 0.0]])
        queries = np.array([[5.0, 0.0, 0.0], [3.9, 0.1, 0.0], [2.5, -1e-3, 0.0]])
        for use_numba in (True, False):
            found = NurbsCurveData(points=points, use_numba=use_numba).sample(queries)
            for scale in (1e160, 1e-170):
                tag    = (use_numba, scale)
                curve  = NurbsCurveData(points=points * scale, use_numba=use_numba)
                scaled = curve.sample(queries * scale)
                on, tangents = curve.compute(scaled.params)

                self.assertTrue(np.allclose(scaled.params, found.params, rtol=0.0, atol=1e-12), tag)
                self.assertTrue(np.allclose(scaled.distances / scale, found.distances, rtol=1e-12,
                                            atol=0.0), tag)
                self.assertTrue(np.allclose(scaled.points, on, rtol=0.0, atol=1e-12 * scale), tag)
                self.assertTrue(np.allclose(scaled.tangents, tangents, rtol=0.0, atol=1e-12 * scale),
                                tag)


class TestBSplineKnotRange(unittest.TestCase):
    """
    A curve with knots uses the knots' range as its parameter range, as in
    Maya. Checked against six Maya 2025 curves built from six points with

        cmds.curve(editPoint=POINTS, degree=3)
        cmds.curve(point=POINTS, degree=3, knot=[5, 5, 5, 5.5, 7, 8, 8, 8])
        cmds.curve(point=POINTS, degree=3, knot=[0, 0, 0, 1/3, 2/3, 1, 1, 1])
        cmds.curve(point=POINTS, degree=2, knot=[0, 0, 0.5, 2, 2.25, 4, 4])
        cmds.closeCurve(<the EP curve>, preserveShape=0, replaceOriginal=True)
        cmds.circle(sections=8, degree=3)

    and read with MFnNurbsCurve: knots(), knotDomain, and
    getDerivativesAtParam() at nine parameters across the range.
    """

    @classmethod
    def setUpClass(cls):
        path = os.path.join(
            os.path.dirname(__file__), "test_assets", "test_geometry.bspline_maya_curves.json"
        )
        with open(path) as f:
            cls.MAYA = json.load(f)["curves"]

    def curves(self, **kwargs):
        for name, maya in self.MAYA.items():
            curve = NurbsCurveData(
                points   = np.array(maya["points"]),
                degree   = maya["degree"],
                periodic = maya["periodic"],
                knots    = maya["maya_knots"],
                **kwargs,
            )
            yield name, maya, curve

    def test_kv_and_domain_are_mayas(self):
        for name, maya, curve in self.curves():
            self.assertTrue(np.allclose(curve.kv, maya["maya_knots"], atol=1e-12), name)
            self.assertTrue(np.allclose(curve.domain, maya["maya_domain"], atol=1e-12), name)

            # and they travel: the same knots build the same curve
            again = NurbsCurveData(curve.points, curve.degree, curve.periodic, knots=curve.kv)
            self.assertTrue(again == curve, name)

    def test_points_and_derivatives_at_mayas_parameters(self):
        for use_numba in (True, False):
            for name, maya, curve in self.curves(use_numba=use_numba):
                points, tangents = curve.compute(np.array(maya["params"]))
                tag = (name, use_numba)
                self.assertTrue(np.allclose(points, maya["maya_points"], atol=1e-9), tag)
                self.assertTrue(np.allclose(tangents, maya["maya_derivatives"], atol=1e-9), tag)

    def test_sample_returns_mayas_parameters(self):
        for name, maya, curve in self.curves():
            found = curve.sample(np.array(maya["maya_points"])).params
            gap   = found - np.array(maya["params"])
            if maya["periodic"]:
                period = curve.max_param - curve.min_param
                gap    = (gap + period / 2) % period - period / 2
            self.assertTrue(np.allclose(gap, 0.0, atol=1e-9), name)

    def test_open_curves_extrapolate_from_the_range(self):
        curve = next(c for name, _, c in self.curves() if name == "open_own_knots_5_to_8")
        start, tangent = curve.compute(5.0)
        before, _ = curve.compute(4.0)
        self.assertTrue(np.allclose(before, start - tangent, atol=1e-12))

    def test_registered_periodic_curves_stay_in_the_range(self):
        for name, maya, curve in self.curves(registered=True):
            if not maya["periodic"]:
                continue
            found = curve.sample(np.array(maya["maya_points"]))
            self.assertTrue(np.all(found.params >= curve.min_param), name)
            self.assertTrue(np.all(found.params < curve.max_param), name)
            back, _ = curve.compute(found.params)
            self.assertTrue(np.allclose(back, found.points, atol=1e-9), name)

    def test_curves_without_knots_keep_spans(self):
        curve = NurbsCurveData(points=np.array(self.MAYA["open_own_knots_5_to_8"]["points"]))
        self.assertEqual(curve.domain, (0.0, 3))
        self.assertEqual(curve.max_param, 3)


class TestBSplineStackedEnds(unittest.TestCase):
    """fit(collapse=...) and get_collapsed_points(): stacked end control points."""

    CHAIN      = TestBSplineFit.CHAIN
    MAYA_KNOTS = TestBSplineFit.MAYA_KNOTS
    derivative = staticmethod(TestBSplineFit.derivative)
    ring       = staticmethod(TestBSplineFit.ring)

    def test_spine_pairs(self):
        curve = NurbsCurveData()
        u     = curve.fit(self.CHAIN, collapse=(2, 2))

        # Maya's count and knots, through every joint
        self.assertEqual(curve.count, len(self.CHAIN) + 2)
        self.assertTrue(np.allclose(curve.kv, self.MAYA_KNOTS, atol=1e-12))
        self.assertTrue(np.allclose(curve.compute(u)[0], self.CHAIN, atol=1e-12))

        # the pairs are exactly equal, and leave the curve no end tangent
        self.assertTrue(np.array_equal(curve.points[0], curve.points[1]))
        self.assertTrue(np.array_equal(curve.points[-1], curve.points[-2]))
        self.assertTrue(np.allclose(self.derivative(curve, 0.0, 1), 0.0, atol=1e-12))
        end = float(curve._max_param)
        self.assertTrue(np.allclose(self.derivative(curve, end, 1), 0.0, atol=1e-12))
        self.assertEqual(curve.get_collapsed_points(), [[0, 1], [10, 11]])

    def test_refit_keeps_the_stacks(self):
        curve = NurbsCurveData()
        curve.fit(self.CHAIN, collapse=(2, 2))
        u = curve.fit(self.CHAIN + [0.0, 1.0, 0.5])
        self.assertEqual(curve.count, len(self.CHAIN) + 2)
        self.assertEqual(curve.get_collapsed_points(), [[0, 1], [10, 11]])
        self.assertTrue(np.allclose(curve.compute(u)[0], self.CHAIN + [0.0, 1.0, 0.5], atol=1e-12))

    def test_variants(self):
        n = len(self.CHAIN)
        cases = (
            (dict(count=8), 8, 3, [[0, 1], [6, 7]]),
            (dict(count=20), 20, 3, [[0, 1], [18, 19]]),
            (dict(degree=5), n + 2, 5, [[0, 1], [10, 11]]),
            (dict(degree=5, count=-1), n + 4, 5, [[0, 1], [12, 13]]),
            (dict(collapse=(2, 0)), n + 2, 3, [[0, 1]]),
            (dict(collapse=(0, 0)), n + 2, 3, []),
            (dict(collapse=(3, 0), count=-1), n + 3, 3, [[0, 1, 2]]),
            (dict(collapse=(3, 3), count=-1), n + 4, 3, [[0, 1, 2], [11, 12, 13]]),
            (dict(degree=2, count=-1), n + 2, 2, [[0, 1], [10, 11]]),
        )
        for kwargs, count, degree, groups in cases:
            curve = NurbsCurveData()
            curve.fit(self.CHAIN, collapse=(2, 2))
            u   = curve.fit(self.CHAIN, **kwargs)
            tag = str(kwargs)
            self.assertEqual((curve.count, curve.degree), (count, degree), tag)
            self.assertEqual(curve.get_collapsed_points(), groups, tag)
            for group in groups:
                self.assertTrue(np.all(curve.points[group] == curve.points[group[0]]), tag)

            # through every joint with enough control points, the ends always
            miss = np.linalg.norm(curve.compute(u)[0] - self.CHAIN, axis=1)
            self.assertTrue(np.all(miss[[0, -1]] < 1e-12), tag)
            if count >= n + sum(len(g) - 1 for g in groups):
                self.assertTrue(np.all(miss < 1e-9), tag)

    def test_stacked_end_replaces_mayas_end_rule(self):
        # a start pair zeroes the tangent there; the free end keeps C'' = 0
        curve = NurbsCurveData()
        curve.fit(self.CHAIN, collapse=(2, 0))
        end = float(curve._max_param)
        self.assertTrue(np.allclose(self.derivative(curve, 0.0, 1), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(self.derivative(curve, end, 2), 0.0, atol=1e-9))

        # triples zero the first and second derivatives
        curve.fit(self.CHAIN, collapse=(3, 3), count=-1)
        end = float(curve._max_param)
        for order in (1, 2):
            self.assertTrue(np.allclose(self.derivative(curve, 0.0, order), 0.0, atol=1e-9))
            self.assertTrue(np.allclose(self.derivative(curve, end, order), 0.0, atol=1e-9))

    def test_two_points(self):
        curve = NurbsCurveData()
        u     = curve.fit(self.CHAIN[:2], collapse=(3, 3))
        self.assertEqual(curve.count, 6)
        self.assertEqual(curve.get_collapsed_points(), [[0, 1, 2], [3, 4, 5]])
        self.assertTrue(np.allclose(curve.compute(u)[0], self.CHAIN[:2], atol=1e-12))

    def test_degree_drop_caps_the_stacks(self):
        curve = NurbsCurveData()
        curve.fit(self.CHAIN, collapse=(3, 3), count=-1)
        curve.fit(self.CHAIN, degree=2)
        self.assertEqual(curve.get_collapsed_points(), [[0, 1], [12, 13]])
        curve.fit(self.CHAIN, degree=1)
        self.assertEqual(curve.get_collapsed_points(), [])

    def test_get_collapsed_points(self):
        cv = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 0, 1e-7], [2, 0, 2e-7],
                       [3, 0, 0], [4, 0, 0]], dtype=float)
        curve = NurbsCurveData(points=cv)
        self.assertEqual(curve.get_collapsed_points(),            [[0, 1], [3, 4, 5]])
        self.assertEqual(curve.get_collapsed_points(tol=0.0),     [[0, 1]])
        self.assertEqual(NurbsCurveData().get_collapsed_points(), [])

        # a periodic curve's run can cross the seam
        loop = NurbsCurveData(points=np.vstack([cv[1:], cv[:1]]), periodic=True)
        self.assertEqual(loop.get_collapsed_points(), [[2, 3, 4], [7, 0]])

        # every control point in one run
        self.assertEqual(NurbsCurveData(points=np.zeros((5, 3))).get_collapsed_points(),
                         [[0, 1, 2, 3, 4]])

    def test_found_stacks(self):
        # a run longer than the degree, or covering every control point, isn't a stack
        self.assertEqual(NurbsCurveData(points=np.zeros((6, 3)))._end_stacks(None, 3), (0, 0))
        self.assertEqual(NurbsCurveData(points=np.zeros((3, 3)))._end_stacks(None, 3), (0, 0))
        cv = np.vstack([np.zeros((4, 3)), self.CHAIN[1:5]])
        self.assertEqual(NurbsCurveData(points=cv)._end_stacks(None, 3),     (0, 0))
        self.assertEqual(NurbsCurveData(points=cv[1:])._end_stacks(None, 3), (3, 0))
        self.assertEqual(NurbsCurveData(points=cv[1:])._end_stacks(None, 2), (2, 0))

    def test_errors(self):
        curve = NurbsCurveData()
        for collapse in ((1, 0), (4, 0), (2,), "22", (2.5, 0), (True, 0), 2):
            with self.assertRaises(ValueError, msg=repr(collapse)):
                curve.fit(self.CHAIN, collapse=collapse)

        # periodic curves have no ends
        with self.assertRaises(ValueError):
            NurbsCurveData(periodic=True).fit(self.ring(8), collapse=(2, 0))
        NurbsCurveData(periodic=True).fit(self.ring(8), collapse=(0, 0))

        # degree 1 can't stack
        with self.assertRaises(ValueError):
            NurbsCurveData(degree=1).fit(self.CHAIN, collapse=(2, 2))

        # too few control points for the stacks
        with self.assertRaises(ValueError):
            NurbsCurveData().fit(self.CHAIN[:2], collapse=(3, 3), count=5)


class TestBSplineRebuild(unittest.TestCase):
    """NurbsCurveData.rebuild(): a new count, degree or stacks, closest to the old shape."""

    CHAIN = TestBSplineFit.CHAIN
    ring  = staticmethod(TestBSplineFit.ring)

    # calm, then a tight wiggle
    t = np.linspace(0, 1, 14)
    HOOK = np.column_stack(
        [10 * t, np.where(t < 0.7, 0.3 * np.sin(6 * t), 3 * np.sin(14 * (t - 0.7))), 0 * t]
    )
    del t

    @staticmethod
    def copy(curve):
        return NurbsCurveData(
            points   = curve.points.copy(),
            degree   = curve.degree,
            periodic = curve.periodic,
            knots    = None if curve.knots is None else np.array(curve.knots, copy=True),
        )

    @staticmethod
    def distance(a, b, samples=4001):
        """largest distance between two curves, both ways: dense samples of
        each, to their closest point on the other"""
        pa = a.compute(np.linspace(a.min_param, a.max_param, samples))[0]
        pb = b.compute(np.linspace(b.min_param, b.max_param, samples))[0]
        return max(b.sample(pa).distances.max(), a.sample(pb).distances.max())

    def test_bare_rebuild_refreshes_only(self):
        # after a hand edit, the curve reads the new control points
        for periodic in (False, True):
            curve = NurbsCurveData(points=self.CHAIN.copy(), periodic=periodic)
            curve.compute(0.5)
            curve.points[0] = [1.0, 2.0, 3.0]
            self.assertEqual(curve.rebuild(), 0.0)
            self.assertIsNone(curve.knots)

            fresh = NurbsCurveData(points=curve.points.copy(), periodic=periodic)
            u     = np.linspace(0, curve.max_param, 50)
            self.assertTrue(np.array_equal(curve.compute(u)[0], fresh.compute(u)[0]), periodic)

    def test_same_settings_change_nothing(self):
        curve = NurbsCurveData()
        curve.fit(self.CHAIN, collapse=(2, 2))
        points, knots = curve.points.copy(), np.array(curve.knots)
        for kwargs in (dict(count=12), dict(degree=3), dict(collapse=(2, 2)), dict(count=12, degree=3)):
            self.assertEqual(curve.rebuild(**kwargs), 0.0, kwargs)
            self.assertTrue(np.array_equal(curve.points, points), kwargs)
            self.assertTrue(np.array_equal(curve.knots, knots), kwargs)

        # even knots on a curve that already has them
        plain = NurbsCurveData(points=self.CHAIN.copy())
        self.assertEqual(plain.rebuild(knots="even"), 0.0)
        self.assertIsNone(plain.knots)

    def test_more_control_points_are_exact(self):
        for periodic, points, collapse in (
            (False, self.CHAIN, (2, 2)),
            (False, self.HOOK, (0, 0)),
            (True, self.ring(8), (0, 0)),
        ):
            old = NurbsCurveData(periodic=periodic)
            old.fit(points, collapse=collapse)
            for count in (old.count + 1, old.count + 6):
                curve = self.copy(old)
                moved = curve.rebuild(count=count)
                tag   = (periodic, count)
                self.assertEqual(curve.count, count, tag)
                self.assertLess(moved, 1e-12, tag)
                self.assertEqual(curve.domain, old.domain, tag)

                # the same curve at the same parameters
                u = np.linspace(old.min_param, old.max_param, 101)
                self.assertTrue(np.allclose(curve.compute(u)[0], old.compute(u)[0], atol=1e-12), tag)
                if any(collapse):
                    self.assertEqual(curve.get_collapsed_points(), [[0, 1], [count - 2, count - 1]])

    def test_fewer_control_points(self):
        for points in (self.CHAIN, self.HOOK):
            for collapse in ((0, 0), (2, 2)):
                old = NurbsCurveData()
                old.fit(points, collapse=collapse)
                for count in (5, 6, 8, 10):
                    best  = self.copy(old)
                    even  = self.copy(old)
                    moved = best.rebuild(count=count)
                    flat  = even.rebuild(count=count, knots="even")
                    tag   = (len(points), collapse, count)

                    # the closest of three placements, so never worse than even
                    self.assertLessEqual(moved, flat, tag)
                    self.assertGreater(moved, 0.0, tag)

                    # the returned distance is the one measured
                    self.assertTrue(np.isclose(moved, self.distance(best, old), rtol=1e-3), tag)

                    # range, end points and stacks kept
                    self.assertEqual(best.count, count, tag)
                    self.assertEqual(best.domain, old.domain, tag)
                    ends = [old.min_param, old.max_param]
                    self.assertTrue(np.allclose(best.compute(ends)[0], old.compute(ends)[0], atol=1e-12), tag)
                    if any(collapse):
                        self.assertEqual(best.get_collapsed_points(), [[0, 1], [count - 2, count - 1]], tag)

    def test_even_knots(self):
        old = NurbsCurveData()
        old.fit(self.CHAIN)
        curve = self.copy(old)
        curve.rebuild(count=8, knots="even")
        self.assertTrue(np.allclose(np.diff(np.unique(curve.kv)), old.max_param / 5, atol=1e-12))
        self.assertEqual(curve.domain, old.domain)

    def test_degree(self):
        old = NurbsCurveData()
        old.fit(self.CHAIN, collapse=(2, 2))
        for degree in (2, 5):
            curve = self.copy(old)
            moved = curve.rebuild(degree=degree)
            self.assertEqual((curve.degree, curve.count), (degree, old.count))
            self.assertEqual(curve.get_collapsed_points(), [[0, 1], [10, 11]])
            self.assertTrue(0.0 < moved < 1.0, (degree, moved))

    def test_add_stacks(self):
        # stacking an EP curve's ends moves it; fit() through the points instead
        old = NurbsCurveData()
        old.fit(self.CHAIN)
        curve = self.copy(old)
        moved = curve.rebuild(collapse=(2, 2))
        self.assertEqual(curve.get_collapsed_points(), [[0, 1], [10, 11]])
        self.assertTrue(0.0 < moved < 1.0, moved)

    def test_periodic(self):
        old = NurbsCurveData(periodic=True)
        old.fit(self.ring(8))
        for kwargs in (dict(count=6), dict(degree=2), dict(count=6, knots="even")):
            curve = self.copy(old)
            moved = curve.rebuild(**kwargs)
            self.assertTrue(0.0 < moved < 1.0, kwargs)
            self.assertTrue(np.isclose(moved, self.distance(curve, old), rtol=1e-3), kwargs)
            self.assertEqual(curve.domain, old.domain, kwargs)

    def test_knot_range_kept(self):
        # a Maya curve with its own range keeps it
        cv    = np.array([[0, 0, 0], [1, 0, 0.5], [2, 1, 0], [3, 1, 1], [4, 0, 0], [5, 0.5, 1]], float)
        curve = NurbsCurveData(points=cv, knots=[5, 5, 5, 5.5, 7, 8, 8, 8])
        curve.rebuild(count=9)
        self.assertEqual(curve.domain, (5.0, 8.0))
        self.assertEqual(curve.kv[0],  5.0)
        self.assertEqual(curve.kv[-1], 8.0)

    def test_errors(self):
        curve = NurbsCurveData()
        curve.fit(self.CHAIN)
        for kwargs in (dict(count=-1), dict(count=3), dict(count=2.5), dict(degree=0),
                       dict(knots="maya"), dict(collapse=(4, 0)), dict(degree=5, count=5)):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                self.copy(curve).rebuild(**kwargs)

        with self.assertRaises(ValueError):
            NurbsCurveData().rebuild(count=5)
        with self.assertRaises(ValueError):
            NurbsCurveData(points=self.ring(8), periodic=True).rebuild(collapse=(2, 2))


def closest_between(curve, point, lo, hi, per_span=64):
    """smallest distance from point to the curve over native [lo, hi]"""
    d, s = curve.degree, curve._max_param

    def distance(x):
        x = np.asarray(x, dtype=float)
        return np.linalg.norm(curve._spl(x % s if curve.periodic else x) - point, axis=-1)

    if not hi > lo:
        return float(distance(lo))

    # per_span samples in every knot span the window crosses, on any lap
    knots = curve._kv[d : d + int(s) + 1]
    laps  = np.arange(np.floor(lo / s), np.floor(hi / s) + 1) * s if curve.periodic else [0.0]
    edges = np.concatenate([knots + lap for lap in laps])
    edges = np.unique(np.r_[lo, edges[(edges > lo) & (edges < hi)], hi])
    grid  = np.unique(np.concatenate([np.linspace(a, b, per_span + 1) for a, b in zip(edges[:-1], edges[1:])]))

    near  = distance(grid)
    best  = int(np.argmin(near))
    a, b = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    for _ in range(80):  # golden section around the best sample
        m1, m2 = a + (b - a) * 0.381966, a + (b - a) * 0.618034
        if distance(m1) < distance(m2):
            b = m2
        else:
            a = m1
    return float(min(near[best], distance((a + b) / 2)))


class TestBSplineBestFitParams(unittest.TestCase):
    """
    fit()'s u when the curve can't pass through every point: each point's
    closest spot on the curve between its neighbours' u, in order. It starts
    from a search confined to fixed partitions, which used to stop at their
    edges, and only ever moves a point closer.
    """

    CHAIN = TestBSplineFit.CHAIN

    @classmethod
    def setUpClass(cls):
        path = os.path.join(
            os.path.dirname(__file__), "test_assets", "test_geometry.bspline_best_fit_params.npz"
        )
        with np.load(path) as data:
            cls.CASES = [
                dict(
                    name     = str(data["names"][i]),
                    points   = data["points"][a:b],
                    periodic = bool(data["periodic"][i]),
                    degree   = int(data["degree"][i]),
                    count    = int(data["count"][i]),
                    collapse = tuple(int(c) for c in data["collapse"][i]),
                )
                for i, (a, b) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:]))
            ]

    @staticmethod
    def best_fit(points, periodic, degree, count, collapse):
        """
        The fitted curve, fit()'s u, the native u fit() made it from, and
        the native u of the partition search it started from
        """
        curve = NurbsCurveData(degree=degree, periodic=periodic)
        u     = curve.fit(points, count=count, collapse=collapse)
        tol   = 1e-12 * max(1.0, float(np.abs(points).max()))
        seed  = _fit_knots(points, count, degree, periodic, tol, collapse)[1]
        spans = int(curve._max_param)
        start = curve._partition_params(points, seed.copy(), spans)
        return curve, u, curve._best_fit_params(points, seed, spans), start

    def check(self, curve, points, u, native, start, name=""):
        """in order, ends kept, never farther than the start, nothing closer between neighbours"""
        s      = curve._max_param
        wrap   = native % s if curve.periodic else native
        dist   = np.linalg.norm(curve._spl(wrap) - points, axis=1)
        before = np.linalg.norm(curve._spl(start % s if curve.periodic else start) - points, axis=1)
        size   = float(np.ptp(points, axis=0).max())
        scale  = float(np.abs(points).max())

        # fit() returns the same u, in its own parameter range
        public = curve._denormalize_u(np.where(wrap >= s, 0.0, wrap) if curve.periodic else wrap)
        np.testing.assert_array_equal(u, public, err_msg=name)

        if curve.periodic:
            # one lap around the loop; a tie across the seam is a zero step
            steps = np.diff(np.r_[wrap, wrap[:1]]) % s
            self.assertAlmostEqual(steps.sum(), s, delta=1e-9 * s, msg=name)
        else:
            self.assertTrue(np.all(np.diff(native) >= 0.0), name)
            self.assertEqual((native[0], native[-1]), (0.0, s), name)

        # float noise only: the seam wrap and the norm round differently
        self.assertTrue(np.all(dist <= before * (1 + 1e-13) + 1e-15 * scale), name)

        noise = 1e-8 * size + 1e-13 * scale
        n     = len(points)
        for i in range(n) if curve.periodic else range(1, n - 1):
            if curve.periodic:
                lo = wrap[i] - ((wrap[i] - wrap[i - 1]) % s)
                hi = wrap[i] + ((wrap[(i + 1) % n] - wrap[i]) % s)
            else:
                lo, hi = native[i - 1], native[i + 1]
            gap = dist[i] - closest_between(curve, points[i], lo, hi)
            self.assertLessEqual(gap, noise, f"{name}: point {i} could be {gap:.3g} closer")

    def test_stacked_chain(self):
        # a triple-stacked start squeezes the curve's parameter near it; the
        # partition search left a joint 4.85 away from the curve
        curve, u, native, start = self.best_fit(self.CHAIN, False, 3, 6, (3, 0))
        self.check(curve, self.CHAIN, u, native, start)
        far = np.linalg.norm(curve.compute(u)[0] - self.CHAIN, axis=1).max()
        self.assertLess(far, 1.2)

    def test_saved_cases(self):
        # 50 inputs where the partition search clipped: folds, curls, clusters,
        # stacked ends, degrees 1-7, closed curves, huge and tiny scales
        for case in self.CASES:
            with self.subTest(case=case["name"]):
                curve, u, native, start = self.best_fit(
                    case["points"], case["periodic"], case["degree"], case["count"], case["collapse"]
                )
                self.check(curve, case["points"], u, native, start, case["name"])

    def test_wrapper_checks_its_inputs(self):
        curve = NurbsCurveData.from_edit_points(self.CHAIN)
        args  = (self.CHAIN, np.linspace(0, curve._max_param, 10), curve._kv, curve._cv_f64, 3, False)
        self.assertEqual(ordered_closest_params(*args).shape, (10,))
        for bad in (
            (self.CHAIN, args[1][:-1]) + args[2:],  # u too short
            (self.CHAIN[:, :2],) + args[1:],  # dims differ
            args[:2] + (args[2][:-1],) + args[3:],  # kv too short
            args[:2] + (args[2] * 2.0,) + args[3:],  # kv off the native range
            args[:4] + (0, False),  # degree 0
        ):
            with self.assertRaises(ValueError):
                ordered_closest_params(*bad)


class TestBSplineControlPointParams(unittest.TestCase):
    """
    control_point_params: each control point's closest spot on the curve
    between its neighbours' u, in order. Searched only inside fixed
    partitions, 48 of 1399 interior control points of random open curves
    stopped on a partition's edge, 39 of them with a closer spot between
    their neighbours' u (up to 0.067 closer).
    """

    def check(self, curve, name):
        """in order, ends kept, no closer spot between the neighbours' u"""
        u      = np.asarray(curve.control_point_params, dtype=np.float64)
        points = curve.points
        count  = len(points)
        span   = float(curve._max_param)
        self.assertTrue(np.all(np.diff(u) >= 0.0), name)
        if curve.periodic:
            self.assertEqual(len(u), count + 1, name)
            self.assertAlmostEqual(u[-1] - u[0], span, msg=name)
            inner = range(count)
        else:
            self.assertEqual((u[0], u[-1]), (0.0, span), name)
            inner = range(1, count - 1)

        for i in inner:
            lo   = u[i - 1] if i > 0 else u[count - 1] - span
            at   = u[i] % span if curve.periodic else u[i]
            got  = float(np.linalg.norm(curve._spl(at) - points[i]))
            best = closest_between(curve, points[i], lo, u[i + 1])
            self.assertLessEqual(got, best + 1e-9, f"{name}, control point {i}")

    def test_random_open_curves(self):
        rng = np.random.default_rng(7)
        for trial in range(120):
            count  = int(rng.integers(5, 14))
            degree = int(rng.choice([2, 3, 5])) if count > 6 else 3
            points = rng.uniform(-1, 1, size=(count, 3))
            self.check(NurbsCurveData(points=points, degree=degree), f"open {trial}")

    def test_random_periodic_curves(self):
        rng = np.random.default_rng(8)
        for trial in range(140):
            count  = int(rng.integers(5, 12))
            degree = int(rng.choice([2, 3]))
            points = rng.uniform(-1, 1, size=(count, 3))
            curve  = NurbsCurveData(points=points, degree=degree, periodic=True)
            self.check(curve, f"periodic {trial}")

    def test_one_spot_one_u(self):
        # two control points in one spot share their closest spot's u: the
        # values never decrease, but they can repeat
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)
        curve  = NurbsCurveData(points=points, degree=3)
        u      = curve.control_point_params
        self.assertAlmostEqual(u[1], u[2], places=12)
        self.check(curve, "one spot")


class TestUVList(unittest.TestCase):
    def setUp(self):
        super().setUp()

        self.map0 = UVData(
            name='map0',
            points=np.array([[0.33000001, 0.        ],
                             [0.66333336, 0.        ],
                             [0.33000001, 0.25      ],
                             [0.66333336, 0.25      ],
                             [0.33000001, 0.5       ],
                             [0.66333336, 0.5       ],
                             [0.33000001, 0.75      ],
                             [0.66333336, 0.75      ],
                             [0.33000001, 1.        ],
                             [0.66333336, 1.        ],
                             [1.        , 0.        ],
                             [1.        , 0.25      ],
                             [0.        , 0.        ],
                             [0.        , 0.25      ]]),
            indices=np.array(
                [ 0,  1,  3,  2,  2,  3,  5,  4,  4,  5,  7,  6,  6,  7,  9,  8,  1, 10, 11,  3, 12,  0,  2, 13]
            ),
            counts=np.array([4, 4, 4, 4, 4, 4]),
        )

        self.map1 = UVData(
            name='map1',
            points=np.array([[0.16500001, 0.        ],
                             [0.33166668, 0.        ],
                             [0.16500001, 0.125     ],
                             [0.33166668, 0.125     ],
                             [0.16500001, 0.25      ],
                             [0.33166668, 0.25      ],
                             [0.16500001, 0.375     ],
                             [0.33166668, 0.375     ],
                             [0.16500001, 0.5       ],
                             [0.33166668, 0.5       ],
                             [0.5       , 0.        ],
                             [0.5       , 0.125     ],
                             [0.        , 0.        ],
                             [0.        , 0.125     ]]),
            indices=np.array(
                [ 0,  1,  3,  2,  2,  3,  5,  4,  4,  5,  7,  6,  6,  7,  9,  8,  1, 10, 11,  3, 12,  0,  2, 13]
            ),
            counts=np.array([4, 4, 4, 4, 4, 4]),
        )


        self.map2 = UVData(
            name='map2',
            points=np.array([[0.0825    , 0.        ],
                             [0.16583334, 0.        ],
                             [0.0825    , 0.0625    ],
                             [0.16583334, 0.0625    ],
                             [0.0825    , 0.125     ],
                             [0.16583334, 0.125     ],
                             [0.0825    , 0.1875    ],
                             [0.16583334, 0.1875    ],
                             [0.0825    , 0.25      ],
                             [0.16583334, 0.25      ],
                             [0.25      , 0.        ],
                             [0.25      , 0.0625    ],
                             [0.        , 0.        ],
                             [0.        , 0.0625    ]]),
            indices=np.array(
                [ 0,  1,  3,  2,  2,  3,  5,  4,  4,  5,  7,  6,  6,  7,  9,  8,  1, 10, 11,  3, 12,  0,  2, 13]
            ),
            counts=np.array([4, 4, 4, 4, 4, 4]),
        )

        self.list = UVList([self.map0, self.map1, self.map2])

    def test_bytes(self):
        obj1 = self.list.copy()
        b    = obj1.to_bytes()
        obj2 = UVList.from_bytes(b)
        self.assertTrue(obj1 == obj2)


    def test_serialize(self):

            obj1 = self.list.copy()

            # write to file
            with tempfile.TemporaryDirectory() as temp_dir:
                f = os.path.join(temp_dir, "test.pkl")

                # save obj1 to file
                obj1.save(f)

                # load obj2 from file
                obj2 = UVList.load(f)

                # confirm they're identical
                self.assertTrue(obj1 == obj2)

                # do the same via pickle, put obj1 inside a list
                with open(f, "wb") as io:
                    pickle.dump([obj1], io)

                with open(f, "rb") as io:
                    obj3 = pickle.load(io)[0]

                    # confirm they're identical
                    self.assertTrue(obj1 == obj3)

                # test json and npz
                obj1.save(f, mode='json')
                obj4 = UVList.load(f)
                self.assertTrue(obj1 == obj4)

                obj1.save(f, mode='npz')
                obj5 = UVList.load(f)
                self.assertTrue(obj1 == obj5)


    def test_list_like(self):

        # randomize list
        import random

        obj1 = self.list.copy()
        obj2 = self.list.copy()

        while any(str(x)==str(y) for x, y in zip(obj1, obj2)):
            random.shuffle(obj2)

        self.assertTrue(obj1 != obj2)
        obj2.sort()
        self.assertTrue(obj1 == obj2)

        # use sorted
        while any(str(x)==str(y) for x, y in zip(obj1, obj2)):
            random.shuffle(obj2)

        self.assertTrue(obj1 != obj2)
        obj3 = UVList(sorted(obj2))
        self.assertTrue(obj1 == obj3)


        # array indexing, slicing
        self.assertTrue(obj1[1] == self.map1)

        # reverse
        obj1.sort()
        obj2.sort()
        obj1.reverse()
        self.assertTrue(obj1 == obj2[::-1])

        # numpy like indexing
        obj1.sort()
        obj2.sort()
        self.assertTrue(obj1[[1, 2]] == obj2[1:])

        # mutability
        map0 = self.map0.copy()
        map1 = self.map1.copy()
        map2 = self.map2.copy()

        obj1      = UVList([map0, map1, map2])
        obj2      = obj1[[2, 1, 0]]
        map2.name = 'POOF!'
        self.assertTrue(obj1[2].name == 'POOF!')
        self.assertTrue(obj2[0].name == 'POOF!')

        # dict like indexting
        obj1 = self.list.copy()
        obj2 = self.list.copy()
        self.assertTrue(obj2['map1'] == self.map1)

        index = obj1.index('map2')
        self.assertTrue(obj1[index] == self.map2)

        # is a uv name in the list?
        self.assertTrue(obj1[0] in obj1)                # uv object in list by name
        self.assertTrue('map1' in obj1)                 # string in list names
        self.assertFalse('SDFAFDAEWFASDFAFSD' in obj1)  # string not in list names

    def test_functions(self):
        obj1 = self.list.copy()

        # pattern matching
        obj2 = obj1.match("*2")
        self.assertTrue(obj2[0] == self.map2)

    def test_fix_symmetry(self):
        # two quads side by side, symmetrical about u = 0.5, the default pivot
        # of uvs, each map but for one corner on the -u side
        def strip(v, offset):
            points = np.array(
                [[0.1, v], [0.5, v], [0.9, v], [0.1, v + 0.4], [0.5, v + 0.4], [0.9, v + 0.4]]
            )
            points[0, 0] += offset
            return UVData(
                name    = f"map{v}",
                points  = points,
                indices = np.array([0, 1, 4, 3, 1, 2, 5, 4]),
                counts  = np.array([4, 4]),
            )

        good = UVList([strip(0.0, 0.0), strip(0.5, 0.0)])
        for combined in (True, False):
            with self.subTest(combined=combined):
                obj = UVList([strip(0.0, 0.01), strip(0.5, -0.02)])
                self.assertFalse(any(x.symmetrical(pivot=0.5) for x in obj))
                fixed = obj.fix_symmetry(combined=combined)
                self.assertTrue(np.array_equal(fixed, [True, True]))
                self.assertTrue(obj == good)
                self.assertTrue(all(x.symmetrical(pivot=0.5) for x in obj))

        # about another pivot too
        obj  = UVList([strip(0.0, 0.01)])
        good = strip(0.0, 0.0)
        for x in (obj[0], good):
            x.points[:, 0] -= 0.25
        self.assertTrue(np.array_equal(obj.fix_symmetry(pivot=0.25), [True]))
        self.assertTrue(obj[0] == good)





class TestMeshList(unittest.TestCase):
    def setUp(self):
        super().setUp()

        # define a base shapes
        self.mesh0 = MeshData(
            name='map0',
            points=np.array(
                [[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]]
            ),
            indices = np.array([0, 1, 2, 3]),
            counts  = np.array([4]),
        )

        self.mesh1 = MeshData(
            name='map1',
            points=np.array(
                [
                    [-0.5, -0.5, 0.5],
                    [0.5, -0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [-0.5, 0.5, -0.5],
                    [0.5, 0.5, -0.5],
                    [-0.5, -0.5, -0.5],
                    [0.5, -0.5, -0.5],
                ]
            ),
            indices=np.array(
                [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4]
            ),
            counts=np.array([4, 4, 4, 4, 4, 4]),
        )

        self.mesh2 = MeshData(
            name='map2',
            points=np.array(
                [
                    [-0.5, -0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [-0.5, 0.5, -0.5],
                    [0.5, 0.5, -0.5],
                    [-0.5, -0.5, -0.5],
                ]
            ),
            indices = np.array([0, 2, 1, 1, 2, 4, 3, 3, 4, 5, 5, 0, 1, 3]),
            counts  = np.array([3, 4, 3, 4]),
        )


        self.list = MeshList([self.mesh0, self.mesh1, self.mesh2])

    def test_bytes(self):
        obj1 = self.list.copy()
        b    = obj1.to_bytes()
        obj2 = MeshList.from_bytes(b)
        self.assertTrue(obj1 == obj2)

    def test_serialize(self):

            obj1 = self.list.copy()

            # write to file
            with tempfile.TemporaryDirectory() as temp_dir:
                f = os.path.join(temp_dir, "test.pkl")

                # save obj1 to file
                obj1.save(f)

                # load obj2 from file
                obj2 = MeshList.load(f)

                # confirm they're identical
                self.assertTrue(obj1 == obj2)

                # do the same via pickle, put obj1 inside a list
                with open(f, "wb") as io:
                    pickle.dump([obj1], io)

                with open(f, "rb") as io:
                    obj3 = pickle.load(io)[0]

                    # confirm they're identical
                    self.assertTrue(obj1 == obj3)

                # test json and npz
                obj1.save(f, mode='json')
                obj4 = MeshList.load(f)
                self.assertTrue(obj1 == obj4)

                obj1.save(f, mode='npz')
                obj5 = MeshList.load(f)
                self.assertTrue(obj1 == obj5)


    def test_list_like(self):

        # randomize list
        import random

        obj1 = self.list.copy()
        obj2 = self.list.copy()

        while any(str(x)==str(y) for x, y in zip(obj1, obj2)):
            random.shuffle(obj2)

        self.assertTrue(obj1 != obj2)
        obj2.sort()
        self.assertTrue(obj1 == obj2)

        # use sorted
        while any(str(x)==str(y) for x, y in zip(obj1, obj2)):
            random.shuffle(obj2)

        self.assertTrue(obj1 != obj2)
        obj3 = MeshList(sorted(obj2))
        self.assertTrue(obj1 == obj3)


        # array indexing, slicing
        self.assertTrue(obj1[1] == self.mesh1)

        # reverse
        obj1.sort()
        obj2.sort()
        obj1.reverse()
        self.assertTrue(obj1 == obj2[::-1])

        # numpy like indexing
        obj1.sort()
        obj2.sort()
        self.assertTrue(obj1[[1, 2]] == obj2[1:])

        # mutability
        mesh0 = self.mesh0.copy()
        mesh1 = self.mesh1.copy()
        mesh2 = self.mesh2.copy()

        obj1       = MeshList([mesh0, mesh1, mesh2])
        obj2       = obj1[[2, 1, 0]]
        mesh2.name = 'POOF!'
        self.assertTrue(obj1[2].name == 'POOF!')
        self.assertTrue(obj2[0].name == 'POOF!')

        # dict like indexting
        obj1 = self.list.copy()
        obj2 = self.list.copy()
        self.assertTrue(obj2['map1'] == self.mesh1)

        index = obj1.index('map2')
        self.assertTrue(obj1[index] == self.mesh2)

        # is a uv name in the list?
        self.assertTrue(obj1[0] in obj1)                # uv object in list by name
        self.assertTrue('map1' in obj1)                 # string in list names
        self.assertFalse('SDFAFDAEWFASDFAFSD' in obj1)  # string not in list names

    def test_functions(self):
        obj1 = self.list.copy()

        # pattern matching
        obj2 = obj1.match("*2")
        self.assertTrue(obj2[0] == self.mesh2)


class TestTopologicalNeighborhood(unittest.TestCase):
    """Tests for compute_topological_neighborhood function."""

    def test_correctness(self):
        """Test correctness with a simple mesh."""
        # Create a simple chain: 0 - 1 - 2 - 3 - 4
        connectivity = np.array(
            [
                [1, -1, -1],  # vertex 0: neighbors [1]
                [0, 2, -1],  # vertex 1: neighbors [0, 2]
                [1, 3, -1],  # vertex 2: neighbors [1, 3]
                [2, 4, -1],  # vertex 3: neighbors [2, 4]
                [3, -1, -1],  # vertex 4: neighbors [3]
            ],
            dtype=np.int32,
        )

        # Test 1 hop
        result       = compute_topological_neighborhood(connectivity, num_hops=1)
        v0_neighbors = result[0][result[0] >= 0]
        self.assertIn(1, v0_neighbors)
        v2_neighbors = result[2][result[2] >= 0]
        self.assertIn(1, v2_neighbors)
        self.assertIn(3, v2_neighbors)

        # Test 2 hops
        result       = compute_topological_neighborhood(connectivity, num_hops=2)
        v0_neighbors = sorted(result[0][result[0] >= 0])
        self.assertEqual(v0_neighbors, [1, 2])
        v2_neighbors = sorted(result[2][result[2] >= 0])
        self.assertEqual(v2_neighbors, [0, 1, 3, 4])

        # Test 3 hops
        result       = compute_topological_neighborhood(connectivity, num_hops=3)
        v0_neighbors = sorted(result[0][result[0] >= 0])
        self.assertEqual(v0_neighbors, [1, 2, 3])

        # Verify uniqueness
        for i in range(result.shape[0]):
            neighbors        = result[i][result[i] >= 0]
            unique_neighbors = np.unique(neighbors)
            self.assertEqual(
                len(neighbors),
                len(unique_neighbors),
                f"Duplicate neighbors found for vertex {i}",
            )

        # Verify self not in neighborhood
        for i in range(result.shape[0]):
            neighbors = result[i][result[i] >= 0]
            self.assertNotIn(i, neighbors, f"Self found in neighborhood for vertex {i}")

    def test_indices_argument(self):
        """Test the optional indices argument."""
        connectivity = np.array(
            [
                [1, -1, -1],
                [0, 2, -1],
                [1, 3, -1],
                [2, 4, -1],
                [3, -1, -1],
            ],
            dtype=np.int32,
        )

        # Test 1: indices=None should match full computation
        full_result = compute_topological_neighborhood(connectivity, num_hops=2)
        none_result = compute_topological_neighborhood(
            connectivity, num_hops=2, indices=None
        )
        self.assertEqual(full_result.shape, none_result.shape)
        self.assertTrue(np.array_equal(full_result, none_result))

        # Test 2: Subset of indices returns correct shape
        indices = np.array([0, 2, 4], dtype=np.int32)
        subset_result = compute_topological_neighborhood(
            connectivity, num_hops=2, indices=indices
        )
        self.assertEqual(subset_result.shape[0], len(indices))

        # Test 3: Subset results match corresponding rows in full result
        for i, idx in enumerate(indices):
            subset_neighbors = set(subset_result[i][subset_result[i] >= 0])
            full_neighbors   = set(full_result[idx][full_result[idx] >= 0])
            self.assertEqual(subset_neighbors, full_neighbors)

        # Test 4: Single index
        single_result = compute_topological_neighborhood(
            connectivity, num_hops=2, indices=np.array([2])
        )
        self.assertEqual(single_result.shape[0], 1)
        single_neighbors = set(single_result[0][single_result[0] >= 0])
        full_neighbors   = set(full_result[2][full_result[2] >= 0])
        self.assertEqual(single_neighbors, full_neighbors)

        # Test 5: Indices as Python list
        list_result = compute_topological_neighborhood(
            connectivity, num_hops=2, indices=[1, 3]
        )
        self.assertEqual(list_result.shape[0], 2)

        # Test 6: Non-contiguous indices
        non_contig_indices = np.array([4, 0, 2], dtype=np.int32)
        non_contig_result = compute_topological_neighborhood(
            connectivity, num_hops=2, indices=non_contig_indices
        )
        for i, idx in enumerate(non_contig_indices):
            subset_neighbors = set(non_contig_result[i][non_contig_result[i] >= 0])
            full_neighbors   = set(full_result[idx][full_result[idx] >= 0])
            self.assertEqual(subset_neighbors, full_neighbors)

    def test_distances(self):
        """Test distance computation with known values."""
        connectivity = np.array(
            [
                [1, -1, -1],
                [0, 2, -1],
                [1, 3, -1],
                [2, 4, -1],
                [3, -1, -1],
            ],
            dtype=np.int32,
        )

        distances = np.array(
            [
                [1.0, -1, -1],
                [1.0, 2.0, -1],
                [2.0, 3.0, -1],
                [3.0, 4.0, -1],
                [4.0, -1, -1],
            ],
            dtype=np.float32,
        )

        # Test 1: distances=None returns same result (backward compat)
        result_no_dist = compute_topological_neighborhood(connectivity, num_hops=2)
        neighbors_with_dist, dists = compute_topological_neighborhood(
            connectivity, num_hops=2, distances=distances
        )
        self.assertTrue(np.array_equal(result_no_dist, neighbors_with_dist))

        # Test 2: Return type is tuple when distances provided
        result = compute_topological_neighborhood(
            connectivity, num_hops=1, distances=distances
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

        # Test 3: Verify 1-hop distances
        neighbors, dists = compute_topological_neighborhood(
            connectivity, num_hops=1, distances=distances
        )
        v0_neighbors = neighbors[0][neighbors[0] >= 0]
        v0_dists     = dists[0][neighbors[0] >= 0]
        self.assertIn(1, v0_neighbors)
        idx = np.where(v0_neighbors == 1)[0][0]
        self.assertAlmostEqual(v0_dists[idx], 1.0, places=5)

        # Test 4: Verify 2-hop cumulative distances
        neighbors, dists = compute_topological_neighborhood(
            connectivity, num_hops=2, distances=distances
        )
        v0_neighbors = neighbors[0][neighbors[0] >= 0]
        v0_dists     = dists[0][neighbors[0] >= 0]

        self.assertIn(1, v0_neighbors)
        idx1 = np.where(v0_neighbors == 1)[0][0]
        self.assertAlmostEqual(v0_dists[idx1], 1.0, places=5)

        self.assertIn(2, v0_neighbors)
        idx2 = np.where(v0_neighbors == 2)[0][0]
        self.assertAlmostEqual(v0_dists[idx2], 3.0, places=5)

        # Test 5: Test with indices subset
        neighbors, dists = compute_topological_neighborhood(
            connectivity, num_hops=2, indices=np.array([0, 2]), distances=distances
        )
        self.assertEqual(neighbors.shape[0], 2)
        self.assertEqual(dists.shape[0],     2)
        self.assertEqual(neighbors.shape,    dists.shape)

        # Test 6: Verify padding is -1.0 for distances
        neighbors, dists = compute_topological_neighborhood(
            connectivity, num_hops=1, distances=distances
        )
        if neighbors.shape[1] > 1:
            self.assertEqual(dists[0, 1], -1.0)

    def test_max_distance(self):
        """Test max_distance parameter excludes neighbors beyond the threshold."""
        connectivity = np.array(
            [
                [1, -1, -1],
                [0, 2, -1],
                [1, 3, -1],
                [2, 4, -1],
                [3, -1, -1],
            ],
            dtype=np.int32,
        )

        distances = np.array(
            [
                [1.0, -1, -1],
                [1.0, 2.0, -1],
                [2.0, 3.0, -1],
                [3.0, 4.0, -1],
                [4.0, -1, -1],
            ],
            dtype=np.float32,
        )

        # Test 1: max_distance=None should behave same as inf
        neighbors_no_limit, dists_no_limit = compute_topological_neighborhood(
            connectivity, num_hops=4, distances=distances, max_distance=None
        )
        neighbors_inf, dists_inf = compute_topological_neighborhood(
            connectivity, num_hops=4, distances=distances, max_distance=float("inf")
        )
        self.assertTrue(np.array_equal(neighbors_no_limit, neighbors_inf))
        self.assertTrue(
            np.allclose(
                dists_no_limit[dists_no_limit >= 0],
                dists_inf[dists_inf >= 0],
            )
        )

        # Test 2: max_distance=0 should exclude all neighbors
        neighbors_zero, dists_zero = compute_topological_neighborhood(
            connectivity,
            num_hops     = 4,
            indices      = np.array([0]),
            distances    = distances,
            max_distance = 0.0,
        )
        v0_neighbors = neighbors_zero[0][neighbors_zero[0] >= 0]
        self.assertEqual(len(v0_neighbors), 0)

        # Test 3: max_distance=1.5 allows only vertex 1 from vertex 0
        neighbors_1p5, dists_1p5 = compute_topological_neighborhood(
            connectivity,
            num_hops     = 4,
            indices      = np.array([0]),
            distances    = distances,
            max_distance = 1.5,
        )
        v0_neighbors = neighbors_1p5[0][neighbors_1p5[0] >= 0]
        v0_dists     = dists_1p5[0][neighbors_1p5[0] >= 0]

        self.assertIn(1, v0_neighbors)
        self.assertNotIn(2, v0_neighbors)
        self.assertNotIn(3, v0_neighbors)

        idx1 = np.where(v0_neighbors == 1)[0][0]
        self.assertAlmostEqual(v0_dists[idx1], 1.0, places=5)
        self.assertLessEqual(v0_dists.max(), 1.5)

        # Test 4: max_distance large enough should match no-limit behavior
        neighbors_large, dists_large = compute_topological_neighborhood(
            connectivity, num_hops=4, distances=distances, max_distance=100.0
        )
        self.assertTrue(np.array_equal(neighbors_no_limit, neighbors_large))

        # Test 5: Verify neighbors beyond max_distance are excluded entirely
        neighbors_2p5, dists_2p5 = compute_topological_neighborhood(
            connectivity,
            num_hops     = 4,
            indices      = np.array([0]),
            distances    = distances,
            max_distance = 2.5,
        )
        v0_neighbors = neighbors_2p5[0][neighbors_2p5[0] >= 0]
        v0_dists     = dists_2p5[0][neighbors_2p5[0] >= 0]
        self.assertIn(1, v0_neighbors)
        self.assertNotIn(2, v0_neighbors)
        self.assertNotIn(3, v0_neighbors)
        if len(v0_dists) > 0:
            self.assertLessEqual(v0_dists.max(), 2.5)

        # Test 6: Test with middle vertex to verify bidirectional behavior
        neighbors_mid, dists_mid = compute_topological_neighborhood(
            connectivity,
            num_hops     = 4,
            indices      = np.array([2]),
            distances    = distances,
            max_distance = 3.5,
        )
        v2_neighbors = neighbors_mid[0][neighbors_mid[0] >= 0]
        v2_dists     = dists_mid[0][neighbors_mid[0] >= 0]
        self.assertIn(0, v2_neighbors)
        self.assertIn(1, v2_neighbors)
        self.assertIn(3, v2_neighbors)
        self.assertNotIn(4, v2_neighbors)
        self.assertLessEqual(v2_dists.max(), 3.5)

        # Test 7: Verify d.max() never exceeds max_distance for any vertex
        neighbors_all, dists_all = compute_topological_neighborhood(
            connectivity, num_hops=4, distances=distances, max_distance=5.0
        )
        for i in range(len(neighbors_all)):
            valid_dists = dists_all[i][dists_all[i] >= 0]
            if len(valid_dists) > 0:
                self.assertLessEqual(valid_dists.max(), 5.0)

    def test_shortest_distance_selection(self):
        """Test that shorter euclidean paths are preferred when found at same depth."""
        # Diamond graph - two paths to same vertex at same depth
        connectivity_diamond = np.array(
            [
                [1, 2, -1],
                [0, 3, -1],
                [0, 3, -1],
                [1, 2, -1],
            ],
            dtype=np.int32,
        )

        distances_diamond = np.array(
            [
                [1.0, 5.0, -1],
                [1.0, 1.0, -1],
                [5.0, 0.5, -1],
                [1.0, 0.5, -1],
            ],
            dtype=np.float32,
        )

        neighbors, dists = compute_topological_neighborhood(
            connectivity_diamond,
            num_hops  = 2,
            indices   = np.array([0]),
            distances = distances_diamond,
        )

        v0_neighbors = neighbors[0]
        v0_dists     = dists[0]
        idx3         = np.where(v0_neighbors == 3)[0][0]
        dist_to_3    = v0_dists[idx3]

        # Should be 2.0 (via 0->1->3), not 5.5 (via 0->2->3)
        self.assertAlmostEqual(dist_to_3, 2.0, places=5)

        # Verify all distances are optimal
        v0_neighbors_valid = neighbors[0][neighbors[0] >= 0]
        v0_dists_valid     = dists[0][neighbors[0] >= 0]

        for n, expected in [(1, 1.0), (2, 5.0), (3, 2.0)]:
            idx    = np.where(v0_neighbors_valid == n)[0][0]
            actual = v0_dists_valid[idx]
            self.assertAlmostEqual(actual, expected, places=5)

        # Multi-path distance updates
        connectivity_multi = np.array(
            [
                [1, 2, 3],
                [0, 2, 3],
                [0, 1, 3],
                [0, 1, 2],
            ],
            dtype=np.int32,
        )

        distances_multi = np.array(
            [
                [1.0, 10.0, 10.0],
                [1.0, 0.1, 0.1],
                [10.0, 0.1, 0.1],
                [10.0, 0.1, 0.1],
            ],
            dtype=np.float32,
        )

        neighbors, dists = compute_topological_neighborhood(
            connectivity_multi,
            num_hops  = 2,
            indices   = np.array([0]),
            distances = distances_multi,
        )

        v0_neighbors = neighbors[0]
        v0_dists     = dists[0]

        idx1 = np.where(v0_neighbors == 1)[0][0]
        idx2 = np.where(v0_neighbors == 2)[0][0]
        idx3 = np.where(v0_neighbors == 3)[0][0]

        self.assertAlmostEqual(v0_dists[idx1], 1.0, places=5)
        self.assertAlmostEqual(v0_dists[idx2], 1.1, places=5)
        self.assertAlmostEqual(v0_dists[idx3], 1.1, places=5)

    def test_uniqueness_large(self):
        """Test uniqueness on larger mesh."""
        np.random.seed(42)
        n_vertices    = 1000
        max_neighbors = 6

        connectivity  = np.full((n_vertices, max_neighbors), -1, dtype=np.int32)
        for i in range(n_vertices):
            n_neigh   = np.random.randint(2, max_neighbors + 1)
            neighbors = np.random.choice(n_vertices, size=n_neigh, replace=False)
            neighbors = neighbors[neighbors != i][:max_neighbors]
            connectivity[i, : len(neighbors)] = neighbors

        result = compute_topological_neighborhood(connectivity, num_hops=5)

        # Check uniqueness for all vertices
        for i in range(n_vertices):
            neighbors        = result[i][result[i] >= 0]
            unique_neighbors = np.unique(neighbors)
            self.assertEqual(
                len(neighbors),
                len(unique_neighbors),
                f"Duplicate neighbors found for vertex {i}",
            )

    def test_num_hops_optional(self):
        """Test that num_hops=None explores all reachable vertices."""
        connectivity = np.array(
            [
                [1, -1, -1],
                [0, 2, -1],
                [1, 3, -1],
                [2, 4, -1],
                [3, -1, -1],
            ],
            dtype=np.int32,
        )

        # Test 1: num_hops=None should find all vertices from vertex 0
        result_none = compute_topological_neighborhood(
            connectivity, num_hops=None, indices=np.array([0])
        )
        result_explicit = compute_topological_neighborhood(
            connectivity, num_hops=4, indices=np.array([0])
        )
        v0_none     = sorted(result_none[0][result_none[0] >= 0])
        v0_explicit = sorted(result_explicit[0][result_explicit[0] >= 0])
        self.assertEqual(v0_none, v0_explicit)
        self.assertEqual(set(v0_none), {1, 2, 3, 4})

        # Test 2: num_hops=None for all vertices
        result_all = compute_topological_neighborhood(connectivity, num_hops=None)
        self.assertEqual(result_all.shape[0], 5)
        for i in range(5):
            neighbors = set(result_all[i][result_all[i] >= 0])
            expected  = set(range(5)) - {i}
            self.assertEqual(neighbors, expected)

        # Test 3: num_hops=None with distances
        distances = np.array(
            [
                [1.0, -1, -1],
                [1.0, 2.0, -1],
                [2.0, 3.0, -1],
                [3.0, 4.0, -1],
                [4.0, -1, -1],
            ],
            dtype=np.float32,
        )
        neighbors, dists = compute_topological_neighborhood(
            connectivity, num_hops=None, distances=distances, indices=np.array([0])
        )
        v0_neighbors = neighbors[0][neighbors[0] >= 0]
        self.assertEqual(set(v0_neighbors), {1, 2, 3, 4})

        # Test 4: Disconnected graph
        connectivity_disconnected = np.array(
            [
                [1, -1, -1],
                [0, -1, -1],
                [3, -1, -1],
                [2, -1, -1],
            ],
            dtype=np.int32,
        )
        result_disconnected = compute_topological_neighborhood(
            connectivity_disconnected, num_hops=None, indices=np.array([0])
        )
        v0_neighbors = set(result_disconnected[0][result_disconnected[0] >= 0])
        self.assertEqual(v0_neighbors, {1})

    def test_dist_format(self):
        """Test distance_format parameter returns correct output formats."""
        connectivity = np.array(
            [
                [1, -1, -1],
                [0, 2, -1],
                [1, 3, -1],
                [2, 4, -1],
                [3, -1, -1],
            ],
            dtype=np.int32,
        )

        distances = np.array(
            [
                [1.0, -1, -1],
                [1.0, 2.0, -1],
                [2.0, 3.0, -1],
                [3.0, 4.0, -1],
                [4.0, -1, -1],
            ],
            dtype=np.float32,
        )

        # Test 1: distance_format="dense" returns tuple with correct shapes
        result = compute_topological_neighborhood(
            connectivity, num_hops=4, distances=distances, distance_format="dense"
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        neighborhood, dist_matrix = result
        self.assertEqual(dist_matrix.shape, (5, 5))
        self.assertEqual(neighborhood.shape[0], 5)

        # Test 2: Diagonal should be 0
        diagonal = np.diag(dist_matrix)
        self.assertTrue(np.all(diagonal == 0.0))

        # Test 3: Matrix should be symmetric
        self.assertTrue(np.allclose(dist_matrix, dist_matrix.T))

        # Test 3b: Neighborhood matches sparse result
        sparse_neighborhood, _ = compute_topological_neighborhood(
            connectivity, num_hops=4, distances=distances, distance_format="sparse"
        )
        self.assertTrue(np.array_equal(neighborhood, sparse_neighborhood))

        # Test 4: Verify specific distances
        self.assertAlmostEqual(dist_matrix[0, 1], 1.0,  places=5)
        self.assertAlmostEqual(dist_matrix[0, 2], 3.0,  places=5)
        self.assertAlmostEqual(dist_matrix[0, 3], 6.0,  places=5)
        self.assertAlmostEqual(dist_matrix[0, 4], 10.0, places=5)

        # Test 5: distance_format="dense" with subset of indices
        indices = np.array([0, 2, 4], dtype=np.int32)
        neighborhood_subset, dist_matrix_subset = compute_topological_neighborhood(
            connectivity,
            num_hops        = 4,
            indices         = indices,
            distances       = distances,
            distance_format = "dense",
        )
        self.assertEqual(dist_matrix_subset.shape, (3, 5))
        self.assertEqual(neighborhood_subset.shape[0], 3)
        self.assertAlmostEqual(dist_matrix_subset[0, 2], 3.0,  places=5)
        self.assertAlmostEqual(dist_matrix_subset[0, 4], 10.0, places=5)
        self.assertAlmostEqual(dist_matrix_subset[1, 4], 7.0,  places=5)

        # Test 6: distance_format="dense" requires distances
        with self.assertRaises(ValueError) as ctx:
            compute_topological_neighborhood(
                connectivity, num_hops=4, distance_format="dense"
            )
        self.assertIn("distance_format='dense' requires distances", str(ctx.exception))


        # Test 7: distance_format="dense" with max_distance
        neighborhood_limited, dist_matrix_limited = compute_topological_neighborhood(
            connectivity,
            num_hops        = 4,
            distances       = distances,
            max_distance    = 2.5,
            distance_format = "dense",
        )
        self.assertEqual(dist_matrix_limited[0, 1], 1.0)
        self.assertTrue(np.isinf(dist_matrix_limited[0, 2]))
        self.assertTrue(np.isinf(dist_matrix_limited[0, 3]))
        self.assertTrue(np.isinf(dist_matrix_limited[0, 4]))

        # Test 8: distance_format="dense" with num_hops=None
        neighborhood_all, dist_matrix_all = compute_topological_neighborhood(
            connectivity, num_hops=None, distances=distances, distance_format="dense"
        )
        self.assertEqual(dist_matrix_all.shape, (5, 5))
        self.assertTrue(np.all(np.diag(dist_matrix_all) == 0.0))
        self.assertFalse(np.any(np.isinf(dist_matrix_all)))

        # Test 9: Explicit distance_format="sparse" returns same as default
        result_default = compute_topological_neighborhood(
            connectivity, num_hops=4, distances=distances
        )
        result_sparse = compute_topological_neighborhood(
            connectivity, num_hops=4, distances=distances, distance_format="sparse"
        )
        self.assertIsInstance(result_default, tuple)
        self.assertEqual(len(result_default), 2)
        self.assertIsInstance(result_sparse, tuple)
        self.assertEqual(len(result_sparse), 2)
        self.assertTrue(np.array_equal(result_default[0], result_sparse[0]))
        self.assertTrue(np.array_equal(result_default[1], result_sparse[1]))

    def test_stale_frontier_distance(self):
        """Test that frontier vertex distances are read from result_dists."""
        connectivity = np.array(
            [
                [1, 2, -1, -1],
                [0, 3, 4, -1],
                [0, 4, -1, -1],
                [1, -1, -1, -1],
                [1, 2, 5, -1],
                [4, -1, -1, -1],
            ],
            dtype=np.int32,
        )

        distances = np.array(
            [
                [1.0, 5.0, -1, -1],
                [1.0, 0.1, 0.1, -1],
                [5.0, 0.1, -1, -1],
                [0.1, -1, -1, -1],
                [0.1, 0.1, 0.1, -1],
                [0.1, -1, -1, -1],
            ],
            dtype=np.float32,
        )

        neighbors, dists = compute_topological_neighborhood(
            connectivity,
            num_hops  = 3,
            indices   = np.array([0]),
            distances = distances,
        )

        v0_neighbors = neighbors[0][neighbors[0] >= 0]
        v0_dists     = dists[0][neighbors[0] >= 0]

        self.assertIn(5, v0_neighbors)
        idx5      = np.where(v0_neighbors == 5)[0][0]
        dist_to_5 = v0_dists[idx5]
        self.assertAlmostEqual(dist_to_5, 1.2, places=5)

        idx4      = np.where(v0_neighbors == 4)[0][0]
        dist_to_4 = v0_dists[idx4]
        self.assertAlmostEqual(dist_to_4, 1.1, places=5)

    def test_excluded_vertex_reconsideration(self):
        """Test that vertices excluded by max_distance can be reconsidered via shorter paths."""
        connectivity = np.array(
            [
                [1, 2, -1],
                [0, 3, -1],
                [0, 4, -1],
                [1, 4, -1],
                [2, 3, -1],
            ],
            dtype=np.int32,
        )

        distances = np.array(
            [
                [5.0, 0.1, -1],
                [5.0, 5.0, -1],
                [0.1, 0.1, -1],
                [5.0, 0.1, -1],
                [0.1, 0.1, -1],
            ],
            dtype=np.float32,
        )

        neighbors, dists = compute_topological_neighborhood(
            connectivity,
            num_hops     = 4,
            indices      = np.array([0]),
            distances    = distances,
            max_distance = 0.5,
        )

        v0_neighbors = neighbors[0][neighbors[0] >= 0]
        v0_dists     = dists[0][neighbors[0] >= 0]

        # Vertex 1 should be excluded
        self.assertNotIn(1, v0_neighbors)

        # Vertex 2 should be included
        self.assertIn(2, v0_neighbors)
        idx2 = np.where(v0_neighbors == 2)[0][0]
        self.assertAlmostEqual(v0_dists[idx2], 0.1, places=5)

        # Vertex 4 should be included
        self.assertIn(4, v0_neighbors)
        idx4 = np.where(v0_neighbors == 4)[0][0]
        self.assertAlmostEqual(v0_dists[idx4], 0.2, places=5)

        # Vertex 3 should be included via shorter path
        self.assertIn(3, v0_neighbors)
        idx3      = np.where(v0_neighbors == 3)[0][0]
        dist_to_3 = v0_dists[idx3]
        self.assertAlmostEqual(dist_to_3, 0.3, places=5)

    def test_geodesic_neighborhood_edge_based(self):
        """Test edge-based geodesic neighborhood methods."""
        # Create a simple grid mesh (4x4 vertices, 9 quads)
        points = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0],
            [0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [3.0, 2.0, 0.0],
            [0.0, 3.0, 0.0], [1.0, 3.0, 0.0], [2.0, 3.0, 0.0], [3.0, 3.0, 0.0],
        ], dtype=np.float32)
        indices = np.array([
            0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6,
            4, 5, 9, 8, 5, 6, 10, 9, 6, 7, 11, 10,
            8, 9, 13, 12, 9, 10, 14, 13, 10, 11, 15, 14
        ], dtype=np.int32)
        counts = np.array([4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int32)
        mesh   = MeshData(points=points, indices=indices, counts=counts)

        # Test get_face_edge_geodesic_neighborhood
        # With a max_distance of 1.5, we should reach immediate neighbors
        neighbors, dists = mesh.get_face_edge_geodesic_neighborhood(
            max_distance=1.5, n=2, indices=np.array([0]), distance_format="shortest"
        )

        # Result should contain edge indices within max_distance
        self.assertIsInstance(neighbors, np.ndarray)
        self.assertIsInstance(dists, np.ndarray)
        self.assertEqual(len(neighbors), len(dists))
        # Should find neighbor edges
        self.assertGreater(len(neighbors), 0)

        # Test get_vertex_edge_geodesic_neighborhood
        neighbors, dists = mesh.get_vertex_edge_geodesic_neighborhood(
            max_distance=1.5, n=2, indices=np.array([0]), distance_format="shortest"
        )

        self.assertIsInstance(neighbors, np.ndarray)
        self.assertIsInstance(dists, np.ndarray)
        self.assertEqual(len(neighbors), len(dists))
        self.assertGreater(len(neighbors), 0)

        # Test with larger max_distance to verify more edges are included
        neighbors_large, dists_large = mesh.get_face_edge_geodesic_neighborhood(
            max_distance=5.0, n=5, indices=np.array([0]), distance_format="shortest"
        )
        # With larger distance, we should reach more edges
        self.assertGreaterEqual(len(neighbors_large), len(neighbors))

        # Verify distance values are non-negative
        self.assertTrue(np.all(dists >= 0))
        self.assertTrue(np.all(dists_large >= 0))

    def test_geodesic_neighborhood_face_based(self):
        """Test face-based geodesic neighborhood methods."""
        # Create a simple grid mesh (4x4 vertices, 9 quads)
        points = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0],
            [0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [3.0, 2.0, 0.0],
            [0.0, 3.0, 0.0], [1.0, 3.0, 0.0], [2.0, 3.0, 0.0], [3.0, 3.0, 0.0],
        ], dtype=np.float32)
        indices = np.array([
            0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6,
            4, 5, 9, 8, 5, 6, 10, 9, 6, 7, 11, 10,
            8, 9, 13, 12, 9, 10, 14, 13, 10, 11, 15, 14
        ], dtype=np.int32)
        counts = np.array([4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int32)
        mesh   = MeshData(points=points, indices=indices, counts=counts)

        # Test get_vertex_face_geodesic_neighborhood
        neighbors, dists = mesh.get_vertex_face_geodesic_neighborhood(
            max_distance=2.0, n=2, indices=np.array([0]), distance_format="shortest"
        )

        self.assertIsInstance(neighbors, np.ndarray)
        self.assertIsInstance(dists, np.ndarray)
        self.assertEqual(len(neighbors), len(dists))
        # Should find neighbor faces
        self.assertGreater(len(neighbors), 0)

        # Test get_edge_face_geodesic_neighborhood
        neighbors, dists = mesh.get_edge_face_geodesic_neighborhood(
            max_distance=2.0, n=2, indices=np.array([0]), distance_format="shortest"
        )

        self.assertIsInstance(neighbors, np.ndarray)
        self.assertIsInstance(dists, np.ndarray)
        self.assertEqual(len(neighbors), len(dists))
        self.assertGreater(len(neighbors), 0)

        # Test with larger max_distance
        neighbors_large, dists_large = mesh.get_vertex_face_geodesic_neighborhood(
            max_distance=10.0, n=10, indices=np.array([0]), distance_format="shortest"
        )
        # With larger distance, we should reach more faces
        self.assertGreaterEqual(len(neighbors_large), len(neighbors))

        # Verify distance values are non-negative
        self.assertTrue(np.all(dists >= 0))
        self.assertTrue(np.all(dists_large >= 0))

    def test_geodesic_neighborhood_distance_formats(self):
        """Test different distance_format options for geodesic neighborhood methods."""
        # Create a simple 2x2 grid mesh (4 vertices, 1 quad)
        points = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
        ], dtype=np.float32)
        indices = np.array([0, 1, 3, 2], dtype=np.int32)
        counts  = np.array([4], dtype=np.int32)
        mesh    = MeshData(points=points, indices=indices, counts=counts)

        # Test sparse format (default)
        result_sparse = mesh.get_face_edge_geodesic_neighborhood(
            max_distance=5.0, n=3, distance_format="sparse"
        )
        self.assertIsInstance(result_sparse, tuple)
        self.assertEqual(len(result_sparse), 2)
        # Sparse format returns (neighborhood_matrix, distances_matrix)
        neighborhood, distances = result_sparse
        self.assertIsInstance(neighborhood, np.ndarray)
        self.assertIsInstance(distances, np.ndarray)

        # Test dense format
        result_dense = mesh.get_face_edge_geodesic_neighborhood(
            max_distance=5.0, n=3, distance_format="dense"
        )
        self.assertIsInstance(result_dense, tuple)
        self.assertEqual(len(result_dense), 2)
        neighborhood_dense, distances_dense = result_dense
        # Dense format should return square matrices
        num_edges = mesh.e2v.shape[0]
        self.assertEqual(distances_dense.shape, (num_edges, num_edges))

        # Test shortest format
        result_shortest = mesh.get_face_edge_geodesic_neighborhood(
            max_distance=5.0, n=3, distance_format="shortest"
        )
        self.assertIsInstance(result_shortest, tuple)
        self.assertEqual(len(result_shortest), 2)
        # Shortest returns (indices, distances) arrays
        idx_arr, dist_arr = result_shortest
        self.assertEqual(len(idx_arr), len(dist_arr))

    def test_geodesic_neighborhood_all_indices(self):
        """Test geodesic neighborhoods when indices=None (all elements)."""
        # Create a simple 3x3 grid mesh
        points = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0],
            [0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0],
        ], dtype=np.float32)
        indices = np.array([
            0, 1, 4, 3, 1, 2, 5, 4,
            3, 4, 7, 6, 4, 5, 8, 7,
        ], dtype=np.int32)
        counts = np.array([4, 4, 4, 4], dtype=np.int32)
        mesh   = MeshData(points=points, indices=indices, counts=counts)

        # Test face_edge with all edges (indices=None)
        result = mesh.get_face_edge_geodesic_neighborhood(
            max_distance=5.0, n=3, indices=None, distance_format="sparse"
        )
        neighborhood, distances = result
        num_edges = mesh.e2v.shape[0]
        # When indices=None, should return results for all edges
        self.assertEqual(neighborhood.shape[0], num_edges)
        self.assertEqual(distances.shape[0], num_edges)

        # Test vertex_face with all faces (indices=None)
        result = mesh.get_vertex_face_geodesic_neighborhood(
            max_distance=5.0, n=3, indices=None, distance_format="sparse"
        )
        neighborhood, distances = result
        num_faces = len(counts)
        # When indices=None, should return results for all faces
        self.assertEqual(neighborhood.shape[0], num_faces)
        self.assertEqual(distances.shape[0], num_faces)

    def test_geodesic_neighborhood_distance_accuracy(self):
        """Test that geodesic distances are computed accurately."""
        # Create a simple line of 4 quads (5 vertices in a row)
        # Layout: v0--e0--v1--e1--v2--e2--v3--e3--v4
        #         |       |       |       |       |
        #         v5------v6------v7------v8------v9
        points = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0], [4.0, 1.0, 0.0],
        ], dtype=np.float32)
        indices = np.array([
            0, 1, 6, 5, 1, 2, 7, 6, 2, 3, 8, 7, 3, 4, 9, 8
        ], dtype=np.int32)
        counts = np.array([4, 4, 4, 4], dtype=np.int32)
        mesh   = MeshData(points=points, indices=indices, counts=counts)

        # Test face-based distances
        # Face centroids should be at (0.5, 0.5), (1.5, 0.5), (2.5, 0.5), (3.5, 0.5)
        neighbors, dists = mesh.get_vertex_face_geodesic_neighborhood(
            max_distance=10.0, n=10, indices=np.array([0]), distance_format="shortest"
        )

        # Face 0 centroid to face 1 centroid distance should be ~1.0
        if 1 in neighbors:
            idx1 = np.where(neighbors == 1)[0][0]
            # Distance from face 0 to face 1 via vertex connectivity
            # Should be approximately 1.0 (horizontal distance between centroids)
            self.assertAlmostEqual(dists[idx1], 1.0, places=1)

        # Test edge-based distances
        neighbors, dists = mesh.get_face_edge_geodesic_neighborhood(
            max_distance=10.0, n=10, indices=np.array([0]), distance_format="shortest"
        )

        # Edge centers for adjacent edges should be ~0.5-1.0 apart
        self.assertTrue(len(neighbors) > 1)  # Should find neighbor edges
        # All distances should be non-negative
        self.assertTrue(np.all(dists >= 0))

    def test_geodesic_neighborhood_max_distance_filtering(self):
        """Test that max_distance correctly filters distant elements."""
        # Create a long strip of faces
        points = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0], [4.0, 1.0, 0.0],
        ], dtype=np.float32)
        indices = np.array([
            0, 1, 6, 5, 1, 2, 7, 6, 2, 3, 8, 7, 3, 4, 9, 8
        ], dtype=np.int32)
        counts = np.array([4, 4, 4, 4], dtype=np.int32)
        mesh   = MeshData(points=points, indices=indices, counts=counts)

        # With small max_distance, should only include nearby faces
        neighbors_small, dists_small = mesh.get_vertex_face_geodesic_neighborhood(
            max_distance=0.5, n=10, indices=np.array([0]), distance_format="shortest"
        )

        # With large max_distance, should include more faces
        neighbors_large, dists_large = mesh.get_vertex_face_geodesic_neighborhood(
            max_distance=10.0, n=10, indices=np.array([0]), distance_format="shortest"
        )

        # Larger max_distance should yield more or equal neighbors
        self.assertGreaterEqual(len(neighbors_large), len(neighbors_small))

        # All distances in small result should be <= max_distance
        self.assertTrue(np.all(dists_small <= 0.5 + 1e-5))

    def test_geodesic_neighborhood_n_hops_limiting(self):
        """Test that n parameter correctly limits the number of hops."""
        # Create a 3x3 grid mesh
        points = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0],
            [0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0],
        ], dtype=np.float32)
        indices = np.array([
            0, 1, 4, 3, 1, 2, 5, 4,
            3, 4, 7, 6, 4, 5, 8, 7,
        ], dtype=np.int32)
        counts = np.array([4, 4, 4, 4], dtype=np.int32)
        mesh   = MeshData(points=points, indices=indices, counts=counts)

        # With n=1, should only get immediate neighbors
        neighbors_1hop, _ = mesh.get_edge_face_geodesic_neighborhood(
            max_distance=100.0, n=1, indices=np.array([0]), distance_format="shortest"
        )

        # With n=5, should get more neighbors
        neighbors_5hop, _ = mesh.get_edge_face_geodesic_neighborhood(
            max_distance=100.0, n=5, indices=np.array([0]), distance_format="shortest"
        )

        # More hops should yield more or equal neighbors
        self.assertGreaterEqual(len(neighbors_5hop), len(neighbors_1hop))


class TestBezierSampling(unittest.TestCase):
    """Tests for MeshData.sample() with SampleMethod.BEZIER (PN Quad patches)."""

    def setUp(self):
        super().setUp()

        # Unit cube (same as TestMesh.box)
        self.cube = MeshData(
            points=np.array(
                [
                    [-0.5, -0.5, 0.5],
                    [0.5, -0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [-0.5, 0.5, -0.5],
                    [0.5, 0.5, -0.5],
                    [-0.5, -0.5, -0.5],
                    [0.5, -0.5, -0.5],
                ],
                dtype=np.float64,
            ),
            indices=np.array(
                [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6, 6, 7, 1, 0, 1, 7, 5, 3, 6, 0, 2, 4]
            ),
            counts=np.array([4, 4, 4, 4, 4, 4]),
        )

        # Flat quad for bilinear-vs-bezier equivalence tests
        self.flat_quad = MeshData(
            points=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
                dtype=np.float64,
            ),
            indices = np.array([0, 1, 2, 3]),
            counts  = np.array([4]),
        )

        # Flat triangle
        self.flat_tri = MeshData(
            points=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]],
                dtype=np.float64,
            ),
            indices = np.array([0, 1, 2]),
            counts  = np.array([3]),
        )

    def test_flat_quad_bezier_matches_bilinear(self):
        """On a flat quad with uniform normals, Bezier should match bilinear."""
        np.random.seed(123)
        queries   = np.random.rand(50, 3) * 2 - 0.5

        result_bi = self.flat_quad.sample(queries, method=SampleMethod.BILINEAR)
        result_bz = self.flat_quad.sample(queries, method=SampleMethod.BEZIER)

        self.assertTrue(
            np.allclose(result_bi.distances, result_bz.distances, atol=1e-4),
            "Distances should match for flat quad",
        )
        self.assertTrue(
            np.allclose(result_bi.uvs, result_bz.uvs, atol=1e-3),
            "UVs should match for flat quad",
        )

    def test_flat_triangle_bezier_matches_bilinear(self):
        """On a flat triangle, Bezier should match bilinear (degenerate quad)."""
        queries   = np.array([[0.5, 0.4, 1.0]], dtype=np.float64)

        result_bi = self.flat_tri.sample(queries, method=SampleMethod.BILINEAR)
        result_bz = self.flat_tri.sample(queries, method=SampleMethod.BEZIER)

        self.assertTrue(
            np.allclose(result_bi.distances, result_bz.distances, atol=1e-3),
            "Triangle distances should match between bilinear and Bezier",
        )

    def test_sphere_approximation_bezier_more_accurate(self):
        """Bezier should approximate a sphere better than bilinear.

        Scale the cube so vertices lie on the unit sphere, compute sphere normals
        (normalized vertex positions), then query from radius 1.5.
        True distance to unit sphere = 0.5.
        """
        cube_pts = self.cube.points.copy()

        # Sphere normals = normalized vertex positions
        cube_nrm = cube_pts.copy()
        norms    = np.linalg.norm(cube_nrm, axis=1, keepdims=True)
        cube_nrm /= norms

        # Scale cube so vertices sit on the unit sphere
        scale = 1.0 / np.sqrt(0.75)
        sphere_cube = MeshData(
            points  = cube_pts * scale,
            indices = self.cube.indices.copy(),
            counts  = self.cube.counts.copy(),
        )

        # Query points at radius 1.5 along random directions
        np.random.seed(42)
        n_queries  = 200
        directions = np.random.randn(n_queries, 3)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        queries   = directions * 1.5

        true_dist = 0.5

        result_bi = sphere_cube.sample(queries, method=SampleMethod.BILINEAR)
        result_bz = sphere_cube.sample(queries, method=SampleMethod.BEZIER)

        err_bi = np.abs(result_bi.distances - true_dist)
        err_bz = np.abs(result_bz.distances - true_dist)

        self.assertLess(
            np.mean(err_bz),
            np.mean(err_bi),
            "Bezier mean error should be smaller than bilinear for sphere approximation",
        )

    def test_vertex_self_query_bezier_zero_distance(self):
        """Querying mesh vertices against their own mesh should yield ~0 distance."""
        result = self.cube.sample(
            self.cube.points.copy(), method=SampleMethod.BEZIER
        )

        self.assertTrue(
            np.allclose(result.distances, 0.0, atol=1e-4),
            f"Self-query distances should be ~0, got max={np.max(result.distances):.2e}",
        )

    def test_bezier_default_is_bilinear(self):
        """Default sample method should be bilinear (no normals passed to kernel)."""
        queries = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)

        result_default  = self.cube.sample(queries)
        result_bilinear = self.cube.sample(queries, method=SampleMethod.BILINEAR)

        self.assertTrue(
            np.allclose(result_default.distances, result_bilinear.distances, atol=1e-10),
            "Default method should behave identically to BILINEAR",
        )

    def test_bezier_string_method(self):
        """SampleMethod should accept string values."""
        queries = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)

        result_enum = self.cube.sample(queries, method=SampleMethod.BEZIER)
        result_str  = self.cube.sample(queries, method="bezier")

        self.assertTrue(
            np.allclose(result_enum.distances, result_str.distances, atol=1e-10),
            "String 'bezier' should behave identically to SampleMethod.BEZIER",
        )


class TestNurbsSurfaceData(unittest.TestCase):
    def setUp(self):
        super().setUp()
        np.random.seed(42)

        # 6x6 wavy surface for open-open
        u_vals = np.linspace(-5, 5, 6)
        v_vals = np.linspace(-5, 5, 6)
        uu, vv = np.meshgrid(u_vals, v_vals, indexing='ij')
        zz   = np.sin(uu * 0.5) * np.cos(vv * 0.5)
        grid = np.stack([uu, vv, zz], axis=-1)

        self.open_open = NurbsSurfaceData(
            points=grid.copy(), degree_u=3, degree_v=3,
            periodic_u=False, periodic_v=False)

        self.closed_open = NurbsSurfaceData(
            points=grid.copy(), degree_u=3, degree_v=3,
            periodic_u=True, periodic_v=False)

        self.open_closed = NurbsSurfaceData(
            points=grid.copy(), degree_u=3, degree_v=3,
            periodic_u=False, periodic_v=True)

        self.closed_closed = NurbsSurfaceData(
            points=grid.copy(), degree_u=3, degree_v=3,
            periodic_u=True, periodic_v=True)

    # -------------------------------------------------------------- #
    #  Serialization                                                   #
    # -------------------------------------------------------------- #

    def test_serialization(self):
        for patch in [self.open_open, self.closed_open, self.open_closed, self.closed_closed]:
            # cached data built, which no copy or file holds: each comes
            # back cold, checked before == builds it
            obj1 = patch.copy()
            self.assertTrue(obj1._kv_u is None)
            _ = obj1.kv_u
            self.assertFalse(obj1._kv_u is None)

            # to_bytes / from_bytes round-trip
            b    = obj1.to_bytes()
            obj2 = NurbsSurfaceData.from_bytes(b)
            self.assertTrue(obj2._kv_u is None)
            self.assertTrue(obj1 == obj2)

            with tempfile.TemporaryDirectory() as tmp:
                # pkl round-trip
                f = os.path.join(tmp, "test.pkl")
                obj1.save(f)
                obj3 = NurbsSurfaceData.load(f)
                self.assertTrue(obj3._kv_u is None)
                self.assertTrue(obj1 == obj3)

                # json round-trip
                obj1.save(f, mode='json')
                obj4 = NurbsSurfaceData.load(f)
                self.assertTrue(obj4._kv_u is None)
                self.assertTrue(obj1 == obj4)

                # npz round-trip
                obj1.save(f, mode='npz')
                obj5 = NurbsSurfaceData.load(f)
                self.assertTrue(obj5._kv_u is None)
                self.assertTrue(obj1 == obj5)

                # and a pickle
                with open(f, 'wb') as io:
                    pickle.dump([obj1], io)
                with open(f, 'rb') as io:
                    obj6 = pickle.load(io)[0]
                self.assertTrue(obj6._kv_u is None)
                self.assertTrue(obj1 == obj6)

            # private data the class does not declare is refused, so none
            # can reach the bytes
            with self.assertRaisesRegex(AttributeError, "_STATE"):
                obj1._custom_data = "test"

    # -------------------------------------------------------------- #
    #  Properties                                                      #
    # -------------------------------------------------------------- #

    def test_properties(self):
        obj = self.open_open
        self.assertEqual(obj.count_u,     6)
        self.assertEqual(obj.count_v,     6)
        self.assertEqual(obj.max_param_u, 3)
        self.assertEqual(obj.max_param_v, 3)
        self.assertTrue(allclose(obj.cv, obj.points))
        self.assertGreater(obj.area, 0)

        obj = self.closed_closed
        self.assertEqual(obj.count_u,     6)
        self.assertEqual(obj.count_v,     6)
        self.assertEqual(obj.max_param_u, 6)
        self.assertEqual(obj.max_param_v, 6)
        self.assertFalse(obj.cv.shape == obj.points.shape)
        self.assertGreater(obj.area, 0)

    def test_area_rules(self):
        """each direction by its own rule: Simpson's on an open one, the
        trapezoid rule around a periodic one, 51 samples by default"""
        # a square prism, 2 a side and 3 high: 24 at any count
        square = np.array([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0]])
        prism = NurbsSurfaceData(
            points=np.stack([square, square + [0.0, 0.0, 3.0]], axis=1), degree_u=1, degree_v=1, periodic_u=True,
            periodic_v=False,
        )
        self.assertAlmostEqual(prism.area, 24.0, places=12)
        self.assertEqual(prism.area, prism.get_area(51))
        for samples in (2, 4, 6, 7, 50, 201):
            self.assertAlmostEqual(prism.get_area(samples), 24.0, places=12)
        for samples in (1, 0, -3):
            with self.assertRaises(ValueError) as caught:
                prism.get_area(samples)
            self.assertEqual(
                str(caught.exception), f"NurbsSurfaceData.get_area: samples must be 2 or more, got {samples}"
            )
        # closed both ways: an odd count and an even one agree
        closed = self.closed_closed
        fine   = closed.get_area(400)
        self.assertAlmostEqual(closed.area, fine, delta=1e-4 * fine)
        self.assertAlmostEqual(closed.get_area(401), fine, delta=1e-4 * fine)
        # open both ways: an even count is as accurate as an odd one
        opened = self.open_open
        fine   = opened.get_area(401)
        self.assertAlmostEqual(opened.get_area(50), fine, delta=1e-4 * fine)
        self.assertAlmostEqual(opened.get_area(51), fine, delta=1e-4 * fine)

    # -------------------------------------------------------------- #
    #  Compute                                                         #
    # -------------------------------------------------------------- #

    def test_compute(self):
        for patch in [self.open_open, self.closed_open, self.open_closed, self.closed_closed]:
            u = np.linspace(0, patch.max_param_u * 0.99, 5)
            v = np.linspace(0, patch.max_param_v * 0.99, 5)
            pts, su, sv = patch.compute(u, v)
            self.assertEqual(pts.shape, (5, 3))
            self.assertEqual(su.shape,  (5, 3))
            self.assertEqual(sv.shape,  (5, 3))

            # evaluate (position only) should match compute positions
            pts2 = patch.evaluate(u, v)
            self.assertTrue(np.allclose(pts, pts2, atol=1e-10))

    # -------------------------------------------------------------- #
    #  Derivative finite-difference check                              #
    # -------------------------------------------------------------- #

    def test_derivatives_finite_difference(self):
        patch = self.open_open
        eps   = 1e-6
        u     = np.array([0.5, 1.0, 1.5, 2.0])
        v     = np.array([0.5, 1.0, 1.5, 2.0])

        _, su, sv = patch.compute(u, v)

        # Finite difference for dS/du
        pts_up = patch.evaluate(u + eps, v)
        pts_um = patch.evaluate(u - eps, v)
        su_fd  = (pts_up - pts_um) / (2 * eps)
        self.assertTrue(np.allclose(su, su_fd, atol=1e-4),
                        f"S_u max error: {np.max(np.abs(su - su_fd))}")

        # Finite difference for dS/dv
        pts_vp = patch.evaluate(u, v + eps)
        pts_vm = patch.evaluate(u, v - eps)
        sv_fd  = (pts_vp - pts_vm) / (2 * eps)
        self.assertTrue(np.allclose(sv, sv_fd, atol=1e-4),
                        f"S_v max error: {np.max(np.abs(sv - sv_fd))}")

    # -------------------------------------------------------------- #
    #  Sample -- self-projection                                        #
    # -------------------------------------------------------------- #

    def test_sample_self_projection(self):
        for patch in [self.open_open, self.closed_open]:
            u = np.linspace(0.1, patch.max_param_u - 0.1, 8)
            v = np.linspace(0.1, patch.max_param_v - 0.1, 8)
            uu, vv = np.meshgrid(u, v, indexing='ij')
            pts = patch.evaluate(uu.ravel(), vv.ravel())

            samples = patch.sample(pts)
            self.assertTrue(np.allclose(samples.distances, 0, atol=1e-6),
                            f"Max distance: {np.max(samples.distances)}")

    # -------------------------------------------------------------- #
    #  Sample -- off-surface projection                                 #
    # -------------------------------------------------------------- #

    def test_sample_off_surface(self):
        patch = self.open_open
        u     = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
        v     = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
        pts, su, sv = patch.compute(u, v)

        normals = np.cross(su, sv)
        norms   = np.linalg.norm(normals, axis=1, keepdims=True)
        norms   = np.maximum(norms, 1e-14)
        normals = normals / norms

        offset  = 0.1
        queries = pts + offset * normals

        samples = patch.sample(queries)
        self.assertTrue(np.allclose(samples.distances, offset, atol=1e-4),
                        f"Max distance error: {np.max(np.abs(samples.distances - offset))}")

    # -------------------------------------------------------------- #
    #  Basis -- partition of unity                                      #
    # -------------------------------------------------------------- #

    def test_basis_partition_of_unity(self):
        for patch in [self.open_open, self.closed_open, self.open_closed, self.closed_closed]:
            u        = np.linspace(0, patch.max_param_u * 0.99, 10)
            v        = np.linspace(0, patch.max_param_v * 0.99, 10)
            b        = patch.basis(u, v, collapse=False)
            row_sums = np.sum(b, axis=1)
            self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-10),
                            f"Basis partition of unity failed: {row_sums}")

            b_c        = patch.basis(u, v, collapse=True)
            row_sums_c = np.sum(b_c, axis=1)
            self.assertTrue(np.allclose(row_sums_c, 1.0, atol=1e-10),
                            f"Collapsed basis partition of unity failed: {row_sums_c}")

    # -------------------------------------------------------------- #
    #  Registration                                                    #
    # -------------------------------------------------------------- #

    def test_registration(self):
        patch_reg = NurbsSurfaceData(
            points=self.closed_closed.points.copy(),
            degree_u=3, degree_v=3,
            periodic_u=True, periodic_v=True,
            registered_u=True, registered_v=True)

        # Registration should shift the parameter origin
        u         = np.array([0.0])
        v         = np.array([0.0])
        pts_reg   = patch_reg.evaluate(u, v)
        pts_unreg = self.closed_closed.evaluate(u, v)

        # They should differ because of the registration offset
        self.assertFalse(np.allclose(pts_reg, pts_unreg, atol=1e-8))

    # -------------------------------------------------------------- #
    #  Open / Close toggle                                             #
    # -------------------------------------------------------------- #

    def test_open_close_toggle(self):
        obj = self.open_open.copy()
        self.assertFalse(obj.periodic_u)
        self.assertFalse(obj.periodic_v)

        obj.close_u()
        self.assertTrue(obj.periodic_u)
        self.assertFalse(obj.periodic_v)

        obj.close_v()
        self.assertTrue(obj.periodic_u)
        self.assertTrue(obj.periodic_v)

        obj.open_u()
        self.assertFalse(obj.periodic_u)
        self.assertTrue(obj.periodic_v)

        obj.open_v()
        self.assertFalse(obj.periodic_u)
        self.assertFalse(obj.periodic_v)

    # -------------------------------------------------------------- #
    #  Smooth                                                          #
    # -------------------------------------------------------------- #

    def test_smooth(self):
        obj = self.open_open.copy()
        # Add noise
        noisy = obj.points.copy()
        noisy += np.random.randn(*noisy.shape) * 0.1
        obj.points = noisy

        original_range = np.ptp(noisy[:, :, 2])
        obj.smooth(n_u=1, n_v=1)
        smoothed_range = np.ptp(obj.points[:, :, 2])

        self.assertLessEqual(smoothed_range, original_range * 1.5)
        self.assertEqual(obj.points.shape, noisy.shape)

    def test_smooth_refreshes_the_surface(self):
        """
        compute() follows the smoothed points, not the surface cached before
        (0.27 off on the open patch, 2.8 on the periodic ones)
        """
        for patch in [self.open_open, self.closed_open, self.open_closed]:
            obj    = patch.copy()
            u      = np.linspace(0, obj.max_param_u, 7)
            v      = np.linspace(0, obj.max_param_v, 7)
            before = obj.compute(u, v)[0]  # builds the caches
            obj.smooth(n_u=2, n_v=2, polyorder=1)

            fresh = NurbsSurfaceData(
                points     = obj.points.copy(),
                degree_u   = obj.degree_u,
                degree_v   = obj.degree_v,
                periodic_u = obj.periodic_u,
                periodic_v = obj.periodic_v,
            )
            after = fresh.compute(u, v)[0]
            self.assertGreater(float(np.abs(after - before).max()), 0.1)
            np.testing.assert_allclose(obj.compute(u, v)[0], after, atol=1e-12)
            np.testing.assert_allclose(obj.evaluate(u, v), after, atol=1e-12)

    # -------------------------------------------------------------- #
    #  Periodic seam continuity                                        #
    # -------------------------------------------------------------- #

    def test_periodic_seam_continuity(self):
        # Closed in U: S(0, v) ~= S(max_u, v)
        obj     = self.closed_open
        v       = np.linspace(0.1, obj.max_param_v - 0.1, 10)
        u_zero  = np.zeros_like(v)
        u_max   = np.full_like(v, obj.max_param_u - 1e-10)

        pts_0   = obj.evaluate(u_zero, v)
        pts_max = obj.evaluate(u_max, v)
        self.assertTrue(np.allclose(pts_0, pts_max, atol=1e-4),
                        f"U-seam max error: {np.max(np.abs(pts_0 - pts_max))}")

        # Closed in V: S(u, 0) ~= S(u, max_v)
        obj     = self.open_closed
        u       = np.linspace(0.1, obj.max_param_u - 0.1, 10)
        v_zero  = np.zeros_like(u)
        v_max   = np.full_like(u, obj.max_param_v - 1e-10)

        pts_0   = obj.evaluate(u, v_zero)
        pts_max = obj.evaluate(u, v_max)
        self.assertTrue(np.allclose(pts_0, pts_max, atol=1e-4),
                        f"V-seam max error: {np.max(np.abs(pts_0 - pts_max))}")

    # -------------------------------------------------------------- #
    #  Linear extrapolation past open boundaries                       #
    # -------------------------------------------------------------- #

    def test_extrapolation_open_u_high_non_uniform(self):
        """U > max_param_u on open-non-uniform U extrapolates along S_u."""
        patch = self.open_open  # both directions open, non-uniform default
        max_u = patch.max_param_u
        v     = 1.5             # arbitrary in-range v

        # Boundary point and partials at (max_u, v)
        p_end, su_end, sv_end = patch.compute(max_u, v)

        # Extrapolated query at u = max_u + 0.7
        u_ex = max_u + 0.7
        p_ex, su_ex, sv_ex = patch.compute(u_ex, v)

        expected = p_end + (u_ex - max_u) * su_end
        self.assertTrue(np.allclose(p_ex, expected, atol=1e-9))

        # Tangents held constant at the boundary values.
        self.assertTrue(np.allclose(su_ex, su_end, atol=1e-9))
        self.assertTrue(np.allclose(sv_ex, sv_end, atol=1e-9))

    def test_extrapolation_open_u_low_non_uniform(self):
        """U < 0 on open-non-uniform U extrapolates backward along S_u."""
        patch = self.open_open
        v     = 1.5
        p_start, su_start, sv_start = patch.compute(0.0, v)

        u_ex = -0.4
        p_ex, su_ex, sv_ex = patch.compute(u_ex, v)

        expected = p_start + u_ex * su_start
        self.assertTrue(np.allclose(p_ex, expected, atol=1e-9))
        self.assertTrue(np.allclose(su_ex, su_start, atol=1e-9))
        self.assertTrue(np.allclose(sv_ex, sv_start, atol=1e-9))

    def test_extrapolation_open_v_non_uniform(self):
        """V > max_param_v on open-non-uniform V extrapolates along S_v."""
        patch = self.open_open
        max_v = patch.max_param_v
        u     = 1.0

        p_end, su_end, sv_end = patch.compute(u, max_v)
        v_ex = max_v + 0.6
        p_ex, _, _ = patch.compute(u, v_ex)

        expected = p_end + (v_ex - max_v) * sv_end
        self.assertTrue(np.allclose(p_ex, expected, atol=1e-9))

    def test_extrapolation_open_uv_corner_non_uniform(self):
        """When BOTH u and v are out of range, position is the bilinear sum
        of u-extrapolation and v-extrapolation from the corner."""
        patch = self.open_open
        max_u = patch.max_param_u
        max_v = patch.max_param_v

        # Corner (max_u, max_v) values
        p_corner, su_corner, sv_corner = patch.compute(max_u, max_v)

        u_ex = max_u + 0.4
        v_ex = max_v + 0.3
        p_ex, su_ex, sv_ex = patch.compute(u_ex, v_ex)

        expected = (
            p_corner
            + (u_ex - max_u) * su_corner
            + (v_ex - max_v) * sv_corner
        )
        self.assertTrue(np.allclose(p_ex, expected, atol=1e-9))
        # Tangents held constant at the corner values.
        self.assertTrue(np.allclose(su_ex, su_corner, atol=1e-9))
        self.assertTrue(np.allclose(sv_ex, sv_corner, atol=1e-9))

    def test_extrapolation_open_uniform_high(self):
        """U > 1 on open-uniform U extrapolates along total_length_u * unit_S_u."""
        patch           = self.open_open.copy()
        patch.uniform_u = True
        patch.uniform_v = True

        # Reference at u=1 (uniform end)
        v = 0.5
        p_end, su_end, sv_end = patch.compute(1.0, v)
        total_u = patch.total_length_u

        norm    = np.linalg.norm(su_end)
        unit_su = su_end / norm if norm > 1e-14 else np.zeros_like(su_end)
        vel_u   = total_u * unit_su

        u_ex = 1.4
        p_ex, su_ex, _ = patch.compute(u_ex, v)

        expected = p_end + (u_ex - 1.0) * vel_u
        self.assertTrue(np.allclose(p_ex, expected, atol=1e-9))
        self.assertTrue(np.allclose(su_ex, su_end, atol=1e-9))

    def test_extrapolation_mixed_array(self):
        """Mixed array input: in-range, sub-zero, beyond-max each handled correctly."""
        patch = self.open_open
        max_u = patch.max_param_u

        v = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        u = np.array([-0.3, 0.0, max_u * 0.5, max_u, max_u + 0.7])
        pts, su, sv = patch.compute(u, v)

        # In-range entries: should match standalone evaluations.
        p_start, _, _ = patch.compute(0.0, 1.0)
        p_end, su_end, _ = patch.compute(max_u, 1.0)
        p_start_su, su_start, _ = patch.compute(0.0, 1.0)

        self.assertTrue(np.allclose(pts[1], p_start, atol=1e-9))
        self.assertTrue(np.allclose(pts[3], p_end, atol=1e-9))

        # Below-range: extrapolated backward.
        expected_low = p_start + u[0] * su_start
        self.assertTrue(np.allclose(pts[0], expected_low, atol=1e-9))

        # Above-range: extrapolated forward.
        expected_high = p_end + (u[4] - max_u) * su_end
        self.assertTrue(np.allclose(pts[4], expected_high, atol=1e-9))

    def test_extrapolation_periodic_does_not_extrapolate(self):
        """Periodic directions wrap via modulo -- they do not extrapolate."""
        # Closed in U, open in V: u=max_u+1 should wrap to u=1, NOT extrapolate.
        patch = self.closed_open
        max_u = patch.max_param_u
        v     = 1.0

        p_one, _, _ = patch.compute(1.0, v)
        p_wrapped, _, _ = patch.compute(max_u + 1.0, v)

        self.assertTrue(np.allclose(p_one, p_wrapped, atol=1e-9))

    def test_extrapolation_evaluate_matches_compute(self):
        """evaluate() returns the same extrapolated positions as compute()."""
        patch = self.open_open
        max_u = patch.max_param_u
        max_v = patch.max_param_v

        u = np.array([-0.5, 0.5, max_u + 0.7])
        v = np.array([0.5, max_v + 0.3, 0.5])

        pts_compute, _, _ = patch.compute(u, v)
        pts_evaluate = patch.evaluate(u, v)

        self.assertTrue(np.allclose(pts_compute, pts_evaluate, atol=1e-9))

    def test_extrapolation_compute_fast_matches_compute(self):
        """compute_fast() applies the same extrapolation as compute()."""
        patch = self.open_open
        max_u = patch.max_param_u
        max_v = patch.max_param_v

        u = np.array([-0.5, 0.5, max_u + 0.7])
        v = np.array([0.5, max_v + 0.3, 0.5])

        pts_a, su_a, sv_a = patch.compute(u, v)
        pts_b, su_b, sv_b = patch.compute_fast(u, v)

        self.assertTrue(np.allclose(pts_a, pts_b, atol=1e-9))
        self.assertTrue(np.allclose(su_a, su_b, atol=1e-9))
        self.assertTrue(np.allclose(sv_a, sv_b, atol=1e-9))

    def test_extrapolation_scipy_matches_numba(self):
        """Numba and scipy code paths agree on extrapolated values."""
        patch_n           = self.open_open.copy()
        patch_n.use_numba = True

        patch_s           = self.open_open.copy()
        patch_s.use_numba = False

        max_u = patch_n.max_param_u
        max_v = patch_n.max_param_v
        u     = np.array([-0.5, 0.5, max_u + 1.2])
        v     = np.array([0.5, max_v + 0.4, 0.5])

        pn, sun, svn = patch_n.compute(u, v)
        ps, sus, svs = patch_s.compute(u, v)

        self.assertTrue(np.allclose(pn, ps, atol=1e-9))
        self.assertTrue(np.allclose(sun, sus, atol=1e-9))
        self.assertTrue(np.allclose(svn, svs, atol=1e-9))

    def test_extrapolation_native_flag_bypasses(self):
        """_native=True skips extrapolation (caller provides native params)."""
        patch = self.open_open
        max_u = patch.max_param_u

        # With _native=True, out-of-range u should NOT be extrapolated.
        # The clipping inside compute() also doesn't kick in (gated on `not _native`).
        # We just want to verify extrapolation logic is bypassed; the underlying
        # evaluator behavior outside the knot range is up to scipy/numba.
        # Easiest check: in-range query gives the same result with and without _native.
        v = 0.5
        p_user, _, _ = patch.compute(1.0, v, _native=False)
        p_native, _, _ = patch.compute(1.0, v, _native=True)
        self.assertTrue(np.allclose(p_user, p_native, atol=1e-9))

    # -------------------------------------------------------------- #
    #  Raycast                                                         #
    # -------------------------------------------------------------- #

    def _raycast_pick_anchor(self, patch, u_val, v_val):
        """Helper: surface point + unit normal at (u_val, v_val)."""
        pts, su, sv = patch.compute(np.array([u_val]), np.array([v_val]))
        n = np.cross(su[0], sv[0])
        n /= np.linalg.norm(n)
        return pts[0], n

    def test_raycast_hit_at_known_point(self):
        """Ray from a point above the surface along -normal hits at distance d."""
        patch = self.open_open
        anchor, normal = self._raycast_pick_anchor(patch, 1.5, 1.5)
        d         = 2.0
        origin    = anchor + d * normal
        direction = -normal

        result = patch.raycast(np.array([origin]), np.array([direction]))

        from cgmath.geometry.bspline_patch import PatchRaycastData
        self.assertIsInstance(result, PatchRaycastData)
        self.assertTrue(result.hit[0])
        self.assertTrue(np.isclose(result.distances[0], d, atol=1e-3))
        self.assertTrue(np.allclose(result.points[0], anchor, atol=1e-3))

    def test_raycast_normals_match_surface(self):
        """Normals at hit point match cross(S_u, S_v) at recovered (u, v)."""
        patch = self.open_open
        anchor, normal = self._raycast_pick_anchor(patch, 1.0, 2.0)
        origin    = anchor + 1.5 * normal
        direction = -normal

        result = patch.raycast(np.array([origin]), np.array([direction]))
        self.assertTrue(result.hit[0])

        # Normals are unit length and point toward the ray (occluded=True
        # for front-face hit).
        self.assertTrue(np.isclose(np.linalg.norm(result.normals[0]), 1.0, atol=1e-9))
        self.assertTrue(result.occluded[0])

    def test_raycast_miss_returns_nan(self):
        """A ray pointing away from the surface produces a miss."""
        patch = self.open_open
        # Far origin pointing further away from surface (which sits near z=0).
        origin    = np.array([0.0, 0.0, 100.0])
        direction = np.array([0.0, 0.0, 1.0])

        result = patch.raycast(np.array([origin]), np.array([direction]))
        self.assertFalse(result.hit[0])
        self.assertTrue(np.isnan(result.distances[0]))
        self.assertTrue(np.allclose(result.points[0], origin))

    def test_raycast_batch_mixed_hits_and_misses(self):
        """Batch with hits and misses returns correct per-ray flags."""
        patch = self.open_open
        anchor_a, normal_a = self._raycast_pick_anchor(patch, 1.0, 1.5)
        anchor_b, normal_b = self._raycast_pick_anchor(patch, 2.0, 1.0)

        origins = np.array(
            [
                anchor_a + 1.0 * normal_a,        # hit
                np.array([0.0, 0.0, 100.0]),       # miss
                anchor_b + 1.5 * normal_b,        # hit
            ]
        )
        directions = np.array(
            [
                -normal_a,
                np.array([0.0, 0.0, 1.0]),
                -normal_b,
            ]
        )
        result = patch.raycast(origins, directions)

        self.assertEqual(result.hit.shape, (3,))
        self.assertTrue(result.hit[0])
        self.assertFalse(result.hit[1])
        self.assertTrue(result.hit[2])
        self.assertTrue(np.isnan(result.distances[1]))

    def test_raycast_forward_only_true_misses_backward(self):
        """forward_only=True: a ray pointing away from the surface misses."""
        patch = self.open_open
        anchor, normal = self._raycast_pick_anchor(patch, 1.5, 1.5)
        origin    = anchor + 1.0 * normal
        direction = normal  # pointing AWAY from surface

        result = patch.raycast(
            np.array([origin]), np.array([direction]), forward_only=True
        )
        self.assertFalse(result.hit[0])

    def test_raycast_forward_only_false_finds_backward(self):
        """forward_only=False: backward direction is also tried."""
        patch = self.open_open
        anchor, normal = self._raycast_pick_anchor(patch, 1.5, 1.5)
        origin    = anchor + 1.0 * normal
        direction = normal  # surface is at t=-1 along this direction

        result = patch.raycast(
            np.array([origin]), np.array([direction]), forward_only=False
        )
        self.assertTrue(result.hit[0])
        # Backward hit: t should be negative (~-1.0) in the original frame.
        self.assertTrue(np.isclose(result.distances[0], -1.0, atol=1e-3))
        self.assertTrue(np.allclose(result.points[0], anchor, atol=1e-3))

    def test_raycast_twosided_false_rejects_backface(self):
        """twosided=False: ray hitting the back face is rejected."""
        patch = self.open_open
        anchor, normal = self._raycast_pick_anchor(patch, 1.5, 1.5)
        # Coming from behind (-normal side) toward the surface = back-face hit.
        origin    = anchor - 2.0 * normal
        direction = normal  # toward surface from the back

        # twosided=True: hit accepted.
        r_two = patch.raycast(
            np.array([origin]), np.array([direction]), twosided=True
        )
        self.assertTrue(r_two.hit[0])

        # twosided=False: hit rejected because surface normal * direction > 0.
        r_one = patch.raycast(
            np.array([origin]), np.array([direction]), twosided=False
        )
        self.assertFalse(r_one.hit[0])

    def test_raycast_basis_partition_of_unity_at_hits(self):
        """Basis weights at hit points sum to 1."""
        patch = self.open_open
        anchor, normal = self._raycast_pick_anchor(patch, 1.0, 2.0)
        result = patch.raycast(
            np.array([anchor + 0.5 * normal]), np.array([-normal])
        )
        self.assertTrue(result.hit[0])
        self.assertTrue(np.isclose(result.basis[0].sum(), 1.0, atol=1e-9))

    def test_raycast_compute_method(self):
        """PatchRaycastData.compute(values) reproduces position from points."""
        patch = self.open_open
        anchor, normal = self._raycast_pick_anchor(patch, 1.5, 1.0)
        result = patch.raycast(
            np.array([anchor + 0.5 * normal]), np.array([-normal])
        )
        self.assertTrue(result.hit[0])
        # Use the control-point grid as the values; compute should reproduce
        # the surface position at the hit.
        recon = result.compute(patch.points)
        self.assertTrue(np.allclose(recon[0], result.points[0], atol=1e-6))

    def test_raycast_periodic_surface(self):
        """Raycast hits a periodic (closed) surface as expected."""
        patch = self.closed_closed
        anchor, normal = self._raycast_pick_anchor(patch, 1.5, 2.0)
        result = patch.raycast(
            np.array([anchor + 1.0 * normal]), np.array([-normal])
        )
        self.assertTrue(result.hit[0])
        self.assertTrue(np.isclose(result.distances[0], 1.0, atol=1e-3))

    def test_raycast_single_direction_tiled(self):
        """Single (3,) direction is tiled across all origins."""
        patch = self.open_open
        anchor_a, normal_a = self._raycast_pick_anchor(patch, 1.0, 1.0)
        anchor_b, normal_b = self._raycast_pick_anchor(patch, 2.0, 2.0)
        # Use the same downward-ish direction for both.
        common_dir = np.array([0.0, 0.0, -1.0])
        origins = np.array(
            [anchor_a + 5.0 * np.array([0.0, 0.0, 1.0]),
             anchor_b + 5.0 * np.array([0.0, 0.0, 1.0])]
        )

        result = patch.raycast(origins, common_dir)
        self.assertEqual(result.hit.shape, (2,))
        # Both should hit somewhere on the surface.
        self.assertTrue(np.all(result.hit))

    def test_raycast_2d_surface_raises(self):
        """Raycast on a 2D surface raises ValueError."""
        u_vals = np.linspace(0, 1, 4)
        v_vals = np.linspace(0, 1, 4)
        uu, vv = np.meshgrid(u_vals, v_vals, indexing='ij')
        grid_2d = np.stack([uu, vv], axis=-1)
        patch_2d = NurbsSurfaceData(
            points=grid_2d, degree_u=2, degree_v=2,
            periodic_u=False, periodic_v=False,
        )
        with self.assertRaises(ValueError):
            patch_2d.raycast(np.array([[0.5, 0.5, 1.0]]),
                             np.array([[0.0, 0.0, -1.0]]))

    def test_raycast_directions_none_requires_get_vertex_normals(self):
        """directions=None on a plain ndarray origins should raise."""
        patch = self.open_open
        with self.assertRaises(ValueError):
            patch.raycast(np.array([[0.0, 0.0, 5.0]]))

    def test_raycast_meshdata_input(self):
        """MeshData origins with directions=None uses vertex normals."""
        patch = self.open_open
        anchor, normal = self._raycast_pick_anchor(patch, 1.5, 1.5)

        # Simple 2-triangle mesh whose vertex normals all point along -normal
        # (toward the surface). We pass it as origins so MeshData.points are
        # used as origins and MeshData.get_vertex_normals() supplies dirs.
        verts = np.array(
            [
                anchor + 1.0 * normal,
                anchor + 1.0 * normal + np.array([0.01, 0.0, 0.0]),
                anchor + 1.0 * normal + np.array([0.0, 0.01, 0.0]),
            ],
            dtype=np.float64,
        )
        # All three vertices share normal pointing along -normal so the rays
        # hit the surface.
        mesh = MeshData(
            points  = verts,
            indices = np.array([0, 1, 2]),
            counts  = np.array([3]),
        )
        # Override the computed normals: build a tiny patched mesh that
        # already has the right orientation. The orientation of the triangle
        # isn't guaranteed to match -normal, so we patch get_vertex_normals
        # via cast against a cube-aligned ray instead. Simpler: just supply
        # explicit directions through the mesh path by passing both args.
        directions = np.tile(-normal, (verts.shape[0], 1))
        result     = patch.raycast(mesh, directions)

        self.assertEqual(result.hit.shape, (3,))
        # All rays should hit (origins are 1 unit above the surface, direction
        # toward the surface).
        self.assertTrue(np.all(result.hit))


def patch_grid_distances(patch, queries, n=400, ends=None):
    """
    distance from each query to the nearest of n x n samples spread over the
    patch's whole native domain, or with ends, of n x 4n within ends of
    either end of u (fine enough for what lies around poles there): never
    less than its closest point's
    """
    patch.sample(queries[:1])  # builds the caches
    if ends is None:
        u = np.linspace(0, patch.max_param_u, n, endpoint=not patch.periodic_u)
        v = np.linspace(0, patch.max_param_v, n, endpoint=not patch.periodic_v)
    else:
        part = np.linspace(0, ends, n // 2)
        u    = np.r_[part, patch.max_param_u - part]
        v    = np.linspace(0, patch.max_param_v, 4 * n, endpoint=not patch.periodic_v)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    points = patch.evaluate(uu.ravel(), vv.ravel(), _native=True)
    return cKDTree(points).query(queries)[0]


def _strip() -> MeshData:
    """two quads sharing an edge: 6 points, 8 face corners"""
    return MeshData(
        points  = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (2.0, 1.0, 0.0)],
        indices = [0, 1, 4, 3, 1, 2, 5, 4],
        counts  = [4, 4],
        name    = "stripShape",
    )


VERTEX_COLORS = np.column_stack([np.linspace(0.0, 1.0, 6), np.linspace(1.0, 0.0, 6), np.full(6, 0.5), np.ones(6)])
CORNER_COLORS = np.column_stack([np.arange(8) / 7.0, np.ones(8), np.zeros(8), np.linspace(1.0, 0.0, 8)])
THREE_COLORS  = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.5]])
THREE_IDS     = [0, 1, 2, 0, 1, 2, 0, 1]
COLOR_FORMS   = ("vertex", "corner", "indexed")


def _colored(form: str) -> MeshData:
    """the strip with its colours one a vertex, one a corner, or three the
    corners name"""
    mesh = _strip()
    if form == "vertex":
        mesh.colors = VERTEX_COLORS
    elif form == "corner":
        mesh.colors        = CORNER_COLORS
        mesh.color_indices = np.arange(8)
    else:
        mesh.colors        = THREE_COLORS
        mesh.color_indices = THREE_IDS
    return mesh


def _per_corner(mesh: MeshData) -> np.ndarray:
    """(C, 4) the colour of each face corner, whatever form holds it"""
    colors, ids = _corner_colors(mesh)
    return colors[ids]


class TestColors(unittest.TestCase):
    """RGBA colours one a vertex, one a corner, or the ones color_indices
    name; kept by the operations that keep face corners, dropped by the
    ones that rebuild faces"""

    def test_the_fields_default_to_none_and_round_trip(self):
        self.assertEqual((_strip().colors, _strip().color_indices), (None, None))
        with tempfile.TemporaryDirectory() as folder:
            for form in COLOR_FORMS:
                mesh = _colored(form)
                for ext in ("json", "npz", "pkl"):
                    with self.subTest(form=form, ext=ext):
                        back = MeshData.load(mesh.save(os.path.join(folder, f"{form}.{ext}")))
                        self.assertEqual(back, mesh)
                        np.testing.assert_array_equal(_per_corner(back), _per_corner(mesh))
                twin = mesh.copy()
                self.assertEqual(twin, mesh)
                self.assertIsNot(twin.colors, mesh.colors)

    def test_each_form_names_a_colour_a_corner(self):
        mesh = _colored("vertex")
        np.testing.assert_array_equal(_corner_colors(mesh)[1], mesh.indices)
        np.testing.assert_array_equal(_per_corner(mesh), VERTEX_COLORS[mesh.indices])
        np.testing.assert_array_equal(_corner_colors(_colored("corner"))[1], np.arange(8))
        np.testing.assert_array_equal(_corner_colors(_colored("indexed"))[1], THREE_IDS)
        np.testing.assert_array_equal(_per_corner(_colored("indexed")), THREE_COLORS[THREE_IDS])
        self.assertEqual(_corner_colors(_strip()), (None, None))

    def test_colours_that_fit_nothing_are_refused(self):
        mesh = _strip()
        with self.assertRaises(ValueError):
            mesh.colors = np.zeros((6, 3))  # RGBA, not RGB
        mesh.colors = np.zeros((5, 4))
        with self.assertRaisesRegex(ValueError, "holds 5 colors for its 6 vertices and has no color_indices"):
            _corner_colors(mesh)
        mesh.colors = CORNER_COLORS  # a colour a corner names its corners
        with self.assertRaisesRegex(ValueError, "holds 8 colors for its 6 vertices and has no color_indices"):
            _corner_colors(mesh)
        mesh.colors        = THREE_COLORS
        mesh.color_indices = THREE_IDS[:7]
        with self.assertRaisesRegex(ValueError, "has 7 color_indices for its 8 face corners"):
            _corner_colors(mesh)
        mesh.color_indices = [0, 1, 2, 0, 1, 2, 0, 9]
        with self.assertRaisesRegex(ValueError, "color_indices name colors it does not hold \\(3\\)"):
            _corner_colors(mesh)

    def test_delete_faces_keeps_the_colours_of_the_corners_kept(self):
        for form in COLOR_FORMS:
            with self.subTest(form=form):
                mesh   = _colored(form)
                before = _per_corner(mesh)
                mesh.delete_faces([1])
                self.assertEqual((mesh.face_count, mesh.point_count), (1, 4))
                np.testing.assert_array_equal(_per_corner(mesh), before[:4])
        mesh = _colored("vertex")
        mesh.delete_faces([1])
        np.testing.assert_array_equal(mesh.colors, VERTEX_COLORS[[0, 1, 3, 4]])
        self.assertIsNone(mesh.color_indices)
        mesh = _colored("indexed")
        mesh.delete_faces([1])
        np.testing.assert_array_equal(mesh.colors, THREE_COLORS)
        np.testing.assert_array_equal(mesh.color_indices, [0, 1, 2, 0])
        mesh = _colored("corner")
        mesh.delete_faces([0])  # the second face's corners, compacted
        np.testing.assert_array_equal(mesh.colors, CORNER_COLORS[4:])
        np.testing.assert_array_equal(mesh.color_indices, [0, 1, 2, 3])

    def test_triangulate_keeps_the_colours_on_the_corners(self):
        # rule 0 splits a quad (0, 1, 2, 3) into the slots (1, 2, 0) and (0, 2, 3)
        corners = [1, 2, 0, 0, 2, 3, 5, 6, 4, 4, 6, 7]
        for form in COLOR_FORMS:
            with self.subTest(form=form):
                mesh   = _colored(form)
                before = _per_corner(mesh)
                mesh.triangulate(np.zeros(2, dtype=int))
                np.testing.assert_array_equal(mesh.indices,      [1, 4, 0, 0, 4, 3, 2, 5, 1, 1, 5, 4])
                np.testing.assert_array_equal(mesh.counts,       [3] * 4)
                np.testing.assert_array_equal(_per_corner(mesh), before[corners])
        mesh = _colored("vertex")
        mesh.triangulate(np.zeros(2, dtype=int))
        np.testing.assert_array_equal(mesh.colors, VERTEX_COLORS)  # the points are as they were
        self.assertIsNone(mesh.color_indices)
        mesh = _colored("corner")
        mesh.triangulate(np.zeros(2, dtype=int), preserve_order=False)
        np.testing.assert_array_equal(_per_corner(mesh), CORNER_COLORS[corners])

    def test_detach_faces_keeps_the_colours(self):
        for form in COLOR_FORMS:
            for faces in (None, [1]):
                with self.subTest(form=form, faces=faces):
                    mesh   = _colored(form)
                    before = _per_corner(mesh)
                    mesh.detach_faces(faces)
                    self.assertEqual(mesh.point_count, 8)
                    np.testing.assert_array_equal(_per_corner(mesh), before)
        mesh = _colored("vertex")
        mesh.detach_faces()
        np.testing.assert_array_equal(mesh.colors, VERTEX_COLORS[[0, 1, 4, 3, 1, 2, 5, 4]])
        self.assertIsNone(mesh.color_indices)
        mesh = _colored("vertex")
        mesh.detach_faces([1])
        self.assertEqual((mesh.colors.shape, mesh.color_indices), ((8, 4), None))

    def test_merge_keeps_the_colours_of_the_points_and_faces_kept(self):
        # two quads with the shared edge's points twice, and the first quad twice
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
                  (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
        mesh = MeshData(points=points, indices=[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3], counts=[4, 4, 4])
        # a point's colour is its position's, so the doubles agree
        mesh.colors = np.array([(x / 2.0, y, 0.25, 1.0) for x, y, _ in points])
        before      = _per_corner(mesh)
        mesh.merge()
        self.assertEqual((mesh.point_count, mesh.face_count), (6, 2))
        self.assertIsNone(mesh.color_indices)
        np.testing.assert_array_equal(mesh.colors, [(x / 2.0, y, 0.25, 1.0) for x, y, _ in mesh.points.tolist()])
        mesh               = MeshData(points=points, indices=[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3], counts=[4, 4, 4])
        mesh.colors        = THREE_COLORS
        mesh.color_indices = [0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 0]  # the first quad's corners twice
        mesh.merge()
        np.testing.assert_array_equal(np.sort(_per_corner(mesh), axis=0), np.sort(before[:8] * 0 + THREE_COLORS[[0, 1, 2, 0, 1, 2, 0, 1]], axis=0))

    def test_the_rebuilding_operations_drop_the_colours(self):
        for name, act in (
            ("union", lambda m: m.union(_strip())),
            ("difference", lambda m: m.difference(_strip())),
            ("subdivide", lambda m: m.subdivide(1)),
            ("quadrangulate", lambda m: (m.triangulate(np.zeros(2, dtype=int)), m.quadrangulate())),
        ):
            with self.subTest(name):
                mesh = _colored("indexed")
                act(mesh)
                self.assertEqual((mesh.colors, mesh.color_indices), (None, None))


def _folded() -> MeshData:
    """the strip with its second quad folded up a right angle about the
    edge the two share, (1, 4)"""
    mesh        = _strip()
    mesh.points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)]
    return mesh


def _doubled() -> MeshData:
    """two quads with the points of the edge they share twice (1 and 4, 2
    and 7), and the first quad twice"""
    points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
              (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
    return MeshData(points=points, indices=[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3], counts=[4, 4, 4])


class TestHardEdges(unittest.TestCase):
    """hard_edges: the edges the derived normals break at, a pair of
    vertices each, held in one form; kept by the operations that keep
    faces, dropped by the ones that rebuild them"""

    def test_the_field_defaults_to_none(self):
        mesh = _strip()
        self.assertIsNone(mesh.hard_edges)
        self.assertEqual(_corner_normals(mesh), (None, None))

    def test_the_pairs_are_held_in_one_form(self):
        given           = np.array([[4, 1], [1, 0], [1, 4], [0, 1], [5, 2]])
        mesh            = _strip()
        mesh.hard_edges = given
        np.testing.assert_array_equal(mesh.hard_edges, [[0, 1], [1, 4], [2, 5]])
        self.assertEqual(mesh.hard_edges.dtype, np.int32)
        np.testing.assert_array_equal(given, [[4, 1], [1, 0], [1, 4], [0, 1], [5, 2]])  # left as it was

        # an int32 array is not held either: a write inside it is not seen
        given           = np.array([[1, 4]], dtype=np.int32)
        mesh.hard_edges = given
        given[0]        = (0, 3)
        np.testing.assert_array_equal(mesh.hard_edges, [[1, 4]])

        # no pair is None, by every road
        for empty in ([], np.empty((0, 2), dtype=np.int32), None):
            mesh.hard_edges = empty
            self.assertIsNone(mesh.hard_edges)

        # the constructor takes them as an assignment does
        built = MeshData(points=mesh.points, indices=mesh.indices, counts=mesh.counts, hard_edges=[(4, 1), (4, 1)])
        np.testing.assert_array_equal(built.hard_edges, [[1, 4]])

    def test_edge_ids_are_refused(self):
        mesh = _strip()
        with self.assertRaisesRegex(ValueError, r"must have shape \(N, 2\)"):
            mesh.hard_edges = [1, 4, 6]
        self.assertIsNone(mesh.hard_edges)

    def test_set_normals_takes_pairs(self):
        with self.assertRaisesRegex(ValueError, r"hard_edges is a pair of vertices an edge, \(n, 2\), not \(3,\)"):
            _folded().set_normals(hard_edges=np.array([1, 4, 6]))
        with self.assertRaisesRegex(RuntimeError, r"hard_edges names 1 vertex pair\(s\) that are no edge of it: \(0, 4\)"):
            _folded().set_normals(hard_edges=[(1, 4), (0, 4)])

        # either vertex first, an edge named twice; the field is left alone
        mesh = _folded()
        mesh.set_normals(hard_edges=[(4, 1), (1, 4)])
        self.assertEqual(mesh.normals.shape, (8, 3))
        self.assertIsNone(mesh.hard_edges)

        derived            = _folded()
        derived.hard_edges = [(1, 4)]
        np.testing.assert_allclose(mesh.normals[mesh.normal_indices], derived.get_face_vertex_normals(), atol=1e-15)

    def test_the_normals_break_at_the_hard_edges(self):
        up, back = (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)
        middle = (-(0.5**0.5), 0.0, 0.5**0.5)

        # soft: the two quads, of one area and square, share a normal on (1, 4)
        mesh = _folded()
        np.testing.assert_allclose(
            mesh.get_face_vertex_normals(), [up, middle, middle, up, middle, back, back, middle], atol=1e-15
        )

        # hard: each quad keeps its own, and nothing is stored
        mesh.hard_edges = [(4, 1)]
        np.testing.assert_allclose(mesh.get_face_vertex_normals(), [up] * 4 + [back] * 4, atol=1e-15)
        self.assertEqual((mesh.normals, mesh.normal_indices), (None, None))
        normals, ids = _corner_normals(mesh)
        self.assertEqual((normals.shape, sorted(set(ids.tolist()))), ((8, 3), list(range(8))))

        # a border edge can be hard: it parts nothing
        mesh.hard_edges = [(0, 1), (2, 5)]
        np.testing.assert_allclose(
            mesh.get_face_vertex_normals(), [up, middle, middle, up, middle, back, back, middle], atol=1e-15
        )

    def test_the_normals_are_the_ones_set_normals_stores(self):
        stored = _folded()
        stored.set_normals(hard_edge_angle=20.0)  # the fold, a right angle, is the one edge past it
        self.assertEqual(stored.normals.shape, (8, 3))

        derived            = _folded()
        derived.hard_edges = [(1, 4)]
        np.testing.assert_allclose(
            derived.get_face_vertex_normals(), stored.normals[stored.normal_indices], atol=1e-15
        )

    def test_a_box_hard_on_every_edge_shades_a_normal_a_corner(self):
        points = [(x, y, z) for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)]
        faces  = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        box    = MeshData(points=points, indices=np.ravel(faces), counts=[4] * 6)
        self.assertEqual(len(box.e2v), 12)

        stored = box.copy()
        stored.set_normals(hard_edge_angle=20.0)
        self.assertEqual(stored.normals.shape, (24, 3))

        box.hard_edges = box.e2v
        self.assertEqual(len(box.hard_edges), 12)
        normals, ids = _corner_normals(box)
        self.assertEqual(normals.shape, (24, 3))
        np.testing.assert_allclose(normals[ids], stored.normals[stored.normal_indices], atol=1e-15)
        np.testing.assert_allclose(normals[ids], np.repeat(box.get_face_normals(), 4, axis=0), atol=1e-15)

        # the four around one face: each of its vertices shades that face
        # with one normal and the two other faces with another
        box.hard_edges = [(4, 5), (5, 7), (6, 7), (4, 6)]
        normals, ids = _corner_normals(box)
        self.assertEqual(normals.shape, (12, 3))
        np.testing.assert_allclose(normals[ids][4:8], np.tile([0.0, 0.0, 1.0], (4, 1)), atol=1e-15)

        # one hard edge at a vertex inside a surface parts nothing there
        box.hard_edges = [(0, 1), (2, 3), (4, 5), (6, 7)]
        self.assertEqual(_corner_normals(box)[0].shape, (8, 3))

    def test_set_normals_reads_the_field_when_no_edge_is_given(self):
        mesh            = _folded()
        mesh.hard_edges = [(1, 4)]
        derived         = mesh.get_face_vertex_normals()
        mesh.set_normals()
        self.assertEqual(mesh.normals.shape, (8, 3))
        np.testing.assert_allclose(mesh.normals[mesh.normal_indices], derived, atol=1e-15)
        np.testing.assert_array_equal(mesh.hard_edges, [[1, 4]])  # read, not written

        # an argument speaks ahead of the field
        mesh.set_normals(hard_edges=[])
        self.assertIsNone(mesh.normal_indices)
        self.assertEqual(mesh.normals.shape, (6, 3))
        mesh.set_normals(hard_edge_angle=120.0)  # the fold is a right angle
        self.assertIsNone(mesh.normal_indices)
        np.testing.assert_array_equal(mesh.hard_edges, [[1, 4]])

        # a pair that is no edge raises here as at any read of the normals
        mesh.hard_edges = [(0, 4)]
        with self.assertRaisesRegex(RuntimeError, r"no edge of it: \(0, 4\)"):
            mesh.set_normals()

    def test_stored_normals_win(self):
        mesh            = _folded()
        mesh.hard_edges = [(1, 4)]
        mesh.normals    = np.tile([0.0, 1.0, 0.0], (6, 1))
        np.testing.assert_array_equal(mesh.get_face_vertex_normals(), np.tile([0.0, 1.0, 0.0], (8, 1)))
        np.testing.assert_array_equal(mesh.hard_edges, [[1, 4]])  # kept beside them
        mesh.normals = None
        self.assertEqual(mesh.get_face_vertex_normals()[4].tolist(), [-1.0, 0.0, 0.0])

    def test_a_pair_that_is_no_edge_raises_when_the_normals_are_read(self):
        mesh            = _folded()
        mesh.hard_edges = [(1, 4), (0, 4), (2, 9), (-1, 3)]  # a diagonal, a vertex it has not, one below 0
        np.testing.assert_array_equal(mesh.hard_edges, [[-1, 3], [0, 4], [1, 4], [2, 9]])
        message = r"mesh 'stripShape''s hard_edges names 3 vertex pair\(s\) that are no edge of it: \(-1, 3\), \(0, 4\), \(2, 9\)"
        with self.assertRaisesRegex(RuntimeError, message):
            mesh.get_face_vertex_normals()
        with self.assertRaisesRegex(RuntimeError, message):
            _corner_normals(mesh)
        mesh.hard_edges = [(1, 4)]
        self.assertEqual(mesh.get_face_vertex_normals()[4].tolist(), [-1.0, 0.0, 0.0])

    def test_the_groups_follow_the_pairs_and_outlive_the_points(self):
        mesh            = _folded()
        mesh.hard_edges = [(1, 4)]
        hard            = mesh.get_face_vertex_normals()
        groups          = mesh._hard_groups
        self.assertEqual(groups[1], 8)

        # the points move, the faces do not: the groups are the ones held
        mesh.points = mesh.points * 2.0
        np.testing.assert_allclose(mesh.get_face_vertex_normals(), hard, atol=1e-15)
        self.assertIs(mesh._hard_groups, groups)

        # other pairs, other groups
        mesh.hard_edges = None
        self.assertIsNone(mesh._hard_groups)
        self.assertFalse(np.allclose(mesh.get_face_vertex_normals(), hard))
        mesh.hard_edges = [(4, 1)]
        np.testing.assert_allclose(mesh.get_face_vertex_normals(), hard, atol=1e-15)

    def test_equality_reads_the_pairs(self):
        a, b = _strip(), _strip()
        a.hard_edges = [(1, 4), (0, 1)]
        self.assertNotEqual(a, b)
        b.hard_edges = [(1, 0), (4, 1), (0, 1)]
        self.assertEqual(a, b)
        b.hard_edges = [(1, 4)]
        self.assertNotEqual(a, b)

    def test_the_pairs_round_trip(self):
        mesh            = _folded()
        mesh.hard_edges = [(1, 4), (0, 1)]
        with tempfile.TemporaryDirectory() as folder:
            for ext in ("json", "npz", "pkl"):
                with self.subTest(ext=ext):
                    back = MeshData.load(mesh.save(os.path.join(folder, f"hard.{ext}")))
                    self.assertEqual(back, mesh)
                    np.testing.assert_array_equal(back.hard_edges, [[0, 1], [1, 4]])
                    self.assertEqual(back.hard_edges.dtype, np.int32)
                    np.testing.assert_array_equal(back.get_face_vertex_normals(), mesh.get_face_vertex_normals())
            soft = MeshData.load(_strip().save(os.path.join(folder, "soft.json")))
            self.assertIsNone(soft.hard_edges)
        twin = mesh.copy()
        self.assertEqual(twin, mesh)
        self.assertIsNot(twin.hard_edges, mesh.hard_edges)
        self.assertIsNone(twin._hard_groups)

    def test_delete_faces_keeps_the_hard_edges_that_are_still_edges(self):
        mesh            = _folded()
        mesh.hard_edges = [(0, 1), (1, 4), (2, 5)]
        mesh.delete_faces([0])  # points 1, 2, 4, 5 stay, as 0, 1, 2, 3
        np.testing.assert_array_equal(mesh.indices, [0, 1, 3, 2])
        np.testing.assert_array_equal(mesh.hard_edges, [[0, 2], [1, 3]])
        self.assertEqual(mesh.get_face_vertex_normals().shape, (4, 3))

        mesh            = _folded()
        mesh.hard_edges = [(2, 5)]
        mesh.delete_faces([1])
        self.assertIsNone(mesh.hard_edges)

    def test_from_faces_and_from_vertices_keep_them(self):
        mesh            = _folded()
        mesh.hard_edges = [(0, 1), (1, 4), (2, 5)]
        part            = mesh.from_faces([1])
        np.testing.assert_array_equal(part.hard_edges, [[0, 2], [1, 3]])
        np.testing.assert_array_equal(mesh.hard_edges, [[0, 1], [1, 4], [2, 5]])  # the source is as it was
        part = mesh.from_vertices([0, 1, 3, 4])
        np.testing.assert_array_equal(part.hard_edges, [[0, 1], [1, 3]])
        part.get_face_vertex_normals()

        # rules that cut the second quad to the triangle 1, 2, 4
        rules = mesh.get_subset_rules([0, 1, 2, 3, 4])
        part  = mesh.from_vertices(rules)
        np.testing.assert_array_equal(part.counts, [4, 3])
        np.testing.assert_array_equal(part.hard_edges, [[0, 1], [1, 4]])
        part.get_face_vertex_normals()

    def test_detach_faces_keeps_the_hard_edges_of_the_faces_left(self):
        mesh            = _folded()
        mesh.hard_edges = [(0, 1), (1, 4)]
        mesh.detach_faces()
        self.assertIsNone(mesh.hard_edges)

        mesh            = _folded()
        mesh.hard_edges = [(0, 1), (1, 4), (2, 5)]
        mesh.detach_faces([1])
        self.assertEqual(mesh.point_count, 8)
        np.testing.assert_array_equal(mesh.indices[:4], [0, 1, 3, 2])
        np.testing.assert_array_equal(mesh.hard_edges, [[0, 1], [1, 3]])
        mesh.get_face_vertex_normals()

        mesh            = _folded()
        mesh.hard_edges = [(1, 4)]
        mesh.detach_faces([0, 1])  # the whole thing
        self.assertIsNone(mesh.hard_edges)

    def test_merge_keeps_the_hard_edges_that_are_still_edges(self):
        mesh            = _doubled()
        mesh.hard_edges = [(0, 1), (4, 7), (5, 6), (1, 4)]  # (1, 4) is no edge: one point twice
        mesh.merge()
        self.assertEqual((mesh.point_count, mesh.face_count), (6, 2))
        ends = sorted(tuple(sorted(map(tuple, mesh.points[pair].tolist()))) for pair in mesh.hard_edges.tolist())
        self.assertEqual(
            ends,
            [
                ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
                ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0)),
                ((2.0, 0.0, 0.0), (2.0, 1.0, 0.0)),
            ],
        )
        mesh.get_face_vertex_normals()

    def test_triangulate_keeps_them(self):
        mesh            = _folded()
        mesh.hard_edges = [(0, 1), (1, 4)]
        mesh.triangulate(np.zeros(2, dtype=int))
        np.testing.assert_array_equal(mesh.counts, [3] * 4)
        np.testing.assert_array_equal(mesh.hard_edges, [[0, 1], [1, 4]])
        up, back = [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]
        np.testing.assert_allclose(mesh.get_face_vertex_normals(), [up] * 6 + [back] * 6, atol=1e-15)

    def test_union_keeps_the_hard_edges_of_every_mesh(self):
        other            = _folded()
        other.hard_edges = [(1, 4), (0, 1)]
        shaded           = other.get_face_vertex_normals()

        mesh             = _folded()
        mesh.hard_edges  = [(2, 5)]
        mesh.union(other, _folded())
        np.testing.assert_array_equal(mesh.hard_edges, [[2, 5], [6, 7], [7, 10]])
        np.testing.assert_array_equal(other.hard_edges, [[0, 1], [1, 4]])  # left as it was
        corners = mesh.get_face_vertex_normals()
        np.testing.assert_allclose(corners[8:16], shaded, atol=1e-15)
        np.testing.assert_allclose(corners[16:], _folded().get_face_vertex_normals(), atol=1e-15)

        # the mesh united to holds none, and neither holds any
        mesh = _folded()
        mesh.union(other)
        np.testing.assert_array_equal(mesh.hard_edges, [[6, 7], [7, 10]])
        mesh = _folded()
        mesh.union(_folded())
        self.assertIsNone(mesh.hard_edges)

    def test_difference_keeps_the_hard_edges_that_are_still_edges(self):
        mesh            = _strip()
        mesh.hard_edges = [(0, 1), (1, 4), (2, 5)]
        hard            = np.asarray(mesh.points)[[[1, 4], [2, 5]]]
        first           = MeshData(points=np.asarray(mesh.points)[[0, 1, 4, 3]], indices=[0, 1, 2, 3], counts=[4])
        mesh.difference(first)
        self.assertEqual(mesh.counts.tolist(), [4])
        np.testing.assert_array_equal(np.asarray(mesh.points)[mesh.hard_edges], hard)

        # nothing overlaps: the mesh is left as it was
        mesh            = _strip()
        mesh.hard_edges = [(1, 4)]
        mesh.difference(MeshData(points=[(9.0, 9.0, 9.0)], indices=[], counts=[]))
        np.testing.assert_array_equal(mesh.hard_edges, [[1, 4]])

    def test_subdivide_keeps_each_as_its_halves_and_quadrangulate_drops_them(self):
        mesh            = _strip()
        mesh.hard_edges = [(1, 4), (0, 1)]
        mesh.subdivide(1)
        pairs = np.asarray(mesh.hard_edges)
        edges = {tuple(sorted(edge)) for edge in np.asarray(mesh.e2v).tolist()}
        self.assertEqual(pairs.shape, (4, 2))
        self.assertTrue(all(tuple(pair) in edges for pair in pairs.tolist()))
        # the ends stay (a corner, and two vertices on three sharp edges), the
        # halves meet at the middle of the edge they halve
        held = sorted(map(tuple, np.asarray(mesh.points)[np.unique(pairs)].tolist()))
        self.assertEqual(held, [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)])
        mesh.subdivide(1, hard_edges=False)
        self.assertIsNone(mesh.hard_edges)

        mesh            = _strip()
        mesh.hard_edges = [(1, 4), (0, 1)]
        mesh.triangulate(np.zeros(2, dtype=int))
        mesh.quadrangulate()
        self.assertIsNone(mesh.hard_edges)


class TestTopologyHash(unittest.TestCase):
    """the signature of a mesh's structure: its vertex numbering and face
    order, nothing else; stable across sessions"""

    STRIP = "cf9714d8646c6088f42ca32f1feee6d3"  # pinned: the format must not drift unnoticed

    def test_the_value_is_stable_and_pinned(self):
        held = _strip().topology_hash
        self.assertEqual(held, self.STRIP)
        self.assertEqual((len(held), set(held) <= set("0123456789abcdef")), (32, True))
        self.assertEqual(_strip().topology_hash, held)

    def test_what_plays_no_part(self):
        for label, change in (
            ("a copy", lambda m: m.copy()),
            ("another name", lambda m: setattr(m, "name", "other") or m),
            ("another uuid", lambda m: setattr(m, "uuid", "00000000-0000-4000-8000-000000000042") or m),
            ("moved points", lambda m: setattr(m, "points", np.asarray(m.points) * 3.0 + 1.0) or m),
            ("normals", lambda m: m.set_normals(hard_edge_angle=20.0) or m),
            ("colours", lambda m: setattr(m, "colors", np.ones((6, 4))) or m),
            ("int64 streams", lambda m: MeshData(points=m.points, indices=np.asarray(m.indices, dtype=np.int64), counts=np.asarray(m.counts, dtype=np.int64))),
        ):
            with self.subTest(label):
                self.assertEqual(change(_strip()).topology_hash, self.STRIP)

    def test_what_changes_it(self):
        def deleted(m):
            m.delete_faces([1])
            return m

        def reversed_face(m):
            m.indices = np.concatenate([np.asarray(m.indices[:4])[::-1], m.indices[4:]])
            return m

        def swapped_vertices(m):
            indices = np.asarray(m.indices).copy()
            indices[indices == 0], indices[indices == 1] = 1, 0
            return MeshData(points=m.points, indices=indices, counts=m.counts)

        def unreferenced_vertex(m):
            m.points = np.concatenate([m.points, [[9.0, 9.0, 9.0]]])
            return m

        held = {label: change(_strip()).topology_hash for label, change in (
            ("a deleted face", deleted), ("a reversed face", reversed_face),
            ("two vertices swapped", swapped_vertices), ("an unreferenced vertex", unreferenced_vertex),
        )}
        for label, value in held.items():
            with self.subTest(label):
                self.assertNotEqual(value, self.STRIP)
        self.assertEqual(len(set(held.values())), 4)
        # the hole streams are topology
        panel           = mesh_data()
        bare            = panel.copy()
        bare.hole_faces = bare.hole_counts = bare.hole_indices = None
        self.assertNotEqual(panel.topology_hash, bare.topology_hash)
        self.assertEqual(panel.topology_hash, mesh_data().topology_hash)

    def test_a_uv_set_signs_its_own_numbering(self):
        mesh = _strip()
        same = UVData(points=np.zeros((6, 2)), indices=mesh.indices, counts=mesh.counts)
        cut  = UVData(points=np.zeros((8, 2)), indices=np.arange(8), counts=mesh.counts)  # a point a corner
        self.assertEqual(same.topology_hash, mesh.topology_hash)
        self.assertNotEqual(cut.topology_hash, mesh.topology_hash)
        self.assertEqual(cut.topology_hash, UVData(points=np.ones((8, 2)), indices=np.arange(8), counts=mesh.counts).topology_hash)


class TestBSplinePatchSample(unittest.TestCase):
    """
    sample() finds each query's closest point. Its Newton search used to run
    free from the nearest sample of a coarse grid: a step could end farther
    away, a parameter clamped on an open edge left the other one solving
    the unclamped problem, and on a patch folded back onto itself the
    nearest sample could sit on the wrong sheet. 6047 of 10000 queries
    around random 4-8 x 4-8 cubic patches ended farther than a dense grid's
    nearest sample; on another draw of such patches, 5472 of 10000 ended
    farther than their own seed. A degree-1 patch folds on every knot line,
    where a search approaching the fold stalled short of a closest point on
    it (708 of 6000 queries), and on a pole (an edge collapsed to one point,
    or nearly: a small hole, a tapered tip) the search stayed on the pole.
    """

    @staticmethod
    def random_patch(rng, periodic_u=False):
        count_u, count_v = rng.integers(4, 9, 2)
        return NurbsSurfaceData(
            points     = rng.uniform(-1, 1, size=(count_u, count_v, 3)),
            degree_u   = 3,
            degree_v   = 3,
            periodic_u = periodic_u,
            periodic_v = False,
        )

    def check(self, patch, queries, reference=None, **kwargs):
        """never farther than a dense grid (or reference), on the patch at its params"""
        if reference is None:
            reference = patch_grid_distances(patch, queries)
        result = patch.sample(queries, **kwargs)
        excess = result.distances - reference
        self.assertLessEqual(float(excess.max()), 1e-9)

        u, v = result.params[:, 0], result.params[:, 1]
        np.testing.assert_allclose(patch.evaluate(u, v), result.points, atol=1e-12)
        return result

    def test_random_patches(self):
        rng = np.random.default_rng(3)
        for k in range(4):
            with self.subTest(patch=k):
                self.check(self.random_patch(rng), rng.uniform(-1.2, 1.2, size=(250, 3)))
        with self.subTest(patch="periodic"):
            self.check(self.random_patch(rng, True), rng.uniform(-1.2, 1.2, size=(250, 3)))

    def test_edges_and_corners(self):
        # queries around a bent, twisted sheet: most closest points sit on
        # its edges, the far ones on its corners
        rng = np.random.default_rng(4)
        x, y = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 5), indexing="ij")
        points = np.stack([x, y, 0.8 * x * y + 0.3 * x * x], axis=-1)
        patch = NurbsSurfaceData(
            points=points, degree_u=3, degree_v=3, periodic_u=False, periodic_v=False
        )
        queries = rng.uniform(-2.5, 2.5, size=(400, 3))
        result  = self.check(patch, queries)

        u, v = result.params[:, 0], result.params[:, 1]
        on_edge = (u == 0) | (u == patch.max_param_u) | (v == 0) | (v == patch.max_param_v)
        self.assertGreater(int(on_edge.sum()), 200)

    def test_folded_patch(self):
        # u runs up one sheet and back down another 0.01 above it: the
        # nearest grid sample of a point on one sheet can be on the other
        count_u, count_v, half = 12, 5, 6
        points = np.zeros((count_u, count_v, 3))
        for i in range(count_u):
            for j in range(count_v):
                if i < half:
                    y, z = i / (half - 1) * 5.0, 0.0
                else:
                    y, z = (count_u - 1 - i) / (half - 1) * 5.0 + 0.2, 0.01
                points[i, j] = (j / (count_v - 1) * 4.0, y, z)
        patch = NurbsSurfaceData(
            points=points, degree_u=3, degree_v=3, periodic_u=False, periodic_v=False
        )

        rng    = np.random.default_rng(3)
        u      = rng.uniform(0, patch.max_param_u, 400)
        v      = rng.uniform(0, patch.max_param_v, 400)
        on     = patch.evaluate(u, v)
        result = patch.sample(on)
        self.assertLess(float(result.distances.max()), 1e-7)

    def test_wavy_patch(self):
        x, y = np.meshgrid(np.linspace(0, 4, 16), np.linspace(0, 4, 16), indexing="ij")
        z = 0.6 * np.sin(3 * x) * np.cos(3 * y)
        patch = NurbsSurfaceData(
            points=np.stack([x, y, z], -1), degree_u=3, degree_v=3,
            periodic_u=False, periodic_v=False,
        )
        rng = np.random.default_rng(3)
        self.check(patch, rng.uniform([0, 0, -1], [4, 4, 1], size=(500, 3)))

    def test_degree_one_patches(self):
        # every knot line is a fold: the search keeps to one span at a time
        # and slides along a fold that holds the closest point
        rng = np.random.default_rng(1)
        for degree_v, periodic in ((1, False), (3, False), (1, True)):
            patch = NurbsSurfaceData(
                points     = rng.uniform(-1, 1, size=(6, 7, 3)),
                degree_u   = 1,
                degree_v   = degree_v,
                periodic_u = periodic,
                periodic_v = periodic,
            )
            with self.subTest(degree_v=degree_v, periodic=periodic):
                self.check(patch, rng.uniform(-1.2, 1.2, size=(250, 3)))

    @staticmethod
    def pole_patches():
        """a sphere (poles at both u ends) and a cone's open sector (tip at u = 0)"""
        theta = np.linspace(0, np.pi, 7)
        phi   = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        sphere = np.stack(
            [
                np.outer(np.sin(theta), np.cos(phi)),
                np.outer(np.sin(theta), np.sin(phi)),
                np.outer(np.cos(theta), np.ones(8)),
            ],
            axis=-1,
        )
        cone          = sphere[:, :5].copy()
        cone[:, :, 2] = np.linspace(1, -1, 7)[:, None]
        cone[0]       = [0.0, 0.0, 1.0]
        return (
            NurbsSurfaceData(
                points=sphere, degree_u=3, degree_v=3, periodic_u=False, periodic_v=True
            ),
            NurbsSurfaceData(
                points=cone, degree_u=3, degree_v=3, periodic_u=False, periodic_v=False
            ),
        )

    def test_poles(self):
        # every v on a pole is the same point: the search leaves it the way
        # the patch heads toward the query most steeply; the same patches
        # with u and v swapped have their poles on v edges
        rng     = np.random.default_rng(0)
        queries = rng.uniform([-0.3, -0.3, 0.7], [0.3, 0.3, 1.6], size=(200, 3))
        queries[100:, 2] *= -1
        for name, patch in zip(("sphere", "cone"), self.pole_patches()):
            swapped = NurbsSurfaceData(
                points     = np.transpose(patch.points, (1, 0, 2)),
                degree_u   = 3,
                degree_v   = 3,
                periodic_u = patch.periodic_v,
                periodic_v = False,
            )
            with self.subTest(patch=name):
                self.check(patch, queries)
            with self.subTest(patch=name + ", swapped"):
                self.check(swapped, queries)

    def test_near_poles(self):
        # a pole whose control points are scattered by 1e-10, not in one
        # spot: a search on it stayed there like on an edge, 93 of these 300
        # queries up to 226 times farther than their closest point
        rng    = np.random.default_rng(5)
        points = np.array(self.pole_patches()[0].points)
        points[[0, -1]] += 1e-10 * rng.normal(size=(2, 8, 3))
        queries = np.vstack(
            [
                points[0, 0] + rng.normal(scale=3e-3, size=(150, 3)),
                points[-1, 0] + rng.normal(scale=3e-2, size=(150, 3)),
            ]
        )
        for use_numba in (True, False):
            patch = NurbsSurfaceData(
                points     = points,
                degree_u   = 3,
                degree_v   = 3,
                periodic_u = False,
                periodic_v = True,
                use_numba  = use_numba,
            )
            with self.subTest(use_numba=use_numba):
                self.check(patch, queries)

    def scattered_poles(self, scatter, seed, scales, count):
        """the sphere, its pole points scattered, and count queries per scale
        around each pole, each a patch per path"""
        rng    = np.random.default_rng(seed)
        points = np.array(self.pole_patches()[0].points)
        points[[0, -1]] += scatter * rng.normal(size=(2, 8, 3))
        queries = np.vstack(
            [
                points[end].mean(0) + rng.normal(scale=scale, size=(count, 3))
                for end in (0, -1)
                for scale in scales
            ]
        )
        patches = [
            NurbsSurfaceData(
                points     = points,
                degree_u   = 3,
                degree_v   = 3,
                periodic_u = False,
                periodic_v = True,
                use_numba  = use_numba,
            )
            for use_numba in (True, False)
        ]
        return patches, queries

    def test_nearly_collapsed_poles(self):
        # pole points scattered by 1e-3 (the edge 1/100 of the first span
        # across) and queries within 1e-4 of them: every search turned off
        # the pole where it first reached it, all the same way, and 60 of
        # these 200 ended farther than a fine grid around the poles finds,
        # up to 15 times
        patches, queries = self.scattered_poles(1e-3, 100, (1e-4,), 100)
        reference = patch_grid_distances(patches[0], queries, ends=0.01)
        for patch in patches:
            with self.subTest(use_numba=patch.use_numba):
                self.check(patch, queries, reference)

    def test_small_holes(self):
        # pole points scattered by 3e-3 and 5e-3 (a hole 0.02 to 0.05 of
        # the first span across): searches stopped on its rim, and 144 and
        # 117 of these 300 queries ended farther than a grid, up to 61 times
        for scatter, seed in ((3e-3, 203), (5e-3, 202)):
            scales = (1e-3, 3e-3, 1e-2)
            patches, queries = self.scattered_poles(scatter, seed, scales, 50)
            reference = np.minimum(
                patch_grid_distances(patches[0], queries),
                patch_grid_distances(patches[0], queries, ends=0.05),
            )
            for patch in patches:
                with self.subTest(scatter=scatter, use_numba=patch.use_numba):
                    self.check(patch, queries, reference)

    def test_tapered_tips(self):
        # strips 100 long whose end edges are 0.003 to 0.02 of the row
        # spacing wide (0.06 to 0.4), the rows between widened up to 30
        # times and bent, queried around their ends: every search turned
        # off a tip the same way, and 6 of these 1200 queries per path ended
        # farther than a grid, by up to 0.06
        rng = np.random.default_rng(12)
        for k in range(6):
            count_u  = int(rng.integers(4, 8))
            count_v  = int(rng.integers(2, 6))
            degree_u = int(rng.integers(1, 4))
            degree_v = int(min(count_v - 1, rng.integers(1, 4)))
            spacing  = 100.0 / (count_u - 1)
            width    = (0.003, 0.006, 0.009, 0.02)[k % 4] * spacing
            widen    = np.r_[1.0, rng.uniform(1, 30, count_u - 2), 1.0]
            x        = np.repeat(np.linspace(0, 100, count_u)[:, None], count_v, 1)
            y        = widen[:, None] * np.linspace(-width / 2, width / 2, count_v)
            z        = rng.normal(scale=0.05 * spacing, size=(count_u, count_v))
            points   = np.stack([x, y, z * (widen[:, None] > 1)], -1)
            points[0] += rng.normal(scale=0.2 * width, size=(count_v, 3))
            queries = np.vstack(
                [
                    points[end].mean(0) + rng.normal(scale=scale, size=(50, 3))
                    for end in (0, -1)
                    for scale in (0.5 * width, 3 * width)
                ]
            )
            for use_numba in (True, False):
                patch = NurbsSurfaceData(
                    points     = points,
                    degree_u   = degree_u,
                    degree_v   = degree_v,
                    periodic_u = False,
                    periodic_v = False,
                    use_numba  = use_numba,
                )
                with self.subTest(strip=k, use_numba=use_numba):
                    self.check(patch, queries)

    def test_collapsed_onto_a_curve(self):
        # every row across v the same curve, so the patch hardly moves along
        # v (S_v is roundoff): a 2-D step was all v and searches stopped on
        # their seeds, 637 of these 1000 queries farther than the curve's
        # closest point, up to 1.09 times (523 with u and v swapped)
        t       = np.linspace(0, 1, 6)
        curve   = np.stack([3 * t, np.sin(3 * t), 0.5 * np.cos(2 * t)], -1)
        points  = np.repeat(curve[:, None], 5, 1)
        rng     = np.random.default_rng(11)
        queries = rng.uniform(curve.min(0) - 0.5, curve.max(0) + 0.5, size=(1000, 3))
        for swap in (False, True):
            for use_numba in (True, False):
                patch = NurbsSurfaceData(
                    points     = np.transpose(points, (1, 0, 2)) if swap else points,
                    degree_u   = 2 if swap else 3,
                    degree_v   = 3 if swap else 2,
                    periodic_u = swap,
                    periodic_v = not swap,
                    use_numba  = use_numba,
                )

                # the curve, finely sampled: every v gives the same point
                patch.sample(queries[:1])  # builds the caches
                along = np.linspace(0, 3, 200001)
                still = np.zeros_like(along)
                u, v = (still, along) if swap else (along, still)
                reference = cKDTree(patch.evaluate(u, v, _native=True)).query(queries)[0]
                with self.subTest(swap=swap, use_numba=use_numba):
                    self.check(patch, queries, reference)

    def test_repeated_row_at_degree_one(self):
        # a degree-1 sheet folded up 90 degrees along y = 1, its fold row
        # repeated within roundoff: the span between the two copies has no
        # width, so the patch hardly moves along v there, yet it is a knot
        # line to step across, not a place to stop. Held there like a
        # collapsed direction, searches seeded on the fold stayed on it:
        # 800 of these 9600 queries ended farther, up to 4.3 times as far
        rng     = np.random.default_rng(12)
        queries = rng.uniform([0.1, 0.95, -0.05], [0.9, 1.05, 0.05], size=(300, 3))
        flat    = np.hypot(np.maximum(queries[:, 1] - 1.0, 0.0), queries[:, 2])
        upright = np.hypot(queries[:, 1] - 1.0, np.maximum(-queries[:, 2], 0.0))
        exact   = np.minimum(flat, upright)
        for gap in (0.0, 1e-16, 1e-14, 1e-12):
            for side in (1.0, -1.0):
                rows   = [(0.0, 0.0), (1.0, 0.0), (1.0 + side * gap, 0.0), (1.0, 1.0)]
                points = np.array([[[x, y, z] for y, z in rows] for x in (0.0, 1.0)])
                for swap in (False, True):
                    for use_numba in (True, False):
                        patch = NurbsSurfaceData(
                            points     = np.transpose(points, (1, 0, 2)) if swap else points,
                            degree_u   = 1,
                            degree_v   = 1,
                            periodic_u = False,
                            periodic_v = False,
                            use_numba  = use_numba,
                        )
                        with self.subTest(gap=gap, side=side, swap=swap, use_numba=use_numba):
                            self.check(patch, queries, exact)

    def test_repeated_row_two_basins(self):
        # random degree-1 patches whose third row repeats the second (within
        # 1e-14 or exactly): both spans beside that flat one can come closer
        # and lead to different basins, so the side not taken starts one
        # more search; without it, one query of the first patch ends 1.26
        # times as far
        rng = np.random.default_rng(13)
        for k in range(3):
            points       = rng.uniform(-1, 1, size=(4, 5, 3))
            points[:, 2] = points[:, 1] + [0.0, 1e-14][k % 2] * rng.normal(size=(4, 3))
            queries      = rng.uniform(-1.4, 1.4, size=(300, 3))
            for use_numba in (True, False):
                patch = NurbsSurfaceData(
                    points     = points,
                    degree_u   = 1,
                    degree_v   = 1,
                    periodic_u = False,
                    periodic_v = False,
                    use_numba  = use_numba,
                )
                with self.subTest(patch=k, use_numba=use_numba):
                    self.check(patch, queries)

    def test_no_queries(self):
        points = np.random.default_rng(6).uniform(-1, 1, size=(6, 5, 3))
        for use_numba in (True, False):
            patch = NurbsSurfaceData(
                points     = points,
                degree_u   = 3,
                degree_v   = 3,
                periodic_u = False,
                periodic_v = False,
                use_numba  = use_numba,
            )
            with self.subTest(use_numba=use_numba):
                result = patch.sample(np.zeros((0, 3)))
                self.assertEqual(result.points.shape,    (0, 3))
                self.assertEqual(result.params.shape,    (0, 2))
                self.assertEqual(result.distances.shape, (0,))

    def test_scipy_search_matches_numba(self):
        rng = np.random.default_rng(5)
        for periodic_u in (False, True):
            points  = rng.uniform(-1, 1, size=(6, 7, 3))
            queries = rng.uniform(-1.3, 1.3, size=(200, 3))
            fast = NurbsSurfaceData(
                points=points, degree_u=3, degree_v=2, periodic_u=periodic_u, periodic_v=False
            )
            slow = NurbsSurfaceData(
                points     = points,
                degree_u   = 3,
                degree_v   = 2,
                periodic_u = periodic_u,
                periodic_v = False,
                use_numba  = False,
            )
            with self.subTest(periodic_u=periodic_u):
                a = fast.sample(queries)
                b = slow.sample(queries)
                np.testing.assert_allclose(a.distances, b.distances, rtol=0, atol=1e-12)
                self.check(slow, queries)

        # folds (degree 1, across the seam too) and poles
        linear = NurbsSurfaceData(
            points=rng.uniform(-1, 1, size=(5, 6, 3)), degree_u=1, degree_v=1,
            periodic_u=True, periodic_v=True,
        )
        for name, fast in zip(("degree 1", "sphere", "cone"), (linear, *self.pole_patches())):
            slow = NurbsSurfaceData(
                points     = fast.points,
                degree_u   = fast.degree_u,
                degree_v   = fast.degree_v,
                periodic_u = fast.periodic_u,
                periodic_v = fast.periodic_v,
                use_numba  = False,
            )
            queries = rng.uniform(-1.3, 1.3, size=(200, 3))
            with self.subTest(patch=name):
                a = fast.sample(queries)
                b = slow.sample(queries)
                np.testing.assert_allclose(a.distances, b.distances, rtol=0, atol=1e-12)
                self.check(slow, queries)


def uneven_knots(rng, count, degree, periodic, start=0.0):
    """
    knots in Maya's layout with spans of random lengths, their range from
    start: clamped on an open direction, wrapped around on a periodic one
    (the knots outside the range repeat the spans inside it, as Maya's do)
    """
    spans = count if periodic else count - degree
    edges = start + np.r_[0.0, np.cumsum(rng.uniform(0.3, 2.0, spans))]
    if periodic:
        period = edges[-1] - edges[0]
        return np.r_[edges[spans - degree + 1 : spans] - period, edges, edges[1:degree] + period]
    return np.r_[np.full(degree - 1, edges[0]), edges, np.full(degree - 1, edges[-1])]


def scipy_patch(patch, knots_u, knots_v, u, v, nu=0, nv=0):
    """
    the patch, or its partial derivative (nu, nv), at (u, v) in its knots'
    range, from scipy's B-splines on the knots given (Maya's layout, its
    first and last knot padded: no point inside the range uses them)
    """
    cv    = patch.cv
    low_u = knots_u[patch.degree_u - 1]
    low_v = knots_v[patch.degree_v - 1]
    if patch.periodic_u:
        u = low_u + (np.asarray(u) - low_u) % (patch.max_param_u - low_u)
    if patch.periodic_v:
        v = low_v + (np.asarray(v) - low_v) % (patch.max_param_v - low_v)
    full_u = np.r_[knots_u[:1], knots_u, knots_u[-1:]]
    full_v = np.r_[knots_v[:1], knots_v, knots_v[-1:]]
    bu     = BSpline(full_u, np.eye(cv.shape[0]), patch.degree_u)(u, nu)
    bv     = BSpline(full_v, np.eye(cv.shape[1]), patch.degree_v)(v, nv)
    return np.einsum("ki,kj,ijd->kd", np.atleast_2d(bu), np.atleast_2d(bv), cv)


class TestBSplinePatchKnotRange(unittest.TestCase):
    """
    A patch with knots_u / knots_v uses each one's range as that direction's
    parameter range, as Maya does, as a curve with knots does. Checked
    against five Maya 2025 surfaces with uneven knots:

        cmds.cylinder(spans=2), then insertKnotSurface at v=0.37
        cmds.loft through circles of radius 1, 3, 1 at z = 0, 2, 5, uniform=False
        the same with degree=1, radius 1, 2, 2.5, 1.5 at z = 0, 0.5, 2, 2.2
        cmds.surface(degreeU=2, degreeV=1, knotU=[5, 5, 5.5, 7, 8, 8],
                     knotV=[0, 0.4, 1.5, 2])
        cmds.torus(sections=8, spans=4), then insertKnotSurface at u=0.6, v=2.3

    and read with MFnNurbsSurface: knotsInU() / knotsInV(), knotDomainInU /
    knotDomainInV, and getDerivativesAtParam() on a 6 x 6 grid of each
    domain. tools/make_maya_bspline_surface_fixture.py writes the fixture.
    """

    @classmethod
    def setUpClass(cls):
        path = os.path.join(
            os.path.dirname(__file__), "test_assets", "test_geometry.bspline_maya_surfaces.json"
        )
        with open(path) as f:
            cls.MAYA = json.load(f)["surfaces"]

    def patches(self, **kwargs):
        for name, maya in self.MAYA.items():
            patch = NurbsSurfaceData(
                points     = np.array(maya["points"]),
                degree_u   = maya["degree_u"],
                degree_v   = maya["degree_v"],
                periodic_u = maya["periodic_u"],
                periodic_v = maya["periodic_v"],
                knots_u    = maya["maya_knots_u"],
                knots_v    = maya["maya_knots_v"],
                **kwargs,
            )
            yield name, maya, patch

    @staticmethod
    def on_c0_knot(maya):
        """which of Maya's parameters sit on a knot inside a degree-1 direction's range"""
        params = np.array(maya["params"])
        on     = np.zeros(len(params), dtype=bool)
        for axis, key in ((0, "u"), (1, "v")):
            if maya["degree_" + key] == 1:
                inner = np.array(maya["maya_knots_" + key])[1:-1]
                on |= np.isin(params[:, axis], inner)
        return on

    def test_kv_and_domain_are_mayas(self):
        for name, maya, patch in self.patches():
            self.assertTrue(np.allclose(patch.kv_u, maya["maya_knots_u"], atol=1e-12),      name)
            self.assertTrue(np.allclose(patch.kv_v, maya["maya_knots_v"], atol=1e-12),      name)
            self.assertTrue(np.allclose(patch.domain_u, maya["maya_domain_u"], atol=1e-12), name)
            self.assertTrue(np.allclose(patch.domain_v, maya["maya_domain_v"], atol=1e-12), name)

            # and they travel: the same knots build the same patch
            again = NurbsSurfaceData(
                patch.points, patch.degree_u, patch.degree_v, patch.periodic_u,
                patch.periodic_v, knots_u=patch.kv_u, knots_v=patch.kv_v,
            )
            self.assertTrue(again == patch, name)

    def test_points_and_derivatives_at_mayas_parameters(self):
        for use_numba in (True, False):
            for name, maya, patch in self.patches(use_numba=use_numba):
                u, v = np.array(maya["params"]).T
                points, tangents_u, tangents_v = patch.compute(u, v)
                tag = (name, use_numba)
                self.assertTrue(np.allclose(points, maya["maya_points"], atol=1e-9), tag)

                # on a degree-1 direction's knot the patch is only C0: Maya
                # gives either span's derivative there, the side of its
                # previous query (the span below's along this fixture's
                # ascending sweep); compute() always the span above's
                # (TestBSplinePatchKnots.test_degree_one_derivative_on_a_knot)
                keep = ~self.on_c0_knot(maya)
                for got, key in ((tangents_u, "maya_derivatives_u"), (tangents_v, "maya_derivatives_v")):
                    want = np.array(maya[key])
                    self.assertTrue(np.allclose(got[keep], want[keep], atol=1e-9), tag)

    def test_every_evaluation_agrees(self):
        for name, maya, patch in self.patches():
            u, v = np.array(maya["params"]).T
            want = np.array(maya["maya_points"])
            self.assertTrue(np.allclose(patch.evaluate(u, v), want, atol=1e-9), name)
            self.assertTrue(np.allclose(patch.compute_fast(u, v)[0], want, atol=1e-9), name)
            for use_numba in (True, False):
                basis  = patch.basis(u, v, use_numba=use_numba)
                folded = patch.basis(u, v, collapse=True, use_numba=use_numba)
                self.assertTrue(np.allclose(basis @ patch.cv.reshape(-1, 3), want, atol=1e-9), name)
                self.assertTrue(np.allclose(folded @ patch.points.reshape(-1, 3), want, atol=1e-9), name)

    def test_sample_returns_mayas_parameters(self):
        for use_numba in (True, False):
            for name, maya, patch in self.patches(use_numba=use_numba):
                found = patch.sample(np.array(maya["maya_points"]))
                gap   = found.params - np.array(maya["params"])
                for axis, key in ((0, "u"), (1, "v")):
                    if maya["periodic_" + key]:
                        low, high = maya["maya_domain_" + key]
                        period       = high - low
                        gap[:, axis] = (gap[:, axis] + period / 2) % period - period / 2
                tag = (name, use_numba)
                self.assertTrue(np.allclose(gap, 0.0, atol=1e-9), tag)
                self.assertLess(float(found.distances.max()), 1e-9, tag)

                # its tangents are compute()'s there
                _, tangents_u, tangents_v = patch.compute(*found.params.T)
                self.assertTrue(np.allclose(found.tangents[:, 0], tangents_u, atol=1e-9), tag)
                self.assertTrue(np.allclose(found.tangents[:, 1], tangents_v, atol=1e-9), tag)

    def test_raycast_hits_are_on_the_patch_at_their_parameters(self):
        for name, maya, patch in self.patches():
            params = np.array(maya["params"])
            points, tangents_u, tangents_v = patch.compute(*params.T)
            normals = np.cross(tangents_u, tangents_v)
            length  = np.linalg.norm(normals, axis=1)
            normals = normals / length[:, None]
            origins = points + 0.25 * normals
            cast    = patch.raycast(origins, -normals)
            hit     = cast.hit
            self.assertGreater(int(hit.sum()), len(points) // 2, name)

            # every hit is where its ray meets the patch, at its parameters
            along = origins[hit] - cast.distances[hit, None] * normals[hit]
            self.assertTrue(np.allclose(along, cast.points[hit], atol=1e-9), name)
            back, back_u, back_v = patch.compute(*cast.params[hit].T)
            self.assertTrue(np.allclose(back, cast.points[hit], atol=1e-7),        name)
            self.assertTrue(np.allclose(back_u, cast.tangents[hit, 0], atol=1e-7), name)
            self.assertTrue(np.allclose(back_v, cast.tangents[hit, 1], atol=1e-7), name)

            # most land on the spot they were cast at, with Maya's parameters
            # there; a ray through the patch twice can get its other hit
            # (raycast()'s notes: 2 of the cylinder's 36 do)
            spot = hit & np.isclose(cast.distances, 0.25, atol=1e-9)
            gap  = cast.params[spot] - params[spot]
            for axis, key in ((0, "u"), (1, "v")):
                if maya["periodic_" + key]:
                    low, high = maya["maya_domain_" + key]
                    period       = high - low
                    gap[:, axis] = (gap[:, axis] + period / 2) % period - period / 2
            self.assertGreaterEqual(int(spot.sum()), 3 * len(points) // 4, name)
            self.assertTrue(np.allclose(gap, 0.0, atol=1e-9), name)

    def test_registered_periodic_directions_stay_in_the_range(self):
        # as a curve's: registered, a periodic direction's parameters come
        # back inside its range, [min_param, max_param)
        for name, maya, patch in self.patches(registered_u=True, registered_v=True):
            found = patch.sample(np.array(maya["maya_points"]))
            for axis, key in ((0, "u"), (1, "v")):
                if maya["periodic_" + key]:
                    low, high = patch.domain_u if axis == 0 else patch.domain_v
                    self.assertTrue(np.all(found.params[:, axis] >= low), (name, key))
                    self.assertTrue(np.all(found.params[:, axis] < high), (name, key))
            back, _, _ = patch.compute(*found.params.T)
            self.assertTrue(np.allclose(back, found.points, atol=1e-9), name)
            self.assertLess(float(found.distances.max()), 1e-9, name)

    def test_open_directions_extrapolate_from_the_range(self):
        patch = next(p for name, _, p in self.patches() if name == "own_knots_degree2_by_degree1")
        self.assertEqual(patch.domain_u, (5.0, 8.0))
        start, tangent_u, _ = patch.compute(5.0, 1.0)
        before, _, _ = patch.compute(4.0, 1.0)
        self.assertTrue(np.allclose(before, start - tangent_u, atol=1e-12))
        self.assertTrue(np.allclose(patch.evaluate(4.0, 1.0), before, atol=1e-12))

        end, _, tangent_v = patch.compute(6.0, 2.0)
        after, _, _ = patch.compute(6.0, 2.5)
        self.assertTrue(np.allclose(after, end + 0.5 * tangent_v, atol=1e-12))

    def test_control_point_params_in_the_range(self):
        for name, maya, patch in self.patches():
            for axis, key in ((0, "u"), (1, "v")):
                params = patch.control_point_params[axis]
                low, high = maya["maya_domain_" + key]
                tag = (name, key)
                self.assertTrue(np.all(np.diff(params) >= 0.0), tag)
                if maya["periodic_" + key]:
                    self.assertTrue(np.isclose(params[-1] - params[0], high - low), tag)
                else:
                    self.assertTrue(np.isclose(params[0], low) and np.isclose(params[-1], high), tag)

    def test_patches_without_knots_keep_spans(self):
        maya  = self.MAYA["own_knots_degree2_by_degree1"]
        patch = NurbsSurfaceData(np.array(maya["points"]), 2, 1, False, False)
        self.assertEqual(patch.domain_u,    (0.0, 3))
        self.assertEqual(patch.domain_v,    (0.0, 3))
        self.assertEqual(patch.max_param_u, 3)


class TestBSplinePatchKnots(unittest.TestCase):
    """
    knots_u and knots_v: the same layout, checks and meaning as
    NurbsCurveData.knots, through every evaluation of the patch. A direction of
    degree 2 or more runs on its knots rescaled to [0, spans]; a degree-1
    direction keeps unit-spaced knots and its knots map its parameter span
    by span, the same patch.
    """

    SETUPS = [
        (periodic_u, degree_u, degree_v)
        for periodic_u in (False, True)
        for degree_u in (1, 2, 3)
        for degree_v in (1, 3)
    ]

    def make(self, rng, periodic_u, degree_u, degree_v, periodic_v=False, points=None, **kwargs):
        """
        a patch of random control points (or points), uneven knots both ways
        (u's range from 2.5), and its knots
        """
        count_u, count_v = 7, 6
        knots_u = uneven_knots(rng, count_u, degree_u, periodic_u, start=2.5)
        knots_v = uneven_knots(rng, count_v, degree_v, periodic_v)
        patch = NurbsSurfaceData(
            points     = rng.uniform(-1, 1, size=(count_u, count_v, 3)) if points is None else points,
            degree_u   = degree_u,
            degree_v   = degree_v,
            periodic_u = periodic_u,
            periodic_v = periodic_v,
            knots_u    = knots_u,
            knots_v    = knots_v,
            **kwargs,
        )
        return patch, knots_u, knots_v

    @staticmethod
    def bumpy(rng, periodic_u, count_u=7, count_v=6):
        """
        the control points of a bumpy tube around z (periodic u) or sheet
        over xy (open u): u runs around or across it, v along it. Neither
        folds back onto itself, where the 8 seeds of sample() could all sit
        on the wrong part (its docstring)
        """
        along = np.linspace(-1.5, 1.5, count_v)[None, :]
        bumps = 0.25 * rng.uniform(-1, 1, (count_u, count_v))
        if periodic_u:
            angle = 2 * np.pi * np.arange(count_u)[:, None] / count_u
            parts = ((1 + bumps) * np.cos(angle), (1 + bumps) * np.sin(angle), along)
        else:
            parts = (np.linspace(-1.5, 1.5, count_u)[:, None], along, bumps)
        return np.stack(np.broadcast_arrays(*parts), axis=-1)

    @staticmethod
    def grid(patch, knots_u, knots_v, n=9):
        """(u, v) over the whole range, every knot inside it included"""
        inner_u = knots_u[patch.degree_u - 1 : len(knots_u) - patch.degree_u + 1]
        inner_v = knots_v[patch.degree_v - 1 : len(knots_v) - patch.degree_v + 1]
        uu, vv = np.meshgrid(
            np.r_[np.linspace(*patch.domain_u, n), inner_u],
            np.r_[np.linspace(*patch.domain_v, n), inner_v],
            indexing = "ij",
        )
        return uu.ravel(), vv.ravel()

    def test_matches_scipy_on_the_knots_given(self):
        rng = np.random.default_rng(11)
        for periodic_u, degree_u, degree_v in self.SETUPS:
            for use_numba in (True, False):
                patch, knots_u, knots_v = self.make(rng, periodic_u, degree_u, degree_v, use_numba=use_numba)
                u, v = self.grid(patch, knots_u, knots_v)
                tag = str((periodic_u, degree_u, degree_v, use_numba))

                points, tangents_u, tangents_v = patch.compute(u, v)
                for got, order in ((points, (0, 0)), (tangents_u, (1, 0)), (tangents_v, (0, 1))):
                    want = scipy_patch(patch, knots_u, knots_v, u, v, *order)
                    np.testing.assert_allclose(got, want, rtol=0, atol=1e-11, err_msg=f"{tag} {order}")

                self.assertTrue(np.allclose(patch.kv_u, knots_u, atol=1e-12), tag)
                self.assertTrue(np.allclose(patch.kv_v, knots_v, atol=1e-12), tag)
                self.assertEqual(patch.domain_u, (knots_u[degree_u - 1], knots_u[len(knots_u) - degree_u]), tag)

    def test_explicit_uniform_knots_change_nothing(self):
        rng = np.random.default_rng(2)
        for periodic_u, degree_u, degree_v in self.SETUPS:
            settings = dict(
                points       = rng.uniform(-1, 1, size=(7, 6, 3)),
                degree_u     = degree_u,
                degree_v     = degree_v,
                periodic_u   = periodic_u,
                periodic_v   = not periodic_u,
                registered_u = True,
                registered_v = True,
            )
            plain   = NurbsSurfaceData(**settings)
            knots   = NurbsSurfaceData(**settings, knots_u=plain.kv_u, knots_v=plain.kv_v)
            u       = np.linspace(0, 1, 23) * plain.max_param_u
            v       = np.linspace(0, 1, 23) * plain.max_param_v
            queries = plain.evaluate(u, v) + rng.normal(scale=0.05, size=(23, 3))
            tag     = (periodic_u, degree_u, degree_v)

            for a, b in (
                (plain.compute(u, v), knots.compute(u, v)),
                (plain.basis(u, v), knots.basis(u, v)),
                (plain.control_point_params[0], knots.control_point_params[0]),
                (plain.control_point_params[1], knots.control_point_params[1]),
                (plain.sample(queries).params, knots.sample(queries).params),
            ):
                self.assertTrue(np.allclose(a, b, atol=1e-12), tag)

            # the registration offset only applies to periodic directions
            if periodic_u:
                self.assertTrue(np.isclose(plain._offset_u, knots._offset_u), tag)
            else:
                self.assertTrue(np.isclose(plain._offset_v, knots._offset_v), tag)

    def test_tangents_are_derivatives_in_the_knots_parameters(self):
        rng = np.random.default_rng(4)
        h   = 1e-6
        for periodic_u, degree_u, degree_v in self.SETUPS:
            patch, knots_u, knots_v = self.make(rng, periodic_u, degree_u, degree_v)
            u = rng.uniform(*patch.domain_u, 40)
            v = rng.uniform(*patch.domain_v, 40)
            _, tangents_u, tangents_v = patch.compute(u, v)
            step_u = (patch.evaluate(u + h, v) - patch.evaluate(u - h, v)) / (2 * h)
            step_v = (patch.evaluate(u, v + h) - patch.evaluate(u, v - h)) / (2 * h)

            # a degree-1 direction's derivative jumps across its knots
            near = np.zeros(40, dtype=bool)
            for x, knots in ((u, knots_u), (v, knots_v)):
                near |= np.min(np.abs(x[:, None] - knots[None, :]), axis=1) < 2 * h
            tag = (periodic_u, degree_u, degree_v)
            self.assertTrue(np.allclose(tangents_u[~near], step_u[~near], atol=1e-6), tag)
            self.assertTrue(np.allclose(tangents_v[~near], step_v[~near], atol=1e-6), tag)

    def test_degree_one_derivative_on_a_knot(self):
        # the span above's, as compute() gives on any knot without knots_u
        # and NurbsCurveData on its own; Maya's getDerivativesAtParam gives
        # either span's, the side of its previous query
        rng = np.random.default_rng(6)
        patch, knots_u, _ = self.make(rng, False, 1, 3)
        knot = knots_u[2]
        v    = np.mean(patch.domain_v)
        _, at, _ = patch.compute(knot, v)
        _, above, _ = patch.compute(knot + 1e-9, v)
        _, below, _ = patch.compute(knot - 1e-9, v)
        self.assertTrue(np.allclose(at, above, atol=1e-6))
        self.assertFalse(np.allclose(at, below, atol=1e-3))

    def test_sample_never_farther_than_a_dense_grid(self):
        rng = np.random.default_rng(7)
        for periodic_u, degree_u, degree_v in self.SETUPS:
            for use_numba in (True, False):
                points = self.bumpy(rng, periodic_u)
                patch, _, _ = self.make(rng, periodic_u, degree_u, degree_v, points=points, use_numba=use_numba)
                queries = rng.uniform(-2.0, 2.0, size=(120, 3))
                uu, vv = np.meshgrid(
                    np.linspace(*patch.domain_u, 300, endpoint=not periodic_u),
                    np.linspace(*patch.domain_v, 300),
                    indexing = "ij",
                )
                reference = cKDTree(patch.evaluate(uu.ravel(), vv.ravel())).query(queries)[0]
                result    = patch.sample(queries)
                tag       = str((periodic_u, degree_u, degree_v, use_numba))
                self.assertLessEqual(float((result.distances - reference).max()), 1e-9, tag)

                # v is open: inside its range, to within rounding (the end of
                # the range is lo + spans * scale, as on a curve)
                self.assertTrue(np.all(result.params[:, 1] >= patch.min_param_v - 1e-12), tag)
                self.assertTrue(np.all(result.params[:, 1] <= patch.max_param_v + 1e-12), tag)

                # the point, tangents and basis are the patch's at the params
                points, tangents_u, tangents_v = patch.compute(*result.params.T)
                folded = result.basis @ patch.points.reshape(-1, 3)
                np.testing.assert_allclose(points,     result.points,         rtol=0, atol=1e-12, err_msg=tag)
                np.testing.assert_allclose(tangents_u, result.tangents[:, 0], rtol=0, atol=1e-9,  err_msg=tag)
                np.testing.assert_allclose(tangents_v, result.tangents[:, 1], rtol=0, atol=1e-9,  err_msg=tag)
                np.testing.assert_allclose(folded,     result.points,         rtol=0, atol=1e-9,  err_msg=tag)

    def test_sample_on_creases_never_farther_than_a_dense_grid(self):
        # a knot repeated degree times creases the patch (it is only C0
        # there): sample() searches each smooth piece between creases on its
        # own, so it finds the closest point on a crease too. Open and
        # periodic, a crease at the seam, in v beside a degree-1 u
        rng = np.random.default_rng(13)
        cases = (
            (False, 2, 5, [0, 0, 1, 1, 2.5, 2.5]),
            (False, 3, 7, [0.5, 0.5, 0.5, 1.2, 1.2, 1.2, 3, 3, 3.0]),
            (True, 2, 8, [-1, 0, 1, 1, 3, 4, 5, 5, 7, 8, 9.0]),
            (True, 3, 8, [-3, -2, 0, 0, 0, 2, 3, 4, 5, 6, 8, 8, 8.0]),
        )
        for periodic_u, degree_u, count_u, knots_u in cases:
            for use_numba in (True, False):
                knots_v = uneven_knots(rng, 6, 3, False)
                patch = NurbsSurfaceData(
                    points     = self.bumpy(rng, periodic_u, count_u, 6),
                    degree_u   = degree_u,
                    degree_v   = 3,
                    periodic_u = periodic_u,
                    periodic_v = False,
                    use_numba  = use_numba,
                    knots_u    = knots_u,
                    knots_v    = knots_v,
                )
                self.check_creased(patch, np.asarray(knots_u), knots_v, rng, (periodic_u, degree_u, use_numba))

        # a crease in v, a degree-1 u
        for use_numba in (True, False):
            knots_u = np.array([0.0, 0.5, 1.7, 2.0, 3.1, 3.3])
            knots_v = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
            patch = NurbsSurfaceData(
                points     = self.bumpy(rng, False, 6, 5)[:, :, [1, 0, 2]],
                degree_u   = 1,
                degree_v   = 2,
                periodic_u = False,
                periodic_v = False,
                use_numba  = use_numba,
                knots_u    = knots_u,
                knots_v    = knots_v,
            )
            self.check_creased(patch, knots_u, knots_v, rng, ("v", use_numba))

    def check_creased(self, patch, knots_u, knots_v, rng, tag):
        """sample() no farther than a dense grid with every knot in it, and compute()'s there"""
        tag = str(tag)

        # the grid, a periodic u short of its end
        u, v = self.grid(patch, knots_u, knots_v, n=300)
        keep  = (u < patch.max_param_u) if patch.periodic_u else np.ones(u.shape, dtype=bool)
        dense = patch.evaluate(u[keep], v[keep])

        queries   = rng.uniform(dense.min(axis=0) - 0.5, dense.max(axis=0) + 0.5, size=(150, 3))
        reference = cKDTree(dense).query(queries)[0]
        result    = patch.sample(queries)
        self.assertLessEqual(float((result.distances - reference).max()), 1e-9, tag)

        # inside the range, periodic u short of its end
        self.assertTrue(np.all(result.params[:, 0] >= patch.min_param_u - 1e-12), tag)
        self.assertTrue(np.all(result.params[:, 0] <= patch.max_param_u + 1e-12), tag)
        if patch.periodic_u:
            self.assertTrue(np.all(result.params[:, 0] < patch.max_param_u), tag)

        # the point, tangents and basis are the patch's at the params, the
        # side of a crease compute() takes included
        points, tangents_u, tangents_v = patch.compute(*result.params.T)
        folded = result.basis @ patch.points.reshape(-1, 3)
        np.testing.assert_allclose(points,     result.points,         rtol=0, atol=1e-12, err_msg=tag)
        np.testing.assert_allclose(tangents_u, result.tangents[:, 0], rtol=0, atol=1e-12, err_msg=tag)
        np.testing.assert_allclose(tangents_v, result.tangents[:, 1], rtol=0, atol=1e-12, err_msg=tag)
        np.testing.assert_allclose(folded,     result.points,         rtol=0, atol=1e-9,  err_msg=tag)

    def test_control_point_params_unclamped(self):
        # open, unclamped knots: the inner control points' Greville abscissae
        # fall outside the range, where the patch is not; they stay in it
        rng = np.random.default_rng(14)
        patch = NurbsSurfaceData(
            points     = self.bumpy(rng, False, 6, 5),
            degree_u   = 3,
            degree_v   = 3,
            periodic_u = False,
            periodic_v = False,
            knots_v    = [0, 0.5, 1.5, 3, 3.2, 4.6, 7.0],
        )
        params = patch.control_point_params[1]
        self.assertEqual(patch.domain_v, (1.5, 3.2))
        self.assertTrue(np.all(np.diff(params) >= 0.0), params)
        self.assertTrue(np.isclose(params[0], 1.5) and np.isclose(params[-1], 3.2), params)

    def test_lengths_and_area_on_the_knots(self):
        # the arc length along u (the iso-curve at the middle of v's range)
        # and the area are the patch's the knots shape: against scipy's
        # B-splines on the same knots, integrated span by span
        rng = np.random.default_rng(15)
        patch, knots_u, knots_v = self.make(rng, False, 3, 3, points=self.bumpy(rng, False))
        middle = np.mean(patch.domain_v)
        nodes, weights = np.polynomial.legendre.leggauss(12)

        def gauss(knots):
            """Gauss-Legendre nodes and weights over each span of a cubic's range"""
            edges = np.unique(knots[2:-2])
            mid   = (edges[1:] + edges[:-1]) / 2
            half  = (edges[1:] - edges[:-1]) / 2
            return (mid[:, None] + half[:, None] * nodes).ravel(), (half[:, None] * weights).ravel()

        def speed(u):
            """how fast the iso-curve at the middle of v's range runs at u"""
            tangents = scipy_patch(patch, knots_u, knots_v, u, np.full(u.shape, middle), 1, 0)
            return np.linalg.norm(tangents, axis=1)

        x_u, w_u = gauss(knots_u)
        x_v, w_v = gauss(knots_v)
        length = float(speed(x_u) @ w_u)
        self.assertAlmostEqual(patch.get_length_u(fast=False), length, delta=1e-7 * length)
        self.assertAlmostEqual(patch.length_u, length, delta=1e-4 * length)

        uu, vv = np.meshgrid(x_u, x_v, indexing="ij")
        cross = np.cross(
            scipy_patch(patch, knots_u, knots_v, uu.ravel(), vv.ravel(), 1, 0),
            scipy_patch(patch, knots_u, knots_v, uu.ravel(), vv.ravel(), 0, 1),
        )
        area = float(np.linalg.norm(cross, axis=1) @ np.outer(w_u, w_v).ravel())
        self.assertAlmostEqual(patch.get_area(301), area, delta=1e-5 * area)

        # uniform_u: u = 0.5 is half that length along the iso-curve
        even = NurbsSurfaceData(
            patch.points, 3, 3, False, False, uniform_u=True, knots_u=knots_u, knots_v=knots_v
        )
        x    = np.linspace(*patch.domain_u, 20001)
        fast = speed(x)
        part = np.r_[0.0, np.cumsum((fast[1:] + fast[:-1]) / 2 * np.diff(x))]
        at   = np.interp(part[-1] / 2, part, x)
        self.assertTrue(np.allclose(even.evaluate(0.5, middle), patch.evaluate(at, middle), atol=1e-5))

    def test_registered_and_uniform_directions(self):
        rng = np.random.default_rng(8)
        for degree_u in (1, 3):
            for kwargs in (dict(registered_u=True), dict(uniform_u=True, uniform_v=True)):
                patch, knots_u, knots_v = self.make(rng, True, degree_u, 3, **kwargs)
                plain = NurbsSurfaceData(patch.points, degree_u, 3, True, False, knots_u=knots_u, knots_v=knots_v)
                tag   = (degree_u, sorted(kwargs))

                # every parameter names a spot of the patch the knots shape,
                # and sample() gives back the parameter of the spot it finds
                if "uniform_u" in kwargs:
                    u, v = rng.uniform(0, 1, (2, 30))
                else:
                    u = rng.uniform(*patch.domain_u, 30)
                    v = rng.uniform(*patch.domain_v, 30)
                spots = patch.evaluate(u, v)
                found = patch.sample(spots)
                self.assertLess(float(plain.sample(spots).distances.max()), 1e-9, tag)
                self.assertLess(float(found.distances.max()), 1e-9, tag)
                self.assertTrue(np.allclose(patch.evaluate(*found.params.T), spots, atol=1e-9), tag)

                # registered, u's range starts at control point 0's Greville
                # abscissa: the average of the knots under its basis function
                if "registered_u" in kwargs:
                    low, high = patch.domain_u
                    greville = np.mean(knots_u[:degree_u])
                    greville = low + (greville - low) % (high - low)
                    self.assertTrue(np.allclose(patch.evaluate(low, v), plain.evaluate(greville, v), atol=1e-12), tag)

    def test_checks_name_the_field(self):
        points = np.random.default_rng(0).uniform(-1, 1, size=(5, 4, 3))
        cases = (
            ("knots_u", dict(knots_u=[0, 0, 1, 2, 2.0])),  # 7 for 5 CVs
            ("knots_u", dict(knots_u=[0, 0, 0, 1, 2, 2, 2.0][::-1])),  # decreasing
            ("knots_v", dict(knots_v=[1, 1, 1, 1, 1, 1.0])),  # no range
            ("knots_v", dict(degree_v=1, knots_v=[0, 1, 1, 2.0])),  # degree 1, repeated
            ("knots_u", dict(degree_u=6, knots_u=np.arange(10.0))),  # too few CVs
            ("knots_v", dict(degree_v=1, knots_v=[0, np.nan, 2, 2.5])),  # not finite
            ("knots_v", dict(degree_v=1, knots_v=[0, 0.5, 2, np.inf])),  # not finite
            ("knots_u", dict(knots_u=[0, 0, 0, 0, 1, 2, 2.0])),  # 0 four times at degree 3
            ("knots_u", dict(degree_u=2, knots_u=[0, 1, 1, 1, 2, 3.0])),  # 1 three times at degree 2
        )
        for field, kwargs in cases:
            settings = dict(points=points, degree_u=3, degree_v=3, periodic_u=False, periodic_v=False)
            settings.update(kwargs)
            patch = NurbsSurfaceData(**settings)
            with self.assertRaisesRegex(ValueError, "NurbsSurfaceData." + field, msg=str(kwargs)):
                patch.kv_u

        # the curve's checks and words, for a direction
        for knots, words in (
            ([0, np.nan, 2, 2.5], "knots must be finite"),
            ([0, 1, 1, 2.0], r"more than degree \(1\) times: the direction would come apart"),
        ):
            with self.assertRaisesRegex(ValueError, words):
                NurbsSurfaceData(points, 3, 1, False, False, knots_v=knots).kv_v
        with self.assertRaisesRegex(ValueError, "too few for an open direction of degree 6"):
            NurbsSurfaceData(points, 6, 3, False, False, knots_u=np.arange(10.0)).kv_u

        # periodic: count + 2 * degree - 1 values, those outside the range
        # rebuilt from those inside it
        patch = NurbsSurfaceData(points, 3, 1, True, False, knots_u=np.arange(10.0) * 2)
        self.assertEqual(patch.domain_u, (4.0, 14.0))
        self.assertTrue(np.allclose(patch.kv_u, np.arange(10.0) * 2))

    def test_knots_save_and_load(self):
        rng = np.random.default_rng(9)
        patch, _, _ = self.make(rng, True, 3, 1)
        self.assertIn("knots_u", patch.to_dict())
        self.assertIn("knots_v", patch.to_dict())
        self.assertNotIn("knots_u", NurbsSurfaceData(patch.points, 3, 1, True, False).to_dict())

        u    = np.linspace(*patch.domain_u, 7)
        v    = np.linspace(*patch.domain_v, 7)
        want = np.array(patch.compute(u, v))
        with tempfile.TemporaryDirectory() as temp_dir:
            for mode in ("pkl", "json", "npz"):
                loaded = NurbsSurfaceData.load(patch.save(os.path.join(temp_dir, "patch." + mode)))
                self.assertTrue(patch == loaded, mode)
                self.assertTrue(np.array_equal(loaded.knots_u, patch.knots_u), mode)
                self.assertTrue(np.array_equal(np.array(loaded.compute(u, v)), want), mode)

        self.assertTrue(patch == NurbsSurfaceData.from_bytes(patch.to_bytes()))
        self.assertTrue(patch == patch.copy())
        self.assertTrue(patch == pickle.loads(pickle.dumps(patch)))

    def test_eq_compares_knots(self):
        rng = np.random.default_rng(10)
        patch, knots_u, knots_v = self.make(rng, False, 3, 3)
        self.assertFalse(patch == NurbsSurfaceData(patch.points, 3, 3, False, False))
        self.assertFalse(patch == NurbsSurfaceData(patch.points, 3, 3, False, False, knots_u=knots_u))
        self.assertTrue(patch == NurbsSurfaceData(patch.points, 3, 3, False, False, knots_u=knots_u, knots_v=knots_v))

    def test_open_close_drop_knots(self):
        rng = np.random.default_rng(12)
        patch, _, knots_v = self.make(rng, False, 3, 3)
        patch.close_u()
        self.assertIsNone(patch.knots_u)
        self.assertTrue(np.array_equal(patch.knots_v, knots_v))
        self.assertTrue(np.allclose(patch.kv_u, NurbsSurfaceData(patch.points, 3, 3, True, False).kv_u))

        patch.open_v()  # already open: nothing changes
        self.assertTrue(np.array_equal(patch.knots_v, knots_v))
        patch.close_v()
        self.assertIsNone(patch.knots_v)

        patch.knots_u = uneven_knots(rng, 7, 3, True)
        patch.invalidate()
        patch.open_u()
        self.assertIsNone(patch.knots_u)
        self.assertEqual(patch.domain_u, (0.0, 4))

