"""Tests for reading skin weights out of an fbx.

The Autodesk FBX Python SDK is an optional binary dependency that is not
installed in CI, so the reading tests skip without it and only the guard tests
and the pinned cluster matrices run everywhere. Most fixtures are built through
the SDK and exported to a temporary file; one test reads a file of the test
assets.

The load bearing behaviour here is that influences are resolved through the
``FbxNode`` behind each cluster rather than by name. Fbx lets two nodes share a
name, so a name lookup cannot say which one a cluster meant.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from cgmath.formats import fbx_backend
from cgmath.formats._fbx_io import load_sdk
from cgmath.geometry import SkinData
from cgmath.geometry.skin_weights import SkinList, load_fbx

fbx = load_sdk()


def build_scene(manager):
    scene = fbx.FbxScene.Create(manager, "scene")
    return scene


def add_mesh(scene, name, count):
    node = fbx.FbxNode.Create(scene, name)
    mesh = fbx.FbxMesh.Create(scene, f"{name}Shape")
    mesh.InitControlPoints(count)
    for index in range(count):
        mesh.SetControlPointAt(fbx.FbxVector4(float(index), 0.0, 0.0), index)
    node.SetNodeAttribute(mesh)
    scene.GetRootNode().AddChild(node)
    return node, mesh


def add_joint(scene, name, parent=None):
    node = fbx.FbxNode.Create(scene, name)
    node.SetNodeAttribute(fbx.FbxSkeleton.Create(scene, f"{name}Attr"))
    (parent or scene.GetRootNode()).AddChild(node)
    return node


def bind(scene, mesh, clusters, transform_link=None):
    """clusters is a list of (joint node, {vertex: weight}) pairs

    transform_link maps a joint name to that joint's global ``FbxAMatrix`` at
    bind time.  Left out, the cluster keeps the SDK default of identity, which
    is only the truth for a rig that binds at the origin.
    """
    skin = fbx.FbxSkin.Create(scene, "skin")
    for joint, weights in clusters:
        cluster = fbx.FbxCluster.Create(scene, f"cl_{joint.GetName()}")
        cluster.SetLink(joint)
        for vertex, weight in weights.items():
            cluster.AddControlPointIndex(vertex, weight)
        if transform_link is not None and joint.GetName() in transform_link:
            cluster.SetTransformLinkMatrix(transform_link[joint.GetName()])
        skin.AddCluster(cluster)
    mesh.AddDeformer(skin)
    return skin


def export(manager, scene, path):
    manager.SetIOSettings(fbx.FbxIOSettings.Create(manager, fbx.IOSROOT))
    exporter = fbx.FbxExporter.Create(manager, "")
    if not exporter.Initialize(path, -1, manager.GetIOSettings()):
        raise RuntimeError(exporter.GetStatus().GetErrorString())
    exporter.Export(scene)
    exporter.Destroy()
    return path


class FbxSkinTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def write(self, name, populate):
        """populate(scene) builds the fixture; the manager dies with the file"""
        manager = fbx.FbxManager.Create()
        try:
            scene = build_scene(manager)
            populate(scene)
            return export(manager, scene, self.path(name))
        finally:
            manager.Destroy()

    def simple(self, name="simple.fbx"):
        """4 verts, root owns 0 and 1, tip owns 2 and 3"""

        def populate(scene):
            _, mesh = add_mesh(scene, "body_geo", 4)
            root = add_joint(scene, "root")
            tip  = add_joint(scene, "tip", parent=root)
            bind(scene, mesh, [(root, {0: 1.0, 1: 1.0}), (tip, {2: 1.0, 3: 1.0})])

        return self.write(name, populate)


@unittest.skipIf(fbx is None, "Autodesk FBX Python SDK is not installed")
class TestReading(FbxSkinTest):
    def test_influences_and_weights(self):
        data = load_fbx(self.simple())

        self.assertIsInstance(data, SkinList)
        self.assertEqual(len(data), 1)
        skin = data[0]

        self.assertEqual(skin.name, "skin")  # the deformer's name; the mesh is named by uuid
        self.assertIsNotNone(skin.mesh_uuid)
        self.assertEqual(skin.influences, ["root", "tip"])
        np.testing.assert_allclose(skin.weights, [[1, 0], [1, 0], [0, 1], [0, 1]])

    def test_fractional_weights_survive(self):
        def populate(scene):
            _, mesh = add_mesh(scene, "body_geo", 2)
            root = add_joint(scene, "root")
            tip  = add_joint(scene, "tip", parent=root)
            bind(
                scene,
                mesh,
                [(root, {0: 0.75, 1: 0.25}), (tip, {0: 0.25, 1: 0.75})],
            )

        skin = load_fbx(self.write("fractional.fbx", populate))[0]

        np.testing.assert_allclose(skin.weights, [[0.75, 0.25], [0.25, 0.75]])

    def test_two_clusters_on_one_joint_accumulate(self):
        """a joint reached twice collapses onto one column instead of
        producing a repeated influence name
        """

        def populate(scene):
            _, mesh = add_mesh(scene, "body_geo", 2)
            root = add_joint(scene, "root")
            skin = fbx.FbxSkin.Create(scene, "skin")
            for index, weights in enumerate(({0: 0.25}, {0: 0.75, 1: 1.0})):
                cluster = fbx.FbxCluster.Create(scene, f"cl{index}")
                cluster.SetLink(root)
                for vertex, weight in weights.items():
                    cluster.AddControlPointIndex(vertex, weight)
                skin.AddCluster(cluster)
            mesh.AddDeformer(skin)

        skin = load_fbx(self.write("twice.fbx", populate))[0]

        self.assertEqual(skin.influences, ["root"])
        np.testing.assert_allclose(skin.weights, [[1.0], [1.0]])

    def test_a_mesh_with_no_skin_is_left_out(self):
        def populate(scene):
            _, mesh = add_mesh(scene, "body_geo", 2)
            add_mesh(scene, "prop_geo", 3)
            root = add_joint(scene, "root")
            bind(scene, mesh, [(root, {0: 1.0, 1: 1.0})])

        path = self.write("partial.fbx", populate)
        data = load_fbx(path)

        self.assertEqual(len(data), 1)
        # by the node's name or the mesh's own; the meshes there are listed by their own
        self.assertEqual(SkinData.load_fbx(path, name="body_geo").influences, ["root"])
        self.assertEqual(SkinData.load_fbx(path, name="body_geoShape").influences, ["root"])
        with self.assertRaisesRegex(ValueError, r"Skin of mesh 'prop_geo' not found; available: \['body_geoShape'\]"):
            SkinData.load_fbx(path, name="prop_geo")

    def test_two_skinned_meshes_both_come_back(self):
        def populate(scene):
            _, first = add_mesh(scene, "a_geo", 2)
            _, second = add_mesh(scene, "b_geo", 2)
            root = add_joint(scene, "root")
            bind(scene, first, [(root, {0: 1.0, 1: 1.0})])
            bind(scene, second, [(root, {0: 1.0, 1: 1.0})])

        path = self.write("two.fbx", populate)
        data = load_fbx(path)

        self.assertEqual(len(data), 2)
        self.assertEqual(len({skin.mesh_uuid for skin in data}), 2)
        for mesh in ("a_geo", "b_geo"):
            self.assertEqual(SkinData.load_fbx(path, name=mesh).influences, ["root"])

    def test_rows_match_the_meshs_control_point_count(self):
        skin = load_fbx(self.simple())[0]

        self.assertEqual(skin.weights.shape[0], 4)

    def test_influences_resolve_against_a_rig_from_the_same_file(self):
        from cgmath.hierarchy import HierarchyData

        path = self.simple()
        skin = load_fbx(path)[0]
        rig  = [str(x) for x in HierarchyData.load_fbx(path).name]

        for influence in skin.influences:
            self.assertIn(influence, rig)


@unittest.skipIf(fbx is None, "Autodesk FBX Python SDK is not installed")
class TestClassMethod(FbxSkinTest):
    def test_first_skinned_mesh_by_default(self):
        self.assertEqual(SkinData.load_fbx(self.simple()).influences, ["root", "tip"])

    def test_selection_by_name(self):
        def populate(scene):
            _, first = add_mesh(scene, "a_geo", 2)
            _, second = add_mesh(scene, "b_geo", 2)
            root = add_joint(scene, "root")
            tip  = add_joint(scene, "tip", parent=root)
            bind(scene, first, [(root, {0: 1.0, 1: 1.0})])
            bind(scene, second, [(tip, {0: 1.0, 1: 1.0})])

        path = self.write("named.fbx", populate)

        self.assertEqual(SkinData.load_fbx(path, name="b_geo").influences, ["tip"])

    def test_an_unknown_name_lists_what_is_there(self):
        with self.assertRaises(ValueError) as caught:
            SkinData.load_fbx(self.simple(), name="nope")

        self.assertIn("available", str(caught.exception))
        self.assertIn("body_geo", str(caught.exception))

    def test_a_file_with_no_skin_raises(self):
        def populate(scene):
            add_mesh(scene, "prop_geo", 3)
            add_joint(scene, "root")

        with self.assertRaises(RuntimeError):
            SkinData.load_fbx(self.write("bare.fbx", populate))


@unittest.skipIf(fbx is None, "Autodesk FBX Python SDK is not installed")
class TestDeformRoundTrip(FbxSkinTest):
    def test_the_loaded_pieces_bind_and_deform(self):
        from cgmath.geometry.deform import SkinDeformData
        from cgmath.hierarchy import HierarchyData

        path = self.simple()
        skin = load_fbx(path)[0]
        rig  = HierarchyData.load_fbx(path)
        points = np.array(
            [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.float64
        )

        deformer = SkinDeformData(mesh=points, skin=skin, bind_rig=rig)
        deformer.bind()

        self.assertTrue(deformer.valid)
        np.testing.assert_allclose(deformer.apply(rig), points, atol=1e-9)


@unittest.skipIf(fbx is None, "Autodesk FBX Python SDK is not installed")
class TestOneConvention(FbxSkinTest):
    """every module reads an fbx the same way, names exactly as in the file"""

    def namespaced(self):
        """simple(), with every node in the namespace ns"""

        def populate(scene):
            _, mesh = add_mesh(scene, "ns:body_geo", 4)
            root = add_joint(scene, "ns:root")
            tip  = add_joint(scene, "ns:tip", parent=root)
            bind(scene, mesh, [(root, {0: 1.0, 1: 1.0}), (tip, {2: 1.0, 3: 1.0})])

        return self.write("namespaced.fbx", populate)

    def test_every_module_reads_it(self):
        from cgmath import hierarchy
        from cgmath.geometry import MeshList, mesh, skin_weights

        path = self.namespaced()
        rig  = hierarchy.load_fbx(path)

        self.assertIsInstance(rig, hierarchy.HierarchyData)
        self.assertEqual(hierarchy.load(path).name, rig.name)
        self.assertEqual(rig.namespace[-1], "ns")
        self.assertEqual(skin_weights.load(path).name, ["skin"])
        self.assertEqual(SkinList.load(path).name, ["skin"])
        self.assertEqual(SkinList.load(path)[0].influences, ["ns:root", "ns:tip"])
        self.assertEqual([m.name for m, _ in mesh.load(path)], ["ns:body_geoShape"])
        self.assertEqual(MeshList.load(path).name, ["ns:body_geoShape"])

    def test_strip_the_rig_then_its_skins(self):
        from cgmath.geometry.deform import SkinDeformData
        from cgmath.hierarchy import load_fbx as load_rig

        path  = self.namespaced()
        rig   = load_rig(path)
        skins = load_fbx(path)
        rig.strip_namespace()
        skins.strip_namespace()

        self.assertEqual(skins.name, ["skin"])
        self.assertEqual(skins[0].influences, ["root", "tip"])

        points = np.array(
            [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.float64
        )
        deformer = SkinDeformData(mesh=points, skin=skins[0], bind_rig=rig)
        deformer.bind()
        np.testing.assert_allclose(deformer.apply(rig), points, atol=1e-9)


ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_assets", "maya2025", "zup_skinned", "y_cm.fbx")


def bits(values) -> list:
    """the bit patterns of float64 values, which tell the signs of a zero
    and of a NaN apart"""
    return np.asarray(values, dtype=np.float64).view(np.uint64).ravel().tolist()


def words(*held) -> np.ndarray:
    """the (4, 4) matrix of 16 float64 bit patterns"""
    return np.array(held, dtype=np.uint64).view(np.float64).reshape(4, 4)


# a cluster's TransformLink and Transform as stored, then the matrices the SDK (2020.3) hands back for them once it
# read the file, GetTransformLinkMatrix and GetTransformMatrix: measured
CLUSTERS = (
    (
        "a sheared link and transform",
        words(0xBFE9CBB236C5D47A, 0x3FDC58ECE83D18A8, 0x3FE884CEB781AFA0, 0x0000000000000000, 0xBFD2C564C597A0D0,
              0xBFE299495E909AF8, 0x3FEAA89E34A86102, 0x0000000000000000, 0xBFCA6BB56ACCD8A0, 0x3FD135DA6B9BEB5C,
              0xBFEA4B860CD8D8F2, 0x0000000000000000, 0x40402AD5BF769B2A, 0xC04249BE74092F56, 0xC03CEFD99EC20891,
              0x3FF0000000000000),
        words(0x3FD132980433B8BC, 0xBFE218724F71B1B6, 0x3FD6B41DBFD10900, 0x0000000000000000, 0xBFB603D125EC0750,
              0xBFBFECEA4C7E8A80, 0x3FD1CED30022B1A4, 0x0000000000000000, 0x3FE88A4298DA9E12, 0xBFD1A6CF4D973468,
              0x3FE43EAA21A13EC6, 0x0000000000000000, 0x400A71BA12C3EB54, 0x3FE95518291D3B00, 0x3FDD6A8148DFAE40,
              0x3FF0000000000000),
        words(0xBFE9CBB236C5D47A, 0x3FDC58ECE83D18A8, 0x3FE884CEB781AFA0, 0x0000000000000000, 0xBF6691BF403B61DA,
              0xBFED54CCA2DFA29C, 0x3FE0DCE6B243EA8A, 0x0000000000000000, 0xBFE5076AA04DCC49, 0xBFD2FF9B98086503,
              0xBFE0A203B462819F, 0x0000000000000000, 0x40402AD5BF769B2A, 0xC04249BE74092F56, 0xC03CEFD99EC20891,
              0x3FF0000000000000),
        words(0xBFBFBD41FDB8E705, 0x3FE160EBD0089E0E, 0xBFE1D0847E5A9DD8, 0x0000000000000000, 0x3FC1423D708CA15B,
              0xBFD10A1125BB52E0, 0xBFD28B4FED9AE8B0, 0x0000000000000000, 0xBFECA6FDB0274909, 0xBFD4D0352A4DE2A6,
              0xBFBE2AE5D2AC0362, 0x0000000000000000, 0x403D57CBAAF677A5, 0xC041B9693D942B3D, 0xC03A1F530934F1F9,
              0x3FF0000000000000),
    ),
    (
        "a link holding NaN",
        words(0xFFF8000000000000, 0xFFF8000000000000, 0xFFF8000000000000, 0x0000000000000000, 0xBFCEE3FA748A0CA0,
              0x3FF2092246902DDB, 0xBFC1CC934D1ED895, 0x0000000000000000, 0x966437EA48A78623, 0x963C826234E46734,
              0x1648CDDDADE08883, 0x0000000000000000, 0x4046AAAB29466F3E, 0xC0439FDADA16163C, 0xC0407A561B896F90,
              0x3FF0000000000000),
        words(0x8000000000000000, 0x0000000000000000, 0x400427E511EEB930, 0x0000000000000000, 0x3FFF9401BE8492D0,
              0x8000000000000000, 0x8000000000000000, 0x0000000000000000, 0x0000000000000000, 0x400695CE60852104,
              0x8000000000000000, 0x0000000000000000, 0xBFF95D06FD6B2A40, 0x4041FE59E6F52242, 0xC0433D493F2D8F54,
              0x3FF0000000000000),
        words(0xFFF8000000000000, 0xFFF8000000000000, 0x7FF8000000000000, 0x0000000000000000, 0xFFF8000000000000,
              0xFFF8000000000000, 0xFFF8000000000000, 0x0000000000000000, 0xFFF8000000000000, 0xFFF8000000000000,
              0xFFF8000000000000, 0x0000000000000000, 0x4046AAAB29466F3E, 0xC0439FDADA16163C, 0xC0407A561B896F90,
              0x3FF0000000000000),
        words(0xFFF8000000000000, 0xFFF8000000000000, 0x7FF8000000000000, 0x0000000000000000, 0xFFF8000000000000,
              0xFFF8000000000000, 0x7FF8000000000000, 0x0000000000000000, 0xFFF8000000000000, 0xFFF8000000000000,
              0x7FF8000000000000, 0x0000000000000000, 0xFFF8000000000000, 0xFFF8000000000000, 0xFFF8000000000000,
              0x3FF0000000000000),
    ),
    (
        "a transform holding NaN",
        words(0x3FC9E877E182B484, 0xBFB9E0AE335C7241, 0x3FE3C39D349CD5C2, 0x0000000000000000, 0x3FDA85E5E50CCED9,
              0xBFE5EFD03DFBC05D, 0xBFCFBEC7FB12CC4C, 0x0000000000000000, 0x3FF7FECADABA6AD0, 0x3FF061856819D570,
              0xBFD4BB06D5DBD4E5, 0x0000000000000000, 0x40418A2D594F8878, 0x4036FF1726EC09C4, 0xC043902DA3C35CC3,
              0x3FF0000000000000),
        words(0xFFF8000000000000, 0x8000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
              0x8000000000000000, 0xBFFBA37BDA3B94A4, 0x0000000000000000, 0x0000000000000000, 0x4000455F7491B112,
              0x0000000000000000, 0x0000000000000000, 0x4042334111C65334, 0xC0413E253F4BA376, 0x403B7BA9E97E89F4,
              0x3FF0000000000000),
        words(0x3FC9E877E182B483, 0xBFB9E0AE335C7241, 0x3FE3C39D349CD5C2, 0x0000000000000000, 0x3FDA85E5E50CCED5,
              0xBFE5EFD03DFBC05E, 0xBFCFBEC7FB12CC48, 0x0000000000000000, 0x3FF7FECADABA6AD1, 0x3FF061856819D56E,
              0xBFD4BB06D5DBD4E3, 0x0000000000000000, 0x40418A2D594F8878, 0x4036FF1726EC09C4, 0xC043902DA3C35CC3,
              0x3FF0000000000000),
        words(0xFFF8000000000000, 0xFFF8000000000000, 0x7FF8000000000000, 0x0000000000000000, 0xFFF8000000000000,
              0xFFF8000000000000, 0xFFF8000000000000, 0x0000000000000000, 0xFFF8000000000000, 0xFFF8000000000000,
              0xFFF8000000000000, 0x0000000000000000, 0x405157D0DB1CDFD0, 0x4051C61416C683C1, 0xC030FE6F7959A488,
              0x3FF0000000000000),
    ),
)


class TestClusterMatrices(FbxSkinTest):
    """a cluster's matrices as cgmath's own reader hands them back: the
    SDK's, to the bit, the signs of a zero and of a NaN included"""

    def crafted(self, link, mesh, name="crafted.fbx"):
        """a skinned sample whose every cluster stores ``link`` and ``mesh``
        as its TransformLink and Transform"""
        from cgmath.formats._native import records

        held = records.read_file(ASSET)
        kids = [kid.thaw() for kid in held.kids]
        for record in next(kid for kid in kids if kid.name == "Objects").kids:
            if record.name == "Deformer" and record.values[2] == "Cluster":
                record.first("TransformLink").values = [np.array(link, dtype=np.float64).ravel()]
                record.first("Transform").values     = [np.array(mesh, dtype=np.float64).ravel()]
        path = self.path(name)
        records.write_file(path, kids, held.version, held.closing)
        return path

    @staticmethod
    def parts() -> dict:
        from cgmath.formats import _load

        return dict(_load._PARTS_NODES, meshes=True, skins=True)

    def native(self, path) -> list:
        """the clusters of the first skin cgmath's own reader finds"""
        from cgmath.formats._native import read as native_read

        return native_read.read(native_read.open_reading(path), self.parts())["meshes"][0]["skin"]["clusters"]

    def test_the_sdks_bits_pinned(self):
        for label, link, mesh, want_link, want_mesh in CLUSTERS:
            with self.subTest(label):
                clusters = self.native(self.crafted(link, mesh))
                self.assertEqual(len(clusters), 8)
                for cluster in clusters:
                    self.assertEqual(bits(cluster["link"]), bits(want_link))
                    self.assertEqual(bits(cluster["mesh"]), bits(want_mesh))

    @unittest.skipIf(fbx is None, "Autodesk FBX Python SDK is not installed")
    def test_the_sdks_own_read(self):
        from cgmath.formats import _load
        from cgmath.formats._fbx_io import open_fbx

        rng   = np.random.default_rng(7)
        cases = [(link, mesh) for _, link, mesh, _, _ in CLUSTERS]
        for _ in range(6):
            link, mesh = rng.uniform(-2.0, 2.0, (2, 4, 4)) * 10.0 ** rng.uniform(-3.0, 3.0, (2, 4, 4))
            link[rng.integers(3), :3]              = 0.0
            mesh[rng.integers(3), rng.integers(3)] = rng.choice([np.nan, -np.nan, -0.0, np.inf])
            cases.append((link, mesh))
        for number, (link, mesh) in enumerate(cases):
            with self.subTest(case=number):
                path = self.crafted(link, mesh, "case%d.fbx" % number)
                with open_fbx(path, fbx) as scene:
                    want = _load._read(scene, fbx, self.parts(), path)["meshes"][0]["skin"]["clusters"]
                got = self.native(path)
                self.assertEqual(len(got), len(want))
                for mine, theirs in zip(got, want):
                    self.assertEqual(bits(mine["link"]), bits(theirs["link"]))
                    self.assertEqual(bits(mine["mesh"]), bits(theirs["mesh"]))

    @unittest.skipIf(fbx is None, "Autodesk FBX Python SDK is not installed")
    def test_the_sdks_matrix_arithmetic(self):
        """SetTRS, GetS, GetR, a cluster's keeping, Inverse and a product,
        fed NaN of either sign, infinities and zeros"""
        from cgmath.formats._native import write_skin

        rng  = np.random.default_rng(11)
        odd  = np.array([np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0])
        made = []

        def get(held):
            return np.array([[held.Get(row, column) for column in range(4)] for row in range(4)])

        def vector(fine, chance):
            return np.where(rng.random(3) < chance, rng.choice(odd, 3), fine)

        manager = fbx.FbxManager.Create()
        self.addCleanup(manager.Destroy)
        scene = fbx.FbxScene.Create(manager, "scene")
        for number in range(300):
            chance = (0.0, 0.2, 0.5)[number % 3]
            moved  = rng.uniform(-50.0, 50.0, 3)
            turned = vector(rng.uniform(-180.0, 180.0, 3), chance)
            scaled = vector(rng.uniform(-2.0, 2.0, 3), chance)
            held   = fbx.FbxAMatrix()
            held.SetTRS(fbx.FbxVector4(*moved, 1.0), fbx.FbxVector4(*turned, 0.0), fbx.FbxVector4(*scaled, 0.0))
            matrix = get(held)
            self.assertEqual(bits(write_skin.trs(moved, turned, scaled)), bits(matrix), number)
            self.assertEqual(bits(write_skin.scale_of(matrix)), bits(tuple(held.GetS())[:3]), number)
            self.assertEqual(bits(write_skin.angles_of(matrix)), bits(tuple(held.GetR())[:3]), number)
            self.assertEqual(bits(write_skin.inverse(matrix[None])), bits(get(held.Inverse())), number)
            cluster = fbx.FbxCluster.Create(scene, "cluster%d" % number)
            cluster.SetTransformLinkMatrix(held)
            back = fbx.FbxAMatrix()
            cluster.GetTransformLinkMatrix(back)
            self.assertEqual(bits(write_skin.kept(matrix)), bits(get(back)), number)
            if made:
                before, previous = made[-1]
                self.assertEqual(bits(write_skin.product(matrix[None], previous[None])), bits(get(held * before)))
            made.append((held, matrix))


class TestGuards(FbxSkinTest):
    """these run with or without the sdk"""

    def test_a_missing_sdk_raises_import_error(self):
        # on the sdk backend every fbx reader opens its file with the sdk cgmath.hierarchy holds
        self.addCleanup(fbx_backend, fbx_backend("sdk"))
        with patch("cgmath.hierarchy.hierarchy.FBX", None):
            with self.assertRaises(ImportError):
                load_fbx("whatever.fbx")

    def test_the_native_reader_asks_for_no_sdk(self):
        # cgmath's own reader looks at the file first: one that is not there is not there, sdk or none
        self.addCleanup(fbx_backend, fbx_backend("native"))
        with patch("cgmath.hierarchy.hierarchy.FBX", None):
            with self.assertRaises(FileNotFoundError):
                load_fbx(self.path("absent.fbx"))

    @unittest.skipIf(fbx is None, "Autodesk FBX Python SDK is not installed")
    def test_a_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_fbx(self.path("absent.fbx"))


if __name__ == "__main__":
    unittest.main()