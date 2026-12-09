"""TransformData.aim_at and TransformList.orient_chain, checked against Maya.

test_assets/maya_aim.npz holds what Maya 2025 did, recorded by
tools/make_maya_aim_fixture.py (its docstring lists every array): an
aimConstraint on 168 nodes under a parent, and joint -orientJoint on 54
chains. Each case is built again here from the channels it was made with and
put through cgmath; nothing here needs Maya.

Two of Maya's behaviours are left out on purpose, as aim_at's docstring
says: the aimConstraint reads no rotate axis, and under a parent whose
scale is not even its aim misses the target. The fixture holds neither.
"""
import os
import unittest

import numpy as np
from cgmath.hierarchy import HierarchyData, TransformData
from cgmath.transforms import euler_to_matrix

FIXTURE = os.path.join(os.path.dirname(__file__), "test_assets", "maya_aim.npz")

# cgmath and Maya agree to 6.7e-14 on the aimed world matrices and to 8.1e-14
# on the oriented ones; a wrong rule is off by tenths or whole units
TOLERANCE = 1e-9

SECONDARY = {
    "xup":   (1.0, 0.0, 0.0),
    "xdown": (-1.0, 0.0, 0.0),
    "yup":   (0.0, 1.0, 0.0),
    "ydown": (0.0, -1.0, 0.0),
    "zup":   (0.0, 0.0, 1.0),
    "zdown": (0.0, 0.0, -1.0),
}


def load_fixture():
    with np.load(FIXTURE) as data:
        return {key: data[key] for key in data.files}


def aim_case(data, i) -> HierarchyData:
    """case ``i`` of the aimConstraint record, aimed through cgmath: the
    parent, the node under it, and an up node where Maya aimed with one"""
    parent_joint = bool(data["aim_parent_joint"][i])
    node_joint   = bool(data["aim_node_joint"][i])
    parent = TransformData(
        "parent",
        node_type    = "joint" if parent_joint else "transform",
        translate    = data["aim_parent_translate"][i],
        rotate       = data["aim_parent_rotate"][i],
        rotate_order = int(data["aim_parent_order"][i]),
        scale        = data["aim_parent_scale"][i],
        joint_orient = data["aim_parent_orient"][i] if parent_joint else None,
    )
    node = TransformData(
        "node",
        node_type                = "joint" if node_joint else "transform",
        translate                = data["aim_node_translate"][i],
        rotate_order             = int(data["aim_node_order"][i]),
        scale                    = data["aim_node_scale"][i],
        joint_orient             = data["aim_node_orient"][i] if node_joint else None,
        segment_scale_compensate = bool(data["aim_node_ssc"][i]),
    )
    rig = HierarchyData([parent, node, TransformData("up", translate=data["aim_world_up"][i])])
    rig["node"].set_parent("parent", world_space=False)

    up = rig["up"] if data["aim_up_object"][i] else data["aim_world_up"][i]
    rig["node"].aim_at(data["aim_target"][i], aim_axis=data["aim_vector"][i], up_axis=data["aim_up_vector"][i], up=up)
    return rig


def orient_case(data, c) -> tuple:
    """case ``c`` of the orient joint record, built from its channels: the
    rig, the names of its joints and the slice of the record they hold"""
    lo, hi  = data["orient_start"][c], data["orient_start"][c + 1]
    parents = data["orient_parent"][lo:hi]
    names   = [f"joint{j}" for j in range(hi - lo)]
    nodes   = [
        TransformData(
            names[j],
            node_type                = "joint",
            translate                = data["orient_translate"][lo + j],
            joint_orient             = data["orient_orient"][lo + j],
            scale                    = data["orient_scale"][lo + j],
            segment_scale_compensate = bool(data["orient_ssc"][lo + j]),
        )
        for j in range(hi - lo)
    ]
    rig = HierarchyData(nodes)
    for j, parent in enumerate(parents):
        if parent > -1:
            rig[names[j]].set_parent(names[parent], world_space=False)
    return rig, names, slice(lo, hi)


def orient_like_maya(data, c, rig, names) -> None:
    """orient_chain with the arguments Maya's -orientJoint and
    -secondaryAxisOrient name, on the joints the command was given: a joint
    is aimed at its first child, listed or not, as end_method="child" does"""
    lo, hi   = data["orient_start"][c], data["orient_start"][c + 1]
    selected = [names[j] for j in range(hi - lo) if data["orient_selected"][lo + j]]
    order    = str(data["orient_order"][c])
    rig[selected].orient_chain(
        aim_axis   = order[0],
        up_axis    = order[1],
        up_method  = "vector",
        up_vector  = SECONDARY[str(data["orient_secondary"][c])],
        end_method = "child",
    )


class TestAimConstraint(unittest.TestCase):
    """aim_at against Maya's aimConstraint: the node's world matrix"""

    @classmethod
    def setUpClass(cls):
        cls.data = load_fixture()

    def check(self, cases):
        for i in cases:
            with self.subTest(case=i):
                rig = aim_case(self.data, i)
                np.testing.assert_allclose(rig["node"].world_matrix, self.data["aim_maya_world"][i], rtol=0, atol=TOLERANCE)

    def test_an_up_vector_or_an_up_object(self):
        # signed axes and random vectors, a world up vector or an up object,
        # transforms and joints under transforms and joints, every rotate
        # order, joint orients and segment scale compensate
        self.check(range(0, 144))

    def test_an_up_along_the_aim_turns_from_the_parent_axes(self):
        self.check(range(144, 160))

    def test_a_target_straight_behind_takes_maya_half_turn(self):
        self.check(range(160, 168))


class TestOrientJoint(unittest.TestCase):
    """orient_chain against Maya's joint -orientJoint -secondaryAxisOrient"""

    @classmethod
    def setUpClass(cls):
        cls.data = load_fixture()

    def cases(self, kind):
        return [c for c, k in enumerate(self.data["orient_kind"]) if k == kind]

    def check(self, kind):
        data = self.data
        for c in self.cases(kind):
            with self.subTest(case=c, order=str(data["orient_order"][c]), secondary=str(data["orient_secondary"][c])):
                rig, names, rows = orient_case(data, c)
                np.testing.assert_allclose(rig.world_matrix, data["orient_world_before"][rows], rtol=0, atol=TOLERANCE)

                orient_like_maya(data, c, rig, names)
                np.testing.assert_allclose(rig.world_matrix, data["orient_world_after"][rows],     rtol=0, atol=TOLERANCE)
                np.testing.assert_allclose(rig.translate,    data["orient_translate_after"][rows], rtol=0, atol=TOLERANCE)
                np.testing.assert_allclose(rig.rotate,       data["orient_rotate_after"][rows],    rtol=0, atol=TOLERANCE)

                # the joint orients as rotations: an euler of the same turn
                # could read otherwise
                ours = euler_to_matrix(np.radians(rig.joint_orient), 0)
                maya = euler_to_matrix(np.radians(data["orient_orient_after"][rows]), 0)
                np.testing.assert_allclose(ours, maya, rtol=0, atol=TOLERANCE)

    def test_each_order_and_secondary_orientation(self):
        # 36 chains, each with a twist under its second joint and a hand
        # under its last that the command was not given: they keep their
        # world, their translate and joint orient rewritten, their rotate kept
        self.assertEqual(len(self.cases("matrix")), 36)
        self.check("matrix")

    def test_a_joint_with_no_child_keeps_its_world(self):
        self.check("childless")

    def test_a_bone_along_the_secondary_axis_turns_from_the_parent_axes(self):
        self.check("parallel")

    def test_a_bone_straight_behind_takes_maya_half_turn(self):
        self.check("behind")

    def test_joints_left_out_keep_their_world(self):
        data = self.data
        for c in self.cases("matrix"):
            rig, names, rows = orient_case(data, c)
            orient_like_maya(data, c, rig, names)
            left_out = [j for j in range(len(names)) if not data["orient_selected"][rows][j]]
            for j in left_out:
                with self.subTest(case=c, joint=names[j]):
                    np.testing.assert_allclose(
                        rig[names[j]].world_matrix, data["orient_world_before"][rows][j], rtol=0, atol=TOLERANCE
                    )
                    np.testing.assert_array_equal(rig[names[j]].rotate, np.zeros(3))


if __name__ == "__main__":
    unittest.main()
