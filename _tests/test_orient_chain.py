"""TransformList.orient_chain: joints and transforms oriented down their chain.

What Maya's joint -orientJoint does is held to its recording in
test_maya_aim; this covers the rest: the aim, up and end methods, what
children left out of the list keep, and the refusals.
"""
import unittest

import numpy as np
from cgmath.hierarchy import ClipData, HierarchyData, TransformData, TransformList

TOLERANCE = 1e-12


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def axes(world) -> np.ndarray:
    """a world matrix's axes, its rows at length 1 by Gram-Schmidt"""
    rows = np.asarray(world, dtype=float)[:3, :3]
    x    = unit(rows[0])
    y    = unit(rows[1] - (rows[1] @ x) * x)
    return np.array([x, y, np.cross(x, y)])


def position(rig, name) -> np.ndarray:
    return rig[name].world_matrix[3, :3]


def bone(rig, a, b) -> np.ndarray:
    return unit(position(rig, b) - position(rig, a))


def arm() -> HierarchyData:
    """an arm of three joints, each with a joint orient, the elbow posed; a
    twist under the shoulder (its first child) and under the elbow, a hand
    with two fingers under the wrist, and a group under the shoulder"""
    places = {
        "arm0":   (0.0, 10.0, 0.0),
        "twist0": (2.5, 9.6, -0.4),
        "arm1":   (5.0, 9.0, -1.0),
        "twist1": (7.5, 9.2, -0.2),
        "arm2":   (10.0, 9.5, 0.5),
        "hand":   (12.0, 9.0, 1.0),
        "index":  (13.5, 9.0, 2.0),
        "middle": (13.8, 8.6, 1.2),
        "group":  (1.0, 11.0, 1.0),
    }
    parents = {
        "twist0": "arm0",
        "arm1":   "arm0",
        "twist1": "arm1",
        "arm2":   "arm1",
        "hand":   "arm2",
        "index":  "hand",
        "middle": "hand",
        "group":  "arm0",
    }
    nodes = [
        TransformData(
            name,
            node_type    = "transform" if name == "group" else "joint",
            translate    = place,
            joint_orient = None if name == "group" else (5.0, -7.0, 11.0),
        )
        for name, place in places.items()
    ]
    rig = HierarchyData(nodes)
    for child, parent in parents.items():
        rig[child].set_parent(parent, world_space=True)
    rig["arm1"].rotate  = (10.0, 20.0, -15.0)
    rig["group"].rotate = (30.0, 0.0, 45.0)
    return rig


def chain(points, node_type="joint") -> HierarchyData:
    """nodes of ``node_type`` at ``points``, each under the one before"""
    names = [f"j{i}" for i in range(len(points))]
    rig   = HierarchyData([TransformData(name, node_type=node_type, translate=p) for name, p in zip(names, points)])
    for parent, child in zip(names, names[1:]):
        rig[child].set_parent(parent, world_space=True)
    return rig


ARM = ["arm0", "arm1", "arm2"]


class TestOrient(unittest.TestCase):
    def test_positions_never_move(self):
        ups = (
            {"up_method": "plane"},
            {"up_method": "fit"},
            {"up_method": "vector", "up_vector": (0.0, 1.0, 0.0), "up_axis": "y"},
            {"up_method": "pole", "up_vector": "pole"},
        )
        for up in ups:
            for end in ("parent", "child", "world", "keep"):
                for aim in ("first", "mean"):
                    rig = arm()
                    rig.append(TransformData("pole", translate=(5.0, 4.0, -9.0)))
                    before = {node.name: position(rig, node.name) for node in rig}
                    rig[ARM + ["hand", "index", "middle"]].orient_chain(
                        **{"up_axis": "z", **up}, aim_method=aim, end_method=end
                    )
                    for name, place in before.items():
                        with self.subTest(up=up["up_method"], end=end, aim=aim, node=name):
                            np.testing.assert_allclose(position(rig, name), place, atol=1e-12)

    def test_each_joint_aims_down_its_chain(self):
        rig = arm()
        rig[ARM].orient_chain(end_method="child")
        for a, b in (("arm0", "arm1"), ("arm1", "arm2"), ("arm2", "hand")):
            self.assertAlmostEqual(float(axes(rig[a].world_matrix)[0] @ bone(rig, a, b)), 1.0, places=12)

    def test_any_axis_aims(self):
        rig = arm()
        rig[ARM].orient_chain(aim_axis="-y", up_axis=(1.0, 0.0, 1.0))
        self.assertAlmostEqual(float(-axes(rig["arm0"].world_matrix)[1] @ bone(rig, "arm0", "arm1")), 1.0, places=12)

    def test_a_joint_holds_it_in_joint_orient(self):
        rig = arm()
        self.assertIsNone(rig[ARM].orient_chain())
        for name in ARM:
            np.testing.assert_array_equal(rig[name].rotate, np.zeros(3))
            np.testing.assert_array_equal(rig[name].rotate_axis, np.zeros(3))

    def test_another_node_holds_it_in_rotate(self):
        rig                   = chain([(0, 0, 0), (3, 1, 0), (6, 0, 1)], node_type="transform")
        rig["j0"].rotate_axis = (10.0, 0.0, 0.0)
        rig[["j0", "j1", "j2"]].orient_chain()
        self.assertAlmostEqual(float(axes(rig["j0"].world_matrix)[0] @ bone(rig, "j0", "j1")), 1.0, places=12)
        np.testing.assert_allclose(rig["j0"].rotate_axis, (10.0, 0.0, 0.0))

    def test_children_left_out_keep_their_world(self):
        rig    = arm()
        kept   = ("twist0", "twist1", "hand", "index", "middle", "group")
        before = {name: rig[name].world_matrix for name in kept}
        rotate = {name: rig[name].rotate.copy() for name in kept}
        rig[ARM].orient_chain()
        for name in kept:
            with self.subTest(node=name):
                np.testing.assert_allclose(rig[name].world_matrix, before[name], atol=1e-12)
                if rig[name].node_type == "joint":
                    # as Maya's orient joint: the joint orient takes the turn
                    np.testing.assert_array_equal(rig[name].rotate, rotate[name])

    def test_without_world_space_children_keep_their_channels(self):
        rig      = arm()
        kept     = ("twist0", "twist1", "hand", "group")
        channels = {name: (rig[name].translate.copy(), rig[name].rotate.copy(), rig[name].joint_orient.copy()) for name in kept}
        listed   = {name: position(rig, name) for name in ARM}
        rig[ARM].orient_chain(world_space=False)
        for name in kept:
            with self.subTest(node=name):
                for now, then in zip((rig[name].translate, rig[name].rotate, rig[name].joint_orient), channels[name]):
                    np.testing.assert_array_equal(now, then)
                np.testing.assert_allclose(rig[name].world_matrix, rig[name].matrix @ rig[name].get_parent_matrix(), atol=1e-12)
        for name in ARM:
            np.testing.assert_allclose(position(rig, name), listed[name], atol=1e-12)

    def test_plane_lays_the_up_axis_on_the_bend(self):
        rig  = arm()
        bend = unit(np.cross(bone(rig, "arm1", "arm2"), bone(rig, "arm0", "arm1")))
        rig[ARM].orient_chain(up_axis="z", up_method="plane")
        for name in ("arm0", "arm1"):
            self.assertAlmostEqual(float(axes(rig[name].world_matrix)[2] @ bend), 1.0, places=12)

    def test_plane_undoes_flips_down_the_chain(self):
        # a zig-zag in one plane bends left, right, left: the up axes agree
        rig = chain([(0, 0, 0), (2, 1, 0), (4, 0, 0), (6, 1, 0), (8, 0, 0)])
        rig[[f"j{i}" for i in range(5)]].orient_chain(up_axis="z", up_method="plane")
        z = [axes(rig[f"j{i}"].world_matrix)[2] for i in range(4)]
        for a, b in zip(z, z[1:]):
            self.assertAlmostEqual(float(a @ b), 1.0, places=12)

    def test_plane_on_a_straight_run_takes_the_bend_next_to_it(self):
        rig  = chain([(0, 0, 0), (2, 0, 0), (4, 0, 0), (6, 2, 1)])
        bend = unit(np.cross(bone(rig, "j2", "j3"), bone(rig, "j1", "j2")))
        rig[["j0", "j1", "j2", "j3"]].orient_chain(up_axis="z", up_method="plane")
        for name in ("j0", "j1", "j2"):
            self.assertAlmostEqual(float(axes(rig[name].world_matrix)[2] @ bend), 1.0, places=12)

    def test_a_straight_chain_turns_from_the_parent_axes(self):
        # no bend anywhere: the shortest turn from the world's axes for the
        # root, from the root's new axes below it, as Maya turns
        rig = chain([(0, 0, 0), (0, 3, 0), (0, 6, 0)])
        rig[["j0", "j1", "j2"]].orient_chain(up_axis="z", up_method="plane")
        np.testing.assert_allclose(axes(rig["j0"].world_matrix), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=TOLERANCE)
        np.testing.assert_allclose(axes(rig["j1"].world_matrix), axes(rig["j0"].world_matrix), atol=TOLERANCE)

    def test_fit_lays_every_up_axis_on_one_plane(self):
        # four joints in one plane, a straight run among them: one normal
        rig   = chain([(0, 0, 0), (2, 1, 0), (4, 2, 0), (6, 1.5, 0), (7, 0, 0)])
        names = [f"j{i}" for i in range(5)]
        rig[names].orient_chain(up_axis="z", up_method="fit")
        normal = axes(rig["j0"].world_matrix)[2]
        self.assertAlmostEqual(abs(float(normal @ (0.0, 0.0, 1.0))), 1.0, places=12)
        for name in names[1:4]:
            self.assertAlmostEqual(float(axes(rig[name].world_matrix)[2] @ normal), 1.0, places=12)

        # signed as the plane rule signs the bends
        plane = chain([(0, 0, 0), (2, 1, 0), (4, 2, 0), (6, 1.5, 0), (7, 0, 0)])
        plane[names].orient_chain(up_axis="z", up_method="plane")
        self.assertGreater(float(axes(plane["j3"].world_matrix)[2] @ normal), 0.0)

    def test_fit_is_the_default(self):
        # five joints off one plane, where the two rules part
        points = [(0, 0, 0), (2, 1, 0), (4, 1.5, 0.5), (6, 1, 1.5), (7, 0, 3)]
        names  = [f"j{i}" for i in range(5)]
        worlds = {}
        for up in ({}, {"up_method": "fit"}, {"up_method": "plane"}):
            rig = chain(points)
            rig[names].orient_chain(**up)
            worlds[up.get("up_method")] = np.array([rig[name].world_matrix for name in names])
        np.testing.assert_array_equal(worlds[None], worlds["fit"])
        self.assertGreater(float(np.abs(worlds[None] - worlds["plane"]).max()), 1e-3)

    def test_a_bend_under_a_tenth_of_a_degree_is_straight(self):
        # under a parent rolled 30 degrees: a 0.05 degree bend is straight,
        # j0 turning the shortest way from the parent's axes, here none; a
        # 0.2 degree bend lays the up axis on its normal, either rule
        for up_method in ("fit", "plane"):
            for bend, straight in ((0.05, True), (0.2, False)):
                with self.subTest(up_method=up_method, bend=bend):
                    turn = np.radians(bend)
                    rig  = chain([(0, 0, 0), (10, 0, 0), (10 + 10 * np.cos(turn), 10 * np.sin(turn), 0)])
                    rig.append(TransformData("p", node_type="joint", translate=(-5.0, 0.0, 0.0), rotate=(30.0, 0.0, 0.0)))
                    rig["j0"].set_parent("p", world_space=True)
                    rig[["j0", "j1", "j2"]].orient_chain(up_axis="z", up_method=up_method)
                    if straight:
                        np.testing.assert_allclose(axes(rig["j0"].world_matrix), axes(rig["p"].world_matrix), atol=TOLERANCE)
                    else:
                        self.assertAlmostEqual(abs(float(axes(rig["j0"].world_matrix)[2] @ (0.0, 0.0, 1.0))), 1.0, places=12)

    def test_pole_lays_the_up_axis_on_its_plane(self):
        rig  = arm()
        mid  = (position(rig, "arm0") + position(rig, "arm2")) / 2.0
        pole = mid + 4.0 * (position(rig, "arm1") - mid)  # in the arm's own plane
        rig.append(TransformData("pole", translate=pole))
        rig[ARM].orient_chain(up_axis="z", up_method="pole", up_vector="pole")
        normal = unit(np.cross(position(rig, "arm2") - position(rig, "arm0"), pole - position(rig, "arm0")))
        for name in ("arm0", "arm1"):
            self.assertAlmostEqual(float(axes(rig[name].world_matrix)[2] @ normal), 1.0, places=12)

    def test_a_vector_leans_the_up_axis_toward_it(self):
        rig  = arm()
        lean = np.array([0.2, 1.0, -0.3])
        rig[ARM].orient_chain(up_axis="y", up_method="vector", up_vector=lean)
        for a, b in (("arm0", "arm1"), ("arm1", "arm2")):
            A = bone(rig, a, b)
            self.assertAlmostEqual(float(axes(rig[a].world_matrix)[1] @ unit(lean - (lean @ A) * A)), 1.0, places=12)

    def test_end_modes(self):
        rig = arm()
        rig[ARM].orient_chain(end_method="parent")
        np.testing.assert_allclose(axes(rig["arm2"].world_matrix), axes(rig["arm1"].world_matrix), atol=TOLERANCE)

        rig = arm()
        rig[ARM].orient_chain(end_method="world")
        np.testing.assert_allclose(axes(rig["arm2"].world_matrix), np.eye(3), atol=TOLERANCE)

        rig    = arm()
        before = axes(rig["arm2"].world_matrix)
        rig[ARM].orient_chain(end_method="keep")
        np.testing.assert_allclose(axes(rig["arm2"].world_matrix), before, atol=1e-12)

        # with no child, "child" keeps the world, as Maya keeps it
        rig    = chain([(0, 0, 0), (3, 1, 0)])
        before = rig["j1"].world_matrix
        rig[["j0", "j1"]].orient_chain(end_method="child")
        np.testing.assert_allclose(rig["j1"].world_matrix, before, atol=1e-12)

    def test_each_joint_aims_at_its_nearest_listed_descendant(self):
        # twist0 comes first under arm0 but is left out: arm0 aims at arm1
        rig = arm()
        self.assertEqual(rig["arm0"].get_children().name[0], "twist0")
        rig[ARM].orient_chain()
        self.assertAlmostEqual(float(axes(rig["arm0"].world_matrix)[0] @ bone(rig, "arm0", "arm1")), 1.0, places=12)

        # two listed children: the first in hierarchy order
        rig   = arm()
        first = rig["hand"].get_children().name[0]
        rig[["hand", "index", "middle"]].orient_chain()
        self.assertAlmostEqual(float(axes(rig["hand"].world_matrix)[0] @ bone(rig, "hand", first)), 1.0, places=12)

        # a child sitting on the joint is passed over
        rig = chain([(0, 0, 0), (0, 0, 0), (4, 3, 0)])
        rig[["j0", "j1", "j2"]].orient_chain()
        self.assertAlmostEqual(float(axes(rig["j0"].world_matrix)[0] @ bone(rig, "j0", "j2")), 1.0, places=12)

    def test_a_whole_rig(self):
        rig    = arm()
        joints = TransformList([node for node in rig if node.node_type == "joint"])
        joints.orient_chain()
        self.assertAlmostEqual(float(axes(rig["arm1"].world_matrix)[0] @ bone(rig, "arm1", "twist1")), 1.0, places=12)
        self.assertAlmostEqual(float(axes(rig["hand"].world_matrix)[0] @ bone(rig, "hand", "index")), 1.0, places=12)

    def test_mean_aims_between_the_branches(self):
        rig  = arm()
        mean = (position(rig, "index") + position(rig, "middle")) / 2.0
        rig[["hand", "index", "middle"]].orient_chain(aim_method="mean")
        self.assertAlmostEqual(float(axes(rig["hand"].world_matrix)[0] @ unit(mean - position(rig, "hand"))), 1.0, places=12)

    def test_mean_with_one_branch_is_first(self):
        # no listed node of the arm holds two branches: the same orientation
        first, mean = arm(), arm()
        first[ARM].orient_chain(end_method="child")
        mean[ARM].orient_chain(aim_method="mean", end_method="child")
        for name in ARM:
            np.testing.assert_allclose(mean[name].world_matrix, first[name].world_matrix, atol=1e-12)

    def test_a_mean_on_the_node_falls_back_to_first(self):
        # a pelvis: its spine and legs average out on it, so it aims at its
        # first child
        places = {"hips": (0.0, 0.0, 0.0), "spine": (0.0, 10.0, 0.0), "leg_l": (5.0, -5.0, 0.0), "leg_r": (-5.0, -5.0, 0.0)}
        rig    = HierarchyData([TransformData(name, node_type="joint", translate=p) for name, p in places.items()])
        for child in ("spine", "leg_l", "leg_r"):
            rig[child].set_parent("hips", world_space=True)
        self.assertEqual(rig["hips"].get_children().name[0], "spine")
        rig.orient_chain(aim_method="mean")
        self.assertAlmostEqual(float(axes(rig["hips"].world_matrix)[0] @ bone(rig, "hips", "spine")), 1.0, places=12)

    def test_mean_ends_the_chain_at_the_branch(self):
        # the arm's fit plane stops at the hand, the fingers listed or not:
        # it holds the arm and the hand's aim between them, never the index
        # joint past its root, off the arm's plane
        listed, alone = arm(), arm()
        for rig in (listed, alone):
            rig.append(TransformData("index1", node_type="joint", translate=(15.0, 7.0, 4.0)))
            rig["index1"].set_parent("index", world_space=True)
        listed[ARM + ["hand", "index", "index1", "middle"]].orient_chain(up_axis="z", aim_method="mean", up_method="fit")
        alone[ARM + ["hand"]].orient_chain(up_axis="z", aim_method="mean", up_method="fit", end_method="child")
        for name in ARM + ["hand"]:
            with self.subTest(node=name):
                np.testing.assert_allclose(listed[name].world_matrix, alone[name].world_matrix, atol=1e-12)

    def test_a_child_end_aims_at_the_mean_of_its_children(self):
        rig  = arm()
        mean = (position(rig, "index") + position(rig, "middle")) / 2.0
        rig[["arm2", "hand"]].orient_chain(aim_method="mean", end_method="child")
        self.assertAlmostEqual(float(axes(rig["hand"].world_matrix)[0] @ unit(mean - position(rig, "hand"))), 1.0, places=12)

    def test_a_mean_with_nothing_listed_above_turns_from_the_parent_axes(self):
        # no bone comes in, so no bend: the shortest turn from the world's
        # axes, its parent's, that lays x along the mean
        places = {"palm": (0.0, 0.0, 0.0), "f0": (-1.0, 5.0, 0.0), "f1": (1.0, 5.0, 0.0)}
        rig    = HierarchyData([TransformData(name, node_type="joint", translate=p) for name, p in places.items()])
        for finger in ("f0", "f1"):
            rig[finger].set_parent("palm", world_space=True)
        rig.orient_chain(aim_method="mean", up_axis="z")
        np.testing.assert_allclose(axes(rig["palm"].world_matrix), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=TOLERANCE)

    def test_refused_before_anything_moves(self):
        rig    = arm()
        before = rig.world_matrix
        for kwargs in (
            {"aim_method": "median"},
            {"up_method": "object"},
            {"end_method": "tip"},
            # up_vector: read by "vector" and "pole" only, never guessed from
            {"up_vector": (0.0, 1.0, 0.0)},
            {"up_method": "fit", "up_vector": "arm1"},
            {"up_method": "vector"},
            {"up_method": "pole"},
            {"up_method": "vector", "up_vector": "arm1"},
            {"up_method": "vector", "up_vector": rig["arm1"]},
            {"up_method": "vector", "up_vector": (0.0, 0.0, 0.0)},
            {"up_method": "pole", "up_vector": (0.0, 1.0, 0.0)},
            {"up_method": "pole", "up_vector": "no such node"},
            {"aim_axis": "z", "up_axis": "-z"},
        ):
            with self.subTest(**{key: str(value) for key, value in kwargs.items()}), self.assertRaises(ValueError):
                rig[ARM].orient_chain(**kwargs)
        np.testing.assert_array_equal(rig.world_matrix, before)

        # the messages name the fix
        with self.assertRaisesRegex(ValueError, "^up_vector is read by up_method 'vector' or 'pole', and up_method is 'fit'$"):
            rig[ARM].orient_chain(up_vector=(0.0, 1.0, 0.0))
        with self.assertRaisesRegex(ValueError, "^up_vector 'arm1' is a node, which makes a pole: pass up_method='pole'$"):
            rig[ARM].orient_chain(up_method="vector", up_vector=rig["arm1"])
        with self.assertRaisesRegex(ValueError, r"^up_method 'pole' needs up_vector: a node, its name or uuid$"):
            rig[ARM].orient_chain(up_method="pole")

        shears            = r" holds an uneven scale \[1\.0, 2\.0, 1\.0\]: turning it would shear its children$"
        rig["arm1"].scale = (1.0, 2.0, 1.0)
        before            = rig.world_matrix
        with self.assertRaisesRegex(ValueError, "^'arm1'" + shears):
            rig[ARM].orient_chain()
        np.testing.assert_array_equal(rig.world_matrix, before)

        # a transform alike, though a transform child could take the shear
        rig             = chain([(0, 0, 0), (3, 1, 0), (6, 0, 1)], node_type="transform")
        rig["j1"].scale = (1.0, 2.0, 1.0)
        before          = rig.world_matrix
        with self.assertRaisesRegex(ValueError, "^'j1'" + shears):
            rig[["j0", "j1", "j2"]].orient_chain()
        np.testing.assert_array_equal(rig.world_matrix, before)

        # an uneven scale below the list is fine: nothing turns it
        rig                = arm()
        rig["index"].scale = (1.0, 3.0, 1.0)
        rig[ARM].orient_chain()

    def test_the_nodes_of_a_clip_are_refused(self):
        clip = ClipData(arm(), frames=3)
        for nodes in (TransformList([clip.list[0], clip.list[1]]), clip.frames[1][ARM]):
            with self.assertRaisesRegex(TypeError, "rest pose"):
                nodes.orient_chain()


if __name__ == "__main__":
    unittest.main()
