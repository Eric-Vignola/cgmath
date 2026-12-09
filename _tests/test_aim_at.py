"""aim_at on a node, on a list of nodes and on a clip.

What Maya's aimConstraint does is held to its recording in test_maya_aim;
this covers the rest: the forms the axes, targets and ups take, what the
turn keeps, the fallbacks, the order a list turns in, and a clip turned
frame by frame.
"""
import unittest
import warnings

import numpy as np
from cgmath.hierarchy import ClipData, HierarchyData, TransformData, TransformList
from cgmath.transforms import X, Y, Z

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


def framed(aim, up, toward, lean) -> np.ndarray:
    """the axes Gram-Schmidt gives a node whose ``aim`` points along
    ``toward`` and whose ``up`` leans toward ``lean``"""
    a = unit(aim)
    u = unit(np.asarray(up, dtype=float) - (np.dot(up, a)) * a)
    A = unit(toward)
    U = unit(np.asarray(lean, dtype=float) - (np.dot(lean, A)) * A)
    return np.array([a, u, np.cross(a, u)]).T @ np.array([A, U, np.cross(A, U)])


def shortest(start, aim, toward) -> np.ndarray:
    """``start`` axes turned the shortest way that takes ``aim`` onto ``toward``"""
    now = unit(np.asarray(aim, dtype=float) @ start)
    A   = unit(toward)
    k   = np.cross(now, A)
    s   = np.linalg.norm(k)
    c   = float(now @ A)
    k   = k / s
    K   = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return start @ (np.eye(3) + s * K + (1.0 - c) * K @ K).T


def placed(**kwargs) -> HierarchyData:
    """a parent turned, moved and evenly scaled, a joint under it, and a
    goal and an up node at the world"""
    rig = HierarchyData([
        TransformData("parent", translate=(1.0, 2.0, -3.0), rotate=(30.0, -50.0, 70.0), rotate_order=4, scale=(1.5, 1.5, 1.5)),
        TransformData(
            "node",
            node_type    = "joint",
            translate    = (2.0, -1.0, 0.5),
            rotate       = (11.0, 22.0, 33.0),
            rotate_order = 2,
            rotate_axis  = kwargs.get("rotate_axis", (0.0, 0.0, 0.0)),
            joint_orient = (25.0, -15.0, 40.0),
            scale        = (0.5, 2.0, 1.25),
        ),
        TransformData("child", translate=(3.0, 0.0, 0.0)),
        TransformData("goal", translate=(-6.0, 9.0, 4.0)),
        TransformData("lean", translate=(2.0, -8.0, 7.0)),
    ])
    rig["node"].set_parent("parent", world_space=False)
    rig["child"].set_parent("node", world_space=False)
    return rig


class TestNode(unittest.TestCase):
    """TransformData.aim_at"""

    def test_aim_and_up_by_gram_schmidt(self):
        rig  = placed()
        node = rig["node"]
        node.aim_at((-6.0, 9.0, 4.0), aim_axis="-z", up_axis="y", up=(0.3, 1.0, 0.2))
        here = node.world_matrix[3, :3]
        want = framed((0, 0, -1), (0, 1, 0), np.subtract((-6.0, 9.0, 4.0), here), (0.3, 1.0, 0.2))
        np.testing.assert_allclose(axes(node.world_matrix), want, atol=TOLERANCE)

    def test_axis_forms_agree(self):
        turned = []
        for aim, up in ((X, Y), ("x", "y"), ("+x", "+Y"), ((1, 0, 0), (0, 1, 0)), ((3.0, 0, 0), (0, 0.5, 0))):
            rig = placed()
            rig["node"].aim_at("goal", aim_axis=aim, up_axis=up)
            turned.append(rig["node"].world_matrix)
        for world in turned[1:]:
            np.testing.assert_allclose(world, turned[0], atol=TOLERANCE)

        signed, vector = placed(), placed()
        signed["node"].aim_at("goal", aim_axis="-z", up_axis="-x")
        vector["node"].aim_at("goal", aim_axis=(0, 0, -1), up_axis=(-1, 0, 0))
        np.testing.assert_allclose(signed["node"].world_matrix, vector["node"].world_matrix, atol=TOLERANCE)

    def test_any_vector_for_an_axis(self):
        rig  = placed()
        node = rig["node"]
        node.aim_at("goal", aim_axis=(1.0, 1.0, 0.0), up_axis=(0.0, 0.0, 1.0))
        here = node.world_matrix[3, :3]
        aim  = unit((1.0, 1.0, 0.0)) @ axes(node.world_matrix)
        self.assertAlmostEqual(float(aim @ unit(rig["goal"].world_matrix[3, :3] - here)), 1.0, places=12)

    def test_target_forms_agree(self):
        turned = []
        for how in ("point", "node", "name", "uuid"):
            rig = placed()
            target = {
                "point": (-6.0, 9.0, 4.0),
                "node":  rig["goal"],
                "name":  "goal",
                "uuid":  rig["goal"].uuid,
            }[how]
            self.assertIs(rig["node"].aim_at(target), rig["node"])
            turned.append(rig["node"].world_matrix)
        for world in turned[1:]:
            np.testing.assert_allclose(world, turned[0], atol=TOLERANCE)

    def test_up_node_leans_toward_it(self):
        rig  = placed()
        node = rig["node"]
        node.aim_at("goal", up="lean")
        here = node.world_matrix[3, :3]
        want = framed((1, 0, 0), (0, 1, 0), rig["goal"].world_matrix[3, :3] - here, rig["lean"].world_matrix[3, :3] - here)
        np.testing.assert_allclose(axes(node.world_matrix), want, atol=TOLERANCE)

    def test_writes_rotate_alone(self):
        rig    = placed()
        node   = rig["node"]
        before = {key: np.array(getattr(node, key)) for key in ("translate", "scale", "shear", "rotate_axis", "joint_orient")}
        rotate = node.rotate.copy()
        node.aim_at("goal")
        for key, value in before.items():
            np.testing.assert_array_equal(getattr(node, key), value, err_msg=key)
        self.assertFalse(np.allclose(node.rotate, rotate))

    def test_children_turn_with_it(self):
        rig   = placed()
        local = rig["child"].matrix
        rig["node"].aim_at("goal")
        np.testing.assert_allclose(rig["child"].world_matrix, local @ rig["node"].world_matrix, atol=TOLERANCE)

    def test_rotate_axis_turns_with_the_aim(self):
        # Maya's aimConstraint reads no rotate axis; aim_at's axes land on
        # the target with one
        rig  = placed(rotate_axis=(15.0, -25.0, 40.0))
        node = rig["node"]
        node.aim_at("goal", aim_axis="y", up_axis="z")
        here = node.world_matrix[3, :3]
        self.assertAlmostEqual(float(axes(node.world_matrix)[1] @ unit(rig["goal"].world_matrix[3, :3] - here)), 1.0, places=12)
        np.testing.assert_allclose(node.rotate_axis, (15.0, -25.0, 40.0))

    def test_target_on_the_node_changes_nothing(self):
        rig    = placed()
        node   = rig["node"]
        rotate = node.rotate.copy()
        node.aim_at(node.world_matrix[3, :3])
        np.testing.assert_array_equal(node.rotate, rotate)

    def test_up_along_the_aim_turns_from_the_parent_axes(self):
        rig    = placed()
        node   = rig["node"]
        here   = node.world_matrix[3, :3]
        toward = rig["goal"].world_matrix[3, :3] - here
        node.aim_at("goal", up=toward * 3.0)
        np.testing.assert_allclose(axes(node.world_matrix), shortest(axes(rig["parent"].world_matrix), (1, 0, 0), toward), atol=TOLERANCE)

        # a root turns from the world's axes
        root = TransformData("root", rotate=(10.0, 20.0, 30.0))
        root.aim_at((0.0, 5.0, 0.0))
        np.testing.assert_allclose(axes(root.world_matrix), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=TOLERANCE)

    def test_straight_behind_takes_maya_half_turn(self):
        # an x aim turns half way about y, as Maya's does
        root = TransformData("root", rotate=(10.0, 20.0, 30.0))
        root.aim_at((-5.0, 0.0, 0.0))
        np.testing.assert_allclose(axes(root.world_matrix), np.diag([-1.0, 1.0, -1.0]), atol=TOLERANCE)

    def test_no_up_turns_the_shortest_way_from_where_it_points(self):
        rig    = placed()
        node   = rig["node"]
        before = axes(node.world_matrix)
        here   = node.world_matrix[3, :3]
        toward = rig["goal"].world_matrix[3, :3] - here
        node.aim_at("goal", aim_axis="z", up=None)
        np.testing.assert_allclose(axes(node.world_matrix), shortest(before, (0, 0, 1), toward), atol=TOLERANCE)

    def test_refused(self):
        rig  = placed()
        node = rig["node"]
        for aim, up in (("x", "-x"), ((1, 1, 0), (2, 2, 0))):
            with self.assertRaisesRegex(ValueError, "run along one line"):
                node.aim_at("goal", aim_axis=aim, up_axis=up)
        for bad in (True, 3, -1, "w", (0, 0, 0), (1, 2), (np.nan, 0, 1)):
            with self.subTest(axis=bad), self.assertRaises(ValueError):
                node.aim_at("goal", aim_axis=bad)
        with self.assertRaisesRegex(ValueError, "below 'node'"):
            node.aim_at("child")
        with self.assertRaisesRegex(ValueError, "below 'node'"):
            node.aim_at("goal", up="child")
        with self.assertRaises(ValueError):
            node.aim_at("no such node")
        with self.assertRaises(ValueError):
            node.aim_at((1.0, np.inf, 0.0))
        clip = ClipData(placed(), frames=2)
        with self.assertRaisesRegex(TypeError, "holds every frame"):
            node.aim_at(clip["goal"])

    def test_the_name_is_built_in(self):
        node = TransformData("node")
        with self.assertRaises(ValueError):
            node.add_user_attribute("aim_at", 1.0)

        # a file's user attribute of that name loads hidden, warned of
        saved                            = TransformData("node").to_dict()
        saved["user_defined_attributes"] = {"aim_at": {"attributeType": "double", "value": 2.0}}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = TransformData.from_dict(saved)
        self.assertTrue(any("aim_at" in str(w.message) for w in caught))
        self.assertTrue(callable(loaded.aim_at))
        self.assertIn("aim_at", loaded.user_defined_attributes)


class TestList(unittest.TestCase):
    """TransformList.aim_at, every node of a list"""

    def chain(self) -> HierarchyData:
        rig = HierarchyData([
            TransformData("a", node_type="joint", translate=(0.0, 0.0, 0.0)),
            TransformData("b", node_type="joint", translate=(4.0, 1.0, 0.0)),
            TransformData("c", node_type="joint", translate=(8.0, -1.0, 1.0)),
            TransformData("goal", translate=(3.0, 9.0, 5.0)),
            TransformData("other", translate=(-4.0, 2.0, 8.0)),
        ])
        rig["b"].set_parent("a", world_space=True)
        rig["c"].set_parent("b", world_space=True)
        return rig

    def hits(self, rig, node, target) -> float:
        here = rig[node].world_matrix[3, :3]
        return float(axes(rig[node].world_matrix)[0] @ unit(rig[target].world_matrix[3, :3] - here))

    def test_nested_nodes_aim_from_where_they_end_up(self):
        rig = self.chain()
        rig[["c", "a", "b"]].aim_at("goal")
        for node in ("a", "b", "c"):
            self.assertAlmostEqual(self.hits(rig, node, "goal"), 1.0, places=12)

    def test_returns_the_list(self):
        rig  = self.chain()
        view = rig[["a", "b"]]
        self.assertIs(view.aim_at("goal"), view)
        listed = TransformList([rig["a"]])
        self.assertIs(listed.aim_at("goal"), listed)

    def test_a_target_moved_by_another_aims_after_it(self):
        # a aims at c, which hangs below b; b turns first
        rig = HierarchyData([
            TransformData("a", translate=(-5.0, 0.0, 0.0)),
            TransformData("b", translate=(0.0, 0.0, 0.0)),
            TransformData("c", translate=(3.0, 2.0, 0.0)),
            TransformData("goal", translate=(0.0, 6.0, 6.0)),
        ])
        rig["c"].set_parent("b", world_space=True)
        rig[["a", "b"]].aim_at(["c", "goal"])
        self.assertAlmostEqual(self.hits(rig, "a", "c"), 1.0, places=12)
        self.assertAlmostEqual(self.hits(rig, "b", "goal"), 1.0, places=12)

    def test_targets_and_ups_one_each(self):
        rig   = self.chain()
        goals = np.array([[3.0, 9.0, 5.0], [0.0, -7.0, 2.0], [9.0, 9.0, 9.0]])
        rig[["a", "b", "c"]].aim_at(goals, up=[None, (0.0, 0.0, 1.0), "other"])
        for name, goal in zip(("a", "b", "c"), goals):
            here = rig[name].world_matrix[3, :3]
            self.assertAlmostEqual(float(axes(rig[name].world_matrix)[0] @ unit(goal - here)), 1.0, places=12)

        here = rig["c"].world_matrix[3, :3]
        want = framed((1, 0, 0), (0, 1, 0), goals[2] - here, rig["other"].world_matrix[3, :3] - here)
        np.testing.assert_allclose(axes(rig["c"].world_matrix), want, atol=TOLERANCE)

    def test_the_same_as_one_by_one(self):
        rig, one = self.chain(), self.chain()
        rig[["a", "b"]].aim_at("goal", aim_axis="y", up_axis="-z", up="other")
        for name in ("a", "b"):
            one[name].aim_at("goal", aim_axis="y", up_axis="-z", up="other")
        np.testing.assert_allclose(rig.world_matrix, one.world_matrix, atol=TOLERANCE)

    def test_a_loop_is_refused_before_anything_turns(self):
        rig = HierarchyData([
            TransformData("a", translate=(0.0, 0.0, 0.0)),
            TransformData("a_tip", translate=(2.0, 0.0, 0.0)),
            TransformData("b", translate=(0.0, 5.0, 0.0)),
            TransformData("b_tip", translate=(2.0, 5.0, 0.0)),
        ])
        rig["a_tip"].set_parent("a", world_space=True)
        rig["b_tip"].set_parent("b", world_space=True)
        before = rig.world_matrix
        with self.assertRaisesRegex(ValueError, "close a loop"):
            rig[["a", "b"]].aim_at(["b_tip", "a_tip"])
        np.testing.assert_array_equal(rig.world_matrix, before)

    def test_a_target_below_is_refused(self):
        rig    = self.chain()
        before = rig.world_matrix
        with self.assertRaisesRegex(ValueError, "below 'a'"):
            rig[["b", "a"]].aim_at(["goal", "c"])
        np.testing.assert_array_equal(rig.world_matrix, before)

    def test_wrong_counts_are_refused(self):
        rig = self.chain()
        with self.assertRaises(ValueError):
            rig[["a", "b"]].aim_at(["goal", "goal", "goal"])
        with self.assertRaises(ValueError):
            rig[["a", "b"]].aim_at(np.zeros((3, 3)))

    def test_the_pose_of_a_frame_turns_that_frame(self):
        clip = ClipData(self.chain(), frames=4)
        rest = clip.rotate.copy()
        clip.frames[2][["a", "b"]].aim_at("goal")
        pose = clip.frames[2]
        for name in ("a", "b"):
            here = pose[name].world_matrix[3, :3]
            self.assertAlmostEqual(float(axes(pose[name].world_matrix)[0] @ unit(pose["goal"].world_matrix[3, :3] - here)), 1.0, places=12)
        for frame in (0, 1, 3):
            np.testing.assert_array_equal(clip.rotate[frame], rest[frame])


class TestClip(unittest.TestCase):
    """aim_at on a clip and on one node of a clip, every frame at once"""

    FRAMES = 6

    @staticmethod
    def column(clip, name) -> int:
        """a node's place in the clip, which lists a parent before its children"""
        return [node.name for node in clip.list].index(name)

    def hits(self, clip, name, target) -> np.ndarray:
        """per frame, how square the node's x axis lies on its target: 1 on it"""
        world = clip.world_matrix
        node  = world[:, self.column(clip, name)]
        point = target if not isinstance(target, str) else world[:, self.column(clip, target), 3, :3]
        return np.array([axes(node[f])[0] @ unit(np.broadcast_to(point, (self.FRAMES, 3))[f] - node[f, 3, :3]) for f in range(self.FRAMES)])

    def clip(self) -> ClipData:
        rig = HierarchyData([
            TransformData("root", node_type="joint"),
            TransformData("arm", node_type="joint", translate=(4.0, 1.0, 0.0), joint_orient=(10.0, 20.0, 30.0)),
            TransformData("hand", node_type="joint", translate=(4.0, -1.0, 1.0)),
            TransformData("goal", translate=(3.0, 9.0, 5.0)),
            TransformData("lean", translate=(0.0, 0.0, 9.0)),
        ])
        rig["arm"].set_parent("root", world_space=False)
        rig["hand"].set_parent("arm", world_space=False)
        clip                   = ClipData(rig, frames=self.FRAMES)
        f                      = np.arange(self.FRAMES, dtype=float)[:, None]
        clip["root"].rotate    = np.hstack([f * 12.0, f * -7.0, f * 3.0])
        clip["goal"].translate = np.hstack([3.0 + f, 9.0 - f * 2.0, 5.0 + f * f * 0.3])
        clip["lean"].translate = np.hstack([f * 0.5, 2.0 + f, 9.0 - f])
        return clip

    def test_each_frame_is_the_pose_solve(self):
        clip  = self.clip()
        poses = [clip.frames[f].copy() for f in range(self.FRAMES)]
        clip[["arm", "root", "hand"]].aim_at("goal", aim_axis="y", up_axis="x", up="lean")
        for f, pose in enumerate(poses):
            pose[["arm", "root", "hand"]].aim_at("goal", aim_axis="y", up_axis="x", up="lean")
            with self.subTest(frame=f):
                np.testing.assert_allclose(clip.world_matrix[f], pose.world_matrix, atol=1e-9)

    def test_one_node_and_a_node_target(self):
        clip = self.clip()
        arm  = clip["arm"]
        self.assertIs(arm.aim_at(clip["goal"]), arm)
        np.testing.assert_allclose(self.hits(clip, "arm", "goal"), 1.0, atol=TOLERANCE)

    def test_positions_held_on_every_frame_or_one_a_frame(self):
        clip   = self.clip()
        points = np.stack([np.linspace(-5, 5, self.FRAMES), np.full(self.FRAMES, 7.0), np.zeros(self.FRAMES)], axis=1)
        clip["hand"].aim_at(points)
        np.testing.assert_allclose(self.hits(clip, "hand", points), 1.0, atol=TOLERANCE)

        clip["arm"].aim_at((0.0, 0.0, 12.0))
        np.testing.assert_allclose(self.hits(clip, "arm", np.array([0.0, 0.0, 12.0])), 1.0, atol=TOLERANCE)

    def test_rotate_curves_are_filtered(self):
        clip                   = self.clip()
        f                      = np.arange(self.FRAMES, dtype=float)
        clip["goal"].translate = np.stack([np.cos(f * 1.2) * 8.0, np.sin(f * 1.2) * 8.0, np.full(self.FRAMES, 0.5)], axis=1)
        clip["arm"].aim_at("goal")
        self.assertLess(np.abs(np.diff(clip["arm"].rotate, axis=0)).max(), 180.0)

    def test_a_span_of_frames_turns_those_frames(self):
        clip = self.clip()
        rest = clip.rotate.copy()
        clip.frames[2:4].aim_at(np.array([0.0, 0.0, 20.0]), up=None)
        np.testing.assert_array_equal(clip.rotate[[0, 1, 4, 5]], rest[[0, 1, 4, 5]])
        self.assertFalse(np.allclose(clip.rotate[2:4], rest[2:4]))

    def test_a_target_below_is_refused(self):
        clip   = self.clip()
        before = clip.rotate.copy()
        with self.assertRaisesRegex(ValueError, "below 'root'"):
            clip["root"].aim_at("hand")
        np.testing.assert_array_equal(clip.rotate, before)

    def test_orient_chain_is_refused(self):
        clip = self.clip()
        for part in (clip, clip["arm"]):
            with self.assertRaisesRegex(TypeError, "rest pose"):
                part.orient_chain()


if __name__ == "__main__":
    unittest.main()
