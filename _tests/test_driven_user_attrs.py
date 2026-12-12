"""A clip animates a numeric user attribute whether it is keyable or not.

In Maya a key or a connection drives any attribute; ``keyable`` says only
what the channel box shows and what Set Key picks up. So a clip holds frame
by frame rows for a number, a bool, an enum or a double3 / float3 of three
floats whatever its spec's ``keyable`` says, and the spec keeps the flag it
has. Text, arrays, multis and compounds of other kinds stay static.

An fbx property takes a curve only when it is animatable, so a take that
animates an attribute that is not keyable writes it animatable with its
curve, as Maya's own export of a driven attribute does. cgmath reads its own
file back with ``keyable`` as it was (the spec is kept in the file); a
reader that goes by the flag, as Maya's importer does, reads it keyable. One
no take animates is written as before: not animatable, no curve.
"""

import os
import pickle
import tempfile
import unittest

import numpy as np
from cgmath.formats import FbxFile, load_fbx, save_fbx
from cgmath.formats._fbx_io import load_sdk, new_manager, open_fbx, typed
from cgmath.formats.fbx import FbxExporter
from cgmath.hierarchy import ClipData, ClipList, HierarchyData, TransformData

FBX = load_sdk()

START  = 10
FRAMES = 4
ROWS   = np.array([[70.0], [71.0], [72.5], [73.0]])

# the attributes of root that are not keyable, and the rows each is given:
# (name, kind, value, enum names, rows)
DRIVEN = (
    ("gain", "float", 70.0, None, ROWS),
    ("count", "long", 3, None, np.array([[3.0], [4.0], [5.0], [6.0]])),
    ("on", "bool", True, None, np.array([[1.0], [0.0], [1.0], [1.0]])),
    ("mode", "enum", 1, "a:b:c", np.array([[0.0], [1.0], [2.0], [1.0]])),
)
AIM = np.array([[1.0, -2.0, 0.5], [1.5, -2.0, 0.5], [2.0, -1.0, 0.5], [2.5, 0.0, 0.25]])


def rig() -> HierarchyData:
    """root > tip, two joints; root holds a user attribute of each numeric
    kind that is not keyable, one of them a vector, one held still, a keyable
    one and a text"""
    nodes = HierarchyData(
        [
            TransformData("root", node_type="joint", translate=[0.0, 1.0, 0.0]),
            TransformData("tip", node_type="joint", translate=[0.0, 2.0, 0.0]),
        ]
    )
    nodes["tip"].set_parent(nodes["root"], world_space=False)
    root = nodes["root"]
    for name, kind, value, fields, _ in DRIVEN:
        root.add_user_attribute(name, value, attribute_type=kind, keyable=False, enum_names=fields)
    root.add_user_attribute("still", 5.0, attribute_type="float", keyable=False)
    root.add_user_attribute("heat", 1.0, attribute_type="double", keyable=True)
    root.add_user_attribute("label", "hero", attribute_type="string")
    attrs        = root.user_defined_attributes
    attrs["aim"] = {"attributeType": "double3", "numberOfChildren": 3, "keyable": False, "channel_box": False}
    for suffix, value in zip("012", (1.0, -2.0, 0.5)):
        attrs["aim" + suffix] = {
            "attributeType": "double",
            "value":         value,
            "parent":        "aim",
            "keyable":       False,
            "channel_box":   False,
        }
    return nodes


def take(name: str = "walk") -> ClipData:
    """:func:`rig` over four frames from 10, nothing of it animated yet"""
    return ClipData(rig(), frames=FRAMES, start_frame=START, fps=30.0, take=name)


def driven() -> ClipData:
    """:func:`take` with every attribute of DRIVEN and the vector given rows"""
    clip = take()
    for name, _, _, _, rows in DRIVEN:
        setattr(clip["root"], name, rows)
    clip["root"].aim = AIM
    return clip


def animated(clip: ClipData, node: str = "root") -> list:
    """the user attributes of ``node`` the clip holds rows for"""
    return sorted(clip._user_keys.get(clip[node].uuid, {}))


def keyable(clip: ClipData, name: str, node: str = "root") -> bool:
    return clip.list[[item.name for item in clip.list].index(node)].user_defined_attributes[name]["keyable"]


class TestRows(unittest.TestCase):
    def test_rows_on_an_attribute_that_is_not_keyable(self):
        clip              = take()
        clip["root"].gain = ROWS
        np.testing.assert_array_equal(clip["root"].gain, ROWS)
        self.assertEqual(animated(clip), ["gain"])
        self.assertFalse(keyable(clip, "gain"))
        # each frame's pose reads its row
        self.assertEqual([clip.frames[i]["root"].gain for i in range(FRAMES)], ROWS[:, 0].tolist())
        self.assertEqual(clip.at(START + 2)["root"].gain, 72.5)

    def test_rows_all_equal_hold_none(self):
        clip               = take()
        clip["root"].still = np.full((FRAMES, 1), 6.0)
        self.assertEqual(animated(clip), [])
        self.assertEqual([clip.frames[i]["root"].still for i in range(FRAMES)], [6.0] * FRAMES)
        self.assertFalse(keyable(clip, "still"))

    def test_every_numeric_kind(self):
        clip = driven()
        self.assertEqual(animated(clip), ["aim", "count", "gain", "mode", "on"])
        for name, _, _, _, rows in DRIVEN:
            np.testing.assert_array_equal(getattr(clip["root"], name), rows, err_msg=name)
            self.assertFalse(keyable(clip, name), name)
        np.testing.assert_array_equal(clip["root"].aim, AIM)
        # a frame's pose holds each value as its kind holds it
        pose = clip.frames[1]["root"]
        self.assertEqual((pose.count, type(pose.count)), (4, int))
        self.assertEqual((pose.on, type(pose.on)), (False, bool))
        self.assertEqual((pose.mode, type(pose.mode)), (1, int))
        self.assertEqual(pose.user_defined_attributes["aim0"]["value"], 1.5)

    def test_one_value_covers_every_frame(self):
        clip              = take()
        clip["root"].gain = ROWS
        clip["root"].gain = 80.0
        self.assertEqual(animated(clip), [])
        self.assertEqual([clip.frames[i]["root"].gain for i in range(FRAMES)], [80.0] * FRAMES)

    def test_a_write_through_the_pose_of_one_frame(self):
        clip = take()
        clip.at(START + 2)["root"].gain = 55.0
        np.testing.assert_array_equal(clip["root"].gain, [[70.0], [70.0], [55.0], [70.0]])
        self.assertEqual(animated(clip), ["gain"])
        self.assertFalse(keyable(clip, "gain"))

    def test_the_frame_axis_counts_a_keyable_node_and_one_that_is_not(self):
        clip = take()
        clip["tip"].add_user_attribute("gain", 1.0, attribute_type="float", keyable=True)
        both             = np.stack([ROWS, ROWS / 10.0], axis=1)
        clip.frames.gain = both
        np.testing.assert_array_equal(clip.frames.gain, both)
        self.assertEqual((keyable(clip, "gain"), keyable(clip, "gain", "tip")), (False, True))

    def test_a_text_is_shared_by_every_frame(self):
        clip = take()
        with self.assertRaises(TypeError):
            clip["root"].label = np.array([["a"], ["b"], ["c"], ["d"]])
        with self.assertRaises(AttributeError) as caught:
            clip.at(START)["root"].label = "other"
        self.assertIn("every frame of a clip shares", str(caught.exception))
        clip["root"].label = "other"
        self.assertEqual([clip.frames[i]["root"].label for i in range(FRAMES)], ["other"] * FRAMES)
        self.assertEqual(animated(clip), [])


class TestSaved(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_rows_and_the_flag_come_back(self):
        clip = driven()
        for kind in ("npz", "json", "pkl"):
            with self.subTest(kind=kind):
                path = os.path.join(self.tmp.name, "clip." + kind)
                clip.save(path)
                back = ClipData.load(path)
                self.assertEqual(animated(back), ["aim", "count", "gain", "mode", "on"])
                for name, _, _, _, rows in DRIVEN:
                    np.testing.assert_array_equal(getattr(back["root"], name), rows, err_msg=name)
                    self.assertFalse(keyable(back, name), name)
                np.testing.assert_array_equal(back["root"].aim, AIM)
                self.assertFalse(keyable(back, "still"))
                self.assertTrue(keyable(back, "heat"))


class TestUserChannels(unittest.TestCase):
    """``clip.user_channels``: the user attributes a clip animates, by node"""

    def test_the_animated_ones_by_node(self):
        clip = driven()
        clip["tip"].add_user_attribute("heat", 1.0, attribute_type="double", keyable=True)
        clip["tip"].heat = ROWS / 10.0
        held             = clip.user_channels
        self.assertEqual(list(held), [clip["root"].uuid, clip["tip"].uuid])
        self.assertEqual(sorted(held[clip["root"].uuid]), ["aim", "count", "gain", "mode", "on"])
        self.assertEqual(sorted(held[clip["tip"].uuid]), ["heat"])
        for name, _, _, _, rows in DRIVEN:
            np.testing.assert_array_equal(held[clip["root"].uuid][name], rows, err_msg=name)
        np.testing.assert_array_equal(held[clip["root"].uuid]["aim"], AIM)
        np.testing.assert_array_equal(held[clip["tip"].uuid]["heat"], ROWS / 10.0)
        self.assertEqual(held[clip["root"].uuid]["aim"].shape, (FRAMES, 3))

    def test_one_held_still_is_left_out(self):
        clip = take()
        self.assertEqual(clip.user_channels, {})
        clip["root"].still = np.full((FRAMES, 1), 6.0)
        clip["root"].heat  = 2.0
        self.assertEqual(clip.user_channels, {})
        clip["root"].gain = ROWS
        self.assertEqual({uuid: list(names) for uuid, names in clip.user_channels.items()}, {clip["root"].uuid: ["gain"]})
        # one value over rows makes the channel constant again
        clip["root"].gain = 80.0
        self.assertEqual(clip.user_channels, {})

    def test_it_is_read_only(self):
        clip              = take()
        clip["root"].gain = ROWS
        rows              = clip.user_channels[clip["root"].uuid]["gain"]
        with self.assertRaises(ValueError):
            rows[0, 0] = 1.0
        with self.assertRaises(AttributeError):
            clip.user_channels = {}
        np.testing.assert_array_equal(clip["root"].gain, ROWS)
        # the dict is made at each read: changing it changes no clip
        clip.user_channels.clear()
        self.assertEqual(list(clip.user_channels), [clip["root"].uuid])
        # and a write to the clip shows at the next read
        clip.at(START)["root"].gain = 1.0
        self.assertEqual(float(clip.user_channels[clip["root"].uuid]["gain"][0, 0]), 1.0)

    def test_a_pick_of_nodes_lists_those_nodes(self):
        clip = take()
        clip["tip"].add_user_attribute("heat", 1.0, attribute_type="double", keyable=True)
        clip["root"].gain = ROWS
        clip["tip"].heat  = ROWS / 10.0
        root, tip = clip["root"].uuid, clip["tip"].uuid
        self.assertEqual(list(clip[[1]].user_channels),         [tip])
        self.assertEqual(list(clip[[0]].user_channels),         [root])
        self.assertEqual(list(clip[[1, 0]].user_channels),      [tip, root])
        self.assertEqual(list(clip.match("ti*").user_channels), [tip])

    def test_a_pick_of_frames_cuts_the_rows(self):
        clip              = take()
        clip["root"].gain = ROWS
        part              = clip.frames[1:3]
        rows              = part.user_channels[clip["root"].uuid]["gain"]
        np.testing.assert_array_equal(rows, ROWS[1:3])
        self.assertEqual((part.frame_count, rows.shape), (2, (2, 1)))
        with self.assertRaises(ValueError):
            rows[0, 0] = 1.0
        both = clip[[0]].frames[2:]
        np.testing.assert_array_equal(both.user_channels[clip["root"].uuid]["gain"], ROWS[2:])

    def test_a_copy_and_a_saved_clip_list_the_same(self):
        clip = driven()
        for name, made in (("copy", clip.copy()), ("pickle", pickle.loads(pickle.dumps(clip)))):
            with self.subTest(name=name):
                self.assertEqual(list(made.user_channels), [made["root"].uuid])
                for attr, rows in clip.user_channels[clip["root"].uuid].items():
                    np.testing.assert_array_equal(made.user_channels[made["root"].uuid][attr], rows, err_msg=attr)

    def test_a_user_attribute_of_that_name_is_read_from_its_node(self):
        clip = take()
        clip["root"].add_user_attribute("user_channels", 1.0, attribute_type="float", keyable=False)
        clip["root"].gain = ROWS
        self.assertEqual(list(clip.user_channels[clip["root"].uuid]), ["gain"])
        self.assertEqual(clip.list[0].user_defined_attributes["user_channels"]["value"], 1.0)


def flags(path: str, node: str = "root", stack: int = 0) -> dict:
    """{user property of ``node``: (animatable, keys on the take's layer)}
    as the file at ``path`` holds them; a vector's keys are its X curve's"""
    found = {}
    with open_fbx(path, FBX) as scene:
        held  = scene.FindNodeByName(node)
        take  = typed(scene.GetSrcObject(FBX.FbxCriteria.ObjectType(FBX.FbxAnimStack.ClassId), stack), FBX.FbxAnimStack, FBX)
        layer = typed(take.GetSrcObject(FBX.FbxCriteria.ObjectType(FBX.FbxAnimLayer.ClassId), 0), FBX.FbxAnimLayer, FBX)
        prop  = held.GetFirstProperty()
        while prop.IsValid():
            if prop.GetFlag(FBX.FbxPropertyFlags.EFlags.eUserDefined):
                keys = 0
                if prop.GetCurveNode(layer, False) is not None:
                    curve = prop.GetCurve(layer, False) or prop.GetCurve(layer, "X", False)
                    curve = typed(curve, FBX.FbxAnimCurve, FBX)
                    keys  = curve.KeyGetCount() if curve is not None else 0
                found[str(prop.GetName())] = (bool(prop.GetFlag(FBX.FbxPropertyFlags.EFlags.eAnimatable)), keys)
            prop = held.GetNextProperty(prop)
    return found


def rewritten(source: str, target: str, edit) -> str:
    """the file at ``source`` read by the SDK, ``edit(scene)`` run on it,
    written to ``target`` by the SDK's own writer"""
    manager = new_manager(FBX, None)
    try:
        scene    = FBX.FbxScene.Create(manager, "")
        importer = FBX.FbxImporter.Create(manager, "")
        importer.Initialize(source, -1, manager.GetIOSettings())
        importer.Import(scene)
        importer.Destroy()
        edit(scene)
        exporter = FBX.FbxExporter.Create(manager, "")
        exporter.Initialize(target, -1, manager.GetIOSettings())
        exporter.Export(scene)
        exporter.Destroy()
    finally:
        manager.Destroy()
    return target


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestFbx(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name: str) -> str:
        return os.path.join(self.tmp.name, name)

    def test_the_curve_is_in_the_file_and_the_rows_come_back(self):
        clip = driven()
        path = self.path("driven.fbx")
        clip.save_fbx(path)
        held = flags(path)
        for name in ("gain", "count", "on", "mode", "aim"):
            self.assertEqual(held[name], (True, FRAMES), name)
        back = load_fbx(path).clip[0]
        self.assertEqual(animated(back), ["aim", "count", "gain", "mode", "on"])
        for name, _, _, _, rows in DRIVEN:
            np.testing.assert_array_equal(getattr(back["root"], name), rows, err_msg=name)
            # the spec the file keeps wins over the property's flag
            self.assertFalse(keyable(back, name), name)
        np.testing.assert_array_equal(back["root"].aim, AIM)
        self.assertEqual((back.start_frame, back.frame_count), (START, FRAMES))

    def test_one_no_take_animates_is_written_as_before(self):
        clip              = take()
        clip["root"].gain = ROWS
        path              = self.path("still.fbx")
        clip.save_fbx(path)
        held = flags(path)
        self.assertEqual(held["gain"], (True, FRAMES))
        for name in ("still", "count", "on", "mode", "aim"):
            self.assertEqual(held[name], (False, 0), name)
        # a keyable one is keyed whether it moves or not, as it was
        self.assertEqual(held["heat"], (True, 1))
        back = load_fbx(path).clip[0]
        self.assertEqual(animated(back), ["gain"])
        self.assertEqual(back.frames[0]["root"].still, 5.0)

    def test_a_pose_alone_flags_nothing_more(self):
        path = self.path("pose.fbx")
        rig().save_fbx(path)
        with open_fbx(path, FBX) as scene:
            node = scene.FindNodeByName("root")
            for name in ("gain", "still", "count", "on", "mode", "aim"):
                self.assertFalse(node.FindProperty(name).GetFlag(FBX.FbxPropertyFlags.EFlags.eAnimatable), name)
            self.assertTrue(node.FindProperty("heat").GetFlag(FBX.FbxPropertyFlags.EFlags.eAnimatable))

    def test_without_the_kept_specs_the_flag_is_read_as_maya_reads_it(self):
        clip              = take()
        clip["root"].gain = ROWS
        path              = self.path("kept.fbx")
        clip.save_fbx(path)

        def strip(scene):
            scene.FindNodeByName("root").FindProperty(FbxExporter._USER_ATTR_SPECS).Destroy()

        back = load_fbx(rewritten(path, self.path("bare.fbx"), strip)).clip[0]
        np.testing.assert_array_equal(back["root"].gain, ROWS)
        self.assertTrue(keyable(back, "gain"))
        self.assertFalse(keyable(back, "still"))
        self.assertTrue(keyable(back, "heat"))

    def test_a_curve_on_a_property_that_is_not_animatable_is_read(self):
        # another tool's file, or one edited by hand: the SDK loads the
        # curve of a property whose flag is off, and so does Maya
        clip              = take()
        clip["root"].gain = ROWS
        path              = self.path("flagged.fbx")
        clip.save_fbx(path)

        def unflag(scene):
            node = scene.FindNodeByName("root")
            node.FindProperty(FbxExporter._USER_ATTR_SPECS).Destroy()
            node.FindProperty("gain").ModifyFlag(FBX.FbxPropertyFlags.EFlags.eAnimatable, False)

        bare = rewritten(path, self.path("unflagged.fbx"), unflag)
        if flags(bare)["gain"] != (False, FRAMES):
            self.skipTest("this SDK writes no curve on a property that is not animatable")
        back = load_fbx(bare).clip[0]
        np.testing.assert_array_equal(back["root"].gain, ROWS)
        self.assertFalse(keyable(back, "gain"))

    def test_every_take_keys_what_one_take_animates(self):
        walk, idle = take("walk"), take("idle")
        walk["root"].gain = ROWS
        idle["root"].gain = 5.0
        path              = self.path("takes.fbx")
        save_fbx(path, clip=ClipList([walk, idle]))
        self.assertEqual(flags(path, stack=0)["gain"],  (True, FRAMES))
        self.assertEqual(flags(path, stack=1)["gain"],  (True, 1))
        self.assertEqual(flags(path, stack=1)["still"], (False, 0))
        back = load_fbx(path).clip
        self.assertEqual(back.take, ["walk", "idle"])
        np.testing.assert_array_equal(back[0]["root"].gain, ROWS)
        self.assertEqual(animated(back[1]), [])
        self.assertEqual([back[1].frames[i]["root"].gain for i in range(FRAMES)], [5.0] * FRAMES)
        self.assertFalse(keyable(back[1], "gain"))

    def test_fbx_file_saves_rows_given_to_one_held_still(self):
        source = self.path("source.fbx")
        take().save_fbx(source)
        self.assertEqual(flags(source)["gain"], (False, 0))
        target = self.path("edited.fbx")
        with FbxFile(source) as held:
            clip = held.clip[0]
            self.assertEqual(animated(clip), [])
            clip["root"].gain = ROWS
            held.save(target)
        written = flags(target)
        self.assertEqual(written["gain"], (True, FRAMES))
        for name in ("still", "count", "on", "mode", "aim"):
            self.assertEqual(written[name], (False, 0), name)
        back = load_fbx(target).clip[0]
        np.testing.assert_array_equal(back["root"].gain, ROWS)
        self.assertFalse(keyable(back, "gain"))


if __name__ == "__main__":
    unittest.main()
