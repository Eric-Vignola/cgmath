"""The curve a channel's rows are baked from: ``AnimCurveData``, and a
clip's ``curves``.

A clip holds a row a frame. Beside the rows of a channel it may hold the
keys they came from, an :class:`AnimCurveData`: the rows are the curve on
each row's frame, the curve is what a read between two rows follows, and
what a bridge to Maya or to an fbx file writes back as keys.

What a tangent's rule gives, and what a curve reads between its keys and
past them, are held to Maya 2025: ``test_assets/test_clip_curves.maya_curves.json``
is what Maya made of the same keys (``tools/make_maya_curve_fixture.py``
records it; nothing here needs Maya). The FBX tests need the Autodesk SDK.
"""

import json
import os
import pickle
import unittest

import numpy as np
from cgmath._tests.test_skeleton_fbx import _Files
from cgmath.formats import fbx_backend
from cgmath.formats._fbx_io import load_sdk, open_fbx, typed
from cgmath.formats._native import records
from cgmath.hierarchy import AnimCurveData, ClipData, ClipList, HierarchyData, TransformData

FBX    = load_sdk()
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_assets")
RULED  = ("linear", "flat", "spline", "clamped", "plateau", "auto")

# Maya holds a tangent in single precision: a slope it gives is the rule's to this
SINGLE = 2e-6


def maya_cases() -> list:
    with open(os.path.join(ASSETS, "test_clip_curves.maya_curves.json"), encoding="utf-8") as handle:
        return json.load(handle)["cases"]


def read(case: dict) -> AnimCurveData:
    """the curve of a recorded case, every side holding the slope Maya plays
    and a key that holds its value until the next holding it"""
    keys                 = {name: case[name] for name in ("values", "times", "in_slopes", "out_slopes", "pre_infinity", "post_infinity")}
    keys["out_tangents"] = [name if name in ("step", "stepnext") else "fixed" for name in case["out_tangents"]]
    for name in ("in_weights", "out_weights"):
        if name in case:
            keys[name] = case[name]
    return AnimCurveData(**keys)


def legs() -> HierarchyData:
    """root > hip > knee, joints, and a transform under the hip that holds
    one user attribute of each kind a clip animates"""
    nodes = HierarchyData(
        [
            TransformData("root", node_type="joint", translate=[0.0, 10.0, 0.0]),
            TransformData("hip", node_type="joint", translate=[0.0, 4.0, 0.5], joint_orient=[0.0, 0.0, 20.0], rotate_order=2),
            TransformData("knee", node_type="joint", translate=[0.0, -3.0, 0.0], joint_orient=[10.0, 0.0, 0.0]),
            TransformData("prop", node_type="transform", translate=[5.0, 0.0, 0.0]),
        ]
    )
    for child, parent in (("hip", "root"), ("knee", "hip"), ("prop", "hip")):
        nodes[child].set_parent(nodes[parent], world_space=False)
    nodes["prop"].add_user_attribute("stretch", 1.0, attribute_type="double")
    nodes["prop"].add_user_attribute("count", 2, attribute_type="long")
    nodes["prop"].add_user_attribute("on", True, attribute_type="bool")
    nodes["prop"].add_user_attribute("mode", "b", attribute_type="enum", enum_names="a:b=4:c")
    return nodes


def keyed(frames: int = 41) -> tuple:
    """:func:`legs` over ``frames`` frames with a curve on many channels, and
    one channel written a row a frame; the clip and ``{(node, channel): curve}``"""
    clip = ClipData(legs(), frames=frames, fps=24.0, take="wave")
    rng  = np.random.default_rng(3)
    last = frames - 1
    made = {}
    for at, node in enumerate(("root", "hip", "knee", "prop")):
        for j, axis in enumerate("xyz"):
            made[(node, f"rotate_{axis}")] = AnimCurveData(
                rng.normal(scale=40.0, size=4), [0, 9 + at, 22 + j, last], tangents=RULED[(at + j) % 6]
            )
        made[(node, "translate_y")] = AnimCurveData(
            rng.normal(scale=3.0, size=5), [0, 8, 16, 30, last], in_slopes=rng.normal(size=5), out_slopes=rng.normal(size=5)
        )
    made[("hip", "translate_x")] = AnimCurveData([0.0, 2.0, -1.0], [6, 20, 34], tangents="spline", post_infinity="cycle")
    made[("knee", "translate_z")] = AnimCurveData(
        [0.0, 3.0, 1.0], [0, 20, last], in_slopes=[0.0, 0.2, -0.1], out_slopes=[0.3, -0.2, 0.0],
        in_weights=[5.0, 9.0, 4.0], out_weights=[6.0, 3.0, 5.0],
    )
    made[("prop", "scale_x")] = AnimCurveData(
        [1.0, 2.0, 1.5, 3.0], [0, 10, 25, last], in_tangents="auto", out_tangents=["step", "auto", "stepnext", "auto"]
    )
    made[("prop", "visibility")] = AnimCurveData([1, 0, 1],       [0, 15, 30],     tangents="step")
    made[("prop", "stretch")]    = AnimCurveData([1.0, 2.5, 0.5], [0, 20, last],   tangents="auto")
    made[("prop", "count")]      = AnimCurveData([2, 7, 3],       [0, 20, last],   tangents="step")
    made[("prop", "on")]         = AnimCurveData([1, 0, 1, 0],    [0, 10, 20, 30], tangents="step")
    made[("prop", "mode")]       = AnimCurveData([4, 0, 5],       [0, 12, 28],     tangents="step")
    for (node, key), curve in made.items():
        clip[node].curves[key] = curve
    clip["knee"].scale_y = 1.0 + 0.01 * np.arange(float(frames))
    return clip, made


class TestCurve(unittest.TestCase):
    def test_keys_are_values_on_frames_linear_by_default(self):
        curve = AnimCurveData([0.0, 30.0, 0.0], [0, 8, 24])
        np.testing.assert_array_equal(curve.times, [0.0, 8.0, 24.0])
        self.assertEqual(curve.in_tangents.tolist(), ["linear"] * 3)
        self.assertEqual((curve.pre_infinity, curve.post_infinity), ("constant", "constant"))
        np.testing.assert_allclose(curve.evaluate([4, 8, 16, -5, 99]), [15.0, 30.0, 15.0, 0.0, 0.0], atol=1e-12)
        self.assertEqual(AnimCurveData([1, 2, 3]).times.tolist(), [0.0, 1.0, 2.0])
        self.assertIsInstance(curve.evaluate(4), float)
        self.assertTrue(curve.valid)
        self.assertFalse(curve.weighted)

    def test_a_key_reads_its_value_bit_for_bit(self):
        rng   = np.random.default_rng(1)
        curve = AnimCurveData(rng.normal(size=6), [0, 3.5, 7, 12, 20.25, 31], tangents="auto")
        np.testing.assert_array_equal(curve.evaluate(np.asarray(curve.times)), np.asarray(curve.values))

    def test_a_name_is_read_as_maya_spells_it(self):
        curve = AnimCurveData([0, 1, 0], tangents="Smooth", infinity="cycleRelative")
        self.assertEqual(curve.out_tangents.tolist(), ["spline"] * 3)
        self.assertEqual(curve.post_infinity, "cycle_relative")
        with self.assertRaises(ValueError):
            AnimCurveData([0, 1], tangents="bouncy")
        with self.assertRaises(ValueError):
            AnimCurveData([0, 1], infinity="forever")
        with self.assertRaises(ValueError):
            AnimCurveData([0, 1, 2], [0, 1])

    def test_a_slope_given_makes_its_side_fixed(self):
        curve = AnimCurveData([0, 1, 0], [0, 10, 20], in_slopes=[0.0, 0.5, 0.0], out_slopes=[0.1, -0.5, 0.0])
        self.assertEqual(curve.in_tangents.tolist(), ["fixed"] * 3)
        np.testing.assert_array_equal(curve.out_slopes, [0.1, -0.5, 0.0])
        # a slope that is its tangent's own keeps the name
        flat = AnimCurveData([0, 1, 0], [0, 10, 20], tangents="flat", slopes=[0.0, 0.0, 0.0])
        self.assertEqual(flat.in_tangents.tolist(), ["flat"] * 3)
        off = AnimCurveData([0, 1, 0], [0, 10, 20], tangents="flat", slopes=[0.0, 0.25, 0.0])
        self.assertEqual(off.in_tangents.tolist(), ["flat", "fixed", "flat"])
        self.assertEqual(off.in_slopes[1], 0.25)

    def test_a_held_key_holds_until_the_next(self):
        curve = AnimCurveData([1.0, 5.0, 9.0], [0, 10, 20], out_tangents=["step", "stepnext", "linear"])
        np.testing.assert_array_equal(curve.evaluate([0, 4, 9.99, 10, 15, 19.99, 20]), [1.0, 1.0, 1.0, 5.0, 9.0, 9.0, 9.0])

    def test_an_edit_works_the_ruled_slopes_out_again(self):
        curve           = AnimCurveData([0.0, 1.0, 5.0, 2.0], [0, 10, 20, 30], tangents="spline")
        before          = np.array(curve.in_slopes)
        curve.values[2] = 9.0
        self.assertNotEqual(curve.in_slopes[1], before[1])
        np.testing.assert_allclose(curve.in_slopes[1], (9.0 - 0.0) / 20.0)
        curve.out_tangents[0] = "step"
        self.assertEqual(curve.evaluate(5.0), 0.0)
        curve.times = [0, 5, 20, 30]
        np.testing.assert_allclose(curve.in_slopes[1], (9.0 - 0.0) / 20.0)

    def test_fields_that_disagree_are_not_valid_until_they_agree(self):
        curve        = AnimCurveData([0, 1, 0], [0, 10, 20])
        curve.values = [0, 1, 2, 3]
        self.assertFalse(curve.valid)
        self.assertIn("values holds 4", curve.mismatch)
        with self.assertRaises(ValueError):
            curve.evaluate(1.0)
        curve.times = [0, 10, 20, 30]
        self.assertTrue(curve.valid)
        self.assertIsNone(curve.mismatch)
        self.assertEqual(curve.evaluate(30.0), 3.0)

    def test_a_copy_is_equal_and_its_own(self):
        curve = AnimCurveData([0, 4, 1], [0, 7, 19], tangents="auto", in_weights=[2, 2, 3], out_weights=[2, 4, 3], infinity="oscillate")
        twin  = curve.copy()
        self.assertEqual(twin, curve)
        twin.values[1] = 5.0
        self.assertNotEqual(twin, curve)
        self.assertEqual(curve.values[1], 4.0)
        self.assertTrue(curve.weighted)

    def test_a_curve_saves_and_reads_back(self):
        curve = AnimCurveData(
            [0, 4, 1, 2], [0, 7, 19, 30], in_tangents=["auto", "fixed", "clamped", "flat"], out_tangents=["step", "fixed", "plateau", "flat"],
            in_slopes=[np.nan, 0.5, np.nan, np.nan], out_slopes=[np.nan, -0.25, np.nan, np.nan], pre_infinity="cycle", post_infinity="linear",
        )
        for name, back in (
            ("dict", AnimCurveData.from_dict(curve.to_dict())),
            ("json", AnimCurveData.from_json(curve.to_json())),
            ("bytes", AnimCurveData.from_bytes(curve.to_bytes())),
            ("pickle", pickle.loads(pickle.dumps(curve))),
        ):
            with self.subTest(name):
                self.assertEqual(back, curve)
                np.testing.assert_array_equal(back.evaluate(np.arange(-20.0, 60.0, 0.5)), curve.evaluate(np.arange(-20.0, 60.0, 0.5)))

    def test_tangent_kinds_names_what_a_host_works_out_the_same(self):
        curve = AnimCurveData([0, 4, 1, 2, 5], [0, 7, 19, 30, 41], in_tangents="auto", out_tangents=["auto", "fast", "auto", "plateau", "auto"])
        ins, outs = curve.tangent_kinds()
        # a tangent with no rule, and a plateau side beside another tangent, go as the slope they hold
        self.assertEqual(outs.tolist(), ["auto", "fixed", "auto", "fixed", "auto"])
        self.assertEqual(ins.tolist(), ["auto"] * 5)
        np.testing.assert_array_equal(curve.out_tangents, ["auto", "fast", "auto", "plateau", "auto"])


class TestMaya(unittest.TestCase):
    """an AnimCurveData against what Maya 2025 made of the same keys"""

    @classmethod
    def setUpClass(cls):
        cls.cases = maya_cases()

    def test_a_ruled_tangent_takes_the_slope_maya_gives_it(self):
        seen = 0
        for case in self.cases:
            if not case["label"].startswith("ruled "):
                continue
            seen += 1
            name  = case["in_tangents"][0]
            curve = AnimCurveData(case["values"], case["times"], tangents=name)
            for side in ("in_slopes", "out_slopes"):
                want  = np.array(case[side])
                reach = SINGLE * np.maximum(1.0, np.abs(want))
                with self.subTest(case["label"], side=side):
                    self.assertTrue(np.all(np.abs(np.asarray(getattr(curve, side)) - want) <= reach), (getattr(curve, side), want))
        self.assertEqual(seen, 24)

    def test_the_slopes_maya_holds_keep_their_tangents_names(self):
        for case in self.cases:
            if not case["label"].startswith("ruled "):
                continue
            keys  = {name: case[name] for name in ("values", "times", "in_tangents", "out_tangents", "in_slopes", "out_slopes")}
            curve = AnimCurveData._read(keys, grain=1e-5)
            with self.subTest(case["label"]):
                self.assertEqual(curve.in_tangents.tolist(), case["in_tangents"])
                self.assertEqual(curve.out_tangents.tolist(), case["out_tangents"])

    def test_a_curve_plays_what_maya_plays(self):
        worst = 0.0
        for case in self.cases:
            curve = read(case)
            want  = np.array(case["played"])
            got   = curve.evaluate(np.array(case["asked"]))
            gap   = float(np.abs(got - want).max() / max(1.0, np.abs(want).max()))
            worst = max(worst, gap)
            with self.subTest(case["label"]):
                self.assertLess(gap, 1e-9)
        self.assertLess(worst, 1e-9)

    def test_held_keys_and_every_infinity_are_among_the_cases(self):
        labels = [case["label"] for case in self.cases]
        self.assertEqual(sum(label.startswith("infinity ") for label in labels), 25)
        self.assertTrue(any("step" in case["out_tangents"] for case in self.cases))
        self.assertTrue(any("stepnext" in case["out_tangents"] for case in self.cases))
        self.assertEqual(sum("in_weights" in case for case in self.cases), 8)


class TestClipCurves(unittest.TestCase):
    def setUp(self):
        self.clip  = ClipData(legs(), frames=25, fps=24.0)
        self.curve = AnimCurveData([0, 45, 0], [0, 12, 24], tangents="auto")
        self.clip["knee"].curves["rotate_z"] = self.curve
        self.held = self.clip["knee"].curves["rz"]

    def test_a_curve_given_bakes_its_channels_rows(self):
        clip = self.clip
        self.assertIs(self.held, self.curve)
        np.testing.assert_array_equal(clip["knee"].rotate_z, self.curve.evaluate(np.arange(25.0)))
        self.assertEqual(clip.rotate.shape, (25, 4, 3))
        self.assertEqual(list(clip.curves), [clip["knee"].uuid])
        self.assertTrue(clip.curves.valid)
        self.assertIn("1 curves of 1 nodes", repr(clip.curves))
        self.assertIn("rotate_z", clip["knee"].curves)
        with self.assertRaises(KeyError):
            clip["knee"].curves["rotate_w"] = AnimCurveData([0, 1])
        with self.assertRaises(TypeError):
            clip["knee"].curves["rotate_x"] = [0, 1]

    def test_the_rows_follow_an_edit_of_the_curve(self):
        clip, held = self.clip, self.held
        held.values[1] = 60
        self.assertEqual(clip["knee"].rotate_z[12], 60.0)
        np.testing.assert_array_equal(clip["knee"].rotate_z, held.evaluate(np.arange(25.0)))
        held.times = [0, 10, 24]
        self.assertEqual(clip["knee"].rotate_z[10], 60.0)
        held.values = [0, 1, 2, 3]
        self.assertFalse(held.valid)
        self.assertFalse(clip.curves.valid)
        self.assertIn("rotate_z", clip.curves.mismatches[clip["knee"].uuid])
        self.assertEqual(clip["knee"].rotate_z[10], 60.0)
        held.times = [0, 8, 16, 24]
        self.assertTrue(held.valid)
        self.assertEqual(clip["knee"].rotate_z[16], 2.0)

    def test_rows_written_on_keys_edit_the_curve(self):
        clip, held = self.clip, self.held
        rows                  = np.array(clip["knee"].rotate_z)
        rows[12]              = 30.0
        clip["knee"].rotate_z = rows
        self.assertEqual(held.values[1], 30.0)
        self.assertTrue(held.valid)
        np.testing.assert_array_equal(clip["knee"].rotate_z, held.evaluate(np.arange(25.0)))
        self.assertNotEqual(clip["knee"].rotate_z[13], rows[13])
        clip.at(24)["knee"].rotate_z = -10.0
        self.assertEqual(held.values[2], -10.0)
        whole          = np.array(clip.rotate)
        whole[0, 2, 2] = 12.5
        clip.rotate    = whole
        self.assertEqual(held.values[0], 12.5)
        self.assertTrue(held.valid)

    def test_rows_written_between_keys_stand_and_the_curve_steps_back(self):
        clip, held = self.clip, self.held
        clip.at(9)["knee"].rotate_z = 99.0
        self.assertFalse(held.valid)
        self.assertIn("rows play", held.mismatch)
        self.assertEqual(clip["knee"].rotate_z[9], 99.0)
        self.assertEqual(held.values[1], 45.0)
        # a read between two rows takes the rows, then the curve again
        between = (clip["knee"].rotate_z[8] + 99.0) / 2.0
        self.assertAlmostEqual(clip.at(8.5)["knee"].rotate_z, between, places=12)
        self.assertEqual(clip.rebake(), 1)
        self.assertTrue(held.valid)
        self.assertNotEqual(clip["knee"].rotate_z[9], 99.0)
        self.assertAlmostEqual(clip.at(8.5)["knee"].rotate_z, held.evaluate(8.5), places=12)
        clip.at(9)["knee"].rotate_z = 99.0
        clip.clear_curves()
        self.assertEqual(len(clip.curves), 0)
        self.assertEqual(clip["knee"].rotate_z[9], 99.0)

    def test_a_read_between_rows_is_the_curve_and_past_them_the_clips(self):
        clip, held = self.clip, self.held
        held.post_infinity = "linear"
        fine               = np.arange(0.0, 24.25, 0.25)
        np.testing.assert_allclose(clip.sample(fine)["knee"].rotate_z, held.evaluate(fine), atol=1e-12)
        # past the rows the clip's own infinity reads, constant here
        self.assertEqual(clip.at(40)["knee"].rotate_z, clip["knee"].rotate_z[24])

    def test_copies_and_cuts_keep_the_curves_each_its_own(self):
        clip, held = self.clip, self.held
        twin = clip.copy()
        self.assertEqual(twin, clip)
        twin["knee"].curves["rotate_z"].values[1] = 1.0
        self.assertNotEqual(twin, clip)
        self.assertEqual(held.values[1], 45.0)
        cut = clip.frames[4:20].copy()
        self.assertTrue(cut["knee"].curves["rotate_z"].valid)
        np.testing.assert_array_equal(cut["knee"].rotate_z, clip["knee"].rotate_z[4:20])
        self.assertEqual(len(clip.frames[::-1].copy().curves),     0)
        self.assertEqual(len(clip[["knee"]].copy().curves),        1)
        self.assertEqual(len(clip[["root", "hip"]].copy().curves), 0)
        with self.assertRaises(AttributeError):
            clip.frames[4:20]["knee"].curves["rotate_x"] = AnimCurveData([0, 1])
        again = clip.resample(48.0)
        moved = again["knee"].curves["rotate_z"]
        np.testing.assert_array_equal(moved.times, [0, 24, 48])
        np.testing.assert_allclose(again["knee"].rotate_z[::2], clip["knee"].rotate_z, atol=1e-12)
        clip.start_frame = 100
        np.testing.assert_array_equal(clip["knee"].curves["rotate_z"].times, [100, 112, 124])
        self.assertTrue(clip.curves.valid)

    def test_a_clip_saves_its_curves_and_reads_them_back(self):
        clip = self.clip
        tree = clip.to_dict()
        self.assertEqual(list(tree["curves"]), [clip["knee"].uuid])
        self.assertNotIn("curves", ClipData(legs(), frames=25).to_dict())
        for name, back in (
            ("dict", ClipData.from_dict(tree)),
            ("json", ClipData.from_json(clip.to_json())),
            ("bytes", ClipData.from_bytes(clip.to_bytes())),
            ("pickle", pickle.loads(pickle.dumps(clip))),
        ):
            with self.subTest(name):
                self.assertEqual(back, clip)
                self.assertTrue(back["knee"].curves["rotate_z"].valid)
        clip.at(9)["knee"].rotate_z = 5.0
        back = ClipData.from_bytes(clip.to_bytes())
        self.assertFalse(back["knee"].curves["rotate_z"].valid)
        self.assertEqual(back, clip)

    def test_a_user_attribute_and_a_visibility_take_a_curve(self):
        clip                           = self.clip
        clip["prop"].curves["stretch"] = AnimCurveData([0, 1, 0], [0, 12, 24], tangents="flat")
        self.assertAlmostEqual(float(clip["prop"].stretch[6, 0]), 0.5)
        clip["prop"].curves["count"] = AnimCurveData([0, 3], [0, 24])
        np.testing.assert_array_equal(clip["prop"].count[:, 0], np.floor(np.arange(25) / 8.0 + 0.5))
        clip["prop"].curves["visibility"] = AnimCurveData([1, 0, 1], [0, 10, 20], tangents="step")
        self.assertEqual(clip["prop"].visibility.tolist(), [True] * 10 + [False] * 10 + [True] * 5)
        self.assertIs(clip.at(9.5)["prop"].visibility, True)
        self.assertIs(clip.at(10.5)["prop"].visibility, False)
        # a bool is True from a half up, as a Maya plug holds a curve's value
        clip["prop"].curves["on"] = AnimCurveData([0.0, 1.0], [0, 24])
        self.assertEqual(clip["prop"].on[:, 0].tolist(), [False] * 12 + [True] * 13)
        self.assertEqual(ClipData.from_json(clip.to_json()), clip)

    def test_an_edit_that_solves_nothing_new_keeps_every_curve(self):
        clip = ClipData(legs(), frames=25)
        for axis in "xyz":
            clip["knee"].curves[f"translate_{axis}"] = AnimCurveData([2.0, 3.0], [0, 24])
            clip["knee"].curves[f"scale_{axis}"]     = AnimCurveData([1.0, 2.0], [0, 24])
        clip["knee"].world_matrix = clip["knee"].world_matrix
        self.assertTrue(clip.curves.valid, clip.curves.mismatches)
        clip["hip"].set_parent(None, world_space=False)
        self.assertTrue(clip.curves.valid)
        del clip[2]
        self.assertEqual(len(clip.curves), 0)

    def test_a_list_of_takes_passes_them_on(self):
        takes = ClipList([self.clip.copy(), self.clip.copy()])
        self.assertEqual([len(held) for held in takes.curves], [1, 1])
        takes[0].at(9)["knee"].rotate_z = 1.0
        takes[1].at(9)["knee"].rotate_z = 1.0
        self.assertEqual(takes.rebake(), 2)
        takes.clear_curves()
        self.assertEqual([len(held) for held in takes.curves], [0, 0])


class TestBridge(unittest.TestCase):
    """what a bridge to Maya or a file asks of a clip: ``curves.attach`` on
    the way in, ``curves.to_keys`` on the way out"""

    def setUp(self):
        self.clip   = ClipData(legs(), frames=25, fps=24.0)
        self.source = AnimCurveData([0, 45, 10], [0, 12, 24], tangents="auto")
        self.keys = {
            "values":       [0, 45, 10],
            "times":        [0, 12, 24],
            "in_tangents":  ["auto"] * 3,
            "out_tangents": ["auto"] * 3,
            "in_slopes":    np.asarray(self.source.in_slopes),
            "out_slopes":   np.asarray(self.source.out_slopes),
        }
        self.rows = self.source.evaluate(np.arange(25.0))

    def test_attach_keeps_the_rows_and_the_curve_beside_them(self):
        clip                  = self.clip
        rows                  = self.rows + 1e-9  # the host's own rounding
        clip["knee"].rotate_z = rows
        self.assertTrue(clip["knee"].curves.attach("rotate_z", self.keys))
        np.testing.assert_array_equal(clip["knee"].rotate_z, rows)
        held = clip["knee"].curves["rotate_z"]
        self.assertTrue(held.valid)
        self.assertEqual(held.in_tangents.tolist(), ["auto"] * 3)
        self.assertAlmostEqual(clip.at(5.5)["knee"].rotate_z, self.source.evaluate(5.5), places=9)

    def test_attach_takes_a_keyword_that_says_both_sides(self):
        clip                  = self.clip
        clip["knee"].rotate_z = self.rows
        clip["hip"].rotate_z  = self.rows
        keys                  = {"values": [0, 45, 10], "times": [0, 12, 24], "tangents": "auto", "infinity": "cycle"}
        self.assertTrue(clip["knee"].curves.attach("rotate_z", keys))
        self.assertEqual(clip.curves.attach({"hip": {"rotate_z": keys}}), {clip["hip"].uuid: {"rotate_z": True}})
        for node in ("knee", "hip"):
            held = clip[node].curves["rotate_z"]
            self.assertEqual(held.in_tangents.tolist() + held.out_tangents.tolist(), ["auto"] * 6)
            self.assertEqual((held.pre_infinity, held.post_infinity), ("cycle", "cycle"))
        # a side's own keyword wins over the one for both: a held key is not what these rows play
        clip["root"].rotate_z = self.rows
        self.assertFalse(clip["root"].curves.attach("rotate_z", dict(keys, out_tangents=["auto", "step", "auto"])))
        self.assertTrue(clip["root"].curves.attach("rotate_z", dict(keys, out_tangents=["auto"] * 3)))

    def test_attach_leaves_out_a_curve_the_rows_are_not(self):
        clip                  = self.clip
        clip["knee"].rotate_z = self.rows + np.sin(np.arange(25.0))
        before                = np.array(clip["knee"].rotate_z)
        self.assertFalse(clip["knee"].curves.attach("rotate_z", self.keys))
        self.assertNotIn("rotate_z", clip["knee"].curves)
        np.testing.assert_array_equal(clip["knee"].rotate_z, before)
        # a curve that holds one value says nothing of the rows
        self.assertFalse(clip["knee"].curves.attach("rotate_x", {"values": [0.0, 0.0], "times": [0, 24]}))
        with self.assertRaises(TypeError):
            clip["knee"].curves.attach("rotate_z", self.source)
        with self.assertRaises(AttributeError):
            clip.frames[2:9]["knee"].curves.attach("rotate_z", self.keys)

    def test_attach_takes_in_a_unit_and_an_offset_the_reader_folded_in(self):
        clip                     = self.clip
        clip["knee"].translate_x = self.rows * 0.01 + 3.0
        self.assertTrue(clip["knee"].curves.attach("translate_x", self.keys))
        held = clip["knee"].curves["translate_x"]
        np.testing.assert_allclose(held.values, np.array([0, 45, 10]) * 0.01 + 3.0, atol=1e-9)
        np.testing.assert_allclose(held.evaluate(np.arange(25.0)), clip["knee"].translate_x, atol=1e-7)

    def test_a_slope_that_is_not_its_tangents_own_is_kept_as_fixed(self):
        clip                  = self.clip
        keys                  = dict(self.keys)
        keys["in_slopes"]     = np.array(keys["in_slopes"]) + [0.0, 0.5, 0.0]
        source                = AnimCurveData([0, 45, 10], [0, 12, 24], in_slopes=keys["in_slopes"], out_slopes=keys["out_slopes"])
        clip["knee"].rotate_z = source.evaluate(np.arange(25.0))
        self.assertTrue(clip["knee"].curves.attach("rotate_z", keys))
        held = clip["knee"].curves["rotate_z"]
        self.assertEqual(held.in_tangents.tolist(), ["auto", "fixed", "auto"])
        self.assertEqual(held.out_tangents.tolist(), ["auto"] * 3)

    def test_to_keys_lists_the_curves_that_say_all_their_channel_plays(self):
        clip                              = self.clip
        clip["knee"].curves["rotate_z"]   = self.source.copy()
        clip["knee"].curves["rotate_x"]   = AnimCurveData([0, 5, 1], [4, 12, 20], tangents="spline", pre_infinity="cycle")
        clip["hip"].curves["translate_y"] = AnimCurveData([4, 5, 4], [0, 12, 24], tangents="flat", infinity="oscillate")
        found                             = clip.curves.to_keys()
        self.assertEqual(sorted(found[clip["knee"].uuid]), ["rotate_x", "rotate_z"])
        self.assertEqual(found[clip["hip"].uuid]["translate_y"].post_infinity, "oscillate")
        self.assertEqual(found[clip["knee"].uuid]["rotate_x"].pre_infinity, "cycle")
        self.assertIsNot(found[clip["knee"].uuid]["rotate_z"], clip["knee"].curves["rotate_z"])
        # a curve whose rows were written since is keyed from its rows
        clip.at(9)["knee"].rotate_z = 99.0
        self.assertEqual(sorted(clip.curves.to_keys()[clip["knee"].uuid]), ["rotate_x"])
        # a cut lists a curve whose keys all sit on its frames, and none that reaches outside
        cut = clip.frames[4:21].curves.to_keys()
        self.assertEqual({uuid: sorted(held) for uuid, held in cut.items()}, {clip["knee"].uuid: ["rotate_x"]})
        self.assertEqual(clip.frames[6:20].curves.to_keys(), {})
        self.assertEqual(ClipData(legs(), frames=25).curves.to_keys(), {})

    def test_to_keys_follows_the_clips_infinities(self):
        clip                            = self.clip
        clip["knee"].curves["rotate_z"] = self.source.copy()                                                    # constant
        clip["knee"].curves["rotate_x"] = AnimCurveData([0, 5, 0], [0, 12, 24], tangents="spline", infinity="cycle")
        clip["knee"].curves["rotate_y"] = AnimCurveData([0, 5, 0], [2, 12, 24], tangents="spline", infinity="cycle")
        clip.pre_infinity               = clip.post_infinity = "cycle"
        found                           = clip.curves.to_keys()[clip["knee"].uuid]
        # the clip repeats: only a curve that repeats the same way over the same frames says so
        self.assertEqual(sorted(found), ["rotate_x"])
        clip.pre_infinity = clip.post_infinity = "linear"
        self.assertEqual(clip.curves.to_keys(), {})


class TestManyAtOnce(unittest.TestCase):
    """``clip.curves.attach``: the curves of many channels in one call, the
    answers and the clip one ``clip[node].curves.attach`` a curve gives"""

    FIELDS = ("_times", "_values", "_in_tangents", "_out_tangents", "_in_slopes", "_out_slopes", "_in_weights", "_out_weights")

    @staticmethod
    def host_keys(curve: AnimCurveData) -> dict:
        """what a host holds of ``curve``: every field, its slopes in single precision"""
        keys = {
            "values":        np.array(curve.values),
            "times":         np.array(curve.times),
            "in_tangents":   [str(name) for name in curve.in_tangents],
            "out_tangents":  [str(name) for name in curve.out_tangents],
            "in_slopes":     np.array(curve.in_slopes).astype(np.float32).astype(np.float64),
            "out_slopes":    np.array(curve.out_slopes).astype(np.float32).astype(np.float64),
            "pre_infinity":  curve.pre_infinity,
            "post_infinity": curve.post_infinity,
        }
        if curve.weighted:
            keys["in_weights"]  = np.array(curve.in_weights)
            keys["out_weights"] = np.array(curve.out_weights)
        return keys

    def both_ways(self, clip: ClipData, asked: list) -> tuple:
        """``asked``, ``[(node, channel, keys)]``, attached one call a curve
        on a copy of ``clip`` and in one call on another, checked the same
        to the bit: the answers, the channels in their order, every field
        of every curve, and the rows left as they were. Returns the answers
        and the copy attached in one call."""
        one, many = clip.copy(), clip.copy()
        one.clear_curves()
        many.clear_curves()
        single = [one[node].curves.attach(channel, keys) for node, channel, keys in asked]
        given  = {}
        for node, channel, keys in asked:
            given.setdefault(node, {})[channel] = keys
        answer = many.curves.attach(given)
        self.assertEqual([answer[many[node].uuid][channel] for node, channel, _ in asked], single)
        self.assertEqual(list(many.curves), list(one.curves))
        for uuid in one.curves:
            self.assertEqual(list(many.curves[uuid]), list(one.curves[uuid]))
            for channel, curve in one.curves[uuid].items():
                other = many.curves[uuid][channel]
                for name in self.FIELDS:
                    mine, theirs = getattr(curve, name), getattr(other, name)
                    self.assertEqual(mine is None, theirs is None, (channel, name))
                    if mine is not None:
                        self.assertEqual(mine.dtype, theirs.dtype, (channel, name))
                        np.testing.assert_array_equal(mine, theirs, err_msg=f"{channel} {name}")
                self.assertEqual((curve.pre_infinity, curve.post_infinity), (other.pre_infinity, other.post_infinity))
                self.assertEqual(curve._tolerance, other._tolerance)
                self.assertEqual(curve.valid, other.valid)
                np.testing.assert_array_equal(curve._synced, other._synced)
        for member in ("translate", "rotate", "scale", "visibility"):
            np.testing.assert_array_equal(getattr(many, member), getattr(clip, member))
        self.assertEqual(many.curves.valid, one.curves.valid)
        return single, many

    def test_many_curves_attach_as_one_a_call_does(self):
        clip, made = keyed()
        asked = [(node, channel, self.host_keys(curve)) for (node, channel), curve in made.items()]
        kept, many = self.both_ways(clip, asked)
        self.assertEqual(kept, [True] * len(asked))
        self.assertEqual(sum(len(held) for held in many.curves.values()), len(made))
        self.assertTrue(many.curves.valid)
        self.assertAlmostEqual(many.at(4.5)["hip"].rotate_x, made[("hip", "rotate_x")].evaluate(4.5), places=9)

    def test_what_one_attach_leaves_out_or_fits_the_one_call_does_too(self):
        clip = ClipData(legs(), frames=25, fps=24.0)
        base = AnimCurveData([0.0, 30.0, -10.0, 5.0], [0, 8, 16, 24], tangents="auto")
        rows = base.evaluate(np.arange(25.0))
        for node in ("root", "hip", "knee", "prop"):
            for channel in ("rotate_x", "rotate_y", "rotate_z", "translate_x"):
                setattr(clip[node], channel, rows)
        good = self.host_keys(base)
        asked = [
            ("root", "rotate_x", good),
            ("root", "rotate_y", dict(good, values=np.array(good["values"]) * 2.0)),     # the rows are half the curve
            ("root", "rotate_z", dict(good, values=np.array(good["values"]) + 3.0)),     # an offset folded in
            ("root", "translate_x", dict(good, values=-np.array(good["values"]))),       # a change of sign
            ("hip", "rotate_x", dict(good, values=[0.0, 31.0, -10.0, 5.0])),             # another curve
            ("hip", "rotate_y", {"values": [4.0, 4.0], "times": [0, 24]}),               # one value
            ("hip", "rotate_z", dict(good, times=[0, 8, 8, 24])),                        # times that do not rise
            ("hip", "translate_x", dict(good, values=[0.0, np.nan, -10.0, 5.0])),        # a value that is no number
            ("knee", "rotate_x", dict(good, in_tangents=["Auto", "AUTO", " auto ", "auto"])),
            ("knee", "rotate_y", dict(good, in_slopes=None, out_slopes=None)),           # no slope: the rule's
            ("knee", "rotate_z", dict(good, in_tangents="auto", out_tangents="auto")),   # one name for every key
            ("knee", "translate_x", {"values": good["values"]}),                         # no times: a key a frame
            ("prop", "rotate_x", dict(good, in_slopes=np.array(good["in_slopes"])[:3])), # three slopes for four keys
            ("prop", "rz", good),                                                        # Maya's short name
        ]
        kept, many = self.both_ways(clip, asked)
        self.assertEqual(kept, [True, True, True, True, False, False, False, False, True, True, True, False, False, True])
        np.testing.assert_allclose(many["root"].curves["rotate_y"].values, base.values, atol=1e-9)
        self.assertIn("rotate_z", many["prop"].curves)

    def test_the_curves_maya_recorded_attach_the_same_either_way(self):
        cases = maya_cases()
        nodes = HierarchyData([TransformData(f"n{i}", node_type="transform") for i in range(len(cases))])
        clip  = ClipData(nodes, frames=121, start_frame=-30, fps=24.0)
        asked = []
        for i, case in enumerate(cases):
            keys                = {name: case[name] for name in ("values", "times", "in_tangents", "out_tangents", "in_slopes", "out_slopes")}
            keys["in_tangents"] = ["flat" if name in ("step", "stepnext") else name for name in keys["in_tangents"]]
            keys.update({name: case[name] for name in ("pre_infinity", "post_infinity", "in_weights", "out_weights") if name in case})
            clip[f"n{i}"].translate_y = read(case).evaluate(np.arange(-30.0, 91.0))
            asked.append((f"n{i}", "translate_y", keys))
        kept, _ = self.both_ways(clip, asked)
        self.assertGreater(sum(kept), len(cases) // 2)

    def test_a_node_is_given_by_its_uuid_its_name_or_itself(self):
        clip, made = keyed()
        clip.clear_curves()
        keys  = {key: self.host_keys(curve) for key, curve in made.items()}
        given = {}
        given[clip["hip"].uuid] = {"rotate_x": keys[("hip", "rotate_x")]}
        given["knee"]           = {"rz": keys[("knee", "rotate_z")]}
        given[clip["prop"]]     = {"visibility": keys[("prop", "visibility")], "count": keys[("prop", "count")]}
        kept = clip.curves.attach(given)
        self.assertEqual(list(kept), [clip[name].uuid for name in ("hip", "knee", "prop")])
        self.assertEqual(kept[clip["hip"].uuid], {"rotate_x": True})
        self.assertEqual(kept[clip["knee"].uuid], {"rz": True})
        self.assertEqual(kept[clip["prop"].uuid], {"visibility": True, "count": True})
        self.assertEqual(list(clip["knee"].curves), ["rotate_z"])
        self.assertEqual(clip.curves.attach({}), {})

    def test_two_curves_for_one_channel_the_last_kept_wins(self):
        clip, made = keyed()
        clip.clear_curves()
        auto  = self.host_keys(made[("knee", "rotate_z")])
        fixed = dict(auto, in_tangents="fixed", out_tangents="fixed")
        kept  = clip.curves.attach({"knee": {"rz": auto, "rotate_z": fixed}})
        self.assertEqual(kept[clip["knee"].uuid], {"rz": True, "rotate_z": True})
        self.assertEqual(set(clip["knee"].curves["rotate_z"].in_tangents.tolist()), {"fixed"})
        other = dict(auto, values=np.array(auto["values"]) ** 2)
        kept  = clip.curves.attach({"knee": {"rotate_z": auto, "rz": other}})
        self.assertEqual(kept[clip["knee"].uuid], {"rotate_z": True, "rz": False})
        self.assertEqual(clip["knee"].curves["rotate_z"].in_tangents.tolist(), made[("knee", "rotate_z")].in_tangents.tolist())

    def test_it_refuses_what_one_attach_refuses(self):
        clip = ClipData(legs(), frames=25, fps=24.0)
        keys = {"values": [0, 1], "times": [0, 24]}
        with self.assertRaises(KeyError):
            clip.curves.attach({"nobody": {"rotate_x": keys}})
        with self.assertRaises(KeyError):
            clip.curves.attach({"knee": {"no_such_channel": keys}})
        with self.assertRaises(TypeError):
            clip.curves.attach({"knee": {"rotate_x": AnimCurveData([0, 1], [0, 24])}})
        with self.assertRaises(TypeError):
            clip.curves.attach([("knee", "rotate_x", keys)])
        with self.assertRaises(ValueError):
            clip.curves.attach({"knee": {"rotate_x": dict(keys, in_tangents=["auto", "no such tangent"])}})
        with self.assertRaises(AttributeError):
            clip.frames[2:9].curves.attach({"knee": {"rotate_x": keys}})
        self.assertEqual(len(clip.curves), 0)


class TestSwapAxes(unittest.TestCase):
    def setUp(self):
        self.clip = ClipData(legs(), frames=25, fps=24.0)
        rng       = np.random.default_rng(8)
        for node in ("hip", "knee"):
            for axis in "xyz":
                self.clip[node].curves[f"rotate_{axis}"]    = AnimCurveData(rng.normal(scale=30.0, size=3), [0, 12, 24], tangents="auto")
                self.clip[node].curves[f"translate_{axis}"] = AnimCurveData(rng.normal(scale=3.0, size=3), [0, 12, 24], tangents="spline")
            self.clip[node].curves["scale_y"] = AnimCurveData([1.0, 1.5, 0.75], [0, 10, 24], tangents="auto")

    def test_the_default_swap_solves_rotation_again_and_those_curves_step_back(self):
        clip = self.clip
        clip["hip"].swapaxes(0, 1)
        held = clip["hip"].curves
        self.assertFalse(any(held[f"rotate_{axis}"].valid for axis in "xyz"))
        self.assertIn("rows play", held["rotate_x"].mismatch)
        # the scale curve changed place with its axis, and still plays
        self.assertTrue(held["scale_x"].valid)
        self.assertNotIn("scale_y", held)
        self.assertTrue(all(clip["knee"].curves[f"translate_{axis}"].valid for axis in "xyz"))

    def test_with_the_rotate_order_swapped_the_curves_turn_with_the_axes(self):
        clip  = self.clip
        dense = clip.sample(np.arange(0.0, 24.25, 0.25))
        dense.clear_curves()
        clip["hip"].swapaxes(0, 2, negate=True, swap_rotate_order=True)
        dense["hip"].swapaxes(0, 2, negate=True, swap_rotate_order=True)
        self.assertTrue(clip.curves.valid, clip.curves.mismatches)
        self.assertEqual(clip["hip"].rotate_order, dense["hip"].rotate_order)
        got = clip.sample(np.arange(0.0, 24.25, 0.25))
        for name in ("rotate", "translate", "scale"):
            with self.subTest(name):
                np.testing.assert_allclose(getattr(got.frames, name), getattr(dense.frames, name), atol=1e-9)


class TestFbx(_Files):
    """a clip's curves through an fbx file: their own keys, both ways"""

    def counts(self, path: str) -> dict:
        """how many keys each curve of the file's first take holds"""
        found = {}
        with open_fbx(path, FBX) as scene:
            stack = scene.GetSrcObject(FBX.FbxCriteria.ObjectType(FBX.FbxAnimStack.ClassId), 0)
            layer = stack.GetMember(FBX.FbxCriteria.ObjectType(FBX.FbxAnimLayer.ClassId), 0)

            def walk(node):
                for prop, name in ((node.LclTranslation, "translate"), (node.LclRotation, "rotate"), (node.LclScaling, "scale")):
                    for axis in "XYZ":
                        curve = prop.GetCurve(layer, axis, False)
                        if curve is not None:
                            found[(node.GetName(), f"{name}_{axis.lower()}")] = typed(curve, FBX.FbxAnimCurve, FBX).KeyGetCount()
                curve = node.Visibility.GetCurve(layer, False)
                if curve is not None:
                    found[(node.GetName(), "visibility")] = typed(curve, FBX.FbxAnimCurve, FBX).KeyGetCount()
                for i in range(node.GetChildCount()):
                    walk(node.GetChild(i))

            walk(scene.GetRootNode())
        return found

    def test_a_file_holds_a_curves_own_keys_and_gives_them_back(self):
        clip, made = keyed()
        clip.save_fbx(self.path("curves.fbx"))
        counts = self.counts(self.path("curves.fbx"))
        for (node, key), curve in made.items():
            if (node, key) in counts:
                with self.subTest(node=node, key=key):
                    self.assertEqual(counts[(node, key)], len(curve.times))
        self.assertEqual(counts[("knee", "scale_y")], 41)  # rows alone: a key a row

        back  = ClipData.load_fbx(self.path("curves.fbx"))
        order = [[node.name for node in back.list].index(node.name) for node in clip.list]
        for name in ("translate", "rotate", "scale"):
            mine = np.asarray(getattr(clip.frames, name))
            with self.subTest(name):
                np.testing.assert_allclose(np.asarray(getattr(back.frames, name))[:, order], mine, rtol=0.0, atol=5e-4 * np.abs(mine).max())
        np.testing.assert_array_equal(back["prop"].visibility, clip["prop"].visibility)
        fine = np.arange(0.0, 40.0 + 1e-9, 0.125)
        for (node, key), curve in made.items():
            with self.subTest(node=node, key=key):
                held = back[node].curves[key]
                self.assertTrue(held.valid)
                np.testing.assert_allclose(held.times, curve.times, atol=1e-9)
                np.testing.assert_allclose(held.values, curve.values, rtol=1e-6, atol=1e-5)
                gap = np.abs(held.evaluate(fine) - curve.evaluate(fine)).max() / max(1.0, np.abs(curve.values).max())
                self.assertLess(gap, 5e-4 if curve.weighted else 5e-6)
                self.assertEqual((held.pre_infinity, held.post_infinity), (curve.pre_infinity, curve.post_infinity))
        self.assertNotIn("scale_y", back["knee"].curves)

        # a second trip changes nothing
        back.save_fbx(self.path("again.fbx"))
        self.assertEqual(self.counts(self.path("again.fbx")), counts)
        again = ClipData.load_fbx(self.path("again.fbx"))
        self.assertEqual(
            {node.name: sorted(again[node.name].curves) for node in again.list},
            {node.name: sorted(back[node.name].curves) for node in back.list},
        )

    def test_a_curve_that_is_not_valid_and_a_clip_with_none_are_keyed_a_row(self):
        clip, _ = keyed()
        clip["hip"].rotate_x = np.asarray(clip["hip"].rotate_x) + np.sin(np.arange(41.0))
        self.assertFalse(clip["hip"].curves["rotate_x"].valid)
        clip.save_fbx(self.path("stale.fbx"))
        self.assertEqual(self.counts(self.path("stale.fbx"))[("hip", "rotate_x")], 41)
        back = ClipData.load_fbx(self.path("stale.fbx"))
        np.testing.assert_allclose(back["hip"].rotate_x, clip["hip"].rotate_x, atol=1e-4)

        plain = clip.copy()
        plain.clear_curves()
        plain.save_fbx(self.path("plain.fbx"))
        self.assertLessEqual(set(self.counts(self.path("plain.fbx")).values()), {1, 41})
        self.assertEqual(len(ClipData.load_fbx(self.path("plain.fbx")).curves), 0)

    def test_a_whole_number_channel_is_keyed_as_its_curve_only_where_it_steps(self):
        clip                         = ClipData(legs(), frames=25, fps=24.0)
        clip["prop"].curves["count"] = AnimCurveData([2, 7, 3], [0, 12, 24])  # linear: rounded on every row
        clip["prop"].curves["on"]    = AnimCurveData([1, 0, 1], [0, 12, 24], tangents="step")
        clip.save_fbx(self.path("whole.fbx"))
        back = ClipData.load_fbx(self.path("whole.fbx"))
        np.testing.assert_array_equal(back["prop"].count, clip["prop"].count)
        np.testing.assert_array_equal(back["prop"].on, clip["prop"].on)
        self.assertNotIn("count", back["prop"].curves)
        self.assertEqual(back["prop"].curves["on"].values.tolist(), [1.0, 0.0, 1.0])

    def test_a_cut_whose_curves_hold_keys_outside_it_is_keyed_a_row(self):
        clip, _ = keyed()
        takes         = ClipList([clip.copy(), clip.frames[0:21].copy()])
        takes[1].take = "half"
        takes.save_fbx(self.path("takes.fbx"))
        back = ClipList.load_fbx(self.path("takes.fbx"))
        self.assertEqual([take.frame_count for take in back], [41, 21])
        self.assertGreater(sum(len(held) for held in back[0].curves.values()), 20)
        np.testing.assert_allclose(back[1]["hip"].rotate_x, takes[1]["hip"].rotate_x, atol=1e-4)


@unittest.skipIf(FBX is None, "needs the Autodesk FBX SDK")
class TestFbxTangentNames(_Files):
    """a curve's spline, clamped and auto tangents through an fbx file, on
    either backend: a file holds each as its keys' mode (auto, with its
    clamp, with its progressive clamp) and works the slopes out of it, and
    both backends write the same keys and give the same names back"""

    FIELDS = ("values", "times", "in_tangents", "out_tangents", "in_slopes", "out_slopes")

    def setUp(self):
        super().setUp()
        self.addCleanup(fbx_backend, fbx_backend("native"))

    def made(self) -> tuple:
        """a clip whose translate channels hold named curves, and the
        tangents each comes back with: its own, but where cgmath's clamp
        flattens a key whose neighbour is near and not level, which a
        file's clamp does not, and the key holds its slope as a number; a
        key held to the next one rules the left slope of the key it holds
        to, which takes its name"""
        clip  = ClipData(legs(), frames=41, fps=24.0, take="names")
        whole = [0, 10, 20, 30, 40]
        mixed = ["spline", "clamped", "auto", "auto", "spline"]
        held  = ["auto", "auto", "step", "auto", "auto"]
        made  = {
            ("root", "translate_x"): AnimCurveData([0.0, 5.0, 3.0, 3.0, 8.0], whole, tangents="spline"),
            ("root", "translate_y"): AnimCurveData([0.0, 2.0, 7.0, 4.0, 6.5], [0, 7, 20, 26, 40], tangents="clamped"),
            ("root", "translate_z"): AnimCurveData([0.0, 0.5, 10.0, 10.5, 11.0], whole, tangents="auto"),
            ("hip", "translate_x"):  AnimCurveData([1.0, 1.0, 4.0, 4.0, 2.0], whole, tangents="clamped"),
            ("hip", "translate_y"):  AnimCurveData([0.0, 3.0, 1.0, 4.0, 2.0], whole, tangents=mixed),
            ("hip", "translate_z"):  AnimCurveData(
                [0.0, 2.0, 5.0, 3.0, 6.0],
                whole,
                in_tangents  = ["spline", "spline", "linear", "auto", "auto"],
                out_tangents = ["spline", "linear", "auto", "auto", "auto"],
            ),
            ("knee", "translate_x"): AnimCurveData([0.0, 1.0, 1.03, 3.0, 5.0], whole, tangents="clamped"),
            ("knee", "translate_y"): AnimCurveData(
                [1.0, 2.0, 1.5, 3.0, 2.0],
                whole,
                in_tangents  = "auto",
                out_tangents = held,
            ),
        }
        names = {key: (curve.in_tangents.tolist(), curve.out_tangents.tolist()) for key, curve in made.items()}
        # a key whose neighbour is near and not level holds its slope as a number
        names[("knee", "translate_x")] = (["clamped", "fixed", "fixed", "clamped", "clamped"],) * 2
        # a key after a straight span holds its slopes as numbers: Maya gives a key's mode to both its sides
        names[("hip", "translate_z")] = (
            ["spline", "spline", "linear", "auto", "auto"],
            ["spline", "linear", "fixed", "auto", "auto"],
        )
        # the side a held key reaches is flat, as a file reads it
        names[("knee", "translate_y")] = (["auto", "auto", "auto", "flat", "auto"], held)
        for (node, key), curve in made.items():
            clip[node].curves[key] = curve
        return clip, made, names

    def assertSameCurve(self, got: AnimCurveData, want: AnimCurveData):
        for field in self.FIELDS:
            np.testing.assert_array_equal(getattr(got, field), getattr(want, field), err_msg=field)

    def keys(self, path: str) -> list:
        """each curve of a file: its values, its keys' flags and their four numbers, as stored"""
        found = []
        for record in records.read_file(path).first("Objects").all("AnimationCurve"):
            found.append((
                np.asarray(record.array("KeyValueFloat"), dtype=np.float32).tobytes(),
                np.repeat(record.array("KeyAttrFlags"), record.array("KeyAttrRefCount")).astype(np.int32).tobytes(),
                np.asarray(record.array("KeyAttrDataFloat"), dtype=np.float32).tobytes(),
            ))
        return sorted(found)

    def test_a_named_tangent_comes_back_by_its_name_on_either_backend(self):
        clip, made, names = self.made()
        loads = []
        for writer in ("sdk", "native"):
            fbx_backend(writer)
            clip.save_fbx(self.path(f"{writer}.fbx"))
            for reader in ("sdk", "native"):
                fbx_backend(reader)
                back = ClipData.load_fbx(self.path(f"{writer}.fbx"))
                loads.append(back)
                for (node, key), curve in made.items():
                    with self.subTest(writer=writer, reader=reader, node=node, key=key):
                        held = back[node].curves[key]
                        self.assertEqual((held.in_tangents.tolist(), held.out_tangents.tolist()), names[(node, key)])
                        np.testing.assert_allclose(held.in_slopes, curve.in_slopes, rtol=0.0, atol=1e-5)
                        np.testing.assert_allclose(held.out_slopes, curve.out_slopes, rtol=0.0, atol=1e-5)
        for back in loads[1:]:
            for node, key in made:
                with self.subTest(node=node, key=key):
                    self.assertSameCurve(back[node].curves[key], loads[0][node].curves[key])

        # the same keys either way, each named key holding its mode and no slope
        sdk = self.keys(self.path("sdk.fbx"))
        self.assertEqual(sdk, self.keys(self.path("native.fbx")))
        held = {values: (flags, data) for values, flags, data in sdk}
        for key, mode in (("translate_x", 0x2100), ("translate_y", 0x3100), ("translate_z", 0x6100)):
            flags, data = held[np.asarray(made[("root", key)].values, dtype=np.float32).tobytes()]
            self.assertEqual(set((np.frombuffer(flags, dtype=np.int32) & 0x7F00).tolist()), {mode}, key)
            self.assertFalse(np.frombuffer(data, dtype=np.float32).reshape(-1, 4)[:, :2].any())

    def test_a_second_trip_keeps_the_names(self):
        clip, made, _ = self.made()
        for backend in ("sdk", "native"):
            fbx_backend(backend)
            clip.save_fbx(self.path("first.fbx"))
            back = ClipData.load_fbx(self.path("first.fbx"))
            back.save_fbx(self.path("second.fbx"))
            again = ClipData.load_fbx(self.path("second.fbx"))
            for node, key in made:
                with self.subTest(backend=backend, node=node, key=key):
                    self.assertSameCurve(again[node].curves[key], back[node].curves[key])

    def test_a_key_after_a_straight_span_holds_no_mode(self):
        # Maya gives a key's mode to both its sides: a named key after a straight span would bend the span there
        clip = ClipData(legs(), frames=41, fps=24.0, take="lines")
        curve = AnimCurveData(
            [0.0, 2.0, 5.0, 3.0, 6.0],
            [0, 10, 20, 30, 40],
            in_tangents  = ["auto", "auto", "linear", "auto", "auto"],
            out_tangents = ["auto", "linear", "auto", "auto", "auto"],
        )
        clip["hip"].curves["translate_z"] = curve
        for writer in ("sdk", "native"):
            fbx_backend(writer)
            clip.save_fbx(self.path(f"{writer}.fbx"))
            held = [
                np.repeat(record.array("KeyAttrFlags"), record.array("KeyAttrRefCount")).tolist()
                for record in records.read_file(self.path(f"{writer}.fbx")).first("Objects").all("AnimationCurve")
                if len(record.array("KeyTime")) == 5
            ]
            with self.subTest(writer=writer):
                # auto, a straight span, a cubic key holding its own slopes, auto, auto
                self.assertEqual(held, [[0x6108, 0xC04, 0xC08, 0x6108, 0x6108]])
                back = ClipData.load_fbx(self.path(f"{writer}.fbx"))["hip"].curves["translate_z"]
                np.testing.assert_allclose(back.in_slopes, curve.in_slopes, rtol=0.0, atol=1e-5)
                np.testing.assert_allclose(back.out_slopes, curve.out_slopes, rtol=0.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
