"""The frame each row of a clip sits on, and what a clip reads between two
rows and past them.

A clip built from a frame count holds a row a whole frame, as it always
did. ``ClipData(rig, frames=[0, 8, 24])`` puts its rows on any frames, and
``clip.sample()``, ``clip.at()`` and ``clip.resample()`` read between them:
a straight line by default, the row before for a ``"step"`` clip, rotate
along the shorter arc for ``rotate_interpolation`` ``"quaternion"``.
``pre_infinity`` and ``post_infinity`` say what lies before the first row
and after the last, as Maya names a curve's infinity. The numbers a cycle,
an oscillation and a linear infinity are checked against are the fbx sdk's
own (2020.3.10), measured once on the same keys. The FBX tests need the
Autodesk SDK.
"""

import copy
import os
import pathlib
import pickle
import tempfile
import unittest

import numpy as np
from cgmath._tests.test_skeleton_fbx import _Files
from cgmath._tests.test_views import chain, walk
from cgmath.formats import load_fbx, save_fbx
from cgmath.formats._fbx_io import load_sdk, open_fbx, typed
from cgmath.hierarchy import ClipData, ClipList, HierarchyData, TransformData
from cgmath.render.scene import _whole_frames
from cgmath.transforms import euler_slerp

FBX = load_sdk()

# what a clip saves beside its nodes when it holds any of them
TIME_KEYS  = ("frame_numbers", "interpolation", "rotate_interpolation", "pre_infinity", "post_infinity")

INFINITIES = ("constant", "linear", "cycle", "cycle_relative", "oscillate")

# one channel keyed 0 at frame 0, 8 at frame 8 and 40 at frame 24, read on
# FAR by the fbx sdk under each extrapolation, both sides alike
FAR = (-48, -28, -24, -4, 0, 4, 8, 16, 24, 28, 32, 48, 52, 72)
SDK = {
    "constant":       (0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 8.0, 24.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0),
    "linear":         (-48.0, -28.0, -24.0, -4.0, 0.0, 4.0, 8.0, 24.0, 40.0, 48.0, 56.0, 88.0, 96.0, 136.0),
    "cycle":          (40.0, 32.0, 40.0, 32.0, 0.0, 4.0, 8.0, 24.0, 40.0, 4.0, 8.0, 0.0, 4.0, 0.0),
    "cycle_relative": (-80.0, -48.0, -40.0, -8.0, 0.0, 4.0, 8.0, 24.0, 40.0, 44.0, 48.0, 80.0, 84.0, 120.0),
    "oscillate":      (0.0, 32.0, 40.0, 4.0, 0.0, 4.0, 8.0, 24.0, 40.0, 32.0, 24.0, 0.0, 4.0, 40.0),
}

# the user channels keyed() animates on the spine, the vector aside
USERS = ("weight", "count", "on", "mode")


def keyed(numbers=(0, 8, 24), users: bool = True, **settings) -> ClipData:
    """:func:`chain` with a row on each of ``numbers``: every node's
    translate, rotate and scale its own values on every row (a scale the
    same on the three axes, the only one an fbx file takes on a node with
    children), 'props' shown on every other row and, with ``users``, a
    float, a vector, a long, a bool and an enum animated on the spine.
    ``settings`` are set on the clip"""
    rig = chain()
    if users:
        spine = rig["spine"]
        spine.add_user_attribute("weight", 0.5,  attribute_type="double")
        spine.add_user_attribute("count",  3,    attribute_type="long")
        spine.add_user_attribute("on",     True, attribute_type="bool")
        spine.add_user_attribute("mode", 1, attribute_type="enum", enum_names="a:b:c")
        attrs        = spine.user_defined_attributes
        attrs["aim"] = {"attributeType": "double3", "numberOfChildren": 3, "keyable": True, "channel_box": False}
        for suffix in "012":
            attrs["aim" + suffix] = {
                "attributeType": "double",
                "value":         0.0,
                "parent":        "aim",
                "keyable":       True,
                "channel_box":   False,
            }

    rng  = np.random.default_rng(11)
    clip = ClipData(rig, frames=list(numbers), fps=24.0, take="keyed")
    count, nodes   = clip.frame_count, len(clip)
    clip.translate = rng.normal(scale=10.0, size=(count, nodes, 3))
    clip.rotate    = rng.normal(scale=40.0, size=(count, nodes, 3))
    clip.scale     = np.repeat(rng.uniform(0.5, 2.0, size=(count, nodes, 1)), 3, axis=2)

    clip["props"].visibility = np.arange(count) % 2 == 0
    if users:
        clip["spine"].weight = rng.normal(size=count)
        clip["spine"].aim    = rng.normal(size=(count, 3))
        clip["spine"].count  = np.arange(count) * 3
        clip["spine"].on     = np.arange(count) % 2 == 1
        clip["spine"].mode   = np.arange(count) % 3
    for name, value in settings.items():
        setattr(clip, name, value)
    return clip


def ramp(**settings) -> ClipData:
    """one node whose translate x is 0, 8 and 40 on frames 0, 8 and 24: the
    keys :data:`SDK` was measured on"""
    clip             = ClipData(HierarchyData([TransformData("a")]), frames=[0, 8, 24])
    clip.translate_x = np.array([[0.0], [8.0], [40.0]])
    for name, value in settings.items():
        setattr(clip, name, value)
    return clip


def user(clip, name) -> np.ndarray:
    """the spine's rows of the user channel ``name``, (F, 1) or (F, 3)"""
    return np.asarray(clip.user_channels[clip["spine"].uuid][name])


def straight(numbers, rows, asked) -> np.ndarray:
    """``rows`` (F, ...) read on ``asked`` along straight lines, by
    np.interp one column at a time"""
    rows = np.asarray(rows, dtype=float)
    flat = rows.reshape(len(rows), -1)
    out  = np.stack([np.interp(asked, numbers, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape((len(asked),) + rows.shape[1:])


def time_of(clip) -> tuple:
    return clip.interpolation, clip.rotate_interpolation, clip.pre_infinity, clip.post_infinity


class TestFrameNumbers(unittest.TestCase):
    def test_a_frame_count_puts_a_row_on_every_whole_frame(self):
        clip = ClipData(chain(), frames=4, start_frame=1001, fps=30.0)
        np.testing.assert_array_equal(clip.frame_numbers, [1001.0, 1002.0, 1003.0, 1004.0])
        self.assertEqual(clip.frame_numbers.dtype, np.float64)
        self.assertEqual((clip.start_frame, clip.end_frame), (1001, 1004))
        self.assertIs(type(clip.start_frame), int)
        self.assertIs(type(clip.end_frame), int)
        np.testing.assert_array_equal(clip.times, np.array([1001, 1002, 1003, 1004]) / 30.0)
        self.assertEqual(time_of(clip), ("linear", "euler", "constant", "constant"))
        # the numbers are read, never written through
        with self.assertRaises(ValueError):
            clip.frame_numbers[0] = 5.0
        # and a clip that holds no other time saves as one did before it held any
        for key in TIME_KEYS:
            self.assertNotIn(key, clip.to_dict())

    def test_frames_given_as_numbers_put_each_row_on_its_frame(self):
        clip = ClipData(chain(), frames=[0, 8, 24], fps=24.0)
        self.assertEqual(clip.frame_count, 3)
        np.testing.assert_array_equal(clip.frame_numbers, [0.0, 8.0, 24.0])
        self.assertEqual((clip.start_frame, clip.end_frame), (0, 24))
        np.testing.assert_array_equal(clip.times, [0.0, 8.0 / 24.0, 1.0])
        self.assertEqual(clip.translate.shape, (3, 6, 3))
        # a frame need not be whole, and then its number is a float
        between = ClipData(chain(), frames=np.array([0.5, 1.25, 7.0]))
        np.testing.assert_array_equal(between.frame_numbers, [0.5, 1.25, 7.0])
        self.assertEqual((between.start_frame, between.end_frame), (0.5, 7))
        self.assertIs(type(between.start_frame), float)
        self.assertIs(type(between.end_frame), int)
        # whole frames one after the other are a frame count from a start frame
        rig   = chain()
        plain = ClipData(rig, frames=[5, 6, 7])
        self.assertEqual((plain.start_frame, plain.end_frame, plain.frame_count), (5, 7, 3))
        self.assertNotIn("frame_numbers", plain.to_dict())
        self.assertEqual(plain, ClipData(rig, frames=3, start_frame=5))
        # a count is a count still, whatever kind of whole number it is
        self.assertEqual(ClipData(chain(), frames=np.int64(3)).frame_count, 3)

    def test_frames_that_are_no_rising_numbers_are_refused(self):
        for frames, error, text in (
            ([0, 8, 8], ValueError, "rise from one row to the next"),
            ([0, 8, 4], ValueError, "rise from one row to the next"),
            ([], ValueError, "at least one"),
            ([0.0, np.nan], ValueError, "finite"),
            ([0.0, np.inf], ValueError, "finite"),
            (["a", "b"], TypeError, "numbers"),
        ):
            with self.subTest(frames=frames):
                with self.assertRaisesRegex(error, text):
                    ClipData(chain(), frames=frames)
        # the first row's number is the start frame: another one is refused
        with self.assertRaisesRegex(ValueError, "leave start_frame out"):
            ClipData(chain(), frames=[2, 8, 24], start_frame=10)
        self.assertEqual(ClipData(chain(), frames=[2, 8, 24], start_frame=2).start_frame, 2)

    def test_the_numbers_are_set_on_the_clip(self):
        clip               = walk(4)
        rows               = np.array(clip.translate)
        clip.frame_numbers = [0, 2.5, 6, 20]
        np.testing.assert_array_equal(clip.frame_numbers, [0.0, 2.5, 6.0, 20.0])
        self.assertEqual((clip.start_frame, clip.end_frame, clip.frame_count), (0, 20, 4))
        np.testing.assert_array_equal(clip.translate, rows)  # the rows are the rows still
        # the start frame moves every row with the first
        clip.start_frame = 10
        np.testing.assert_array_equal(clip.frame_numbers, [10.0, 12.5, 16.0, 30.0])
        # None puts the rows back on whole frames from the start frame
        clip.frame_numbers = None
        np.testing.assert_array_equal(clip.frame_numbers, [10.0, 11.0, 12.0, 13.0])
        for value, text in (([0, 1, 2], "4 rows take 4 frame numbers, got 3"), ([0, 1, 1, 2], "rise"), (5.0, "one a row")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, text):
                    clip.frame_numbers = value
        np.testing.assert_array_equal(clip.frame_numbers, [10.0, 11.0, 12.0, 13.0])

    def test_the_time_is_the_clips_not_a_parts(self):
        clip = keyed()
        for part in (clip.frames[1:], clip[1:3], clip["spine"], clip.match("s*")):
            np.testing.assert_array_equal(part.frame_numbers[-1:], [24.0])
            self.assertEqual(time_of(part), ("linear", "euler", "constant", "constant"))
            for name, value in (
                ("frame_numbers", list(part.frame_numbers)),
                ("interpolation", "step"),
                ("rotate_interpolation", "quaternion"),
                ("pre_infinity", "cycle"),
                ("post_infinity", "cycle"),
            ):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(AttributeError, f"{name} is the clip's"):
                        setattr(part, name, value)
        self.assertEqual(time_of(clip), ("linear", "euler", "constant", "constant"))

    def test_a_name_that_is_no_kind_is_refused(self):
        clip = walk()
        for name, value in (
            ("interpolation", "spline"),
            ("interpolation", None),
            ("rotate_interpolation", "slerp"),
            ("pre_infinity", "loop"),
            ("post_infinity", "cycleRelative"),
        ):
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, f"{name} is one of"):
                    setattr(clip, name, value)
        for name in INFINITIES:
            clip.pre_infinity = clip.post_infinity = name
            self.assertEqual((clip.pre_infinity, clip.post_infinity), (name, name))

    def test_a_pick_of_frames_keeps_each_rows_number(self):
        clip = keyed((0, 3, 4, 10, 24))
        np.testing.assert_array_equal(clip.frames[1:4].frame_numbers, [3.0, 4.0, 10.0])
        self.assertEqual((clip.frames[1:4].start_frame, clip.frames[1:4].end_frame), (3, 10))
        np.testing.assert_array_equal(clip.frames[::2].frame_numbers,         [0.0, 4.0, 24.0])
        np.testing.assert_array_equal(clip["spine"].frames[2:].frame_numbers, [4.0, 10.0, 24.0])
        np.testing.assert_array_equal(clip[1:3].frames[:2].times,             np.array([0.0, 3.0]) / 24.0)
        # frames picked backward start on their first row's frame and run on by the same steps
        np.testing.assert_array_equal(clip.frames[::-1].frame_numbers, [24.0, 38.0, 44.0, 45.0, 48.0])
        # and a copy of a pick holds what the pick said
        for query in (slice(1, 4), slice(None, None, 2), slice(None, None, -1), slice(3, None)):
            with self.subTest(query=query):
                cut = clip.frames[query].copy()
                np.testing.assert_array_equal(cut.frame_numbers, clip.frames[query].frame_numbers)
                np.testing.assert_array_equal(cut.translate, np.asarray(clip.translate)[query])

    def test_a_pick_of_a_row_a_frame_is_as_it_was_but_for_a_stride(self):
        clip             = walk(6)
        clip.start_frame = 100
        for query, numbers in (
            (slice(2, 5), [102.0, 103.0, 104.0]),
            (slice(None, None, -1), [105.0, 106.0, 107.0, 108.0, 109.0, 110.0]),
            (slice(4, 1, -1), [104.0, 105.0, 106.0]),
            (slice(None, None, 2), [100.0, 102.0, 104.0]),  # each row its own frame, where it read 100, 101, 102
            (slice(1, None, 3), [101.0, 104.0]),
        ):
            with self.subTest(query=query):
                part = clip.frames[query]
                np.testing.assert_array_equal(part.frame_numbers, numbers)
                self.assertEqual((part.start_frame, part.end_frame), (int(numbers[0]), int(numbers[-1])))
                self.assertIs(type(part.start_frame), int)
                np.testing.assert_array_equal(part.copy().frame_numbers, numbers)
        # a pick of no frame starts where the clip does, as it did
        self.assertEqual((clip.frames[2:2].start_frame, clip.frames[2:2].frame_count), (100, 0))

    def test_a_copy_and_a_delta_keep_the_time(self):
        clip = keyed(
            (0, 3, 4, 10, 24),
            interpolation        = "step",
            rotate_interpolation = "quaternion",
            pre_infinity         = "cycle",
            post_infinity        = "oscillate",
        )
        rest = chain()
        made = {
            "copy()": clip.copy(),
            "copy.copy": copy.copy(clip),
            "copy.deepcopy": copy.deepcopy(clip),
            "pickle": pickle.loads(pickle.dumps(clip)),
            "get_delta": clip.get_delta(rest),
            "clip - rest": clip - rest,
            "add_delta": clip.get_delta(rest).add_delta(rest),
            "a selection's delta": clip.match("s*", "n*").get_delta(rest, by="name"),
            "a selection's copy": clip[1:3].copy(),
            "sample": clip.sample([0, 3, 4, 10, 24]),
        }
        for label, other in made.items():
            with self.subTest(label):
                np.testing.assert_array_equal(other.frame_numbers, [0.0, 3.0, 4.0, 10.0, 24.0])
                self.assertEqual(time_of(other), ("step", "quaternion", "cycle", "oscillate"))
        in_place = clip.copy()
        in_place -= rest
        np.testing.assert_array_equal(in_place.frame_numbers, [0.0, 3.0, 4.0, 10.0, 24.0])
        self.assertEqual(in_place.post_infinity, "oscillate")

    def test_two_clips_are_equal_when_their_time_is(self):
        clip = keyed()
        self.assertEqual(clip, clip.copy())
        for name, value in (
            ("frame_numbers", [0, 9, 24]),
            ("frame_numbers", None),
            ("interpolation", "step"),
            ("rotate_interpolation", "quaternion"),
            ("pre_infinity", "cycle"),
            ("post_infinity", "linear"),
        ):
            with self.subTest(name=name, value=value):
                other = clip.copy()
                setattr(other, name, value)
                self.assertNotEqual(clip, other)

    def test_from_poses_takes_a_frame_a_pose(self):
        poses                      = [chain(), chain(), chain()]
        poses[1]["spine"].rotate_x = 20.0
        poses[2]["spine"].rotate_x = 50.0
        clip                       = ClipData.from_poses(poses, frames=[1, 5, 6.5], fps=30.0)
        np.testing.assert_array_equal(clip.frame_numbers, [1.0, 5.0, 6.5])
        np.testing.assert_array_equal(clip["spine"].rotate_x, [5.0, 20.0, 50.0])
        self.assertEqual(float(clip.at(3)["spine"].rotate[0]), 12.5)
        with self.assertRaisesRegex(ValueError, "3 rows take 3 frame numbers, got 2"):
            ClipData.from_poses(poses, frames=[1, 5])
        self.assertEqual(ClipData.from_poses(poses, start_frame=7).start_frame, 7)


class TestSaved(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_a_clip_saves_its_time_and_reads_it_back(self):
        clip = keyed(
            (0, 2.5, 8, 24),
            interpolation        = "step",
            rotate_interpolation = "quaternion",
            pre_infinity         = "cycle_relative",
            post_infinity        = "oscillate",
        )
        tree = clip.to_dict()
        np.testing.assert_array_equal(tree["frame_numbers"], [0.0, 2.5, 8.0, 24.0])
        self.assertEqual(
            (tree["interpolation"], tree["rotate_interpolation"], tree["pre_infinity"], tree["post_infinity"]),
            ("step", "quaternion", "cycle_relative", "oscillate"),
        )
        routes = {
            "dict":  ClipData.from_dict(tree),
            "json":  ClipData.from_json(clip.to_json()),
            "bytes": ClipData.from_bytes(clip.to_bytes()),
        }
        for name, save, load in (
            ("clip.npz", "save", "load"),
            ("npz.npz", "save_npz", "load_npz"),
            ("json.json", "save_json", "load_json"),
            ("pickle.pkl", "save_pickle", "load_pickle"),
        ):
            path = os.path.join(self.tmp.name, name)
            getattr(clip, save)(path)
            routes[name] = getattr(ClipData, load)(path)
        for label, back in routes.items():
            with self.subTest(label):
                self.assertEqual(back, clip)
                np.testing.assert_array_equal(back.frame_numbers, [0.0, 2.5, 8.0, 24.0])
                self.assertEqual(back.frame_numbers.dtype, np.float64)
                self.assertEqual(time_of(back), ("step", "quaternion", "cycle_relative", "oscillate"))
                self.assertEqual((back.start_frame, back.end_frame), (0, 24))

    def test_only_what_differs_from_a_row_a_frame_is_saved(self):
        clip = walk()
        self.assertEqual([key for key in TIME_KEYS if key in clip.to_dict()], [])
        clip.post_infinity = "cycle"
        self.assertEqual([key for key in TIME_KEYS if key in clip.to_dict()], ["post_infinity"])
        clip.frame_numbers = np.arange(6) * 2
        self.assertEqual([key for key in TIME_KEYS if key in clip.to_dict()], ["frame_numbers", "post_infinity"])
        # start_frame is saved beside them still, the whole frame at or before the first row
        clip.frame_numbers = np.arange(6) * 2 + 3.5
        self.assertEqual(clip.to_dict()["start_frame"], 3)

    def test_a_file_whose_time_is_wrong_is_refused(self):
        clip = keyed()
        for key, value, text in (
            ("frame_numbers", [0.0, 8.0], "frame_numbers: 3 rows take 3 frame numbers, got 2"),
            ("frame_numbers", [0.0, 8.0, 8.0], "frame_numbers: frame numbers rise"),
            ("interpolation", "spline", "interpolation is one of"),
            ("pre_infinity", "loop", "pre_infinity is one of"),
        ):
            with self.subTest(key=key, value=value):
                tree      = clip.to_dict()
                tree[key] = value
                with self.assertRaisesRegex(ValueError, text):
                    ClipData.from_dict(tree)

    def test_a_list_of_takes_passes_the_time_on(self):
        a, b  = keyed((0, 8, 24)), keyed((0, 1, 2, 3))
        clips = ClipList([a, b])
        np.testing.assert_array_equal(clips.frame_numbers[0], [0.0, 8.0, 24.0])
        np.testing.assert_array_equal(clips.frame_numbers[1], [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(list(clips.interpolation), ["linear", "linear"])
        clips.interpolation        = "step"
        clips.pre_infinity         = "cycle"
        clips.post_infinity        = "oscillate"
        clips.rotate_interpolation = "quaternion"
        for clip in (a, b):
            self.assertEqual(time_of(clip), ("step", "quaternion", "cycle", "oscillate"))
        # every take or none: a name one take refuses changes no take
        with self.assertRaisesRegex(ValueError, "post_infinity is one of"):
            clips.post_infinity = "loop"
        self.assertEqual(list(clips.post_infinity), ["oscillate", "oscillate"])
        # numbers that fit one take alone change none
        with self.assertRaises(ValueError):
            clips.frame_numbers = [0, 4, 9]
        np.testing.assert_array_equal(a.frame_numbers, [0.0, 8.0, 24.0])
        np.testing.assert_array_equal(b.frame_numbers, [0.0, 1.0, 2.0, 3.0])
        # a save keeps each take's own
        back = ClipList.from_dict(clips.to_dict())
        self.assertEqual(back, clips)
        np.testing.assert_array_equal(back[0].frame_numbers, [0.0, 8.0, 24.0])
        self.assertEqual(list(back.pre_infinity), ["cycle", "cycle"])

    def test_a_list_of_takes_samples_every_take(self):
        a, b  = keyed((0, 8, 24)), keyed((2, 3, 4, 5))
        clips        = ClipList([a, b])
        clips.active = 1
        whole        = clips.sample()
        self.assertIsInstance(whole, ClipList)
        self.assertEqual(list(whole.frame_count), [25, 4])
        self.assertEqual(whole._active, 1)
        self.assertEqual(whole[0], a.sample())
        picked = clips.sample([2, 2.5, 3])
        self.assertEqual(list(picked.frame_count), [3, 3])
        fast = clips.resample(48.0)
        self.assertEqual(list(fast.fps),       [48.0, 48.0])
        self.assertEqual(list(fast.end_frame), [48, 10])
        self.assertEqual(fast._active,         1)
        self.assertEqual(list(clips.fps),      [24.0, 24.0])


class TestBetweenRows(unittest.TestCase):
    def test_a_frame_on_a_row_is_that_row_bit_for_bit(self):
        for settings in (
            {},
            {"interpolation": "step"},
            {"rotate_interpolation": "quaternion"},
            {"pre_infinity": "cycle_relative", "post_infinity": "cycle_relative"},
            {"pre_infinity": "linear", "post_infinity": "oscillate"},
        ):
            with self.subTest(settings=settings):
                clip = keyed((0, 2.5, 8, 24), **settings)
                same = clip.sample(clip.frame_numbers)
                for channel in ("translate", "rotate", "scale", "rotate_axis", "joint_orient", "shear", "visibility"):
                    np.testing.assert_array_equal(getattr(same, channel), getattr(clip, channel), err_msg=channel)
                for name in USERS + ("aim",):
                    np.testing.assert_array_equal(user(same, name), user(clip, name), err_msg=name)
                self.assertEqual(same, clip)
                self.assertIsNot(same, clip)

    def test_the_sample_of_a_row_a_frame_is_the_clip(self):
        clip             = walk()
        clip.start_frame = 1001
        whole            = clip.sample()
        self.assertEqual(whole, clip)
        self.assertFalse(whole.is_view)
        np.testing.assert_array_equal(whole.rotate, clip.rotate)
        # a clip of its own: a write to it stays out of the clip
        whole.translate_x = 99.0
        self.assertFalse(np.any(np.asarray(clip.translate)[..., 0] == 99.0))

    def test_between_two_rows_it_is_a_straight_line(self):
        clip    = keyed((0, 2.5, 8, 24))
        numbers = np.array([0.0, 2.5, 8.0, 24.0])
        asked   = np.array([0.0, 1.0, 2.0, 2.5, 3.0, 7.75, 8.0, 12.0, 23.5, 24.0])
        got     = clip.sample(asked)
        np.testing.assert_array_equal(got.frame_numbers, asked)
        for channel in ("translate", "rotate", "scale"):
            want = straight(numbers, getattr(clip, channel), asked)
            np.testing.assert_allclose(getattr(got, channel), want, rtol=0, atol=1e-12, err_msg=channel)
        for name in ("weight", "aim"):
            np.testing.assert_allclose(user(got, name), straight(numbers, user(clip, name), asked), rtol=0, atol=1e-12)
        # a channel held still is still
        for channel in ("rotate_axis", "joint_orient", "shear"):
            still = np.broadcast_to(np.asarray(getattr(clip, channel))[:1], (10, 6, 3))
            np.testing.assert_array_equal(getattr(got, channel), still, err_msg=channel)

    def test_no_argument_is_every_whole_frame(self):
        clip  = keyed((0, 8, 24))
        whole = clip.sample()
        self.assertEqual((whole.frame_count, whole.start_frame, whole.end_frame), (25, 0, 24))
        self.assertNotIn("frame_numbers", whole.to_dict())  # a row a frame, as a frame count gives
        want = straight([0.0, 8.0, 24.0], clip.translate, np.arange(25.0))
        np.testing.assert_allclose(whole.translate, want, rtol=0, atol=1e-12)
        self.assertEqual((whole.fps, whole.take), (clip.fps, clip.take))
        # rows that start and end between two frames: from the whole frame at
        # or before the first to the one at or after the last
        loose = keyed((0.5, 3, 6.25)).sample()
        self.assertEqual((loose.start_frame, loose.end_frame, loose.frame_count), (0, 7, 8))

    def test_a_step_clip_holds_the_row_before(self):
        clip  = keyed((0, 2.5, 8, 24), interpolation="step")
        asked = np.array([0.0, 2.0, 2.5, 7.999, 8.0, 23.0, 24.0])
        rows  = [0, 0, 1, 1, 2, 2, 3]
        got   = clip.sample(asked)
        for channel in ("translate", "rotate", "scale", "visibility"):
            np.testing.assert_array_equal(getattr(got, channel), np.asarray(getattr(clip, channel))[rows], err_msg=channel)
        for name in USERS + ("aim",):
            np.testing.assert_array_equal(user(got, name), user(clip, name)[rows], err_msg=name)

    def test_what_holds_a_whole_number_holds_its_row(self):
        clip  = keyed((0, 2.5, 8, 24))
        asked = np.array([0.0, 2.0, 2.5, 7.999, 8.0, 23.0, 24.0])
        rows  = [0, 0, 1, 1, 2, 2, 3]
        got   = clip.sample(asked)
        np.testing.assert_array_equal(got.visibility, np.asarray(clip.visibility)[rows])
        for name in ("count", "on", "mode"):
            np.testing.assert_array_equal(user(got, name), user(clip, name)[rows], err_msg=name)
        # and a float beside them runs between its rows
        self.assertFalse(np.array_equal(user(got, "weight"), user(clip, "weight")[rows]))

    def test_rotate_takes_the_shorter_arc_when_asked(self):
        rig                      = chain()
        rig["neck"].rotate_order = 3
        rig["head"].rotate_order = 5
        clip                     = ClipData(rig, frames=[0, 10])
        clip.rotate              = np.array([[[0.0, 0.0, 0.0]] * 6, [[350.0, 0.0, 0.0]] * 6])

        clip["neck"].rotate = np.array([[10.0, 20.0, 30.0], [80.0, -40.0, 100.0]])
        clip["head"].rotate = np.array([[-20.0, 60.0, 5.0], [45.0, 10.0, -70.0]])
        # axis by axis, the long way round
        np.testing.assert_array_equal(clip.at(5)["spine"].rotate, [175.0, 0.0, 0.0])
        clip.rotate_interpolation = "quaternion"
        np.testing.assert_allclose(clip.at(5)["spine"].rotate, [-5.0, 0.0, 0.0], rtol=0, atol=1e-9)
        got = clip.sample([0, 2.5, 5, 10])
        np.testing.assert_array_equal(np.asarray(got.rotate)[[0, 3]], clip.rotate)  # a row is the row
        for name, order in (("spine", 0), ("neck", 3), ("head", 5)):
            with self.subTest(name):
                a, b  = np.radians(np.asarray(clip[name].rotate))
                read  = np.radians(np.asarray(got[name].rotate)[1:3])
                want  = euler_slerp(np.array([a, a]), np.array([b, b]), np.array([0.25, 0.5]), order, order, order)
                turns = np.degrees(read - want) / 360.0  # the same rotation: whole turns apart at most
                np.testing.assert_allclose(turns, np.round(turns), rtol=0, atol=1e-9)
        # a step clip holds, whatever its rotate says
        clip.interpolation = "step"
        np.testing.assert_array_equal(clip.at(5)["spine"].rotate, [0.0, 0.0, 0.0])

    def test_at_on_a_row_is_live_and_between_rows_a_pose_of_its_own(self):
        clip = keyed((0, 8, 24))
        on   = clip.at(8)
        self.assertTrue(on.is_view)
        self.assertIs(on.owner, clip)
        self.assertIs(on, clip.frames[1])
        between = clip.at(12)
        self.assertEqual((type(between), between.is_view), (HierarchyData, False))
        self.assertIsNone(between.owner)
        self.assertEqual([node.name for node in between], [node.name for node in clip])
        self.assertEqual([node.parent_name for node in between], [node.parent_name for node in clip])
        row = clip.sample([12])
        np.testing.assert_array_equal(np.array([node.translate for node in between]), np.asarray(row.translate)[0])
        np.testing.assert_array_equal(np.array([node.rotate for node in between]), np.asarray(row.rotate)[0])
        np.testing.assert_array_equal(np.array([node.scale for node in between]), np.asarray(row.scale)[0])
        np.testing.assert_array_equal(between.world_matrix, np.asarray(row.world_matrix)[0])
        self.assertEqual(float(between["spine"].weight), float(user(row, "weight")[0, 0]))
        self.assertEqual([between["spine"].count, between["spine"].on], [3, True])  # the row before: frame 8's
        self.assertEqual(bool(between["props"].visibility), False)
        # a write to it stays out of the clip
        kept                         = np.array(clip.translate)
        between["spine"].translate_x = 1234.0
        np.testing.assert_array_equal(clip.translate, kept)
        self.assertIsNot(clip.at(12), between)

    def test_at_between_the_frames_of_a_row_a_frame_blends_them(self):
        clip             = walk(6)
        clip.start_frame = 10
        pose             = clip.at(12.4)
        self.assertFalse(pose.is_view)
        turn = np.asarray(clip["spine"].rotate_x)
        self.assertAlmostEqual(float(pose["spine"].rotate[0]), 0.6 * turn[2] + 0.4 * turn[3], places=12)
        # a whole frame is live, as it was, and so is a frame past either end
        for number, row in ((12, 2), (12.0, 2), (10, 0), (15, 5), (-50, 0), (9.5, 0), (15.5, 5), (99, 5)):
            with self.subTest(number=number):
                self.assertIs(clip.at(number), clip.frames[row])

    def test_at_on_a_part_reads_the_part(self):
        clip = keyed((0, 8, 24))
        # a node, on every frame
        self.assertIs(clip["spine"].at(8), clip.frames[1]["spine"])
        node = clip["spine"].at(12)
        self.assertIsInstance(node, TransformData)
        np.testing.assert_array_equal(node.translate, np.asarray(clip.sample([12])["spine"].translate)[0])
        # a pick of nodes: those nodes, under the parents they have
        part = clip.match("spine", "arm")
        self.assertIs(part.at(8).owner, clip.frames[1])  # on a row: that row, live
        picked = part.at(12)
        self.assertEqual([n.name for n in picked], ["spine", "arm"])
        self.assertTrue(picked.is_view)
        self.assertFalse(picked.owner.is_view)           # between two: a pose of its own
        np.testing.assert_array_equal(picked.world_matrix, np.asarray(clip.sample([12]).world_matrix)[0][[2, 5]])
        # a pick of frames ends where it ends
        late = clip.frames[1:]
        self.assertIs(late.at(0), clip.frames[1])
        np.testing.assert_array_equal(late.at(16)["arm"].translate, np.asarray(clip.sample([16])["arm"].translate)[0])

    def test_one_row_is_held_everywhere(self):
        for kind in INFINITIES:
            with self.subTest(kind):
                clip              = ClipData(chain(), frames=[5], fps=24.0)
                clip.pre_infinity = clip.post_infinity = kind
                self.assertIs(clip.at(-3), clip.frames[0])
                self.assertIs(clip.at(40.5), clip.frames[0])
                got = clip.sample([-3, 5, 40.5])
                np.testing.assert_array_equal(got.translate, np.broadcast_to(np.asarray(clip.translate), (3, 6, 3)))

    def test_a_clip_of_no_frame_is_not_sampled(self):
        with self.assertRaisesRegex(ValueError, "holds no frames"):
            ClipData(chain()).sample()
        with self.assertRaisesRegex(ValueError, "at least one frame"):
            walk().sample([])
        with self.assertRaisesRegex(ValueError, "rise"):
            walk().sample([3, 1])


class TestInfinity(unittest.TestCase):
    def test_each_infinity_reads_as_the_fbx_sdk_reads_it(self):
        for kind, want in SDK.items():
            with self.subTest(kind):
                clip = ramp(pre_infinity=kind, post_infinity=kind)
                np.testing.assert_array_equal(np.asarray(clip.sample(FAR).translate_x)[:, 0], want)
                np.testing.assert_array_equal([float(clip.at(frame)[0].translate[0]) for frame in FAR], want)

    def test_each_side_has_its_own(self):
        clip = ramp(pre_infinity="cycle", post_infinity="linear")
        got  = np.asarray(clip.sample(FAR).translate_x)[:, 0]
        np.testing.assert_array_equal(got[:4],  SDK["cycle"][:4])
        np.testing.assert_array_equal(got[9:],  SDK["linear"][9:])
        np.testing.assert_array_equal(got[4:9], SDK["constant"][4:9])

    def test_a_constant_end_is_the_end_row_live(self):
        clip = ramp()
        self.assertIs(clip.at(-100), clip.frames[0])
        self.assertIs(clip.at(100), clip.frames[2])
        for kind in ("linear", "cycle", "cycle_relative", "oscillate"):
            with self.subTest(kind):
                clip.post_infinity = kind
                self.assertIs(clip.at(-100), clip.frames[0])
                self.assertFalse(clip.at(100).is_view)
                self.assertIs(clip.at(24), clip.frames[2])  # the last row is the last row

    def test_a_step_clip_cycles_its_steps(self):
        clip = ramp(interpolation="step", pre_infinity="cycle", post_infinity="cycle")
        np.testing.assert_array_equal(
            np.asarray(clip.sample([-20, -16, -1, 0, 7, 8, 23, 24, 25, 32, 47, 48]).translate_x)[:, 0],
            [0.0, 8.0, 8.0, 0.0, 0.0, 8.0, 8.0, 40.0, 0.0, 8.0, 8.0, 0.0],
        )
        # a step has no slope to carry on
        clip.pre_infinity = clip.post_infinity = "linear"
        np.testing.assert_array_equal(np.asarray(clip.sample([-9, 30]).translate_x)[:, 0], [0.0, 40.0])

    def test_a_relative_cycle_climbs_only_what_can_climb(self):
        clip   = keyed((0, 8, 24), post_infinity="cycle_relative")
        far    = clip.sample([24, 32, 48, 56])
        moves  = np.asarray(clip.translate)
        rise   = moves[-1] - moves[0]
        weight = user(clip, "weight")
        np.testing.assert_allclose(np.asarray(far.translate)[1], moves[1] + rise, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(far.translate)[2], moves[0] + 2 * rise, rtol=0, atol=1e-12)
        np.testing.assert_allclose(user(far, "weight")[3], weight[1] + 2 * (weight[2] - weight[0]), rtol=0, atol=1e-12)
        # a whole number climbs: 0, 3, 6 then 9, 12 ...
        np.testing.assert_array_equal(user(far, "count")[:, 0], [6.0, 9.0, 12.0, 15.0])
        # a visibility, a bool and an enum read the rows again as they are
        np.testing.assert_array_equal(np.asarray(far["props"].visibility), [True, False, True, False])
        np.testing.assert_array_equal(user(far, "on")[:, 0], [0.0, 1.0, 0.0, 1.0])
        np.testing.assert_array_equal(user(far, "mode")[:, 0], [2.0, 1.0, 0.0, 1.0])


class TestResample(unittest.TestCase):
    def test_a_second_is_a_second_at_the_new_rate(self):
        clip = keyed(tuple(range(25)))
        fast = clip.resample(30.0)
        self.assertEqual((fast.fps, fast.start_frame, fast.end_frame, fast.frame_count), (30.0, 0, 30, 31))
        self.assertNotIn("frame_numbers", fast.to_dict())
        self.assertEqual(float(fast.times[-1]), float(clip.times[-1]))
        want = straight(np.arange(25.0), clip.translate, np.arange(31.0) * 0.8)
        np.testing.assert_allclose(fast.translate, want, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(np.asarray(fast.translate)[[0, -1]], np.asarray(clip.translate)[[0, -1]])
        self.assertEqual((clip.fps, clip.frame_count), (24.0, 25))  # the clip is left as it was
        double = clip.resample(48.0)
        self.assertEqual((double.start_frame, double.end_frame, double.frame_count), (0, 48, 49))
        np.testing.assert_array_equal(np.asarray(double.translate)[::2], clip.translate)

    def test_an_end_between_two_frames_keeps_its_own_row(self):
        clip = keyed(tuple(range(1, 12)))  # frames 1 to 11 at 24: 1.25 to 13.75 at 30
        slow = clip.resample(30.0)
        np.testing.assert_array_equal(slow.frame_numbers, [1.25] + list(range(2, 14)) + [13.75])
        np.testing.assert_array_equal(np.asarray(slow.translate)[[0, -1]], np.asarray(clip.translate)[[0, -1]])
        np.testing.assert_allclose(slow.times[[0, -1]], clip.times[[0, -1]], rtol=0, atol=1e-15)
        # whole frames alone, when that is what is wanted
        whole = slow.sample()
        self.assertEqual((whole.start_frame, whole.end_frame), (1, 14))

    def test_a_loop_still_loops(self):
        clip = keyed(tuple(range(1, 12)), pre_infinity="cycle", post_infinity="cycle")
        slow = clip.resample(30.0)
        self.assertEqual((slow.pre_infinity, slow.post_infinity), ("cycle", "cycle"))
        seconds = np.array([-0.31, 0.2, 0.47, 0.9, 1.33])
        looped  = 1.0 + np.mod(seconds * 24.0 - 1.0, 10.0)  # the clip's own frame, a period of ten frames
        want    = straight(np.arange(1.0, 12.0), clip.translate, looped)
        np.testing.assert_allclose(clip.sample(seconds * 24.0).translate, want, rtol=0, atol=1e-9)
        # ten frames at 24 are twelve and a half at 30: the loop is as long, to the tick
        self.assertEqual(slow.end_frame - slow.start_frame, 12.5)
        once  = slow.sample(seconds * 30.0)
        again = slow.sample(seconds * 30.0 + 12.5)
        later = slow.sample(seconds * 30.0 + 50.0)
        np.testing.assert_allclose(again.translate, once.translate, rtol=0, atol=1e-9)
        np.testing.assert_allclose(later.translate, once.translate, rtol=0, atol=1e-9)
        # and on its own rows it reads what the clip does at the same second
        rows = np.asarray(slow.frame_numbers)
        np.testing.assert_allclose(slow.translate, clip.sample(rows * 0.8).translate, rtol=0, atol=1e-9)

    def test_fps_alone_relabels(self):
        clip     = keyed((0, 8, 24))
        clip.fps = 48.0
        np.testing.assert_array_equal(clip.frame_numbers, [0.0, 8.0, 24.0])
        np.testing.assert_array_equal(clip.times, [0.0, 8.0 / 48.0, 0.5])

    def test_a_rate_that_is_none_is_refused(self):
        for fps in (0.0, -24.0, float("nan")):
            with self.subTest(fps=fps):
                with self.assertRaisesRegex(ValueError, "fps must be positive"):
                    walk().resample(fps)

    def test_a_part_is_resampled_as_a_clip_of_its_own(self):
        clip = keyed(tuple(range(25)))
        part = clip.match("spine", "arm").frames[12:].resample(48.0)
        self.assertEqual(([node.name for node in part], part.start_frame, part.end_frame), (["spine", "arm"], 24, 48))
        self.assertFalse(part.is_view)


class TestAnimate(unittest.TestCase):
    def test_a_row_a_frame_plays_as_it_is(self):
        clip = walk()
        self.assertIs(_whole_frames(clip), clip)
        empty = ClipData(chain())
        self.assertIs(_whole_frames(empty), empty)

    def test_rows_set_apart_are_read_on_every_whole_frame(self):
        clip  = keyed((0, 8, 24))
        whole = _whole_frames(clip)
        self.assertIsNot(whole, clip)
        self.assertEqual(whole, clip.sample())
        np.testing.assert_array_equal(whole.frames.world_matrix, clip.sample().frames.world_matrix)
        loose = _whole_frames(keyed((0.5, 1.5, 2.5)))
        np.testing.assert_array_equal(loose.frame_numbers, [0.0, 1.0, 2.0, 3.0])


def number(member) -> int:
    """an sdk enum member as the number a file holds"""
    return int(getattr(member, "value", member))


def curves(path: str, fps: float, frames) -> dict:
    """{(node, channel, component): (values on ``frames`` by the sdk's own
    Evaluate, key count, key ticks, pre extrapolation and its count, post
    extrapolation and its count, the keys' interpolations)} of a file's
    first take"""
    found = {}
    with open_fbx(path, FBX) as scene:
        stack  = scene.GetSrcObject(FBX.FbxCriteria.ObjectType(FBX.FbxAnimStack.ClassId), 0)
        layer  = stack.GetMember(FBX.FbxCriteria.ObjectType(FBX.FbxAnimLayer.ClassId), 0)
        second = FBX.FbxTime()
        second.SetSecondDouble(1.0)
        ticks = [int(round(frame * second.Get() / fps)) for frame in frames]
        todo  = [scene.GetRootNode()]
        while todo:
            node = todo.pop()
            todo.extend(node.GetChild(i) for i in range(node.GetChildCount()))
            listed = [
                ("translate", node.LclTranslation, "XYZ"),
                ("rotate", node.LclRotation, "XYZ"),
                ("scale", node.LclScaling, "XYZ"),
                ("visibility", node.Visibility, None),
            ]
            for name in USERS:
                prop = node.FindProperty(name)
                if prop.IsValid():
                    listed.append((name, prop, None))
            for channel, prop, parts in listed:
                for part in parts or (None,):
                    curve = prop.GetCurve(layer, False) if part is None else prop.GetCurve(layer, part, False)
                    curve = typed(curve, FBX.FbxAnimCurve, FBX)
                    if curve is None or not curve.KeyGetCount():
                        continue
                    values = []
                    for tick in ticks:
                        when = FBX.FbxTime()
                        when.Set(tick)
                        got = curve.Evaluate(when)
                        values.append(float(got[0] if isinstance(got, tuple) else got))
                    count = curve.KeyGetCount()
                    found[(node.GetName(), channel, part)] = (
                        np.array(values),
                        count,
                        [curve.KeyGetTime(i).Get() for i in range(count)],
                        (number(curve.GetPreExtrapolation()), curve.GetPreExtrapolationCount()),
                        (number(curve.GetPostExtrapolation()), curve.GetPostExtrapolationCount()),
                        {number(curve.KeyGetInterpolation(i)) for i in range(count)},
                    )
    return found


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestFbx(_Files):
    """a clip written by save_fbx plays in the file as it plays in cgmath:
    the sdk's own evaluation of its curves against ``clip.sample()``"""

    FOR_GOOD = 2**32 - 1
    # the sdk's EExtrapolationType: constant 1, repetition 2, mirror 3, keep slope 4, relative repetition 5
    WRITTEN = {"cycle": 2, "oscillate": 3, "linear": 4, "cycle_relative": 5}

    def setUp(self):
        super().setUp()
        kinds         = FBX.FbxAnimCurveDef.EInterpolationType
        self.constant = number(kinds.eInterpolationConstant)
        self.linear   = number(kinds.eInterpolationLinear)

    def assertPlays(self, clip, path, frames, channels=("translate", "rotate", "scale", "visibility") + USERS, atol=1e-5):
        """every curve of the file reads, on ``frames``, what the clip does,
        to the single precision the sdk works in; the curves read"""
        want   = clip.sample(frames)
        names  = [node.name for node in want]
        found  = curves(path, clip.fps, frames)
        blocks = {"translate": want.translate, "rotate": want.rotate, "scale": want.scale}
        seen   = set()
        for (node, channel, part), (values, *_) in found.items():
            column = names.index(node)
            if channel in blocks:
                ref = np.asarray(blocks[channel])[:, column, "XYZ".index(part)]
            elif channel == "visibility":
                ref = np.asarray(want.visibility)[:, column].astype(float)
            else:
                ref = user(want, channel)[:, 0]
            np.testing.assert_allclose(values, ref, rtol=1e-6, atol=atol, err_msg=f"{node}.{channel}{part or ''}")
            seen.add(channel)
        self.assertEqual(seen, set(channels))
        return found

    def test_a_key_sits_on_the_frame_of_each_row(self):
        clip = keyed((0, 3, 4, 10, 24))
        path = self.path("sparse.fbx")
        save_fbx(path, clip=clip)
        found = self.assertPlays(clip, path, np.arange(0.0, 24.5, 0.5))
        values, count, ticks, pre, post, kinds = found[("spine", "translate", "X")]
        self.assertEqual(count,       5)
        self.assertEqual(ticks,       [frame * 5880000 for frame in (0, 3, 4, 10, 24)])  # 141,120,000 ticks a second over 24
        self.assertEqual((pre, post), ((1, 0), (1, 0)))                                  # constant, as the sdk makes a curve
        self.assertEqual(kinds,       {self.linear})
        # what holds its row is keyed constant, and reads as the clip does between rows
        for channel in ("visibility", "count", "on", "mode"):
            node = "props" if channel == "visibility" else "spine"
            self.assertEqual(found[(node, channel, None)][5], {self.constant}, channel)

    def test_a_frame_between_two_whole_ones_is_keyed_at_its_own_tick(self):
        clip = keyed((0.5, 3.25, 7, 10.75))
        path = self.path("between.fbx")
        save_fbx(path, clip=clip)
        found = self.assertPlays(clip, path, np.arange(1.0, 10.5, 0.25))
        self.assertEqual(found[("spine", "rotate", "Y")][2], [2940000, 19110000, 41160000, 63210000])

    def test_a_step_clip_is_keyed_constant(self):
        clip = keyed((0, 3, 4, 10, 24), interpolation="step")
        path = self.path("step.fbx")
        save_fbx(path, clip=clip)
        found = self.assertPlays(clip, path, np.arange(0.0, 24.5, 0.5))
        self.assertEqual({kind for *_, kinds in found.values() for kind in kinds}, {self.constant})

    def test_each_infinity_is_written_and_plays(self):
        for kind, written in self.WRITTEN.items():
            with self.subTest(kind):
                clip = keyed((0, 3, 4, 10, 24), pre_infinity=kind, post_infinity=kind)
                path = self.path(kind + ".fbx")
                save_fbx(path, clip=clip)
                # a slope the sdk holds in single precision, carried on for sixty frames
                found = self.assertPlays(clip, path, np.arange(-60.0, 90.5, 0.5), atol=1e-4 if kind == "linear" else 1e-5)
                self.assertEqual(found[("spine", "translate", "X")][3:5], ((written, self.FOR_GOOD), (written, self.FOR_GOOD)))
                # what cannot climb cycles plainly, and what steps carries no slope on
                flat = {"cycle": 2, "oscillate": 3, "linear": 1, "cycle_relative": 2}[kind]
                self.assertEqual(found[("props", "visibility", None)][4][0], flat)
                self.assertEqual(found[("spine", "on", None)][4][0],         flat)
                self.assertEqual(found[("spine", "mode", None)][3][0],       flat)
                self.assertEqual(found[("spine", "count", None)][4][0],      1 if kind == "linear" else written)

    def test_each_side_is_written_on_its_own(self):
        clip = keyed((2, 5, 9, 20), pre_infinity="cycle", post_infinity="linear", fps=30.0)
        path = self.path("sides.fbx")
        save_fbx(path, clip=clip)
        found = self.assertPlays(clip, path, np.arange(-40.0, 50.5, 0.5), atol=1e-4)
        self.assertEqual(found[("arm", "scale", "Z")][3:5], ((2, self.FOR_GOOD), (4, self.FOR_GOOD)))

    def test_a_row_a_frame_is_written_as_it_was(self):
        clip = keyed(tuple(range(6)))
        path = self.path("dense.fbx")
        save_fbx(path, clip=clip)
        found = self.assertPlays(clip, path, np.arange(6.0))
        for key, (values, count, ticks, pre, post, kinds) in found.items():
            with self.subTest(key=key):
                self.assertEqual(count,       6)
                self.assertEqual(ticks,       [frame * 5880000 for frame in range(6)])
                self.assertEqual((pre, post), ((1, 0), (1, 0)))
                self.assertEqual(kinds,       {self.constant} if key[1] == "visibility" else {self.linear})

    def test_a_file_reads_back_as_a_row_on_every_whole_frame(self):
        clip = keyed((0, 3, 4, 10, 24))
        path = self.path("back.fbx")
        save_fbx(path, clip=clip)
        back  = load_fbx(path).clip.active
        whole = clip.sample()
        self.assertEqual((back.start_frame, back.end_frame, back.frame_count, back.fps), (0, 24, 25, 24.0))
        self.assertNotIn("frame_numbers", back.to_dict())
        for channel in ("translate", "rotate", "scale"):
            np.testing.assert_allclose(getattr(back, channel), getattr(whole, channel), rtol=1e-6, atol=1e-4, err_msg=channel)
        np.testing.assert_array_equal(back.visibility, whole.visibility)
        np.testing.assert_array_equal(user(back, "count"), user(whole, "count"))

    def test_an_arc_between_rows_set_apart_is_keyed_on_every_whole_frame(self):
        clip = keyed((0, 6, 12), rotate_interpolation="quaternion")
        path = self.path("arc.fbx")
        save_fbx(path, clip=clip)
        found = self.assertPlays(clip, path, np.arange(13.0))
        self.assertEqual(found[("spine", "rotate", "X")][1], 13)
        # with a row a frame the rows are the keys, as they are
        dense = keyed(tuple(range(4)), rotate_interpolation="quaternion")
        save_fbx(self.path("arc_dense.fbx"), clip=dense)
        self.assertEqual(curves(self.path("arc_dense.fbx"), 24.0, [0.0])[("spine", "rotate", "X")][1], 4)

    def test_the_exporter_class_writes_them_too(self):
        from cgmath.formats.fbx import FbxExporter

        clip = keyed((0, 3, 4, 10, 24), users=False, pre_infinity="oscillate", post_infinity="cycle_relative")
        path = self.path("exporter.fbx")
        with FbxExporter() as exporter:
            exporter.add_skeleton(clip.at(0).copy())
            exporter.add_takes([clip], ["keyed"], FBX.FbxTime.EMode.eFrames24)
            exporter.export(pathlib.Path(path))
        found = self.assertPlays(clip, path, np.arange(-30.0, 60.5, 0.5), channels=("translate", "rotate", "scale", "visibility"))
        for (node, channel, part), (values, count, ticks, pre, post, kinds) in found.items():
            with self.subTest(node=node, channel=channel, part=part):
                self.assertEqual(count, 5)
                if channel == "visibility":
                    self.assertEqual((pre, post), ((3, self.FOR_GOOD), (2, self.FOR_GOOD)))
                else:
                    self.assertEqual((pre, post), ((3, self.FOR_GOOD), (5, self.FOR_GOOD)))


if __name__ == "__main__":
    unittest.main()
