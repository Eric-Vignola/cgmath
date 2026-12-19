"""Tests for rendering a clip through ``Scene.animate``.

``animate`` is the complement of ``turntable``: one moves the scene and holds
the camera, the other moves the camera and holds the scene. They share their
camera fitting and their encoder dispatch, so the turntable tests in
``test_scene`` are load bearing for this file too.

The thing most worth pinning is that ``animate`` leaves the scene as it was:
the meshes are never deformed in place, every frame places posed copies, and
a clip given for the animation does not stay as the scene's.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from cgmath.render import raytracer
from cgmath.render.scene import _encode_frame_stream, _pose_sample_frames_for, Scene
from cgmath.hierarchy import ClipData, HierarchyData, TransformData

try:
    import pygltflib
except ImportError:
    pygltflib = None

try:
    import trimesh
except ImportError:
    trimesh = None

try:
    from PIL import Image
except ImportError:
    Image = None

if pygltflib is not None:
    from cgmath._tests.test_scene_skin import write_glb


HAVE_GLB = pygltflib is not None and trimesh is not None

RES = {"resolution": (32, 32), "samples_per_pixel": 1}


@unittest.skipIf(not HAVE_GLB, "pygltflib / trimesh are not installed")
class AnimateCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name="hero.glb"):
        return os.path.join(self.tmp.name, name)

    def out(self, name="anim.{frame:04d}.png"):
        return os.path.join(self.tmp.name, name)

    def skinned_glb(self, names=("body",)):
        path = self.path()
        write_glb(path, list(names))
        return path

    def clip(self, path, frames=5, fps=24.0, degrees_per_frame=15.0, rig=None):
        """a clip that swings 'spine' a little further every frame, over the
        file's rig, or over ``rig``"""
        rig   = HierarchyData.load_glb(path) if rig is None else rig
        clip  = ClipData(rig, frames=frames, fps=fps)
        spine = list(rig.name).index("spine")
        for index in range(clip.frame_count):
            clip.frames[index][spine].rotate = np.array([0.0, 0.0, degrees_per_frame * index])
        return clip

    def scene_with(self, path, **kwargs):
        return Scene.load_glb(path, **kwargs)


class TestAnimate(AnimateCase):
    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_writes_one_frame_per_clip_frame(self):
        path    = self.skinned_glb()
        scene   = self.scene_with(path)

        written = scene.animate(self.out(), clip=self.clip(path, frames=5), **RES)

        self.assertEqual(len(written), 5)
        self.assertTrue(all(os.path.exists(p) for p in written))

    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_the_scenes_own_clip_plays(self):
        path       = self.skinned_glb()
        scene      = self.scene_with(path)
        scene.clip = self.clip(path, frames=3)

        written = scene.animate(self.out(), **RES)

        self.assertEqual(len(written), 3)

    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_the_frames_are_not_all_the_same_picture(self):
        """the whole point -- turntable renders the bind pose N times"""
        path    = self.skinned_glb()
        scene   = self.scene_with(path)

        written = scene.animate(self.out(), clip=self.clip(path), **RES)

        blobs   = {open(p, "rb").read() for p in written}
        self.assertGreater(len(blobs), 1)

    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_the_scene_is_handed_back_as_it_was(self):
        path  = self.skinned_glb()
        scene = self.scene_with(path)
        rest  = np.array(scene.meshes[0].points, copy=True)
        tree  = scene.to_dict()

        scene.animate(self.out(), clip=self.clip(path), **RES)

        np.testing.assert_array_equal(rest, scene.meshes[0].points)
        self.assertIsNone(scene.clip)
        self.assertEqual(sorted(scene.to_dict()), sorted(tree))

    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_animating_twice_renders_the_same_thing(self):
        path   = self.skinned_glb()
        scene  = self.scene_with(path)
        clip   = self.clip(path)

        first  = scene.animate(self.out("a.{frame:04d}.png"), clip=clip, **RES)
        second = scene.animate(self.out("b.{frame:04d}.png"), clip=clip, **RES)

        for a, b in zip(first, second):
            self.assertEqual(open(a, "rb").read(), open(b, "rb").read())

    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_rows_set_apart_play_as_a_row_on_every_frame(self):
        """a clip that holds a row on frames 0, 2 and 6 alone plays its
        seven frames, each read between its rows: the pictures are those of
        the clip's own ``sample()``"""
        path  = self.skinned_glb()
        scene = self.scene_with(path)
        rig   = HierarchyData.load_glb(path)
        clip  = ClipData(rig, frames=[0, 2, 6], fps=24.0)
        spine = list(rig.name).index("spine")
        for row, turn in enumerate((0.0, 30.0, 90.0)):
            clip.frames[row][spine].rotate = np.array([0.0, 0.0, turn])

        apart = scene.animate(self.out("a.{frame:04d}.png"), clip=clip, **RES)
        whole = scene.animate(self.out("b.{frame:04d}.png"), clip=clip.sample(), **RES)

        self.assertEqual((len(apart), len(whole)), (7, 7))
        for a, b in zip(apart, whole):
            self.assertEqual(open(a, "rb").read(), open(b, "rb").read())
        # more pictures than rows: the frames between two rows are poses of their own
        self.assertGreater(len({open(p, "rb").read() for p in apart}), 3)

    def test_the_scene_is_handed_back_even_when_a_render_blows_up(self):
        """a failure part way through must not leave the animated clip on
        the scene"""
        path  = self.skinned_glb()
        scene = self.scene_with(path)

        calls = {"n": 0}
        real  = raytracer.render

        def explode(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("boom")
            return real(*args, **kwargs)

        with patch.object(raytracer, "render", explode):
            with self.assertRaises(RuntimeError):
                scene.animate(self.out(), clip=self.clip(path), **RES)

        self.assertIsNone(scene.clip)

    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_frame_n_shows_pose_n(self):
        """'the frames differ' is also satisfied by a clip played backwards:
        each frame's entries hold the mesh posed to that frame"""
        path  = self.skinned_glb()
        scene = self.scene_with(path)
        clip  = self.clip(path)

        seen  = []
        real  = raytracer.render

        def record(*args, **kwargs):
            entries = kwargs["scene"]._render_inputs(kwargs.get("frame")).entries
            seen.append(np.array(entries[0]["mesh"].points, copy=True))
            return real(*args, **kwargs)

        with patch.object(raytracer, "render", record):
            scene.animate(self.out(), clip=clip, **RES)

        deformer = scene._deformer(scene.meshes[0], scene.skins[0])
        self.assertEqual(len(seen), clip.frame_count)
        for index, points in enumerate(seen):
            expected = deformer.apply(clip.at(clip.start_frame + index), scene.meshes[0].points)
            np.testing.assert_allclose(points, expected, atol=1e-9, err_msg=f"frame {index} was rendered at the wrong pose")

    @unittest.skipIf(Image is None, "PIL is not installed")
    def test_an_unskinned_mesh_rides_its_node(self):
        """a mesh with no skin sits where its node is on every frame: the
        clip is over the scene's own nodes, as a file's is"""
        path  = self.skinned_glb()
        scene = self.scene_with(path, load_skin=False)
        rig   = HierarchyData.load_glb(path)
        scene.hierarchy             = rig
        scene.meshes[0].parent_uuid = rig["spine"].uuid
        clip   = self.clip(path, rig=rig)

        worlds = []
        real   = raytracer.render

        def record(*args, **kwargs):
            entries = kwargs["scene"]._render_inputs(kwargs.get("frame")).entries
            worlds.append(np.array(entries[0]["world_matrix"]).T)
            return real(*args, **kwargs)

        with patch.object(raytracer, "render", record):
            written = scene.animate(self.out(), clip=clip, **RES)

        self.assertEqual(len(written), 5)
        for index, world in enumerate(worlds):
            np.testing.assert_allclose(world, clip.at(clip.start_frame + index)["spine"].world_matrix, atol=1e-9)

    def test_fps_defaults_to_the_clips_own(self):
        path  = self.skinned_glb()
        scene = self.scene_with(path)
        clip  = self.clip(path, fps=48.0)

        with patch("cgmath.render.scene._encode_frame_stream", return_value=[]) as encode:
            scene.animate(self.out(), clip=clip, **RES)

        self.assertEqual(encode.call_args.kwargs["fps"], 48)

    def test_an_explicit_fps_beats_the_clip(self):
        path  = self.skinned_glb()
        scene = self.scene_with(path)

        with patch("cgmath.render.scene._encode_frame_stream", return_value=[]) as encode:
            scene.animate(self.out(), clip=self.clip(path, fps=48.0), fps=12, **RES)

        self.assertEqual(encode.call_args.kwargs["fps"], 12)


class TestAnimateGuards(AnimateCase):
    def test_a_scene_with_no_clip_raises(self):
        scene = self.scene_with(self.skinned_glb())

        with self.assertRaises(ValueError) as caught:
            scene.animate(self.out(), **RES)

        self.assertIn("holds no clip", str(caught.exception))

    def test_a_scene_with_no_mesh_raises(self):
        path  = self.skinned_glb()
        scene = Scene("s", hierarchy=HierarchyData.load_glb(path))

        with self.assertRaises(ValueError) as caught:
            scene.animate(self.out(), clip=self.clip(path), **RES)

        self.assertIn("holds no mesh", str(caught.exception))

    def test_an_empty_clip_raises(self):
        """``ClipData`` will not build with 0 frames, so the guard is reached
        by faking the count rather than by constructing one"""
        path  = self.skinned_glb()
        scene = self.scene_with(path)
        clip  = self.clip(path)

        with patch.object(type(clip), "frame_count", property(lambda self: 0)):
            with self.assertRaises(ValueError) as caught:
                scene.animate(self.out(), clip=clip, **RES)

        self.assertIn("no frames", str(caught.exception))

    def test_a_clip_missing_the_joints_raises_by_name(self):
        """a clip for a different rig is the realistic version of this"""
        path  = self.skinned_glb()
        scene = self.scene_with(path)
        other = HierarchyData()
        other.append(TransformData(name="totally_different"))
        clip = ClipData(other, frames=3)

        with self.assertRaises(ValueError) as caught:
            scene.animate(self.out(), clip=clip, **RES)

        message = str(caught.exception)
        self.assertIn("skinned to joints the clip does not hold", message)
        self.assertIn("body", message)

    def test_an_unknown_fit_raises(self):
        path  = self.skinned_glb()
        scene = self.scene_with(path)

        with self.assertRaises(ValueError) as caught:
            scene.animate(self.out(), clip=self.clip(path), fit="wobble", **RES)

        self.assertIn("fit must be", str(caught.exception))

    def test_a_hidden_mesh_does_not_count(self):
        """a mesh on a hidden node is not shown: with nothing shown, the fit
        has nothing to frame (the mesh sits on the clip's root, hidden)"""
        path  = self.skinned_glb()
        scene = self.scene_with(path)
        clip  = self.clip(path)
        scene.meshes[0].parent_uuid = clip["root"].uuid
        clip["root"].visibility     = False

        with self.assertRaises(ValueError) as caught:
            scene.animate(self.out(), clip=clip, **RES)

        self.assertIn("no shown mesh", str(caught.exception))

    def test_a_clip_of_another_class_is_refused(self):
        scene = self.scene_with(self.skinned_glb())
        with self.assertRaises(TypeError):
            scene.animate(self.out(), clip="walk", **RES)


@unittest.skipIf(Image is None, "PIL is not installed")
class TestFraming(AnimateCase):
    def test_static_and_auto_choose_different_cameras(self):
        path   = self.skinned_glb()
        clip   = self.clip(path)

        auto   = self.scene_with(path).animate(self.out("auto.{frame:04d}.png"), clip=clip, fit="auto", **RES)
        static = self.scene_with(path).animate(self.out("static.{frame:04d}.png"), clip=clip, fit="static", **RES)

        self.assertEqual(len(auto), len(static))
        self.assertNotEqual(open(auto[0], "rb").read(), open(static[0], "rb").read())

    def test_an_orbit_changes_the_frames(self):
        path  = self.skinned_glb()
        clip  = self.clip(path)

        still = self.scene_with(path).animate(self.out("still.{frame:04d}.png"), clip=clip, **RES)
        orbit = self.scene_with(path).animate(self.out("orbit.{frame:04d}.png"), clip=clip, end_angle=360.0, **RES)

        self.assertNotEqual(open(still[-1], "rb").read(), open(orbit[-1], "rb").read())

    def test_sampling_more_poses_does_not_change_the_frame_count(self):
        path    = self.skinned_glb()
        scene   = self.scene_with(path)

        written = scene.animate(self.out(), clip=self.clip(path), n_pose_samples=2, **RES)

        self.assertEqual(len(written), 5)


class TestPoseSampling(unittest.TestCase):
    """the default is a cost control, so the arithmetic is worth pinning"""

    def test_a_short_clip_is_sampled_whole(self):
        np.testing.assert_array_equal(_pose_sample_frames_for(4, None), [0, 1, 2, 3])

    def test_a_medium_clip_gets_ten_samples(self):
        self.assertEqual(len(_pose_sample_frames_for(60, None)), 10)

    def test_a_long_clip_scales_to_a_tenth(self):
        self.assertEqual(len(_pose_sample_frames_for(300, None)), 30)

    def test_the_samples_span_the_whole_clip(self):
        picked = _pose_sample_frames_for(300, None)
        self.assertEqual(picked[0], 0)
        self.assertEqual(picked[-1], 299)

    def test_an_explicit_count_wins(self):
        self.assertEqual(len(_pose_sample_frames_for(300, 3)), 3)

    def test_an_explicit_count_is_clamped_to_the_clip(self):
        self.assertEqual(len(_pose_sample_frames_for(4, 99)), 4)

    def test_zero_still_samples_one_frame(self):
        self.assertEqual(len(_pose_sample_frames_for(10, 0)), 1)


class TestEncodeFrameStream(unittest.TestCase):
    """the dispatch turntable and animate share"""

    class FakeFrame:
        def __init__(self, tag):
            self.tag = tag

        def save(self, path):
            with open(path, "w") as handle:
                handle.write(self.tag)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def frames(self, count=3):
        return (self.FakeFrame(f"frame{i}") for i in range(count))

    def test_a_missing_placeholder_is_invented(self):
        out = os.path.join(self.tmp.name, "shot.png")

        written = _encode_frame_stream(self.frames(), out)

        self.assertEqual(
            [os.path.basename(p) for p in written],
            ["shot.0000.png", "shot.0001.png", "shot.0002.png"],
        )

    def test_an_explicit_placeholder_is_honoured(self):
        out = os.path.join(self.tmp.name, "shot_{frame:02d}.png")

        written = _encode_frame_stream(self.frames(2), out)

        self.assertEqual([os.path.basename(p) for p in written], ["shot_00.png", "shot_01.png"])

    def test_a_missing_directory_is_created(self):
        out = os.path.join(self.tmp.name, "nested", "deeper", "shot.png")

        written = _encode_frame_stream(self.frames(1), out)

        self.assertTrue(os.path.exists(written[0]))

    def test_the_stream_is_consumed_lazily(self):
        """a render-per-frame caller must never hold the whole sequence"""
        live = []

        def counted():
            for i in range(3):
                live.append(i)
                yield self.FakeFrame(f"frame{i}")
                self.assertEqual(len(live), i + 1)

        out = os.path.join(self.tmp.name, "lazy.png")
        self.assertEqual(len(_encode_frame_stream(counted(), out)), 3)

    def test_video_extensions_route_to_the_encoder(self):
        for ext, method in (
            (".mp4", "encode_mp4"),
            (".mov", "encode_mp4"),
            (".m4v", "encode_mp4"),
            (".avi", "encode_avi"),
            (".gif", "encode_gif"),
        ):
            with self.subTest(ext):
                out = os.path.join(self.tmp.name, f"clip{ext}")
                with patch(f"cgmath.render.frame.Frame.{method}") as encoder:
                    encoder.return_value = out
                    self.assertEqual(_encode_frame_stream(self.frames(), out), out)
                encoder.assert_called_once()


if __name__ == "__main__":
    unittest.main()
