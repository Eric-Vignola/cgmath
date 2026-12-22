"""Cameras and lights through load_fbx and save_fbx: Maya's conventions, measured.

Maya's exporter (2025) turns a camera's node to fbx's camera axes with a post
rotation of (0, -90, 0) and a directional, spot or area light's node with
(-90, 0, 0); it writes the focal length and film back as they are
(ApertureMode eFocalLength), the film fit as the gate fit, the orthographic
width over 30 as the ortho zoom, a light's intensity times 100, its decay
rate as the decay type, a spot's cone as the inner angle and its cone plus
twice its penumbra as the outer; it drops the camera scale and the dropoff,
and writes an ambient light as a point light that casts no light. cgmath
reads and writes the same. The SDK tests need the Autodesk SDK; the Maya ones
read what Maya 2025 did, recorded once (maya_fixtures), and need no Maya.
"""

import math
import os
import unittest
import warnings

import numpy as np
from cgmath._tests.test_skeleton_fbx import _Files, _Recorded, at_float32, counts
from cgmath._tests.maya_fixtures import same_read
from cgmath.formats import fbx_backend, load_fbx, save_fbx
from cgmath.formats._fbx_io import EXTRAPOLATION_ON, load_sdk, open_fbx, typed
from cgmath.formats._load import _amatrix
from cgmath.formats._native import keys as native_keys, records, takes
from cgmath.formats._write import _enum
from cgmath.geometry import CameraData, CameraList, LightData, LightList, MeshData
from cgmath.hierarchy import ClipData, HierarchyData, TransformData

FBX = load_sdk()

FRAMES = 5
FPS    = 24.0


def views_rig() -> HierarchyData:
    """a turned group over the shot camera's node, an orthographic camera's
    node, three light nodes turned and moved, and a joint"""
    rig = HierarchyData()
    rig.append(TransformData("grp", rotate=(0.0, 45.0, 0.0)))
    rig.append(TransformData("shotCam", translate=(10.0, 20.0, 30.0), rotate=(10.0, 20.0, 30.0)))
    rig["shotCam"].parent_uuid = rig["grp"].uuid
    rig.append(TransformData("orthoCam", rotate=(-90.0, 0.0, 0.0)))
    rig.append(TransformData("key", translate=(1.0, 2.0, 3.0), rotate=(10.0, 20.0, 30.0)))
    rig.append(TransformData("sun", rotate=(-45.0, 30.0, 0.0)))
    rig.append(TransformData("fill", translate=(0.0, 5.0, 0.0)))
    rig.append(TransformData("jnt", node_type="joint", translate=(0.0, 1.0, 0.0), joint_orient=(0.0, 0.0, 90.0)))
    return rig


def shot(rig) -> CameraData:
    return CameraData(
        name="shotShape", focal_length=50.0, horizontal_film_aperture=1.0, vertical_film_aperture=0.6, film_fit="vertical",
        film_offset=[0.1, -0.05], lens_squeeze_ratio=1.5, near_clip_plane=1.0, far_clip_plane=5000.0,
        parent_uuid=rig["shotCam"].uuid,
    )


def ortho(rig) -> CameraData:
    return CameraData(name="orthoShape", orthographic=True, orthographic_width=50.0, parent_uuid=rig["orthoCam"].uuid)


def views_lights(rig) -> LightList:
    return LightList([
        LightData(name="keyShape", kind="spot", color=[0.25, 0.5, 1.0], intensity=2.5, decay_rate=2, cone_angle=50.0,
                  penumbra_angle=5.0, parent_uuid=rig["key"].uuid),
        LightData(name="sunShape", kind="directional", intensity=0.5, parent_uuid=rig["sun"].uuid),
        LightData(name="fillShape", kind="point", color=[1.0, 0.9, 0.8], decay_rate=1, parent_uuid=rig["fill"].uuid),
    ])


def views_clip(rig) -> ClipData:
    """FRAMES frames: the shot camera turning about y, the key light about x"""
    clip                   = ClipData(rig, frames=FRAMES, start_frame=1001, fps=FPS, take="pan")
    f                      = np.arange(FRAMES, dtype=np.float64)[:, None]
    clip["shotCam"].rotate = np.hstack([10.0 + f * 0.0, 20.0 + f * 15.0, 30.0 + f * 0.0])
    clip["key"].rotate     = np.hstack([10.0 + f * 7.0, 20.0 + f * 0.0, 30.0 + f * 0.0])
    return clip


def same_views(test, got, want) -> None:
    """``got``, a CameraList or LightList read back, holds ``want``'s shapes
    in order, equal, named alike"""
    test.assertEqual(type(got), type(want))
    test.assertEqual(len(got), len(want))
    for a, b in zip(got, want):
        test.assertEqual(a, b)
        test.assertEqual(a.name, b.name)


def other_writer(path: str, keyed: bool = True) -> str:
    """an sdk file as another writer makes one: node cam (rotate 10, 20,
    30, no post rotation) holding a camera given by its horizontal field of
    view (60 degrees on a 1 by 0.5 inch back), its rotate y keyed 0 to 90
    over FRAMES frames at 24 fps when ``keyed``; node lens holding a camera
    whose focal length the take keys 35 to 50; node sun (rotate 30, 0, 0,
    no post rotation) holding a directional light; node lamp holding a
    point light whose intensity the take keys 100 to 300; nodes area, vol
    and amb holding an area light, a volume light and a point light that
    casts none"""
    manager = FBX.FbxManager.Create()
    manager.SetIOSettings(FBX.FbxIOSettings.Create(manager, FBX.IOSROOT))
    try:
        scene = FBX.FbxScene.Create(manager, "")
        scene.GetGlobalSettings().SetTimeMode(FBX.FbxTime.EMode.eFrames24)
        root = scene.GetRootNode()

        def node(name, rotate=(0.0, 0.0, 0.0), translate=(0.0, 0.0, 0.0)):
            made = FBX.FbxNode.Create(scene, name)
            made.SetRotationActive(True)
            made.SetTransformationInheritType(FBX.FbxTransform.EInheritType.eInheritRSrs)
            made.LclRotation.Set(FBX.FbxDouble3(*rotate))
            made.LclTranslation.Set(FBX.FbxDouble3(*translate))
            root.AddChild(made)
            return made

        cam    = node("cam", (10.0, 20.0, 30.0), (1.0, 2.0, 3.0))
        camera = FBX.FbxCamera.Create(scene, "camShape")
        camera.ApertureMode.Set(_enum(FBX.FbxCamera, "EApertureMode", "eHorizontal"))
        camera.FieldOfView.Set(60.0)
        camera.FilmWidth.Set(1.0)
        camera.FilmHeight.Set(0.5)
        cam.SetNodeAttribute(camera)
        lens = node("lens")
        zoom = FBX.FbxCamera.Create(scene, "lensShape")
        zoom.ApertureMode.Set(_enum(FBX.FbxCamera, "EApertureMode", "eFocalLength"))
        zoom.FocalLength.Set(35.0)
        lens.SetNodeAttribute(zoom)
        sun   = node("sun", (30.0, 0.0, 0.0))
        light = FBX.FbxLight.Create(scene, "sunShape")
        light.LightType.Set(_enum(FBX.FbxLight, "EType", "eDirectional"))
        sun.SetNodeAttribute(light)
        lamp  = node("lamp", translate=(0.0, 5.0, 0.0))
        point = FBX.FbxLight.Create(scene, "lampShape")
        point.LightType.Set(_enum(FBX.FbxLight, "EType", "ePoint"))
        point.Intensity.Set(100.0)
        lamp.SetNodeAttribute(point)
        for name, kind in (("area", "eArea"), ("vol", "eVolume"), ("amb", "ePoint")):
            held  = node(name)
            other = FBX.FbxLight.Create(scene, name + "Shape")
            other.LightType.Set(_enum(FBX.FbxLight, "EType", kind))
            if name == "amb":
                other.CastLight.Set(False)
            held.SetNodeAttribute(other)

        stack = FBX.FbxAnimStack.Create(scene, "take")
        layer = FBX.FbxAnimLayer.Create(scene, "BaseLayer")
        stack.AddMember(layer)
        times = []
        for frame in range(FRAMES):
            when = FBX.FbxTime()
            when.SetFrame(frame, FBX.FbxTime.EMode.eFrames24)
            times.append(when)
        stack.SetLocalTimeSpan(FBX.FbxTimeSpan(times[0], times[-1]))
        linear = FBX.FbxAnimCurveDef.EInterpolationType.eInterpolationLinear

        def key(curve, values):
            curve.KeyModifyBegin()
            for when, value in zip(times, values):
                index = curve.KeyAdd(when)[0]
                curve.KeySetValue(index, float(value))
                curve.KeySetInterpolation(index, linear)
            curve.KeyModifyEnd()

        if keyed:
            cam.LclRotation.GetCurveNode(layer, True)
            key(typed(cam.LclRotation.GetCurve(layer, "Y", True), FBX.FbxAnimCurve, FBX), np.linspace(0.0, 90.0, FRAMES))
        zoom.FocalLength.GetCurveNode(layer, True)
        key(typed(zoom.FocalLength.GetCurve(layer, True), FBX.FbxAnimCurve, FBX), np.linspace(35.0, 50.0, FRAMES))
        point.Intensity.GetCurveNode(layer, True)
        key(typed(point.Intensity.GetCurve(layer, True), FBX.FbxAnimCurve, FBX), np.linspace(100.0, 300.0, FRAMES))

        exporter = FBX.FbxExporter.Create(manager, "")
        if not exporter.Initialize(path, -1, manager.GetIOSettings()):
            raise RuntimeError(f"cannot write {path}")
        exporter.Export(scene)
        exporter.Destroy()
    finally:
        manager.Destroy()
    return path


def fbx_nodes(path: str, frames=None) -> dict:
    """{node name: (post rotation, world (4, 4) at each of ``frames`` or
    static, the attribute's properties of note)} of a file, through the sdk"""
    out = {}
    with open_fbx(path, FBX) as scene:
        source = FBX.FbxNode.EPivotSet.eSourcePivot
        stack  = [scene.GetRootNode()]
        while stack:
            node = stack.pop()
            for i in range(node.GetChildCount()):
                stack.append(node.GetChild(i))
            if node is scene.GetRootNode():
                continue
            if frames is None:
                worlds = _amatrix(node.EvaluateGlobalTransform())[None]
            else:
                worlds = []
                for frame in frames:
                    when = FBX.FbxTime()
                    when.SetFrame(int(frame), FBX.FbxTime.EMode.eFrames24)
                    worlds.append(_amatrix(node.EvaluateGlobalTransform(when)))
                worlds = np.array(worlds)
            attribute = node.GetNodeAttribute()
            props     = {}
            if attribute is not None and attribute.GetAttributeType() == FBX.FbxNodeAttribute.EType.eCamera:
                camera = typed(attribute, FBX.FbxCamera, FBX)
                props = {
                    "FocalLength":  float(camera.FocalLength.Get()),
                    "FilmWidth":    float(camera.FilmWidth.Get()),
                    "FilmHeight":   float(camera.FilmHeight.Get()),
                    "GateFit":      int(getattr(camera.GateFit.Get(), "value", camera.GateFit.Get())),
                    "ApertureMode": int(getattr(camera.ApertureMode.Get(), "value", camera.ApertureMode.Get())),
                    "Projection":   int(getattr(camera.ProjectionType.Get(), "value", camera.ProjectionType.Get())),
                    "OrthoZoom":    float(camera.OrthoZoom.Get()),
                    "NearPlane":    float(camera.NearPlane.Get()),
                    "FarPlane":     float(camera.FarPlane.Get()),
                    "Interest":     tuple(camera.InterestPosition.Get())[:3],
                    "Up":           tuple(camera.UpVector.Get())[:3],
                }
            if attribute is not None and attribute.GetAttributeType() == FBX.FbxNodeAttribute.EType.eLight:
                light = typed(attribute, FBX.FbxLight, FBX)
                props = {
                    "LightType":  int(getattr(light.LightType.Get(), "value", light.LightType.Get())),
                    "Intensity":  float(light.Intensity.Get()),
                    "DecayType":  int(getattr(light.DecayType.Get(), "value", light.DecayType.Get())),
                    "InnerAngle": float(light.InnerAngle.Get()),
                    "OuterAngle": float(light.OuterAngle.Get()),
                    "Color":      tuple(light.Color.Get())[:3],
                }
            out[str(node.GetName())] = (tuple(node.GetPostRotation(source))[:3], worlds, props)
    return out


def _sdk_file(path: str, fill) -> str:
    """a 24 fps sdk file of the scene ``fill(scene, layer)`` makes, under one
    take of one layer"""
    manager = FBX.FbxManager.Create()
    manager.SetIOSettings(FBX.FbxIOSettings.Create(manager, FBX.IOSROOT))
    try:
        scene = FBX.FbxScene.Create(manager, "")
        scene.GetGlobalSettings().SetTimeMode(FBX.FbxTime.EMode.eFrames24)
        stack = FBX.FbxAnimStack.Create(scene, "take")
        layer = FBX.FbxAnimLayer.Create(scene, "BaseLayer")
        stack.AddMember(layer)
        fill(scene, stack, layer)
        exporter = FBX.FbxExporter.Create(manager, "")
        if not exporter.Initialize(path, -1, manager.GetIOSettings()):
            raise RuntimeError(f"cannot write {path}")
        exporter.Export(scene)
        exporter.Destroy()
    finally:
        manager.Destroy()
    return path


def _frame_time(frame: float):
    """an ``FbxTime`` at a frame of 24 fps, between two at its own tick"""
    one = FBX.FbxTime()
    one.SetFrame(1, FBX.FbxTime.EMode.eFrames24)
    return FBX.FbxTime(int(round(frame * one.Get())))


def _keys(curve, keys, before=None, after=None) -> None:
    """``curve`` keyed: each of ``keys`` (frame, value, kind, tangent, right
    slope, next left slope, weights or None, steps to the next key's value);
    ``before`` and ``after`` (extrapolation number, count) or None"""
    definition = FBX.FbxAnimCurveDef
    kinds      = getattr(FBX.FbxAnimCurveBase, "EExtrapolationType", None) or FBX.FbxAnimCurve.EExtrapolationType
    curve.KeyModifyBegin()
    for frame, value, kind, tangent, right, left, weights, to_next in keys:
        when  = _frame_time(frame)
        index = curve.KeyAdd(when)[0]
        curve.KeySet(
            index,
            when,
            float(value),
            getattr(definition.EInterpolationType, f"eInterpolation{kind.title()}"),
            getattr(definition.ETangentMode, tangent),
            float(right),
            float(left),
            definition.EWeightedMode.eWeightedNone if weights is None else definition.EWeightedMode.eWeightedAll,
            1.0 / 3.0 if weights is None else float(weights[0]),
            1.0 / 3.0 if weights is None else float(weights[1]),
        )
        mode = "eConstantNext" if to_next else "eConstantStandard"
        curve.KeySetConstantMode(index, getattr(definition.EConstantMode, mode))
    curve.KeyModifyEnd()
    names = {1: "eConstant", 2: "eRepetition", 3: "eMirrorRepetition", 4: "eKeepSlope"}
    for side, set_kind, set_count in ((before, curve.SetPreExtrapolation, curve.SetPreExtrapolationCount),
                                      (after, curve.SetPostExtrapolation, curve.SetPostExtrapolationCount)):
        if side is None:
            continue
        if side[0] in names:
            kind = getattr(kinds, names[side[0]])
        else:
            try:
                kind = kinds(side[0])
            except (TypeError, ValueError):
                continue  # a binding that names no relative repetition: that end stays constant
        set_kind(kind)
        set_count(side[1])


def random_curves(path: str, seed: int, weighted: bool = False) -> str:
    """an sdk file of 48 curves, each on a node's translate x: two to five
    keys on and off the frame grid within 48 frames, values within 100, each
    key constant (standard or next), linear or cubic with user or broken
    slopes within 200, each end going on as one of the sdk's extrapolations
    (constant, repetition, mirrored, keep slope, relative repetition) for
    good or for one or two periods. ``weighted``: every key cubic, both
    handles of each span weighted 0.1 to 0.9"""
    rng    = np.random.default_rng(seed)
    counts = (EXTRAPOLATION_ON, 1, 2)

    def fill(scene, stack, layer):
        for n in range(48):
            node = FBX.FbxNode.Create(scene, f"n{n}")
            scene.GetRootNode().AddChild(node)
            node.LclTranslation.GetCurveNode(layer, True)
            curve  = typed(node.LclTranslation.GetCurve(layer, "X", True), FBX.FbxAnimCurve, FBX)
            count  = int(rng.integers(2, 6))
            grid   = np.sort(rng.choice(48, count, replace=False))
            frames = grid + rng.uniform(0.0, 0.99, count) * rng.integers(0, 2, count)
            keys   = []
            for frame in frames.tolist():
                kind    = "cubic" if weighted else str(rng.choice(["constant", "linear", "cubic"]))
                tangent = str(rng.choice(["eTangentUser", "eTangentBreak"]))
                right   = float(rng.uniform(-200.0, 200.0))
                left    = float(rng.uniform(-200.0, 200.0))
                weights = tuple(rng.uniform(0.1, 0.9, 2)) if weighted else None
                value   = float(rng.uniform(-100.0, 100.0))
                to_next = bool(rng.integers(0, 2))
                keys.append((frame, value, kind, tangent, right, left, weights, to_next))
            ends = [(int(rng.integers(1, 6)), counts[int(rng.integers(0, 3))]) for _ in range(2)]
            _keys(curve, keys, *ends)
        stack.SetLocalTimeSpan(FBX.FbxTimeSpan(_frame_time(0), _frame_time(48)))

    return _sdk_file(path, fill)


def keyed_views(path: str) -> str:
    """an sdk file of node lens holding a camera whose focal length a cubic
    curve keys at frames 2.5, 4 and 7 (35, 41.3, 50, user slopes),
    repeating before its first key, and node lamp holding a point light
    whose intensity a cubic curve keys at frames 3 and 6 (100, 300),
    carrying its first slope on before it; the take runs from frame 0 to 8,
    so both read their value at frame 0 off a span between two keys and off
    a slope"""

    def fill(scene, stack, layer):
        lens = FBX.FbxNode.Create(scene, "lens")
        zoom = FBX.FbxCamera.Create(scene, "lensShape")
        zoom.ApertureMode.Set(_enum(FBX.FbxCamera, "EApertureMode", "eFocalLength"))
        lens.SetNodeAttribute(zoom)
        lamp  = FBX.FbxNode.Create(scene, "lamp")
        point = FBX.FbxLight.Create(scene, "lampShape")
        point.LightType.Set(_enum(FBX.FbxLight, "EType", "ePoint"))
        lamp.SetNodeAttribute(point)
        for node in (lens, lamp):
            scene.GetRootNode().AddChild(node)
        zoom.FocalLength.GetCurveNode(layer, True)
        _keys(
            typed(zoom.FocalLength.GetCurve(layer, True), FBX.FbxAnimCurve, FBX),
            [(2.5, 35.0, "cubic", "eTangentUser", 17.3, -3.1, None, False),
             (4.0, 41.3, "cubic", "eTangentUser", 52.9, 8.7, None, False),
             (7.0, 50.0, "cubic", "eTangentUser", 0.0, 0.0, None, False)],
            before=(2, EXTRAPOLATION_ON),
        )
        point.Intensity.GetCurveNode(layer, True)
        _keys(
            typed(point.Intensity.GetCurve(layer, True), FBX.FbxAnimCurve, FBX),
            [(3.0, 100.0, "cubic", "eTangentUser", 613.7, 0.0, None, False),
             (6.0, 300.0, "cubic", "eTangentUser", 0.0, 0.0, None, False)],
            before=(4, EXTRAPOLATION_ON),
        )
        stack.SetLocalTimeSpan(FBX.FbxTimeSpan(_frame_time(0), _frame_time(8)))

    return _sdk_file(path, fill)


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestViews(_Files):
    """cameras and lights on their nodes, saved and read back"""

    def test_round_trip_in_a_rig(self):
        rig     = views_rig()
        cameras = CameraList([shot(rig), ortho(rig)])
        lights  = views_lights(rig)
        save_fbx(self.path("a.fbx"), rig, cameras=cameras, lights=lights)
        back = load_fbx(self.path("a.fbx"))
        self.assertSameSkeleton(back.hierarchy, rig)
        same_views(self, back.cameras, cameras)
        same_views(self, back.lights, lights)
        self.assertEqual([back.hierarchy[c.parent_uuid].name for c in back.cameras], ["shotCam", "orthoCam"])
        self.assertEqual([back.hierarchy[x.parent_uuid].name for x in back.lights], ["key", "sun", "fill"])
        self.assertEqual([x.kind for x in back.lights], ["spot", "directional", "point"])
        self.assertEqual((back.clip, back.meshes, back.skins, back.uvs, back.materials, back.morphs), (None,) * 6)
        # the nodes are Maya's transforms, no rotate axis, their worlds as before
        np.testing.assert_array_equal(np.asarray(back.hierarchy.rotate_axis), 0.0)
        np.testing.assert_allclose(np.asarray(back.hierarchy.world_matrix), np.asarray(rig.world_matrix), rtol=0, atol=1e-12)
        # a second cycle, bit for bit
        save_fbx(self.path("b.fbx"), *back)
        again = load_fbx(self.path("b.fbx"))
        self.assertSameSkeleton(again.hierarchy, back.hierarchy)
        same_views(self, again.cameras, back.cameras)
        same_views(self, again.lights, back.lights)
        # the class routes read the nodes alone
        self.assertEqual(HierarchyData.load_fbx(self.path("a.fbx")).name, rig.name)

    def test_the_file_is_what_maya_writes(self):
        """the node turns and the properties Maya 2025's exporter writes
        (measured): post rotation (0, -90, 0) on a camera's node, (-90, 0, 0)
        on a spot's and a directional light's, none on a point light's; the
        focal length and film back as they are in focal length mode, the
        gate fit, ortho zoom = width / 30, intensity x 100, inner and outer
        angles; the camera's view down the file's +X, a light's down -Y"""
        rig     = views_rig()
        cameras = CameraList([shot(rig), ortho(rig)])
        lights  = views_lights(rig)
        save_fbx(self.path("a.fbx"), rig, cameras=cameras, lights=lights)
        found  = fbx_nodes(self.path("a.fbx"))
        worlds = {node.name: np.asarray(node.world_matrix) for node in rig}
        post, world, props = found["shotCam"]
        np.testing.assert_allclose(post, (0.0, -90.0, 0.0), rtol=0, atol=1e-9)
        self.assertEqual(props["FocalLength"], 50.0)
        self.assertEqual((props["FilmWidth"], props["FilmHeight"]), (1.0, 0.6))
        self.assertEqual(props["GateFit"], _enum(FBX.FbxCamera, "EGateFit", "eFitVertical"))
        self.assertEqual(props["ApertureMode"], _enum(FBX.FbxCamera, "EApertureMode", "eFocalLength"))
        self.assertEqual(props["Projection"], _enum(FBX.FbxCamera, "EProjectionType", "ePerspective"))
        self.assertEqual((props["NearPlane"], props["FarPlane"]), (1.0, 5000.0))
        # fbx's camera looks down its node's +X: our -Z; its up is our +Y
        np.testing.assert_allclose(world[0, 0, :3], -worlds["shotCam"][2, :3], rtol=0, atol=1e-9)
        np.testing.assert_allclose(world[0, 1, :3], worlds["shotCam"][1, :3], rtol=0, atol=1e-9)
        np.testing.assert_allclose(world[0, 3, :3], worlds["shotCam"][3, :3], rtol=0, atol=1e-9)
        np.testing.assert_allclose(props["Interest"], worlds["shotCam"][3, :3] - 5.0 * worlds["shotCam"][2, :3], rtol=0, atol=1e-9)
        np.testing.assert_allclose(props["Up"], worlds["shotCam"][1, :3], rtol=0, atol=1e-9)
        post, world, props = found["orthoCam"]
        self.assertEqual(props["Projection"], _enum(FBX.FbxCamera, "EProjectionType", "eOrthogonal"))
        self.assertAlmostEqual(props["OrthoZoom"], 50.0 / 30.0, places=12)
        for name, turned, kind, intensity, decay in (
            ("key", True, "eSpot", 250.0, "eQuadratic"), ("sun", True, "eDirectional", 50.0, "eNone"), ("fill", False, "ePoint", 100.0, "eLinear"),
        ):
            with self.subTest(name):
                post, world, props = found[name]
                np.testing.assert_allclose(post, (-90.0, 0.0, 0.0) if turned else (0.0, 0.0, 0.0), rtol=0, atol=1e-9)
                self.assertEqual(props["LightType"], _enum(FBX.FbxLight, "EType", kind))
                self.assertEqual(props["Intensity"], intensity)
                self.assertEqual(props["DecayType"], _enum(FBX.FbxLight, "EDecayType", decay))
                if turned:
                    # fbx's light shines down its node's -Y: our -Z
                    np.testing.assert_allclose(-world[0, 1, :3], -worlds[name][2, :3], rtol=0, atol=1e-9)
                np.testing.assert_allclose(world[0, 3, :3], worlds[name][3, :3], rtol=0, atol=1e-9)
        self.assertEqual((found["key"][2]["InnerAngle"], found["key"][2]["OuterAngle"]), (50.0, 60.0))
        np.testing.assert_allclose(found["fill"][2]["Color"], (1.0, 0.9, 0.8), rtol=0, atol=1e-12)

    def test_round_trip_in_a_clip(self):
        """the camera's node keyed: its rotate curves come back as written,
        the camera on it; the lights on theirs"""
        rig     = views_rig()
        clip    = views_clip(rig)
        cameras = CameraList([shot(rig), ortho(rig)])
        lights  = views_lights(rig)
        save_fbx(self.path("a.fbx"), clip=clip, cameras=cameras, lights=lights)
        back = load_fbx(self.path("a.fbx"))
        self.assertIsNone(back.hierarchy)
        got = back.clip.active
        self.assertEqual(got.take, "pan")
        np.testing.assert_array_equal(np.asarray(got.frames.rotate), at_float32(clip.frames.rotate))
        np.testing.assert_array_equal(np.asarray(got.frames.rotate_axis), 0.0)
        same_views(self, back.cameras, cameras)
        same_views(self, back.lights, lights)
        self.assertEqual([got[c.parent_uuid].name for c in back.cameras], ["shotCam", "orthoCam"])
        self.assertEqual(counts(self.path("a.fbx"))["stacks"], 1)
        save_fbx(self.path("b.fbx"), *back)
        again = load_fbx(self.path("b.fbx"))
        np.testing.assert_array_equal(np.asarray(again.clip.active.frames.rotate), np.asarray(got.frames.rotate))
        same_views(self, again.cameras, back.cameras)

    def test_another_writers_file(self):
        """a camera given by its field of view on a node with no post
        rotation: the focal length the view gives, the node turned so the
        camera looks down our -Z where the file's looks down +X, on every
        frame of the keyed take; a directional light likewise, our -Z where
        the file's shines down -Y; keyed attributes read at the first frame
        with a warning; an area, a volume and an ambient light skipped with
        one"""
        path = other_writer(self.path("other.fbx"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            back = load_fbx(path)
        messages = [str(w.message) for w in caught]
        self.assertEqual(len([m for m in messages if "reads point, directional and spot lights" in m]),   1)
        self.assertEqual(len([m for m in messages if "camera 'lensShape' keys ['FocalLength']" in m]),    1)
        self.assertEqual(len([m for m in messages if "point light 'lampShape' keys ['Intensity']" in m]), 1)
        skipped = [m for m in messages if "reads point, directional and spot lights" in m][0]
        for name in ("area light 'areaShape'", "volume light 'volShape'", "ambient light 'ambShape'"):
            self.assertIn(name, skipped)

        clip = back.clip.active
        self.assertEqual(clip.name, ["cam", "lens", "sun", "lamp", "area", "vol", "amb"])
        self.assertEqual([node.node_type for node in clip], ["transform"] * 7)
        cameras = {c.name: c for c in back.cameras}
        self.assertAlmostEqual(cameras["camShape"].focal_length, 1.0 * 25.4 / (2.0 * math.tan(math.radians(30.0))), places=9)
        self.assertEqual((cameras["camShape"].horizontal_film_aperture, cameras["camShape"].vertical_film_aperture), (1.0, 0.5))
        self.assertEqual(cameras["lensShape"].focal_length, 35.0)  # the first frame's
        lights = {x.name: x for x in back.lights}
        self.assertEqual(sorted(lights), ["lampShape", "sunShape"])
        self.assertEqual(lights["lampShape"].intensity, 1.0)  # 100 at the first frame

        # the file's views, frame by frame
        found = fbx_nodes(path, frames=range(FRAMES))
        ours  = np.asarray(clip.frames.world_matrix)
        cam   = clip.name.index("cam")
        sun   = clip.name.index("sun")
        np.testing.assert_allclose(-ours[:, cam, 2, :3], found["cam"][1][:, 0, :3],  rtol=0, atol=1e-6)  # our -Z, its +X
        np.testing.assert_allclose(ours[:, cam, 1, :3],  found["cam"][1][:, 1, :3],  rtol=0, atol=1e-6)  # our +Y, its +Y
        np.testing.assert_allclose(ours[:, cam, 3, :3],  found["cam"][1][:, 3, :3],  rtol=0, atol=1e-6)
        np.testing.assert_allclose(-ours[:, sun, 2, :3], -found["sun"][1][:, 1, :3], rtol=0, atol=1e-9)  # our -Z, its -Y
        np.testing.assert_array_equal(np.asarray(clip.frames.rotate_axis), 0.0)
        self.assertTrue(clip.keyed[cam])
        # the turned rotate is continuous along the frames: no branch flip
        # (a flip steps by 180 or 360); the composed eulers step faster than
        # the file's 22.5 a frame where the composition bends them
        self.assertLess(float(np.abs(np.diff(np.asarray(clip.frames.rotate)[:, cam], axis=0)).max()), 180.0)

    def test_refusals_and_warnings(self):
        rig = views_rig()

        def refused(message, **kwargs):
            with self.assertRaisesRegex(ValueError, message):
                save_fbx(self.path("refused.fbx"), rig, **kwargs)
            self.assertFalse(os.path.exists(self.path("refused.fbx")))

        refused("camera 'shotShape' sits on joint 'jnt'", cameras=CameraData(name="shotShape", parent_uuid=rig["jnt"].uuid))
        refused("spot light 'keyShape' sits on joint 'jnt'", lights=LightData(name="keyShape", kind="spot", parent_uuid=rig["jnt"].uuid))
        two = CameraList([shot(rig), CameraData(name="again", parent_uuid=rig["shotCam"].uuid)])
        refused("camera 'shotShape' and camera 'again' sit on node 'shotCam'; a node holds one shape", cameras=two)
        refused("camera 'shotShape' and the unnamed point light on node 'shotCam' sit on node 'shotCam'",
                cameras=shot(rig), lights=LightData(parent_uuid=rig["shotCam"].uuid))
        mesh = MeshData(indices=[0, 1, 2], counts=[3], points=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], name="tri", parent_uuid=rig["shotCam"].uuid)
        refused("mesh 'tri' and camera 'shotShape' sit on node 'shotCam'", meshes=mesh, cameras=shot(rig))
        refused("camera 'shotShape' sits on node 'grp', which has children", cameras=CameraData(name="shotShape", parent_uuid=rig["grp"].uuid))
        turned                    = views_rig()
        turned["key"].rotate_axis = (0.0, 5.0, 0.0)
        with self.assertRaisesRegex(ValueError, "spot light 'keyShape' sits on node 'key', which holds a rotate axis"):
            save_fbx(self.path("refused.fbx"), turned, lights=views_lights(turned)[0])
        with self.assertRaisesRegex(TypeError, "the cameras are a CameraList or a CameraData, not a LightData"):
            save_fbx(self.path("refused.fbx"), rig, cameras=LightData())
        with self.assertRaisesRegex(TypeError, "the lights are a LightList or a LightData, not a list"):
            save_fbx(self.path("refused.fbx"), rig, lights=[LightData()])

        # what fbx cannot hold: one warning each, the file written without it
        scaled              = shot(rig)
        scaled.camera_scale = 2.0
        drops               = views_lights(rig)
        drops[0].dropoff    = 3.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_fbx(self.path("warned.fbx"), rig, cameras=scaled, lights=drops)
        messages = [str(w.message) for w in caught]
        self.assertEqual(len([m for m in messages if "camera 'shotShape': fbx holds no camera scale" in m]), 1)
        self.assertEqual(len([m for m in messages if "spot light 'keyShape': fbx holds no dropoff" in m]), 1)
        back = load_fbx(self.path("warned.fbx"))
        self.assertEqual((back.cameras[0].camera_scale, back.lights[0].dropoff), (1.0, 0.0))

    def test_a_shape_naming_no_node_goes_on_a_root(self):
        camera = CameraData(name="free")
        light  = LightData(name="lamp", kind="directional")
        save_fbx(self.path("a.fbx"), cameras=camera, lights=light)
        back = load_fbx(self.path("a.fbx"))
        self.assertEqual(back.hierarchy.name, ["free", "lamp"])
        np.testing.assert_array_equal(np.asarray(back.hierarchy.world_matrix), np.broadcast_to(np.eye(4), (2, 4, 4)))
        self.assertEqual([back.hierarchy[c.parent_uuid].name for c in back.cameras], ["free"])
        self.assertEqual([back.hierarchy[x.parent_uuid].name for x in back.lights], ["lamp"])
        same_views(self, back.cameras, CameraList([camera]))
        same_views(self, back.lights, LightList([light]))

    def test_lists(self):
        """each list through its own save_fbx and load_fbx"""
        rig     = views_rig()
        cameras = CameraList([shot(rig), ortho(rig)])
        lights  = views_lights(rig)
        path    = self.path("cameras.fbx")
        cameras.save_fbx(path)
        same_views(self, CameraList.load_fbx(path), cameras)
        # no hierarchy went with them: a root node each at identity, named
        # after its shape, in the list's order
        held = load_fbx(path)
        self.assertEqual(held.hierarchy.name, ["shotShape", "orthoShape"])
        np.testing.assert_array_equal(np.asarray(held.hierarchy.world_matrix), np.broadcast_to(np.eye(4), (2, 4, 4)))
        none = LightList.load_fbx(path)
        self.assertIs(type(none), LightList)
        self.assertEqual(len(none), 0)
        path = self.path("lights.fbx")
        lights.save_fbx(path)
        same_views(self, LightList.load_fbx(path), lights)
        self.assertEqual(load_fbx(path).hierarchy.name, ["keyShape", "sunShape", "fillShape"])
        none = CameraList.load_fbx(path)
        self.assertIs(type(none), CameraList)
        self.assertEqual(len(none), 0)
        # under a rig, both kinds in one file: each list reads its own alone
        path = self.path("both.fbx")
        save_fbx(path, hierarchy=rig, cameras=cameras, lights=lights)
        same_views(self, CameraList.load_fbx(path), cameras)
        same_views(self, LightList.load_fbx(path), lights)
        path = self.path("ascii.fbx")
        lights.save_fbx(path, as_ascii=True)
        same_views(self, LightList.load_fbx(path), lights)


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestEvaluate(_Files):
    """a curve's value at a time as the native reader works it out
    (``cgmath.formats._native.takes.evaluate``), which a keyed camera or
    light property reads at the take's first frame, against the SDK's
    ``FbxAnimCurve::Evaluate``"""

    def evaluations(self, path: str, seed: int) -> tuple:
        """(native, sdk) values of every curve of the file at 40 random ticks
        from three of its spans before its first key to three past its last,
        and on each key"""
        rng    = np.random.default_rng(seed)
        held   = [record for record in records.read_file(path).first("Objects").kids if record.name == "AnimationCurve"]
        curves = native_keys.Curves(held)
        ours   = []
        theirs = []
        with open_fbx(path, FBX) as scene:
            criteria = FBX.FbxCriteria.ObjectType(FBX.FbxAnimCurve.ClassId)
            self.assertEqual(scene.GetSrcObjectCount(criteria), len(held))
            for row in range(len(held)):
                curve = typed(scene.GetSrcObject(criteria, row), FBX.FbxAnimCurve, FBX)
                when  = [curve.KeyGetTime(i).Get() for i in range(curve.KeyGetCount())]
                self.assertEqual(curves.when[curves.keys(row)].tolist(), when)
                span  = when[-1] - when[0]
                ticks = np.concatenate([rng.integers(when[0] - 3 * span, when[-1] + 3 * span + 1, 40), when])
                for tick in ticks.tolist():
                    value = curve.Evaluate(FBX.FbxTime(int(tick)))
                    theirs.append(float(value[0] if isinstance(value, tuple) else value))
                    ours.append(takes.evaluate(curves, row, int(tick)))
        return np.array(ours), np.array(theirs)

    def test_curves_evaluate_to_the_bit(self):
        """constant, linear and cubic keys, user and broken slopes, every
        extrapolation for good or for a period or two: the SDK's number"""
        ours, theirs = self.evaluations(random_curves(self.path("curves.fbx"), 11), 12)
        np.testing.assert_array_equal(ours, theirs)

    def test_weighted_spans_within_a_few_steps(self):
        """weighted handles (0.1 to 0.9): the SDK solves for the share of the
        bezier its own way, native lands within a few 32-bit steps of its
        number (values here within 600, a step under 7e-5)"""
        ours, theirs = self.evaluations(random_curves(self.path("weighted.fbx"), 21, weighted=True), 22)
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-3)
        self.assertTrue((np.float32(ours) == ours).all())

    def test_keyed_views_read_as_the_sdk_evaluates(self):
        """a focal length read off a span its curve's repetition folds frame
        0 onto, an intensity off its curve's first slope carried on before
        it: the native reader's numbers are the SDK backend's"""
        path = keyed_views(self.path("keyed.fbx"))
        self.addCleanup(fbx_backend, fbx_backend())
        read = []
        for backend in ("sdk", "native"):
            fbx_backend(backend)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                back = load_fbx(path)
            read.append((back.cameras[0].focal_length, back.lights[0].intensity))
        self.assertEqual(read[0], read[1])
        focal, intensity = read[1]
        self.assertTrue(41.3 < focal < 50.0, focal)
        self.assertTrue(intensity < 1.0, intensity)


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestMayaViews(_Recorded):
    """Maya 2025's export of its cameras and lights read as Maya shows them,
    and Maya's import of ours; as recorded"""

    CAMERA_FIELDS = (
        ("focalLength", "focal_length"), ("horizontalFilmAperture", "horizontal_film_aperture"),
        ("verticalFilmAperture", "vertical_film_aperture"), ("lensSqueezeRatio", "lens_squeeze_ratio"),
        ("nearClipPlane", "near_clip_plane"), ("farClipPlane", "far_clip_plane"),
    )
    FITS = ("fill", "horizontal", "vertical", "overscan")

    def test_mayas_export_reads_as_maya_shows_it(self):
        """every camera attribute as Maya holds it (the camera scale apart,
        which Maya's export drops: it reads 1), every light's, the kinds, the
        node worlds within 1e-6, the ambient, area and volume lights
        skipped with one warning"""
        held = self.case("views_export")
        made = held.value("made")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            back = load_fbx(self.fixture("maya.fbx"))
        self.assertEqual(len([w for w in caught if "reads point, directional and spot lights" in str(w.message)]), 1)
        rig = back.hierarchy if back.hierarchy is not None else back.clip.active.frames[0]
        for node in made:
            with self.subTest(node):
                self.assertEqual(rig[node].node_type, "transform")
                np.testing.assert_allclose(np.asarray(rig[node].world_matrix), held.array(f"world/{node}"), rtol=0, atol=1e-6)
        cameras  = {rig[c.parent_uuid].name: c for c in back.cameras}
        readings = held.value("cameras")
        self.assertEqual(sorted(cameras), ["orthoCam1", "plainCam1", "tunedCam1"])
        for node, camera in cameras.items():
            shape = readings[node]
            with self.subTest(node):
                for attr, field in self.CAMERA_FIELDS + (("orthographicWidth", "orthographic_width"),):
                    self.assertAlmostEqual(getattr(camera, field), shape[attr], places=9, msg=attr)
                self.assertEqual(camera.film_fit, self.FITS[shape["filmFit"]])
                np.testing.assert_allclose(camera.film_offset, [shape["horizontalFilmOffset"], shape["verticalFilmOffset"]], rtol=0, atol=1e-12)
                self.assertEqual(camera.orthographic, bool(shape["orthographic"]))
                self.assertEqual(camera.camera_scale, 1.0)
        self.assertEqual(readings["tunedCam1"]["cameraScale"], 2.0)  # what the file lost
        lights   = {rig[x.parent_uuid].name: x for x in back.lights}
        readings = held.value("lights")
        self.assertEqual(sorted(lights), ["directionalLight", "pointLight", "spotLight"])
        for node, light in lights.items():
            shape = readings[node]
            with self.subTest(node):
                self.assertEqual(light.kind, shape["type"][: -len("Light")])
                np.testing.assert_allclose(light.color, shape["color"], rtol=0, atol=1e-12)
                self.assertAlmostEqual(light.intensity, shape["intensity"], places=9)
                self.assertEqual(light.decay_rate, shape["decayRate"])
                if light.kind == "spot":
                    self.assertAlmostEqual(light.cone_angle, shape["coneAngle"], places=9)
                    self.assertAlmostEqual(light.penumbra_angle, shape["penumbraAngle"], places=9)
                    self.assertEqual(light.dropoff, 0.0)  # what the file lost
        self.assertEqual(readings["spotLight"]["dropoff"], 3.0)

    def test_maya_imports_our_save_as_we_hold_it(self):
        """our cameras and lights, imported: Maya's camera and light shapes
        with our attributes, on transforms at our worlds within 1e-6"""
        held    = self.case("views_import")
        rig     = views_rig()
        cameras = CameraList([shot(rig), ortho(rig)])
        lights  = views_lights(rig)
        self.assertFreshSave(self.fixture("ours.fbx"), hierarchy=rig, cameras=cameras, lights=lights)
        worlds = {node.name: np.asarray(node.world_matrix) for node in rig}
        for node in rig:
            with self.subTest(node.name):
                np.testing.assert_allclose(held.array(f"world/{node.name}"), worlds[node.name], rtol=0, atol=1e-6)
        readings = held.value("cameras")
        for camera in cameras:
            node  = rig[camera.parent_uuid].name
            shape = readings[node]
            with self.subTest(node):
                self.assertEqual(shape["shape_count"], 1)
                for attr, field in self.CAMERA_FIELDS:
                    self.assertAlmostEqual(shape[attr], getattr(camera, field), places=6, msg=attr)
                self.assertEqual(shape["filmFit"], self.FITS.index(camera.film_fit))
                self.assertAlmostEqual(shape["horizontalFilmOffset"], camera.film_offset[0], places=9)
                self.assertAlmostEqual(shape["verticalFilmOffset"], camera.film_offset[1], places=9)
                self.assertEqual(bool(shape["orthographic"]), camera.orthographic)
                if camera.orthographic:
                    self.assertAlmostEqual(shape["orthographicWidth"], camera.orthographic_width, places=6)
        readings = held.value("lights")
        for light in lights:
            node  = rig[light.parent_uuid].name
            shape = readings[node]
            with self.subTest(node):
                self.assertEqual(shape["shape_count"], 1)
                self.assertEqual(shape["type"], f"{light.kind}Light")
                np.testing.assert_allclose(shape["color"], light.color, rtol=0, atol=1e-6)
                self.assertAlmostEqual(shape["intensity"], light.intensity, places=6)
                self.assertEqual(shape["decayRate"], light.decay_rate)
                if light.kind == "spot":
                    self.assertAlmostEqual(shape["coneAngle"], light.cone_angle, places=6)
                    self.assertAlmostEqual(shape["penumbraAngle"], light.penumbra_angle, places=6)

    def test_maya_reads_another_writers_camera_as_we_do(self):
        """a camera and a directional light on nodes with no post rotation,
        as another writer leaves them: Maya's import puts their transforms
        where our turn puts them, within 1e-6, on every frame"""
        held = self.case("other_writer")
        path = other_writer(self.path("other.fbx"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            same_read(self, load_fbx(path), load_fbx(self.fixture("other.fbx")))
            clip = load_fbx(self.fixture("other.fbx")).clip.active
        ours = np.asarray(clip.frames.world_matrix)
        for name in ("cam", "sun"):
            column = clip.name.index(name)
            np.testing.assert_allclose(held.array(f"world/{name}"), ours[:, column], rtol=0, atol=1e-6, err_msg=name)

    def test_angle_of_view_is_mayas(self):
        """CameraData's angle of view against Maya's own query on the tuned
        camera: squeeze 1.5, scale 2, 50 mm on a 1 by 0.6 inch back"""
        fov = self.case("views_export").value("fov")
        # Maya's query is within 1e-4 of a degree of 2 atan(aperture / 2 focal):
        # its own inch holds a few more digits of rounding (measured 5.5e-5
        # on 28.5035 degrees); neither the camera scale nor the squeeze shows
        camera = CameraData(focal_length=50.0, horizontal_film_aperture=1.0, vertical_film_aperture=0.6, lens_squeeze_ratio=1.5, camera_scale=2.0)
        self.assertAlmostEqual(camera.horizontal_angle_of_view, fov["tunedCam1"]["h"], delta=1e-3)
        self.assertAlmostEqual(camera.vertical_angle_of_view, fov["tunedCam1"]["v"], delta=1e-3)
        plain = CameraData()
        self.assertAlmostEqual(plain.horizontal_angle_of_view, fov["plainCam1"]["h"], delta=1e-3)


if __name__ == "__main__":
    unittest.main()
