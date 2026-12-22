"""FbxFile: an fbx file held open, read a kind at a time, saved back as it was read.

Each property equals load_fbx's field of the same name, in any order the
properties are read, the nodes' uuids shared by all of them; a property
reads what it depends on alone. A save of the untouched file writes the
SDK's own scene: everything the SDK reads is kept, cgmath's kinds and what
cgmath does not read (a bind pose, an LOD group, user properties) alike,
in the file's own axes and unit, its embedded media embedded again, named
beside the saved file. A record added, removed or moved under another node
refuses the save (the values of a record changed: test_fbx_edit). A binary
file no fbx reader takes is refused in load_fbx's words. The tests need the
Autodesk SDK; the Maya files were written by Maya 2025, recorded once
(maya_fixtures), and need no Maya.
"""

import base64
import collections
import copy
import os
import pickle
import re
import shutil
import struct
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
from cgmath._tests.maya_fixtures import recorded, same_read
from cgmath._tests.test_fbx_materials import box, materials, plane, plane_uvs
from cgmath._tests.test_fbx_morphs import face_morphs
from cgmath._tests.test_fbx_nurbs import sheet, wave
from cgmath._tests.test_skeleton_fbx import _Files, bundle
from cgmath.formats import FbxContents, FbxFile, _fbx_file, fbx_backend, load_fbx, save_fbx
from cgmath.formats._fbx_io import FbxReadError, load_sdk, open_fbx, typed
from cgmath.formats._native import document, records
from cgmath.geometry import (
    CameraData,
    CameraList,
    LightData,
    LightList,
    MeshList,
    NurbsCurveData,
    NurbsCurveList,
    NurbsSurfaceData,
    NurbsSurfaceList,
)

FBX = load_sdk()

FIELDS = FbxContents._fields

# Maya's files, every kind and quirk the reader takes among them: skinned,
# Z-up in cm and in metres, embedded and linked textures, keyed blend
# shapes, cameras and lights (an ambient and an area light warned on), a
# camera keyed by another writer, NURBS shapes, pivots, vertex colours,
# several takes, no UVs, a keyed visibility
MAYA_FILES = (
    ("skin_geo", "maya.fbx"),
    ("uvs_export", "maya.fbx"),
    ("zup_skinned", "z_cm.fbx"),
    ("zup", "z_m.fbx"),
    ("materials_export", "maya_embedded.fbx"),
    ("materials_export", "maya_linked.fbx"),
    ("normals_export", "maya_embedded.fbx"),
    ("morphs_export", "maya.fbx"),
    ("views_export", "maya.fbx"),
    ("other_writer", "other.fbx"),
    ("nurbs_export", "maya_rational_surface.fbx"),
    ("pivots_export", "maya.fbx"),
    ("colors_export", "shared.fbx"),
    ("takes_each", "ours.fbx"),
    ("uvs_none", "maya.fbx"),
    ("visibility_locator", "maya.fbx"),
    ("two_meshes", "ours.fbx"),
    ("rrss", "source.fbx"),
)

USER = None if FBX is None else FBX.FbxPropertyFlags.EFlags.eUserDefined


def maya_file(case: str, name: str) -> str:
    return recorded(case).path(name)


def every_kind(path: str) -> str:
    """a file of every kind cgmath reads: bundle()'s bind pose, its clip,
    the skinned body and its skin; the materials test's plane and box, the
    plane's UV set, its textured lambert (an embedded texture) and phong,
    the box's phong, and the morphs test's targets; a camera, a spot light,
    a curve and a surface. Every shape the bind pose holds no node for goes
    on a root node of its own"""
    data   = bundle()
    shapes = MeshList([plane(), box()])
    held   = MeshList([data["meshes"], shapes[0], shapes[1]])
    save_fbx(
        path,
        hierarchy = data["hierarchy"],
        clip      = data["clip"],
        meshes    = held,
        skins     = data["skins"],
        uvs       = plane_uvs(shapes[0]),
        cameras   = CameraList([CameraData(name="shotShape", focal_length=50.0)]),
        lights    = LightList([LightData(name="keyShape", kind="spot", intensity=2.0)]),
        materials = materials(shapes),
        morphs    = face_morphs(shapes),
        curves    = NurbsCurveList([NurbsCurveData(points=wave(6), degree=3)]),
        surfaces  = NurbsSurfaceList([NurbsSurfaceData(points=sheet(4, 4), degree_u=3, degree_v=3, periodic_u=False, periodic_v=False)]),
    )
    return path


def extended(source: str, path: str) -> str:
    """``source`` with what cgmath does not read added through the SDK,
    written by the handle's own save: an LOD group on a new root node, a
    user property on it, and a user property on the first node"""
    with FbxFile(source, verbose=False) as f:
        scene = f._scene
        group = FBX.FbxLODGroup.Create(scene, "lodShape")
        node  = FBX.FbxNode.Create(scene, "lod")
        node.SetNodeAttribute(group)
        scene.GetRootNode().AddChild(node)
        for owner, name in ((node, "lodNote"), (scene.GetRootNode().GetChild(0), "rigNote")):
            prop = FBX.FbxProperty.Create(owner, FBX.FbxDoubleDT, name)
            prop.ModifyFlag(USER, True)
            FBX.FbxPropertyDouble1(prop).Set(2.5)
        f.save(path)
    return path


def census(path: str) -> tuple:
    """what the SDK reads of a file: its objects by class, its properties,
    its user properties, its curve keys, and its poses"""
    kinds = collections.Counter()
    props = user = keys = 0
    with open_fbx(path, FBX) as scene:
        for i in range(scene.GetSrcObjectCount()):
            held = scene.GetSrcObject(i)
            kinds[str(held.GetClassId().GetName())] += 1
            prop = held.GetFirstProperty()
            while prop.IsValid():
                props += 1
                user  += bool(prop.GetFlag(USER))
                prop = held.GetNextProperty(prop)
        wanted = FBX.FbxCriteria.ObjectType(FBX.FbxAnimCurve.ClassId)
        for i in range(scene.GetSrcObjectCount(wanted)):
            keys += typed(scene.GetSrcObject(wanted, i), FBX.FbxAnimCurve, FBX).KeyGetCount()
        poses = scene.GetPoseCount()
    return dict(kinds), props, user, keys, poses


def read(f: FbxFile, order) -> FbxContents:
    """the handle's properties read in ``order``, as one load_fbx result"""
    for field in order:
        getattr(f, field)
    return FbxContents(*(getattr(f, field) for field in FIELDS))


def one(field: str, value):
    """a load_fbx-like result of one field, for same_read"""
    return collections.namedtuple("One", (field,))(value)


def node_uuids(held) -> list:
    """the uuids of the nodes a read's shapes sit on: the hierarchy's,
    else the clip's"""
    if held.hierarchy is not None:
        return [node.uuid for node in held.hierarchy]
    if held.clip is not None:
        return [node.uuid for node in held.clip[0]]
    return []


def damaged(source: str, folder: str) -> dict:
    """{what: path} of files no fbx reader takes, made in ``folder`` from
    ``source``, a binary file: a version between the seven read, a header
    naming another version, a FileId of 15 bytes, a CreationTime the bytes
    after the records do not follow, the file cut 8 bytes after its records
    and in half, a record ending past its parent, a value of no type known"""
    with open(source, "rb") as stream:
        data = stream.read()
    held  = records.read_file(source)
    head  = 24 if held.wide else 12
    after = held.kids[-1]._end + head + 1

    def edited(name: str, value, child: str = None) -> bytes:
        kids   = [kid.thaw() for kid in held.kids]
        record = next(kid for kid in kids if kid.name == name)
        if child is not None:
            record = record.first(child)
        record.values[0] = value
        return records.to_bytes(kids, held.version, held.closing)

    inner = held.kids[0].kids[0]
    past  = bytearray(data)
    struct.pack_into("<Q" if held.wide else "<I", past, inner._at - 1 - len(inner.name) - head, held.kids[0]._end + 8)
    unknown            = bytearray(data)
    unknown[inner._at] = ord("X")
    made = {
        "version 7250":          data[:23] + struct.pack("<I", 7250) + data[27:],
        "header 7500":           edited("FBXHeaderExtension", 7500, "FBXVersion"),
        "file id of 15 bytes":   edited("FileId", bytes(15)),
        "another creation time": edited("CreationTime", "1971-01-01 10:00:00:000"),
        "cut after its records": data[:after + 8],
        "cut in half":           data[:len(data) // 2],
        "past its parent":       bytes(past),
        "unknown type":          bytes(unknown),
    }
    paths = {}
    for what, raw in made.items():
        paths[what] = os.path.join(folder, what.replace(" ", "_") + ".fbx")
        with open(paths[what], "wb") as stream:
            stream.write(raw)
    return paths


# a video's or texture's block of an ASCII file, and a line of one naming a file
_ASCII_MEDIA = re.compile(r'^\t(Video|Texture): [^\n]*?"(?:Video|Texture)::([^"]*)"[^\n]*\{\n(.*?)^\t\}', re.M | re.S)
_ASCII_ROW = re.compile(
    r'^\t+(?:P: "(Path|RelPath)", "KString", "XRefUrl", "", |(Filename|FileName|RelativeFilename): )"([^"]*)"', re.M
)

# the relative ones among the fields naming a media file
RELATIVE = ("RelPath", "RelativeFilename")


def media_rows(path: str, as_ascii: bool) -> list:
    """(kind, object, field, value) of each path a file's videos and
    textures name their media by, in the file's order: a video's Path,
    RelPath, Filename and RelativeFilename, a texture's FileName and
    RelativeFilename"""
    out = []
    if as_ascii:
        with open(path, encoding="utf-8", errors="surrogateescape") as stream:
            text = stream.read()
        for block in _ASCII_MEDIA.finditer(text):
            for row in _ASCII_ROW.finditer(block.group(3)):
                out.append((block.group(1), block.group(2), row.group(1) or row.group(2), row.group(3)))
        return out
    for kid in records.read_file(path).first("Objects").kids:
        if kid.name in ("Video", "Texture"):
            name = kid.values[1].split("\x00")[0]
            for record in kid.kids:
                if record.name in ("Filename", "FileName", "RelativeFilename"):
                    out.append((kid.name, name, record.name, record.values[0]))
                elif record.name == "Properties70":
                    rows = [row for row in record.kids if row.values[0] in ("Path", "RelPath")]
                    out += [(kid.name, name, row.values[0], row.values[4]) for row in rows]
    return out


def blobs(path: str, as_ascii: bool) -> list:
    """the bytes of each media file a file embeds, sorted"""
    if as_ascii:
        with open(path, "rb") as stream:
            text = stream.read()
        return sorted(base64.b64decode(held) for held in re.findall(rb'Content: ,\s*"([^"]*)"', text))
    out = []
    for kid in records.read_file(path).first("Objects").kids:
        content = kid.first("Content") if kid.name == "Video" else None
        if content is not None and content.values and len(content.values[0]):
            out.append(bytes(content.values[0]))
    return sorted(out)


def strings(path: str, as_ascii: bool) -> list:
    """every string value of a binary file, every line of an ASCII one"""
    if as_ascii:
        with open(path, encoding="utf-8", errors="surrogateescape") as stream:
            return stream.read().splitlines()
    out = []

    def walk(kids):
        for kid in kids:
            out.extend(value for value in kid.values if isinstance(value, str))
            walk(kid.kids)

    walk(records.read_file(path).kids)
    return out


def apart(a: str, b: str, as_ascii: bool) -> list:
    """what differs between two files: each line of an ASCII file, each
    record of a binary one whose values' bytes differ, by its path of
    record names; the same names in the same order are asked of both"""
    if as_ascii:
        x, y = strings(a, True), strings(b, True)
        if len(x) != len(y):
            raise AssertionError(f"{len(x)} lines against {len(y)}")
        return [(p, q) for p, q in zip(x, y) if p != q]
    first, second = records.read_file(a), records.read_file(b)
    if (first.version, first.closing) != (second.version, second.closing):
        raise AssertionError("another version, or other closing bytes")
    out = []

    def walk(xs, ys, where):
        if [x.name for x in xs] != [y.name for y in ys]:
            raise AssertionError(f"other records under {where or 'the top'}")
        for x, y in zip(xs, ys):
            if x._buf[x._at : x._kids_at] != y._buf[y._at : y._kids_at]:
                out.append((f"{where}/{x.name}", x.values, y.values))
            walk(x.kids, y.kids, f"{where}/{x.name}")

    walk(first.kids, second.kids, "")
    return out


class _Handles(_Files):
    def assertAgrees(self, path: str, label: str = "", **options) -> None:
        """the handle's properties equal load_fbx's fields, read forwards,
        backwards and each alone, every link naming a record of its own
        handle"""
        want = load_fbx(path, verbose=False, **options)
        for name, order in (("forwards", FIELDS), ("backwards", FIELDS[::-1])):
            with FbxFile(path, verbose=False, **options) as f:
                got = read(f, order)
            same_read(self, got, want, f"{label}{name}: ")
            self.assertLinked(got, f"{label}{name}: ")
        for field in FIELDS:
            with FbxFile(path, verbose=False, **options) as f:
                same_read(self, one(field, getattr(f, field)), one(field, getattr(want, field)), f"{label}alone: ")

    def assertLinked(self, held, label: str = "") -> None:
        """every shape on a node of the read, every record on a mesh a mesh
        of it; the bind pose's nodes the clip's, uuid for uuid"""
        nodes  = set(node_uuids(held))
        meshes = {mesh.uuid for mesh in held.meshes or ()}
        for field in ("meshes", "cameras", "lights", "curves", "surfaces"):
            for item in getattr(held, field) or ():
                self.assertIn(item.parent_uuid, nodes, f"{label}{field}")
        for field in ("skins", "uvs", "materials", "morphs"):
            for item in getattr(held, field) or ():
                self.assertIn(item.mesh_uuid, meshes, f"{label}{field}")
        if held.hierarchy is not None and held.clip is not None:
            for take in held.clip:
                self.assertEqual([node.uuid for node in take], [node.uuid for node in held.hierarchy], f"{label}clip")


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestAgrees(_Handles):
    """each property is load_fbx's field, in any read order"""

    def test_every_kind(self):
        path = every_kind(self.path("every.fbx"))
        held = load_fbx(path, verbose=False)
        self.assertEqual([field for field in FIELDS if getattr(held, field) is None], [])
        self.assertAgrees(path)

    def test_maya_files(self):
        for case, name in MAYA_FILES:
            with self.subTest(case=case, name=name):
                self.assertAgrees(maya_file(case, name), f"{case}/{name} ")

    def test_textures_off(self):
        """no pixels decoded, each texture's file named, as load_fbx(...,
        textures=False) reads it"""
        path = maya_file("materials_export", "maya_embedded.fbx")
        self.assertAgrees(path, textures=False)
        with FbxFile(path, textures=False, verbose=False) as f:
            self.assertTrue(f.materials)
            self.assertTrue(all(material.texture is None for material in f.materials))
            self.assertTrue(any(material.texture_file for material in f.materials))


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestReadsAlone(_Handles):
    """a property reads what it depends on, nothing more"""

    def test_hierarchy(self):
        """the bind pose off a read of the skins alone: no mesh read, no
        record built but the nodes and the clip they ask after"""
        with FbxFile(maya_file("skin_geo", "maya.fbx"), verbose=False) as f:
            self.assertIsNotNone(f.hierarchy)
            self.assertTrue(f._reads)
            self.assertFalse([kinds for kinds in f._reads if "meshes" in kinds])
            self.assertLessEqual(set(f._values), {"hierarchy", "clip"})

    def test_meshes(self):
        """the meshes build no material"""
        with FbxFile(maya_file("materials_export", "maya_embedded.fbx"), verbose=False) as f:
            self.assertTrue(f.meshes)
            self.assertNotIn("materials", f._values)
            self.assertFalse([kinds for kinds in f._reads if "materials" in kinds])

    def test_curves(self):
        with FbxFile(maya_file("nurbs_export", "maya_rational_surface.fbx"), verbose=False) as f:
            self.assertTrue(f.curves)
            self.assertEqual(list(f._reads), [frozenset(("curves", "surfaces"))])


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestSave(_Handles):
    """an untouched save writes the SDK's own scene back"""

    def assertKept(self, source: str, saved: str) -> None:
        self.assertEqual(census(saved), census(source))
        same_read(self, load_fbx(saved, verbose=False), load_fbx(source, verbose=False), "saved: ")

    def test_untouched(self):
        """a bind pose, an LOD group and user properties, which cgmath
        does not read, kept by a save with nothing read and by one after
        every property"""
        every  = every_kind(self.path("every.fbx"))
        source = extended(every, self.path("extended.fbx"))
        kinds, _, user, _, poses = census(source)
        self.assertEqual((kinds.get("FbxLODGroup"), user, poses), (1, census(every)[2] + 2, 1))
        with FbxFile(source, verbose=False) as f:
            self.assertEqual(f.save(self.path("unread.fbx")), self.path("unread.fbx"))
            read(f, FIELDS)
            f.save(self.path("read.fbx"))
        for name in ("unread.fbx", "read.fbx"):
            with self.subTest(name=name):
                self.assertKept(source, self.path(name))

    def test_embedded_media(self):
        """a texture the file embeds is embedded again, its pixels the
        file's, whether the handle decoded them or not; no media folder is
        left beside the file"""
        for case, name in (("materials_export", "maya_embedded.fbx"), ("normals_export", "maya_embedded.fbx")):
            source = maya_file(case, name)
            want   = load_fbx(source, verbose=False).materials
            for textures in (True, False):
                with self.subTest(case=case, textures=textures):
                    out = self.path(f"{case}_{textures}.fbx")
                    with FbxFile(source, textures=textures, verbose=False) as f:
                        f.materials
                        f.save(out)
                    got = load_fbx(out, verbose=False).materials
                    self.assertEqual(len(got), len(want))
                    for x, y in zip(got, want):
                        self.assertEqual(x, y)
                    self.assertTrue(any(x.texture is not None or x.normal_map is not None for x in got))
                    self.assertEqual(sorted(os.listdir(self.folder)), sorted(x for x in os.listdir(self.folder) if x.endswith(".fbx")))

    def test_writer_adds_a_video(self):
        """the SDK's writer adds one empty FbxVideo (20 properties) to a
        file holding a material's binding table (Maya's standardSurface)
        beside a file texture; nothing else differs, the read is the
        file's, and a save of the save adds none"""
        for name in ("maya_embedded.fbx", "maya_linked.fbx"):
            with self.subTest(name=name):
                source = maya_file("materials_export", name)
                first  = self.path(f"first_{name}")
                again  = self.path(f"again_{name}")
                with FbxFile(source, verbose=False) as f:
                    f.save(first)
                with FbxFile(first, verbose=False) as f:
                    f.save(again)
                kinds, props, user, keys, poses = census(source)
                kinds["FbxVideo"] = kinds.get("FbxVideo", 0) + 1
                self.assertEqual(census(first), (kinds, props + 20, user, keys, poses))
                self.assertEqual(census(again), census(first))
                same_read(self, load_fbx(first, verbose=False), load_fbx(source, verbose=False), "saved: ")

    def test_axes_and_unit(self):
        """a Z-up file in metres comes back Z-up in metres"""
        source = maya_file("zup", "z_m.fbx")
        out    = self.path("z_m.fbx")
        with FbxFile(source, verbose=False) as f:
            f.clip
            f.save(out)

        def axes(path):
            with open_fbx(path, FBX) as scene:
                settings = scene.GetGlobalSettings()
                return tuple(settings.GetAxisSystem().GetUpVector()), settings.GetSystemUnit().GetScaleFactor()

        self.assertEqual(axes(out), axes(source))
        self.assertEqual(axes(out)[1], 100.0)
        self.assertKept(source, out)

    def test_ascii(self):
        """every object kept; the SDK's ASCII writer prints a double to
        within 1e-13 of it (measured: 4e-14 on a bind pose's worlds)"""
        source = maya_file("skin_geo", "maya.fbx")
        out    = self.path("ascii.fbx")
        with FbxFile(source, verbose=False) as f:
            f.save(out, as_ascii=True)
        with open(out, "rb") as handle:
            self.assertTrue(handle.read(64).lstrip().startswith(b";"))
        self.assertEqual(census(out), census(source))
        got, want = load_fbx(out, verbose=False), load_fbx(source, verbose=False)
        self.assertEqual([node.name for node in got.hierarchy], [node.name for node in want.hierarchy])
        np.testing.assert_allclose(np.asarray(got.hierarchy.world_matrix), np.asarray(want.hierarchy.world_matrix), rtol=0, atol=1e-13)
        np.testing.assert_allclose(np.asarray(got.meshes[0].points), np.asarray(want.meshes[0].points), rtol=0, atol=1e-13)

    def test_new_folder(self):
        source = maya_file("rrss", "source.fbx")
        out    = os.path.join(self.folder, "made", "here", "rrss.fbx")
        with FbxFile(source, verbose=False) as f:
            self.assertEqual(f.save(out), out)
        self.assertKept(source, out)

    def test_layout_refused(self):
        """a shape added on no node of the file, and a node moved under
        another in the hierarchy alone of a file whose takes hold it too,
        refuse the save, naming what to do; the target is left as it was
        and nothing else is written"""

        def reparented(f):
            f.hierarchy.list[2].parent_uuid = f.hierarchy.list[0].uuid

        source = every_kind(self.path("every.fbx"))
        target = self.path("target.fbx")
        for change, said in (
            (lambda f: f.cameras.append(CameraData(name="extraShape")), "sits on no node of the file"),
            (reparented, "under another parent, or as another kind, than the hierarchy; a file holds one set of nodes"),
        ):
            with self.subTest(said=said):
                with open(target, "wb") as handle:
                    handle.write(b"before")
                with FbxFile(source, verbose=False) as f:
                    change(f)
                    with self.assertRaises(ValueError) as caught:
                        f.save(target)
                self.assertIn(said, str(caught.exception))
                self.assertTrue(str(caught.exception).startswith("FbxFile.save: "), str(caught.exception))
                with open(target, "rb") as handle:
                    self.assertEqual(handle.read(), b"before")
                self.assertEqual(sorted(os.listdir(self.folder)), ["every.fbx", "target.fbx"])


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestHandle(_Handles):
    """open, closed, warned, neither pickled nor copied"""

    def test_closed(self):
        """the values read stay; an unread property and a save raise; the
        extracted media go"""
        f = FbxFile(maya_file("materials_export", "maya_embedded.fbx"), verbose=False)
        with f:
            meshes = f.meshes
            media  = f._media
            self.assertTrue(os.listdir(media))
            self.assertFalse(f.closed)
        self.assertTrue(f.closed)
        self.assertFalse(os.path.exists(media))
        self.assertIs(f.meshes, meshes)
        with self.assertRaisesRegex(ValueError, "is closed"):
            f.uvs
        with self.assertRaisesRegex(ValueError, "is closed"):
            f.save(self.path("closed.fbx"))
        f.close()
        self.assertIn("closed", repr(f))
        self.assertFalse(os.listdir(self.folder))

    def test_not_pickled_or_copied(self):
        with FbxFile(maya_file("rrss", "source.fbx"), verbose=False) as f:
            for call in (pickle.dumps, copy.copy, copy.deepcopy):
                with self.assertRaisesRegex(TypeError, "neither pickled nor copied"):
                    call(f)
            self.assertEqual(pickle.loads(pickle.dumps(f.hierarchy)), f.hierarchy)

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            FbxFile(self.path("none.fbx"))

    def test_warnings(self):
        """the warnings load_fbx gives, each once a handle; none quiet"""
        path = maya_file("other_writer", "other.fbx")
        with warnings.catch_warnings(record=True) as want:
            warnings.simplefilter("always")
            load_fbx(path)
        self.assertTrue(want)
        with FbxFile(path) as f:
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                read(f, FIELDS)
            with warnings.catch_warnings(record=True) as again:
                warnings.simplefilter("always")
                read(f, FIELDS[::-1])
        self.assertEqual(sorted(str(x.message) for x in got), sorted(str(x.message) for x in want))
        self.assertEqual(again, [])
        with FbxFile(path, verbose=False) as f:
            with warnings.catch_warnings(record=True) as quiet:
                warnings.simplefilter("always")
                read(f, FIELDS)
        self.assertEqual(quiet, [])


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestRefused(_Handles):
    """a file load_fbx refuses opens and saves whole"""

    def test_trimmed_surface(self):
        """the surfaces raise, every time; the rest is load_fbx's read with
        the surfaces off; the save keeps the trimmed surface"""
        source = maya_file("nurbs_export", "maya_trimmed.fbx")
        with self.assertRaisesRegex(ValueError, "trimmed"):
            load_fbx(source, verbose=False)
        want = load_fbx(source, surfaces=False, verbose=False)
        out  = self.path("trimmed.fbx")
        with FbxFile(source, verbose=False) as f:
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "trimmed"):
                    f.surfaces
            got = FbxContents(*(None if field == "surfaces" else getattr(f, field) for field in FIELDS))
            f.save(out)
        same_read(self, got, want)
        self.assertTrue(got.curves)
        self.assertEqual(census(out), census(source))


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestScene(_Handles):
    """Scene.load_fbx reads a handle as it reads the file"""

    def test_scene(self):
        from cgmath.render.scene import _FBX_FIELDS, Scene

        path = maya_file("uvs_export", "maya.fbx")
        want = Scene.load_fbx(path, verbose=False)
        with FbxFile(path, verbose=False) as f:
            got = Scene.load_fbx(f)
            self.assertEqual(got.name, want.name)
            self.assertIs(got.meshes, f.meshes)
            # the scene holds the handle's records, unchanged: the save goes
            f.save(self.path("scene.fbx"))
            with self.assertRaisesRegex(TypeError, "textures"):
                Scene.load_fbx(f, textures=False)

        def fields(scene):
            return FbxContents(*(getattr(scene, field) if field in _FBX_FIELDS else None for field in FIELDS))

        same_read(self, fields(got), fields(want))



@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestUnread(_Handles):
    """what a file holds that no record does: load_fbx says so, FbxFile
    lists it and keeps it"""

    WANT = {
        "LOD group": 1,
        "display layer": 1,
        "selection sets": 2,
        "constraint": 1,
        "HumanIK character": 1,
        "rest pose": 1,
        "user properties on shapes, materials or other objects that are no nodes": 2,
    }

    def built(self) -> str:
        """every kind, and one or two of each thing cgmath does not read"""
        source = every_kind(self.path("every.fbx"))
        path   = self.path("extras.fbx")
        with FbxFile(source, verbose=False) as f:
            scene = f._scene
            node  = FBX.FbxNode.Create(scene, "lod")
            node.SetNodeAttribute(FBX.FbxLODGroup.Create(scene, "lodShape"))
            scene.GetRootNode().AddChild(node)
            FBX.FbxDisplayLayer.Create(scene, "shown")
            FBX.FbxSelectionSet.Create(scene, "one")
            FBX.FbxSelectionSet.Create(scene, "two")
            FBX.FbxConstraintPosition.Create(scene, "pinned")
            FBX.FbxCharacter.Create(scene, "hero")
            pose = FBX.FbxPose.Create(scene, "rest")
            pose.SetIsBindPose(False)
            scene.AddPose(pose)
            for kind in (FBX.FbxMesh, FBX.FbxSurfaceMaterial):
                owner = scene.GetSrcObject(FBX.FbxCriteria.ObjectType(kind.ClassId), 0)
                prop  = FBX.FbxProperty.Create(owner, FBX.FbxDoubleDT, "note")
                prop.ModifyFlag(USER, True)
            f.save(path)
        return path

    def notices(self, call) -> list:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        return [str(warning.message) for warning in caught if "does not read and save_fbx would not write" in str(warning.message)]

    def test_load_fbx_says_so(self):
        """one warning a read of every kind, naming each thing and how
        many; none with verbose off, for a read of some kinds, or for a
        file holding none"""
        path = self.built()
        told = self.notices(lambda: load_fbx(path))
        self.assertEqual(len(told), 1, told)
        for what, count in self.WANT.items():
            self.assertIn(f"{count} {what}", told[0])
        self.assertIn("FbxFile keeps them", told[0])
        self.assertEqual(self.notices(lambda: load_fbx(path, textures=False)),   told)
        self.assertEqual(self.notices(lambda: load_fbx(path, verbose=False)),    [])
        self.assertEqual(self.notices(lambda: MeshList.load_fbx(path)),          [])
        self.assertEqual(self.notices(lambda: load_fbx(path, cameras=False)),    [])
        self.assertEqual(self.notices(lambda: load_fbx(self.path("every.fbx"))), [])

    def test_handle_lists_and_keeps(self):
        """FbxFile.unread() is the list, in words; a save of the handle
        keeps every item, a property read and changed or not"""
        path = self.built()
        with FbxFile(path, verbose=False) as f:
            self.assertEqual(f.unread(), self.WANT)
            f.hierarchy
            f.meshes[0].name = "renamed"
            f.save(self.path("saved.fbx"))
            self.assertEqual(f.unread(), self.WANT)
        with FbxFile(self.path("saved.fbx"), verbose=False) as f:
            self.assertEqual(f.unread(), self.WANT)
        with FbxFile(self.path("every.fbx"), verbose=False) as f:
            self.assertEqual(f.unread(), {})
        with self.assertRaises(ValueError):
            f.unread()


def told(error: BaseException) -> tuple:
    """what an error says: its class and its words"""
    return type(error), str(error)


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestDamaged(_Handles):
    """a binary file of version 7.1 to 7.7 that no fbx reader takes is
    refused as load_fbx refuses it on either backend, before a folder or an
    SDK manager is made; an ASCII file and a binary one of another version
    go to the SDK as they are"""

    def setUp(self):
        super().setUp()
        self.addCleanup(fbx_backend, fbx_backend("sdk"))

    def test_refused_as_load_fbx_refuses_it(self):
        """the same class and words, whatever the backend; a half made
        handle closes, as often as asked; nothing is left behind"""
        made = damaged(maya_file("rrss", "source.fbx"), self.folder)
        for what, path in made.items():
            with self.subTest(what):
                said = set()
                for backend in ("native", "sdk"):
                    fbx_backend(backend)
                    with self.assertRaises(records.FbxFormatError) as want:
                        load_fbx(path, verbose=False)
                    handle = FbxFile.__new__(FbxFile)
                    with (
                        mock.patch.object(_fbx_file, "media_folder", wraps=_fbx_file.media_folder) as folder,
                        mock.patch.object(_fbx_file, "new_manager", wraps=_fbx_file.new_manager) as manager,
                        self.assertRaises(records.FbxFormatError) as got,
                    ):
                        handle.__init__(path, verbose=False)
                    self.assertEqual(told(got.exception), told(want.exception))
                    self.assertIsInstance(got.exception, ValueError)
                    self.assertEqual((folder.call_count, manager.call_count), (0, 0))
                    handle.close()
                    handle.close()
                    self.assertTrue(handle.closed)
                    said.add(str(got.exception))
                self.assertEqual(len(said), 1, said)
        self.assertEqual(sorted(os.listdir(self.folder)), sorted(os.path.basename(path) for path in made.values()))

    def test_others_go_to_the_sdk(self):
        """an ASCII file and a binary one of version 7.8 are not looked at:
        the SDK reads the first, and refuses the second in its own words,
        as load_fbx does; a sound binary file is looked at once and opens"""
        source = maya_file("rrss", "source.fbx")
        text   = self.path("ascii.fbx")
        newer  = self.path("7800.fbx")
        with FbxFile(source, verbose=False) as f:
            f.save(text, as_ascii=True)
        with open(source, "rb") as stream:
            data = stream.read()
        with open(newer, "wb") as stream:
            stream.write(data[:23] + struct.pack("<I", 7800) + data[27:])
        for path in (text, source):
            want = load_fbx(path, verbose=False).hierarchy
            with mock.patch.object(document, "check", wraps=document.check) as checked:
                with FbxFile(path, verbose=False) as f:
                    got = f.hierarchy
            same_read(self, one("hierarchy", got), one("hierarchy", want))
            self.assertEqual(checked.call_count, int(path == source))
        for backend in ("native", "sdk"):
            fbx_backend(backend)
            with self.assertRaises(FbxReadError) as want:
                load_fbx(newer, verbose=False)
            with mock.patch.object(document, "check", wraps=document.check) as checked:
                with self.assertRaises(FbxReadError) as got:
                    FbxFile(newer, verbose=False)
            self.assertEqual(told(got.exception), told(want.exception))
            self.assertNotIsInstance(got.exception, records.FbxFormatError)
            self.assertEqual(checked.call_count, 0)


def mapped(f) -> None:
    """the first material given another texture: a map the save writes"""
    f.materials[0].texture = 255 - np.asarray(f.materials[0].texture)


def normal_mapped(f) -> None:
    """the second material given a normal map, the first keeping the
    texture the file links"""
    f.materials[1].normal_map = np.full((2, 2, 3), 128, dtype=np.uint8)


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestMediaPaths(_Handles):
    """a media file a save embeds from a temporary folder of the handle is
    named as save_fbx names a PNG beside the file: the saved file's folder
    joined to its name, the name alone as its relative path. Every other
    value, record and line is the SDK's, and no temporary folder is named"""

    def setUp(self):
        super().setUp()
        # the folders tempfile hands out, the handle's among them, in one of the test's own
        self.temp = self.path("temp")
        os.makedirs(self.temp)
        patcher = mock.patch.object(tempfile, "tempdir", self.temp)
        patcher.start()
        self.addCleanup(patcher.stop)
        # a copy of each file the SDK writes, before its paths are renamed
        self.written = []
        rename       = _fbx_file._beside

        def caught(filename, *args, **kwargs):
            self.written.append(self.path(f"sdk{len(self.written)}.fbx"))
            shutil.copy(filename, self.written[-1])
            return rename(filename, *args, **kwargs)

        patcher = mock.patch.object(_fbx_file, "_beside", side_effect=caught)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assertNamesNoTemp(self, path: str, as_ascii: bool) -> None:
        """no string of the file names the temporary folders, nor a folder
        of the handle by its name"""
        temp = os.path.normcase(self.temp)
        held = [
            value for value in strings(path, as_ascii)
            if temp in os.path.normcase(value.replace("/", "\\")) or "cgmath_fbm_" in value or "cgmath_fbx_textures_" in value
        ]
        self.assertEqual(held, [])

    def assertNamedBeside(self, saved: str, written: str, as_ascii: bool) -> tuple:
        """each path value of ``saved`` that the SDK's file ``written``
        names inside the temporary folders is the PNG beside ``saved``, every
        other the SDK's; nothing else differs. (renamed, kept) rows"""
        folder = os.path.dirname(saved)
        temp   = os.path.normcase(self.temp) + os.sep
        got    = media_rows(saved, as_ascii)
        was    = media_rows(written, as_ascii)
        self.assertEqual([row[:3] for row in got], [row[:3] for row in was])
        renamed, kept = [], []
        for (kind, name, field, value), (_, _, _, sdk) in zip(got, was):
            inside = bool(sdk) and os.path.normcase(os.path.normpath(os.path.join(folder, sdk))).startswith(temp)
            if inside:
                base = sdk.replace("/", "\\").rpartition("\\")[2]
                self.assertEqual(value, base if field in RELATIVE else os.path.join(folder, base), (kind, name, field))
                renamed.append((kind, name, field))
            else:
                self.assertEqual(value, sdk, (kind, name, field))
                kept.append((kind, name, field))
        differ = apart(written, saved, as_ascii)
        self.assertEqual(len(differ), len(renamed))
        named = ("/Video/Filename", "/Video/RelativeFilename", "/Texture/FileName", "/Texture/RelativeFilename")
        for where in differ:
            if as_ascii:
                self.assertTrue(_ASCII_ROW.match(where[0]) and _ASCII_ROW.match(where[1]), where)
            elif where[0].endswith("/Video/Properties70/P"):
                # a row's name, type and flags kept, its value alone renamed
                self.assertIn(where[1][0], ("Path", "RelPath"))
                self.assertEqual(where[1][:4], where[2][:4])
            else:
                self.assertTrue(where[0].endswith(named), where[0])
        self.assertNamesNoTemp(saved, as_ascii)
        return renamed, kept

    def test_named_beside(self):
        """a file opened with embedded media and saved as it is, one given
        a map, and one linking its texture and given a normal map: binary
        and ASCII; the linked texture's paths stay the file's"""
        cases = (
            ("embedded", maya_file("materials_export", "maya_embedded.fbx"), None, 6),
            ("three_maps", maya_file("normals_export", "maya_embedded.fbx"), None, 18),
            ("mapped", maya_file("materials_export", "maya_embedded.fbx"), mapped, 6),
            ("linked", maya_file("materials_export", "maya_linked.fbx"), normal_mapped, 6),
        )
        for label, source, change, count in cases:
            with FbxFile(source, verbose=False) as f:
                f.materials
                if change is not None:
                    change(f)
                for as_ascii in (False, True):
                    with self.subTest(label, as_ascii=as_ascii):
                        target = os.path.join(self.folder, f"{label}_{int(as_ascii)}", "saved.fbx")
                        saved  = f.save(target, as_ascii=as_ascii)
                        renamed, kept = self.assertNamedBeside(saved, self.written[-1], as_ascii)
                        self.assertEqual(len(renamed), count)
                        if label == "linked":
                            linked = [row for row in media_rows(saved, as_ascii) if row[1] == "gradFile"]
                            self.assertEqual(len(linked), 6)
                            self.assertTrue(all(row[:3] in kept for row in linked))
                            self.assertTrue(all(row[3].endswith("grad.png") for row in linked))
                # the open scene still names its own folders: the next save embeds from them
                folders = [held for held in (f._media, f._texture_dir) if held]
                self.assertTrue(any(files for held in folders for _, _, files in os.walk(held)))

    def test_linked_alone(self):
        """a file whose texture is not embedded is written as the SDK
        writes it: nothing renamed"""
        source = maya_file("materials_export", "maya_linked.fbx")
        for as_ascii in (False, True):
            with self.subTest(as_ascii=as_ascii):
                with FbxFile(source, verbose=False) as f:
                    saved = f.save(os.path.join(self.folder, f"linked_{int(as_ascii)}.fbx"), as_ascii=as_ascii)
                self.assertEqual(self.written, [])
                rows = [row for row in media_rows(saved, as_ascii) if row[1] == "gradFile"]
                self.assertEqual(len(rows), 6)
                self.assertTrue(all(row[3].endswith("grad.png") for row in rows))
                self.assertNamesNoTemp(saved, as_ascii)

    def test_saved_again(self):
        """open, save, open the save, save it elsewhere, and again beside
        the first: the paths follow the folder, the same in one folder; the
        embedded files are the source's, byte for byte"""
        source = maya_file("normals_export", "maya_embedded.fbx")
        want   = blobs(source, False)
        for as_ascii in (False, True):
            with self.subTest(as_ascii=as_ascii):
                first  = os.path.join(self.folder, f"one_{int(as_ascii)}", "a.fbx")
                second = os.path.join(self.folder, f"two_{int(as_ascii)}", "a.fbx")
                third  = os.path.join(self.folder, f"one_{int(as_ascii)}", "b.fbx")
                with FbxFile(source, verbose=False) as f:
                    f.save(first, as_ascii=as_ascii)
                with FbxFile(first, verbose=False) as f:
                    f.materials
                    f.save(second, as_ascii=as_ascii)
                with FbxFile(second, verbose=False) as f:
                    f.save(third, as_ascii=as_ascii)
                rows = [media_rows(path, as_ascii) for path in (first, second, third)]
                self.assertEqual(rows[2], rows[0])
                for path, held in zip((first, second), rows):
                    folder = os.path.dirname(path)
                    self.assertEqual(len(held), 18)
                    for kind, name, field, value in held:
                        where = "" if field in RELATIVE else folder
                        self.assertEqual(os.path.dirname(value), where, (kind, name, field))
                    self.assertEqual(blobs(path, as_ascii), want)
                self.assertEqual(blobs(third, as_ascii), want)
                self.assertEqual(len(self.written), 3 * (1 + as_ascii))

    def test_failed_rename(self):
        """a rename that fails leaves the target as it was and no file
        beside it; the handle saves again"""
        source = maya_file("materials_export", "maya_embedded.fbx")
        target = self.path("target.fbx")
        with open(target, "wb") as stream:
            stream.write(b"before")
        with FbxFile(source, verbose=False) as f:
            with mock.patch.object(_fbx_file, "_beside", side_effect=OSError("no room")):
                with self.assertRaisesRegex(OSError, "no room"):
                    f.save(target)
            with open(target, "rb") as stream:
                self.assertEqual(stream.read(), b"before")
            self.assertEqual(sorted(os.listdir(self.folder)), ["target.fbx", "temp"])
            f.save(target)
        self.assertNamedBeside(target, self.written[-1], False)


if __name__ == "__main__":
    unittest.main()
