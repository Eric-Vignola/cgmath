"""cgmath's own reader and writer of a binary fbx file, version 7.1 to 7.7: no Autodesk SDK.

``cgmath.formats.fbx_backend(name)`` sets what ``load_fbx`` and ``save_fbx``
read and write a binary file by, ``"native"`` (cgmath's own code,
``cgmath.formats._native``) or ``"sdk"``, for the whole process, and hands
back the one it replaces; a process starts on the one ``CGMATH_FBX_BACKEND``
names. An ASCII file goes through the SDK whatever the backend. Every test
here that leans on a backend sets it and puts back the one it found, so the
module holds whatever the default is. The native tests need no SDK, and one
runs in a child process that holds none; the ones held against the SDK's own
read and write are skipped without it.
"""

import contextlib
import gc
import glob
import json
import logging
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
import warnings
import zlib
from unittest import mock

import numpy as np
import cgmath.formats
from cgmath._tests import child_env, child_python
from cgmath._tests.maya_fixtures import same_read
from cgmath._tests.test_clip_curves import keyed
from cgmath._tests.test_fbx_cameras_lights import ortho, same_views, shot, views_clip, views_lights, views_rig
from cgmath._tests.test_fbx_colors import colored, maps as color_maps, per_corner as color_corners
from cgmath._tests.test_fbx_materials import materials, meshes as material_meshes, plane_uvs, rig as material_rig
from cgmath._tests.test_fbx_materials import same_materials
from cgmath._tests.test_fbx_morphs import face_morphs, same_morphs
from cgmath._tests.test_fbx_nurbs import NODES as NURBS_NODES, _Shapes, by_node, curves as nurbs_curves
from cgmath._tests.test_fbx_nurbs import rig as nurbs_rig, surfaces as nurbs_surfaces
from cgmath._tests.test_skeleton_fbx import BOUND, FPS, FRAMES, START, _Mapped, at_float32, body, bundle, hidden
from cgmath._tests.test_skeleton_fbx import layout, maps, skeleton, structure, take, takes, user_types
from cgmath.formats import _fbx_io, _native, fbx_backend, load_fbx, save_fbx
from cgmath.formats._native import document as native_document, read as native_read, records, scene as native_scene
from cgmath.formats._native import keys as native_keys, write_takes
from cgmath.geometry import CameraList, MeshList, SkinList
from cgmath.hierarchy import AnimCurveData, ClipData, ClipList, HierarchyData, TransformData

FBX = _fbx_io.load_sdk()

HERE       = os.path.dirname(os.path.abspath(__file__))
ASSET_ROOT = os.path.join(HERE, "test_assets")

# every binary fbx file stored with the tests
ASSETS = sorted(
    path for path in glob.glob(os.path.join(ASSET_ROOT, "**", "*.fbx"), recursive=True) if records.is_binary(path)
)

# the ticks of one frame at 24 fps, the SDK's and the file's
ONE_24  = 141120000 // 24
FILE_30 = 46186158000 // 30

# the inverse of a rotation, its xyz angles in degrees: what
# _native.read.inverse_angles gives, to the bit (the SDK's own, measured)
INVERSES = (
    ((0.0, 0.0, 0.0), (-0.0, -0.0, -0.0)),
    ((10.0, 0.0, 0.0), (-10.0, -0.0, -0.0)),
    ((-0.0, -0.0, -0.0), (0.0, -0.0, 0.0)),
    ((0.0, 90.0, 0.0), (0.0, -90.0, 0.0)),
    ((0.0, -90.0, 0.0), (0.0, 90.0, 0.0)),
    ((30.0, 90.0, 45.0), (89.99999999999999, -75.0, -90.0)),
    ((-20.0, -90.0, 70.0), (-90.0, 40.00000000000001, -90.0)),
    ((0.0, 89.99999, 0.0), (0.0, -89.99999, 0.0)),
    ((10.0, 20.0, 30.0), (1.1160546770046347, -22.242180910309514, -28.451775256585492)),
    ((-45.0, 30.0, 0.0), (49.106605350869096, -20.704811054635424, -22.207654298596484)),
    ((180.0, 0.0, 0.0), (-180.0, -0.0, 0.0)),
    ((123.456, -78.9, 300.5), (-96.8039225061909, 26.37828224245083, -83.73838042513691)),
)

# the stored files a process holding no SDK loads and saves again: a skin
# and its take, embedded textures, blend shapes, NURBS, cameras and lights, takes
CHILD_FILES = (
    "maya2025/skin_geo/maya.fbx",
    "maya2025/materials_export/maya_embedded.fbx",
    "maya2025/morphs_export/maya.fbx",
    "maya2025/nurbs_export/maya.fbx",
    "maya2025/views_export/maya.fbx",
    "maya2025/takes/ours.fbx",
)

# a process that holds no Autodesk SDK, on the backend its environment names:
# it loads each file, saves what it read and loads the save; then tries an
# ASCII file and an ASCII save. Prints its report as one line of JSON.
CHILD = """
import json
import os
import sys

for name in ("fbx", "FbxCommon", "fbxsip"):
    sys.modules[name] = None
pairs, ascii_file, ascii_target = json.loads(sys.argv[1])

from cgmath.formats import _fbx_io, fbx_backend, load_fbx, save_fbx
from cgmath.hierarchy import hierarchy


def refused(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except Exception as error:
        return [type(error).__name__, str(error)]
    return None


report = {"backend": fbx_backend(), "sdk": [_fbx_io.load_sdk() is not None, hierarchy.FBX is not None], "loaded": []}
for asset, saved in pairs:
    got = load_fbx(asset)
    save_fbx(saved, *got)
    again = load_fbx(saved)
    report["loaded"].append([field for field in again._fields if getattr(again, field) is not None])
report["as_ascii"] = refused(save_fbx, ascii_target, *load_fbx(pairs[0][0]), as_ascii=True)
report["ascii"]    = refused(load_fbx, ascii_file) if ascii_file else None
report["hidden"]   = all(sys.modules.get(name, 0) is None for name in ("fbx", "FbxCommon", "fbxsip"))
print("REPORT " + json.dumps(report))
"""


@contextlib.contextmanager
def backend(name: str):
    """the block on the backend ``name``, the one found put back after"""
    before = fbx_backend(name)
    try:
        yield
    finally:
        fbx_backend(before)


class _Heard(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def heard(call, *args, **kwargs) -> tuple:
    """``(result, warnings)``: what ``call`` hands back and every warning
    it gives, through ``warnings`` or the ``cgmath`` logger, sorted"""
    logger = logging.getLogger("cgmath")
    catch  = _Heard()
    logger.addHandler(catch)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = call(*args, **kwargs)
    finally:
        logger.removeHandler(catch)
    return result, sorted([str(w.message) for w in caught] + catch.lines)


def bits(values) -> bytes:
    """floats as their bytes: a zero's sign told apart"""
    return struct.pack(f"<{len(values)}d", *values)


def curve_bytes(held) -> bytes:
    """a curve's records as the bytes of a file holding them alone"""
    return records.to_bytes([records.Node("AnimationCurve", kids=list(held))])


def curve_record(held):
    """a curve's records read back, as one record holding them"""
    return records.File(curve_bytes(held)).kids[0]


KEY_ARRAYS = (("KeyTime", np.int64), ("KeyValueFloat", np.float32), ("KeyAttrFlags", np.int32),
              ("KeyAttrDataFloat", np.float32), ("KeyAttrRefCount", np.int32))


def key_arrays(frames, values, flags, data, runs=None) -> list:
    """a curve's five key arrays: its times at ``frames``, 30 a second,
    ``data`` each entry's first numbers (a third each handle's weight),
    one key an entry unless ``runs`` says otherwise"""
    flags = np.asarray(flags, dtype=np.int32)
    four  = np.zeros((len(flags), 4), dtype=np.float32)
    given = np.asarray(data, dtype=np.float32).reshape(len(flags), -1)
    four[:, :given.shape[1]] = given
    four.view(np.int32)[:, 2] = 0x0D050D05
    runs = np.ones(len(flags)) if runs is None else runs
    return [np.asarray(frames, dtype=np.int64) * FILE_30, values, flags, four.reshape(-1), runs]


def key_record(arrays, counts=None):
    """an AnimationCurve record of the five key ``arrays`` (None for one
    left out) read back; ``counts`` a number to add to the count an
    array's bytes say they hold, by name"""
    kids = [records.Node(name, np.asarray(array, dtype=dtype))
            for (name, dtype), array in zip(KEY_ARRAYS, arrays) if array is not None]
    made = bytearray(records.to_bytes([records.Node("AnimationCurve", records.Long(7), kids=kids)]))
    for name, more in (counts or {}).items():
        array = records.File(bytes(made)).kids[0].first(name).values[0]
        struct.pack_into("<I", made, array._at - 12, array.count + more)
    return records.File(bytes(made)).kids[0]


def keys_of(clip) -> dict:
    """{(node, channel): curve} of every curve ``clip`` holds"""
    return {(node.name, channel): curve for node in clip for channel, curve in clip[node.name].curves.items()}


def objects(path: str, kind: str) -> list:
    """the records of a file's objects of one kind"""
    return records.read_file(path).first("Objects").all(kind)


def thawed(path: str) -> tuple:
    """``(kids, version, closing)`` of a file, its records to change and write"""
    held = records.read_file(path)
    return [kid.thaw() for kid in held.kids], held.version, held.closing


class _Native(_Mapped, _Shapes):
    """a test on the native backend, the one found put back after"""

    def setUp(self):
        super().setUp()
        self.addCleanup(fbx_backend, fbx_backend("native"))

    def assertFloat32Layout(self, got, want):
        """``got`` holds ``want``'s rows, as float32"""
        a, b = layout(got), layout(want)
        self.assertEqual(list(a), list(b))
        for key in b:
            self.assertEqual(a[key].shape, b[key].shape, key)
            np.testing.assert_array_equal(a[key], at_float32(b[key]), err_msg=str(key))

    def assertSameKeys(self, got, want, label: str = ""):
        """the curves of two clips, bit for bit"""
        a, b = keys_of(got), keys_of(want)
        self.assertEqual(sorted(a), sorted(b), label)
        for key in b:
            x, y  = a[key], b[key]
            where = f"{label}{key}"
            self.assertEqual(
                (x.pre_infinity, x.post_infinity, x.weighted), (y.pre_infinity, y.post_infinity, y.weighted), where
            )
            fields = ["times", "values", "in_slopes", "out_slopes", "in_tangents", "out_tangents"]
            if y.weighted:
                fields += ["in_weights", "out_weights"]
            for field in fields:
                np.testing.assert_array_equal(
                    np.asarray(getattr(x, field)), np.asarray(getattr(y, field)), err_msg=f"{where} {field}"
                )

    def same_contents(self, got, want, label: str = ""):
        """two ``load_fbx`` results alike: field by field (``same_read``),
        the nodes and the takes bit for bit, the curves too"""
        same_read(self, got, want, label)
        if want.hierarchy is not None:
            self.assertSameSkeleton(got.hierarchy, want.hierarchy)
        if want.clip is not None:
            self.assertSameClips(got.clip, want.clip)
            for a, b in zip(got.clip, want.clip):
                self.assertSameKeys(a, b, label)


class TestBackend(unittest.TestCase):
    """fbx_backend() says, sets and hands back the backend of the process"""

    def setUp(self):
        self.addCleanup(fbx_backend, fbx_backend())

    def test_read_set_and_handed_back(self):
        found = fbx_backend()
        self.assertEqual(_native.BACKENDS, ("native", "sdk"))
        self.assertIn(found, _native.BACKENDS)
        other = "sdk" if found == "native" else "native"
        self.assertEqual(fbx_backend(other), found)
        self.assertEqual(fbx_backend(),      other)
        self.assertEqual(fbx_backend(None),  other)
        self.assertEqual(fbx_backend(other), other)
        self.assertEqual(fbx_backend(found), other)
        self.assertEqual(fbx_backend(),      found)
        # the public name is the module's own
        self.assertIs(cgmath.formats.fbx_backend, _native.fbx_backend)
        self.assertIn("fbx_backend", cgmath.formats.__all__)

    def test_a_name_that_is_no_backend(self):
        found = fbx_backend()
        for name in ("Native", "SDK", "", " native", "fbx", 1):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "the fbx backends are native and sdk, not"):
                    fbx_backend(name)
                self.assertEqual(fbx_backend(), found)

    def started(self, held) -> str:
        """the backend a process starts on whose environment holds ``held``, None for none"""
        with mock.patch.dict(os.environ), mock.patch.object(_native, "_backend", None):
            os.environ.pop(_native.ENVIRONMENT, None)
            if held is not None:
                os.environ[_native.ENVIRONMENT] = held
            return fbx_backend()

    def test_the_environment_names_the_backend_a_process_starts_on(self):
        """read once, trimmed and in either case; none, or an empty one, the default"""
        self.assertEqual(_native.ENVIRONMENT, "CGMATH_FBX_BACKEND")
        self.assertIn(_native.DEFAULT, _native.BACKENDS)
        for held, want in (
            (None, _native.DEFAULT),
            ("", _native.DEFAULT),
            ("  ", _native.DEFAULT),
            ("native", "native"),
            ("sdk", "sdk"),
            (" Native\n", "native"),
            ("SDK", "sdk"),
        ):
            with self.subTest(held=held):
                self.assertEqual(self.started(held), want)
        # read once: a change after the first call moves nothing
        with mock.patch.dict(os.environ, {_native.ENVIRONMENT: "native"}), mock.patch.object(_native, "_backend", None):
            self.assertEqual(fbx_backend(), "native")
            os.environ[_native.ENVIRONMENT] = "sdk"
            self.assertEqual(fbx_backend(), "native")

    def test_an_environment_naming_no_backend_raises(self):
        """on every call that asks for the backend, load_fbx's among them"""
        found = fbx_backend()
        held  = {_native.ENVIRONMENT: "blender"}
        with mock.patch.dict(os.environ, held), mock.patch.object(_native, "_backend", None):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "CGMATH_FBX_BACKEND is 'blender': the fbx backends are native and"):
                    fbx_backend()
            with self.assertRaisesRegex(ValueError, "CGMATH_FBX_BACKEND is 'blender'"):
                load_fbx(ASSETS[0])
        self.assertEqual(fbx_backend(), found)


class TestContainer(unittest.TestCase):
    """_native.records: a file as its records, read and written byte for byte"""

    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix="cgmath_fbx_native_")
        self.addCleanup(shutil.rmtree, self.folder, True)

    def path(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def written(self, name: str, data: bytes) -> str:
        with open(self.path(name), "wb") as stream:
            stream.write(data)
        return self.path(name)

    def test_every_stored_file_is_written_back_byte_for_byte(self):
        """read and written as it was read, and through records to change
        (thawed); written again at version 7400, whose headers are half as
        wide, and back at the file's own: the same bytes"""
        self.assertTrue(ASSETS)
        for path in ASSETS:
            with self.subTest(os.path.relpath(path, ASSET_ROOT)):
                with open(path, "rb") as stream:
                    data = stream.read()
                held = records.read_file(path)
                self.assertTrue(records.OLDEST <= held.version <= records.NEWEST)
                self.assertEqual(records.to_bytes(held.kids, held.version, held.closing), data)
                kids = [kid.thaw() for kid in held.kids]
                self.assertEqual(records.to_bytes(kids, held.version, held.closing), data)
                narrow = records.File(records.to_bytes(kids, 7400, held.closing))
                self.assertEqual((narrow.version, narrow.wide, narrow.closing), (7400, False, held.closing))
                again = [kid.thaw() for kid in narrow.kids]
                self.assertEqual(records.to_bytes(again, held.version, held.closing), data)
                # a record read off a file of narrow headers is not written as a wide one
                with self.assertRaisesRegex(ValueError, "whose headers are not as wide as version"):
                    records.to_bytes(narrow.kids, held.version, held.closing)

    def test_what_is_no_binary_fbx_file_of_a_version_read_here(self):
        """an FbxFormatError, which is a ValueError and the FbxReadError the SDK path raises"""
        self.assertTrue(issubclass(records.FbxFormatError, ValueError))
        self.assertTrue(issubclass(records.FbxFormatError, _fbx_io.FbxReadError))
        with open(ASSETS[0], "rb") as stream:
            data = stream.read()
        ascii_file = b"; FBX 7.7.0 project file\n; ------\n\nFBXHeaderExtension:  {\n\tFBXHeaderVersion: 1004\n}\n"
        for label, held, message in (
            ("text", b"no fbx file at all", "not a binary fbx file"),
            ("ascii", ascii_file, "not a binary fbx file"),
            ("empty", b"", "not a binary fbx file"),
            ("cut in its header", records.MAGIC + b"\x00\x1c", "cut short in its header"),
            ("version 7000", data[:23] + struct.pack("<I", 7000) + data[27:], "of version 7000: versions 7100 to 7700"),
            ("version 7800", data[:23] + struct.pack("<I", 7800) + data[27:], "of version 7800: versions 7100 to 7700"),
            ("cut in its records", data[: len(data) // 2], "outside the list it is in|past the end of the file"),
        ):
            with self.subTest(label):
                with self.assertRaisesRegex(records.FbxFormatError, message) as caught:
                    records.File(held)
                self.assertIsInstance(caught.exception, ValueError)
                self.assertIsInstance(caught.exception, _fbx_io.FbxReadError)
                with self.assertRaises(records.FbxFormatError):
                    records.read_file(self.written(label + ".fbx", held))

    def test_reads_says_which_files_are_read_here(self):
        """a binary file of version 7100 to 7700, by its first 27 bytes"""
        self.assertTrue(all(records.reads(path) for path in ASSETS))
        for label, held, want in (
            ("7100", records.MAGIC + struct.pack("<I", 7100), True),
            ("7400", records.MAGIC + struct.pack("<I", 7400), True),
            ("7700", records.MAGIC + struct.pack("<I", 7700), True),
            ("7099", records.MAGIC + struct.pack("<I", 7099), False),
            ("7701", records.MAGIC + struct.pack("<I", 7701), False),
            ("6100", records.MAGIC + struct.pack("<I", 6100), False),
            ("ascii", b"; FBX 7.7.0 project file\n; ------\n", False),
            ("short", records.MAGIC + b"\x00", False),
            ("empty", b"", False),
        ):
            with self.subTest(label):
                path = self.written(label + ".fbx", held)
                self.assertIs(records.reads(path), want)
                self.assertIs(records.is_binary(path), held[:23] == records.MAGIC and len(held) >= 23)

    def test_versions_and_closing_bytes_written(self):
        node = records.Node("Creator", "cgmath")
        for version in (records.OLDEST, 7400, 7500, records.NEWEST):
            with self.subTest(version=version):
                data = records.to_bytes([node], version)
                self.assertEqual(data[:23], records.MAGIC)
                self.assertEqual(struct.unpack_from("<I", data, 23)[0], version)
                held = records.File(data)
                self.assertEqual((held.version, held.closing), (version, records.CLOSING))
                self.assertEqual([(kid.name, kid.values) for kid in held.kids], [("Creator", ["cgmath"])])
                # the footer: its length a multiple of 16, the version, 120 zeros and 16 fixed bytes
                self.assertEqual(len(data) % 16, 0)
                self.assertEqual(struct.unpack_from("<I", data, len(data) - 140)[0], version)
                self.assertEqual(data[-136:-16], bytes(120))
        for version in (7000, 7099, 7701, 7800):
            with self.assertRaisesRegex(ValueError, f"version {version}: versions 7100 to 7700 are written"):
                records.to_bytes([node], version)
        with self.assertRaisesRegex(ValueError, "closing is 16 bytes"):
            records.to_bytes([node], 7700, bytes(15))

    def test_the_versions_read_are_the_ones_the_sdk_takes(self):
        """7100, 7200 ... 7700; any other number between is refused, as the
        SDK refuses it, and reads() hands such a file here to say so"""
        node = records.Node("Creator", "cgmath")
        self.assertEqual(records.TAKEN, (7100, 7200, 7300, 7400, 7500, 7600, 7700))
        for version in records.TAKEN:
            self.assertEqual(records.File(records.to_bytes([node], version)).version, version)
        for version in (7101, 7150, 7199, 7201, 7250, 7299, 7499, 7501, 7550, 7699):
            with self.subTest(version=version):
                data = records.to_bytes([node], version)
                with self.assertRaisesRegex(
                    records.FbxFormatError,
                    f"^the file's first bytes name version {version}: no fbx reader takes it, only versions 7100, "
                    "7200, 7300, 7400, 7500, 7600 and 7700$",
                ):
                    records.File(data)
                self.assertTrue(records.reads(self.written(f"{version}.fbx", data)))

    def test_the_closing_bytes_follow_the_file_id_and_the_creation_time(self):
        """every stored file's, and the ones written here; the time read as
        C's sscanf reads "%d-%d-%d %d:%d:%d:%d", None for one the SDK reads
        as no time"""
        self.assertEqual(records.closing_of(records.FILE_ID, records.CREATION_TIME), records.CLOSING)
        for path in ASSETS:
            with self.subTest(os.path.relpath(path, ASSET_ROOT)):
                held = records.read_file(path)
                ident, time = held.first("FileId").values[0], held.first("CreationTime").values[0]
                self.assertEqual(records.closing_of(ident, time), held.closing)
        same = ("1970-1-1 10:0:0:0", " 1970-01-01   10:00:00:000", "1970-01-01 10:00:00:000\x00more", "+1970-01-01 10")
        for time in same:
            with self.subTest(time):
                self.assertEqual(records.closing_of(records.FILE_ID, time), records.CLOSING)
        self.assertNotEqual(records.closing_of(records.FILE_ID, "1971-01-01 10:00:00:000"), records.CLOSING)
        # the day is not held to its month's length
        self.assertIsNotNone(records.closing_of(records.FILE_ID, "1970-02-31 10:00:00:000"))
        for time in (
            "1970-13-01 10:00:00:000", "1970-00-01 10:00:00:000", "1970-01-00 10:00:00:000", "1970-01-32 10:00:00:000",
            "10000-01-01 10:00:00:000", "-1-01-01 10:00:00:000", "1970-01-01 24:00:00:000", "1970-01-01 10:60:00:000",
            "1970-01-01 10:00:60:000", "1970-01-01 10:00:00:1000", "1970", "no time", "",
        ):
            with self.subTest(time):
                self.assertIsNone(records.closing_of(records.FILE_ID, time))
        self.assertIsNone(records.closing_of(bytes(15), records.CREATION_TIME))

    def test_an_array_that_does_not_unpack_holds_no_value(self):
        """as the SDK reads it; one whose bytes hold another count of values
        than it says, its count of them, zeros after where they fall short"""
        held = np.arange(400, dtype=np.float64)
        data = records.to_bytes([records.Node("A", held), records.Node("B", 7)])
        # the array: its type at byte 53, then its count, packing and size, its zlib bytes from 66
        self.assertEqual(struct.unpack_from("<II", data, 54), (400, 1))

        def edited(at, *values, fmt="<I"):
            out = bytearray(data)
            struct.pack_into(fmt, out, at, *values)
            return records.File(bytes(out)).kids

        for label, kids in (("zlib", edited(66, 0, fmt="<H")), ("packing", edited(58, 2))):
            with self.subTest(label):
                got = kids[0].values[0].get()
                self.assertEqual((got.dtype, got.shape), (np.dtype("<f8"), (0,)))
                self.assertEqual(kids[1].values, [7])
        np.testing.assert_array_equal(edited(54, 300)[0].values[0].get(), held[:300])
        np.testing.assert_array_equal(edited(54, 500)[0].values[0].get(), np.concatenate([held, np.zeros(100)]))

    def test_a_leaf_goes_out_as_the_node_of_its_name_and_values(self):
        values = (
            7, -2.5, "text", b"\x00raw\xff", True, False,
            records.Long(-(2**40)), records.Short(-3), records.Byte(200), records.Char(89), records.Float(0.25),
            np.arange(5, dtype=np.int32), np.linspace(0.0, 1.0, 300), np.arange(4, dtype=np.int64),
            np.array([True, False]), np.arange(3, dtype=np.uint8), np.ones(400, dtype=np.float32),
        )
        for version in (7400, 7700):
            with self.subTest(version=version):
                for count in range(1, len(values) + 1):
                    held = values[:count]
                    self.assertEqual(
                        records.to_bytes([records.Node("Top", kids=[records.Leaf("Held", *held)])], version),
                        records.to_bytes([records.Node("Top", kids=[records.Node("Held", *held)])], version),
                        count,
                    )
                # on top too, and beside a node's children
                self.assertEqual(
                    records.to_bytes([records.Leaf("Held", *values)], version),
                    records.to_bytes([records.Node("Held", *values)], version),
                )
                leaves = records.Node("Top", 1, kids=[records.Leaf("A", 2), records.Node("B", kids=[records.Leaf("C", "c")])])
                nodes  = records.Node("Top", 1, kids=[records.Node("A", 2), records.Node("B", kids=[records.Node("C", "c")])])
                self.assertEqual(records.to_bytes([leaves], version), records.to_bytes([nodes], version))
        read = records.File(records.to_bytes([records.Leaf("Held", *values)])).kids[0].values
        self.assertEqual(read[:11], [7, -2.5, "text", b"\x00raw\xff", True, False, -(2**40), -3, 200, 89, 0.25])
        for got, want in zip(read[11:], values[11:]):
            np.testing.assert_array_equal(got.get(), want)
        with self.assertRaisesRegex(ValueError, "no leaf"):
            records.Leaf("Empty")

    def test_arrays_are_packed_from_pack_from_bytes(self):
        """1,020 bytes plain, 1,024 packed, zlib level 1, whatever the type"""
        self.assertEqual(records.PACK_FROM, 1024)
        types = ((np.int32, b"i"), (np.float32, b"f"), (np.float64, b"d"), (np.int64, b"l"), (np.uint8, b"c"), (np.bool_, b"b"))
        for dtype, code in types:
            size = np.dtype(dtype).itemsize
            for count, packed in ((records.PACK_FROM // size - 1, 0), (records.PACK_FROM // size, 1), (3000, 1)):
                with self.subTest(dtype=np.dtype(dtype).name, count=count):
                    held = (np.arange(count) % 7).astype(dtype)
                    data = records.to_bytes([records.Node("A", held)])
                    raw  = held.tobytes()
                    # the value: its type, then count, packing and size, at byte 27 + 24 + 2
                    self.assertEqual(data[53:54], code)
                    number, packing, stored = struct.unpack_from("<III", data, 54)
                    body = zlib.compress(raw, 1) if packed else raw
                    self.assertEqual((number, packing, stored), (count, packed, len(body)))
                    self.assertEqual(data[66 : 66 + stored], body)
                    np.testing.assert_array_equal(records.File(data).kids[0].values[0].get(), held)


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestReadAgainstSdk(_Native):
    """load_fbx of every stored binary file on the native backend: what the SDK backend reads"""

    def test_every_stored_file_reads_as_the_sdk_reads_it(self):
        """object for object, bit for bit, with the same warnings; a file one refuses the other refuses alike"""
        for path in ASSETS:
            with self.subTest(os.path.relpath(path, ASSET_ROOT)):
                read = {}
                for name in ("sdk", "native"):
                    with backend(name):
                        try:
                            read[name] = heard(load_fbx, path)
                        except Exception as error:
                            read[name] = error
                want, got = read["sdk"], read["native"]
                if isinstance(want, Exception):
                    self.assertIsInstance(got, type(want))
                    self.assertEqual(str(got), str(want))
                    continue
                self.assertNotIsInstance(got, Exception)
                self.same_contents(got[0], want[0])
                self.assertEqual(got[1], want[1])

    def test_the_kinds_left_unread_come_in_the_sdks_order(self):
        """the warning names them in the order the SDK counts them: display
        layers and selection sets, then HumanIK characters, rest poses after
        them, whatever order the file holds them in (the SDK writes the
        rest pose first)"""
        path    = self.path("kinds.fbx")
        manager = FBX.FbxManager.Create()
        try:
            scene = FBX.FbxScene.Create(manager, "")
            a, b  = FBX.FbxNode.Create(scene, "a"), FBX.FbxNode.Create(scene, "b")
            scene.GetRootNode().AddChild(a)
            scene.GetRootNode().AddChild(b)
            rest = FBX.FbxPose.Create(scene, "rest")
            rest.SetIsBindPose(False)
            rest.Add(a, FBX.FbxMatrix(a.EvaluateLocalTransform()), True)
            scene.AddPose(rest)
            FBX.FbxCharacter.Create(scene, "hik")
            FBX.FbxDisplayLayer.Create(scene, "layer").AddMember(b)
            FBX.FbxSelectionSet.Create(scene, "set").AddMember(a)
            exporter = FBX.FbxExporter.Create(manager, "")
            exporter.Initialize(path, -1, manager.GetIOSettings())
            exporter.Export(scene)
            exporter.Destroy()
        finally:
            manager.Destroy()
        heards = {}
        for name in ("sdk", "native"):
            with backend(name):
                heards[name] = heard(load_fbx, path)[1]
        self.assertEqual(heards["native"], heards["sdk"])
        listed = next(line for line in heards["sdk"] if "rest pose" in line)
        places = [listed.index(kind) for kind in ("display layer", "selection set", "HumanIK character", "rest pose")]
        self.assertEqual(places, sorted(places), listed)


class TestWriteNative(_Native):
    """save_fbx on the native backend, read back on it: what was saved; no SDK needed"""

    def test_a_hierarchy(self):
        """rotate orders, joint orients, rotate axes, segment scale
        compensate, every kind of user attribute: bit for bit, a second
        cycle too; a file of version 7.7 the native reader reads, no take"""
        rig  = skeleton()
        path = self.path("a.fbx")
        save_fbx(path, rig)
        self.assertTrue(records.reads(path))
        self.assertEqual(records.read_file(path).version, native_scene.VERSION)
        self.assertEqual(objects(path, "AnimationStack"), [])
        back, clip = load_fbx(path)[:2]
        self.assertIsNone(clip)
        self.assertSameSkeleton(back, rig)
        save_fbx(self.path("b.fbx"), hierarchy=back)
        self.assertSameSkeleton(load_fbx(self.path("b.fbx")).hierarchy, rig)
        # a locator stays one, a bare null a transform
        rig["prop"].node_type = "locator"
        save_fbx(self.path("c.fbx"), rig)
        held = load_fbx(self.path("c.fbx")).hierarchy
        self.assertEqual((held["prop"].node_type, held["base"].node_type), ("locator", "transform"))

    def test_dense_rows(self):
        """a take keyed a row a frame: every channel back as float32, a
        constant one one key; a second cycle bit for bit"""
        clip = take(skeleton())
        save_fbx(self.path("a.fbx"), clip=clip)
        rig, clips = load_fbx(self.path("a.fbx"))[:2]
        self.assertIsNone(rig)
        self.assertIsInstance(clips, ClipList)
        self.assertEqual(clips.take, ["walk"])
        back = clips.active
        self.assertEqual((back.start_frame, back.frame_count, back.fps), (START, FRAMES, FPS))
        self.assertEqual(structure(back), structure(clip))
        self.assertEqual(back.keyed.tolist(), clip.keyed.tolist())
        self.assertIn(False, clip.keyed.tolist())
        self.assertEqual(back["hips"].label, "hello")
        self.assertFloat32Layout(back, clip)
        save_fbx(self.path("b.fbx"), clip=clips)
        self.assertSameClips(load_fbx(self.path("b.fbx")).clip, clips)

    def test_user_channels(self):
        """each user channel a take keys back on its node: a number, a whole
        number, a bool, an enum, a vector, one held constant"""
        clip = take(skeleton())
        save_fbx(self.path("a.fbx"), clip=clip)
        back = load_fbx(self.path("a.fbx")).clip.active
        self.assertEqual(user_types(back["hips"]), user_types(clip["hips"]))
        for name in ("weight", "count", "on", "mode", "aim", "twist"):
            with self.subTest(name):
                got, want = layout(back)[("hips", name)], layout(clip)[("hips", name)]
                self.assertEqual(got.shape, want.shape)
                np.testing.assert_array_equal(got, at_float32(want))
        self.assertEqual(layout(back)[("hips", "twist")].shape, (1, 1))

    def test_several_takes(self):
        """three takes, one of no name, the second active: each its own
        span, every take back as float32; a second cycle bit for bit"""
        clips = takes()
        save_fbx(self.path("a.fbx"), clip=clips)
        self.assertEqual(len(objects(self.path("a.fbx"), "AnimationStack")), 3)
        rig, back = load_fbx(self.path("a.fbx"))[:2]
        self.assertIsNone(rig)
        self.assertEqual(back.take, ["walk", "run", "Take 003"])
        self.assertIs(back.active, back["run"])
        self.assertEqual(
            (back.start_frame, back.frame_count, back.fps), ([START, START + 2, START], [FRAMES, 6, 3], [FPS] * 3)
        )
        self.assertEqual(len({tuple(uuids) for uuids in back.uuid}), 1)
        for got, want in zip(back, clips):
            self.assertEqual(structure(got), structure(want))
            self.assertEqual(got.keyed.tolist(), want.keyed.tolist())
            self.assertFloat32Layout(got, want)
        self.assertSameClip(ClipData.load_fbx(self.path("a.fbx")), back["run"])
        save_fbx(self.path("b.fbx"), clip=back)
        self.assertSameClips(load_fbx(self.path("b.fbx")).clip, back)

    def test_visibility(self):
        """a node hidden on some frames, one hidden throughout: a stepped
        curve the first, none the second; a second cycle bit for bit"""
        plain = take(skeleton())
        clip  = hidden(take(skeleton()))
        save_fbx(self.path("plain.fbx"), clip=plain)
        save_fbx(self.path("a.fbx"), clip=clip)
        curves = len(objects(self.path("a.fbx"), "AnimationCurve"))
        self.assertEqual(curves, len(objects(self.path("plain.fbx"), "AnimationCurve")) + 1)
        back = load_fbx(self.path("a.fbx")).clip.active
        np.testing.assert_array_equal(back.frames.visibility, clip.frames.visibility)
        self.assertEqual(back.keyed.tolist(), clip.keyed.tolist())
        self.assertFalse(back["head"].visibility.any())
        save_fbx(self.path("b.fbx"), clip=back)
        again = load_fbx(self.path("b.fbx")).clip.active
        self.assertSameClip(again, back)
        np.testing.assert_array_equal(again.frames.visibility, back.frames.visibility)

    def test_sparse_keys_with_tangents_and_weights(self):
        """a clip's own curves: their keys, slopes, weights and infinities
        back, the rows as they were; a channel of rows alone keyed a row; a
        second cycle the same curves"""
        clip, made = keyed()
        clip.save_fbx(self.path("keys.fbx"))
        back  = ClipData.load_fbx(self.path("keys.fbx"))
        order = [[node.name for node in back.list].index(node.name) for node in clip.list]
        for name in ("translate", "rotate", "scale"):
            mine = np.asarray(getattr(clip.frames, name))
            with self.subTest(name):
                np.testing.assert_allclose(
                    np.asarray(getattr(back.frames, name))[:, order], mine, rtol=0.0, atol=5e-4 * np.abs(mine).max()
                )
        np.testing.assert_array_equal(back["prop"].visibility, clip["prop"].visibility)
        self.assertTrue(any(curve.weighted for curve in made.values()))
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
                self.assertEqual(held.weighted, curve.weighted)
        self.assertNotIn("scale_y", back["knee"].curves)
        self.assertIn(41, {len(record.array("KeyTime")) for record in objects(self.path("keys.fbx"), "AnimationCurve")})
        back.save_fbx(self.path("again.fbx"))
        again = ClipData.load_fbx(self.path("again.fbx"))
        self.assertEqual(sorted(keys_of(again)), sorted(keys_of(back)))
        for key, curve in keys_of(back).items():
            self.assertEqual(keys_of(again)[key], curve, key)

    def test_a_mesh_its_normals_and_uv_sets(self):
        """points and faces bit for bit, its normals as it shades, two UV
        sets, one with a seam, one shuffled; a second cycle the same"""
        mesh = body()
        uvs  = maps(mesh)
        save_fbx(self.path("a.fbx"), meshes=mesh, uvs=uvs)
        back = load_fbx(self.path("a.fbx"))
        self.assertIsInstance(back.meshes, MeshList)
        self.assertEqual(len(back.meshes), 1)
        self.assertSameMesh(back.meshes[0], mesh)
        self.assertSameUVs(back.uvs, uvs, back.meshes[0])
        save_fbx(self.path("b.fbx"), *back)
        again = load_fbx(self.path("b.fbx"))
        self.assertSameMesh(again.meshes[0], back.meshes[0])
        self.assertSameUVs(again.uvs, back.uvs, again.meshes[0])

    def test_colours(self):
        """a colour a vertex, a colour a corner, a colour a face through a
        palette: each back to the bit, beside two UV sets"""
        for form in ("vertex", "corner", "palette"):
            with self.subTest(form):
                mesh = colored(form)
                save_fbx(self.path(f"{form}.fbx"), meshes=mesh, uvs=color_maps(mesh))
                got  = load_fbx(self.path(f"{form}.fbx"))
                back = got.meshes[0]
                np.testing.assert_array_equal(back.colors, mesh.colors)
                if form == "vertex":
                    self.assertIsNone(back.color_indices)
                else:
                    np.testing.assert_array_equal(back.color_indices, mesh.color_indices)
                np.testing.assert_array_equal(color_corners(back), color_corners(mesh))
                self.assertEqual([uv.name for uv in got.uvs], ["map1", "lightmap"])
                save_fbx(self.path("again.fbx"), meshes=back, uvs=color_maps(back))
                self.assertEqual(load_fbx(self.path("again.fbx")).meshes[0], back)

    def test_materials_with_embedded_textures(self):
        """a textured lambert and two phongs on two meshes: every field back,
        the texture to the byte from a file moved alone to another folder;
        a second cycle the same"""
        nodes = material_rig()
        held  = material_meshes(nodes)
        given = materials(held)
        save_fbx(self.path("a.fbx"), nodes, meshes=held, uvs=plane_uvs(held[0]), materials=given)
        self.assertEqual(len(objects(self.path("a.fbx"), "Video")), 1)
        moved = os.path.join(self.folder, "moved")
        os.makedirs(moved)
        path = shutil.move(self.path("a.fbx"), os.path.join(moved, "a.fbx"))
        back = load_fbx(path)
        self.assertEqual(sorted(os.listdir(moved)), ["a.fbx"])
        self.assertSameSkeleton(back.hierarchy, nodes)
        self.assertEqual([mesh.name for mesh in back.meshes], ["planeShape", "boxShape"])
        same_materials(self, back.materials, given, back.meshes, held)
        self.assertEqual([back.hierarchy[mesh.parent_uuid].name for mesh in back.meshes], ["plane", "box"])
        save_fbx(self.path("again.fbx"), *back)
        again = load_fbx(self.path("again.fbx"))
        same_materials(self, again.materials, back.materials, again.meshes, back.meshes)

    def test_a_skin_and_its_bind_pose(self):
        """the bind pose, its take, the mesh on its node and its skin: each
        back; the file's one bind pose holding every node at its world"""
        source = bundle()
        path   = self.path("a.fbx")
        save_fbx(path, **source)
        first = load_fbx(path)
        self.assertSameSkeleton(first.hierarchy, source["hierarchy"])
        self.assertIsInstance(first.skins, SkinList)
        self.assertEqual((len(first.meshes), len(first.skins), first.uvs), (1, 1, None))
        self.assertSameMesh(first.meshes[0], source["meshes"])
        self.assertSameSkin(first.skins[0], source["skins"])
        self.assertFloat32Clip(first.clip.active, source["clip"])
        self.assertOn(first.meshes[0], first.hierarchy, "geo")
        self.assertEqual(first.skins[0].mesh_uuid, first.meshes[0].uuid)
        # the pose: one, a bind pose, a node each, at its world
        poses = objects(path, "Pose")
        self.assertEqual(len(poses), 1)
        self.assertEqual(
            (poses[0].values[2], poses[0].value("Type"), poses[0].value("NbPoseNodes")), ("BindPose", "BindPose", len(BOUND))
        )
        names  = {record.values[0]: record.values[1].split("\x00")[0] for record in objects(path, "Model")}
        worlds = {node.name: np.asarray(node.world_matrix) for node in source["hierarchy"]}
        held   = {names[entry.value("Node")]: entry.array("Matrix").reshape(4, 4) for entry in poses[0].all("PoseNode")}
        self.assertEqual(sorted(held), sorted(worlds))
        for name, matrix in held.items():
            np.testing.assert_array_equal(matrix, worlds[name], err_msg=name)
        # a second cycle
        save_fbx(self.path("b.fbx"), *first)
        second = load_fbx(self.path("b.fbx"))
        self.assertSameSkeleton(second.hierarchy, first.hierarchy)
        self.assertSameMesh(second.meshes[0], first.meshes[0])
        self.assertSameSkin(second.skins[0], first.skins[0])
        self.assertSameClips(second.clip, first.clip)
        # and with no take
        del source["clip"]
        save_fbx(self.path("c.fbx"), **source)
        alone = load_fbx(self.path("c.fbx"))
        self.assertIsNone(alone.clip)
        self.assertSameSkeleton(alone.hierarchy, source["hierarchy"])
        self.assertSameSkin(alone.skins[0], source["skins"])

    def test_morph_targets_with_in_betweens(self):
        """every target back on its mesh with its deformer, weight, in-between
        place and offsets; a second cycle bit for bit"""
        nodes = material_rig()
        held  = material_meshes(nodes)
        given = face_morphs(held)
        save_fbx(self.path("a.fbx"), nodes, meshes=held, morphs=given)
        back = load_fbx(self.path("a.fbx"))
        self.assertSameSkeleton(back.hierarchy, nodes)
        same_morphs(self, back.morphs, given, back.meshes, held)
        self.assertEqual([m.deformer for m in back.morphs], ["faceShapes"] * 4 + ["blendShape"])
        self.assertEqual([m.at for m in back.morphs][:2], [given[0].at, given[1].at])
        save_fbx(self.path("b.fbx"), *back)
        again = load_fbx(self.path("b.fbx"))
        same_morphs(self, again.morphs, back.morphs, again.meshes, back.meshes, exact=True)

    def test_cameras_and_lights(self):
        """each on its node, equal, in a rig and in a take; a second cycle the same"""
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
        worlds = np.asarray(back.hierarchy.world_matrix)
        np.testing.assert_allclose(worlds, np.asarray(rig.world_matrix), rtol=0, atol=1e-12)
        save_fbx(self.path("b.fbx"), *back)
        again = load_fbx(self.path("b.fbx"))
        same_views(self, again.cameras, back.cameras)
        same_views(self, again.lights, back.lights)

        clip = views_clip(rig)
        save_fbx(self.path("c.fbx"), clip=clip, cameras=cameras, lights=lights)
        back = load_fbx(self.path("c.fbx"))
        self.assertIsNone(back.hierarchy)
        got = back.clip.active
        self.assertEqual(got.take, "pan")
        np.testing.assert_array_equal(np.asarray(got.frames.rotate), at_float32(clip.frames.rotate))
        same_views(self, back.cameras, cameras)
        same_views(self, back.lights, lights)
        self.assertEqual([got[c.parent_uuid].name for c in back.cameras], ["shotCam", "orthoCam"])

    def test_nurbs_curves_lines_and_surfaces(self):
        """every kind of curve, lines among them, and of surface, rational
        ones too, bit for bit; a shape under no node on a root of its own"""
        nodes   = nurbs_rig()
        given   = nurbs_curves(nodes)
        patches = nurbs_surfaces(nodes)
        save_fbx(self.path("a.fbx"), nodes, curves=given, surfaces=patches)
        back = load_fbx(self.path("a.fbx"))
        self.assertEqual(list(back.hierarchy.name), list(NURBS_NODES) + ["curve", "surface"])
        np.testing.assert_array_equal(np.asarray(back.hierarchy["knots3"].translate), [1.0, 2.0, 3.0])
        self.assertSameCurves(back.curves, given)
        self.assertSameSurfaces(back.surfaces, patches)
        self.assertEqual(
            {name: len(held) for name, held in by_node(back.hierarchy, back.curves, "").items()},
            {name: len(held) for name, held in by_node(nodes, given, "curve").items()},
        )
        self.assertTrue(objects(self.path("a.fbx"), "Geometry"))
        save_fbx(self.path("b.fbx"), *back)
        twice = load_fbx(self.path("b.fbx"))
        self.assertSameCurves(twice.curves, back.curves)
        self.assertSameSurfaces(twice.surfaces, back.surfaces)


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestWriteAgainstSdk(_Native):
    """the same data saved on each backend, each file loaded on each: the
    four reads alike, bit for bit; the SDK reads the native file with no
    warning its own twin does not give"""

    def twins(self, **kwargs) -> None:
        paths = {}
        for name in ("sdk", "native"):
            folder = self.path(name)
            os.makedirs(folder, exist_ok=True)
            paths[name] = os.path.join(folder, "twin.fbx")
            with backend(name):
                save_fbx(paths[name], **kwargs)
        self.assertTrue(records.reads(paths["native"]))
        read = {}
        for written in ("sdk", "native"):
            for reader in ("sdk", "native"):
                with backend(reader):
                    read[(written, reader)] = heard(load_fbx, paths[written])
        want, said = read[("sdk", "sdk")]
        for (written, reader), (got, _) in read.items():
            with self.subTest(written=written, reader=reader):
                self.same_contents(got, want, f"{written} file on {reader}: ")
        told = read[("native", "sdk")][1]
        self.assertEqual([line for line in told if line not in said], [])

    def test_a_hierarchy(self):
        self.twins(hierarchy=skeleton())

    def test_takes(self):
        self.twins(clip=takes())

    def test_visibility(self):
        self.twins(clip=hidden(take(skeleton())))

    def test_sparse_keys(self):
        self.twins(clip=keyed()[0])

    def test_a_mesh(self):
        mesh = body()
        self.twins(meshes=mesh, uvs=maps(mesh))

    def test_colours(self):
        for form in ("vertex", "corner", "palette"):
            with self.subTest(form):
                mesh = colored(form)
                self.twins(meshes=mesh, uvs=color_maps(mesh))

    def test_materials(self):
        nodes = material_rig()
        held  = material_meshes(nodes)
        self.twins(hierarchy=nodes, meshes=held, uvs=plane_uvs(held[0]), materials=materials(held))

    def test_a_skin(self):
        self.twins(**bundle())

    def test_morphs(self):
        nodes = material_rig()
        held  = material_meshes(nodes)
        self.twins(hierarchy=nodes, meshes=held, morphs=face_morphs(held))

    def test_cameras_and_lights(self):
        rig = views_rig()
        self.twins(hierarchy=rig, cameras=CameraList([shot(rig), ortho(rig)]), lights=views_lights(rig))

    def test_nurbs(self):
        nodes = nurbs_rig()
        self.twins(hierarchy=nodes, curves=nurbs_curves(nodes), surfaces=nurbs_surfaces(nodes))


class TestNoSdk(_Native):
    """a process that holds no SDK (``sys.modules["fbx"] = None`` before
    cgmath is imported), started on the native backend by its environment:
    it loads a stored binary file and saves it again; an ASCII file, and an
    ASCII save, raise ImportError"""

    @classmethod
    def setUpClass(cls):
        cls.scratch    = tempfile.mkdtemp(prefix="cgmath_fbx_native_child_")
        cls.ascii_file = ""
        if FBX is not None:
            cls.ascii_file = os.path.join(cls.scratch, "ascii.fbx")
            with backend("sdk"):
                save_fbx(cls.ascii_file, skeleton(), as_ascii=True)
        cls.refused = os.path.join(cls.scratch, "refused.fbx")
        cls.pairs = [
            [os.path.join(ASSET_ROOT, *name.split("/")), os.path.join(cls.scratch, f"child_{at}.fbx")]
            for at, name in enumerate(CHILD_FILES)
        ]
        cls.done = subprocess.run(
            [child_python(), "-c", CHILD, json.dumps([cls.pairs, cls.ascii_file, cls.refused])],
            capture_output = True,
            text           = True,
            env            = child_env(CGMATH_FBX_BACKEND="native"),
            timeout        = 600,
            cwd            = cls.scratch,
        )
        lines      = [line for line in cls.done.stdout.splitlines() if line.startswith("REPORT ")]
        cls.report = json.loads(lines[-1][len("REPORT "):]) if lines else None

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.scratch, True)

    def setUp(self):
        super().setUp()
        self.assertEqual(self.done.returncode, 0, self.done.stderr[-3000:])
        self.assertIsNotNone(self.report, self.done.stdout[-3000:])

    def test_the_child_holds_no_sdk_and_starts_on_the_backend_its_environment_names(self):
        self.assertEqual(self.report["sdk"], [False, False])
        self.assertTrue(self.report["hidden"])
        self.assertEqual(self.report["backend"], "native")

    def test_a_stored_file_is_loaded_and_saved_again(self):
        """what the child saved reads as what this process saves of the same file"""
        self.assertEqual(len(self.report["loaded"]), len(CHILD_FILES))
        for (asset, saved), fields in zip(self.pairs, self.report["loaded"]):
            with self.subTest(os.path.relpath(asset, ASSET_ROOT)), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.assertTrue(records.reads(saved))
                mine = self.path(os.path.basename(saved))
                save_fbx(mine, *load_fbx(asset))
                want = load_fbx(mine)
                self.assertEqual(fields, [field for field in want._fields if getattr(want, field) is not None])
                self.same_contents(load_fbx(saved), want)

    def test_an_ascii_save_takes_the_sdk(self):
        self.assertEqual(self.report["as_ascii"][0], "ImportError")
        self.assertFalse(os.path.exists(self.refused))

    @unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed: no ASCII file to give the child")
    def test_an_ascii_file_takes_the_sdk(self):
        kind, message = self.report["ascii"]
        self.assertEqual(kind, "ImportError")
        self.assertIn("'ascii.fbx'", message)
        self.assertIn("which takes the Autodesk FBX SDK", message)


@unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
class TestAscii(_Native):
    """an ASCII file, read or written, goes through the SDK on the native backend too"""

    def test_an_ascii_file_and_an_ascii_save(self):
        clips = takes()
        path  = self.path("ascii.fbx")
        save_fbx(path, clip=clips, as_ascii=True)
        with open(path, "rb") as stream:
            self.assertEqual(stream.read(5), b"; FBX")
        self.assertFalse(records.reads(path))
        got = load_fbx(path)
        with backend("sdk"):
            want = load_fbx(path)
            twin = self.path("twin.fbx")
            save_fbx(twin, clip=clips, as_ascii=True)
        self.same_contents(got, want)
        self.same_contents(load_fbx(twin), want)
        self.assertEqual(got.clip.take, ["walk", "run", "Take 003"])
        for a, b in zip(got.clip, clips):
            self.assertEqual(structure(a), structure(b))
            np.testing.assert_allclose(np.asarray(a.frames.rotate), np.asarray(b.frames.rotate), rtol=0, atol=1e-4)


class TestMeasuredRules(_Native):
    """what the SDK does, measured once and pinned here: no SDK needed"""

    def test_inverse_angles(self):
        """the angles that undo a rotation, to the bit, a zero's sign
        included, the locked ones among them"""
        self.assertEqual(len(INVERSES), 12)
        for angles, want in INVERSES:
            with self.subTest(angles=angles):
                got = native_read.inverse_angles(angles)
                self.assertEqual(bits(got), bits(want), got)
                self.assertEqual(bits(native_read.inverse_angles(np.array(angles))), bits(want))

    def test_inverse_angles_of_no_number(self):
        """angles that are no number are no turn: the identity's own angles"""
        nan, inf = float("nan"), float("inf")
        for angles in ((nan, 0.0, 0.0), (0.0, inf, 0.0), (0.0, 0.0, -inf), (nan, nan, nan)):
            with self.subTest(angles=angles):
                self.assertEqual(bits(native_read.inverse_angles(angles)), bits((0.0, -0.0, 0.0)))

    @unittest.skipIf(FBX is None, "Autodesk FBX Python SDK is not installed")
    def test_inverse_angles_are_the_sdks(self):
        for angles in [angles for angles, _ in INVERSES] + [(float("nan"), 0.0, 0.0)]:
            with self.subTest(angles=angles):
                post = FBX.FbxAMatrix()
                post.SetR(FBX.FbxVector4(*angles, 1.0))
                self.assertEqual(bits(native_read.inverse_angles(angles)), bits(tuple(post.Inverse().GetR())[:3]))

    def test_file_ticks(self):
        """the SDK's ticks (141,120,000 a second) as a file holds them
        (46,186,158,000 a second): cut toward zero, an int for an int, int64
        for an array"""
        for ticks, want in (
            (0, 0),
            (1, 327),
            (-1, -327),
            (23519, 7697365),
            (23520, 7697693),
            (-23520, -7697693),
            (141120000, 46186158000),
            (-141120000, -46186158000),
            (-4704001, -1539538927),
            (2**40 + 7, 359851316352202),
            (np.int64(-1), -327),
        ):
            with self.subTest(ticks=ticks):
                got = native_scene.file_ticks(ticks)
                self.assertIs(type(got), int)
                self.assertEqual(got, want)
        got = native_scene.file_ticks(np.array([0, 1, -1, 23519, -23519, 141120000, -141120000, -4704001]))
        self.assertEqual(got.dtype, np.int64)
        self.assertEqual(got.tolist(), [0, 327, -327, 7697365, -7697365, 46186158000, -46186158000, -1539538927])
        self.assertEqual(native_scene.file_ticks([5880000] * 2).tolist(), [FILE_30 * 30 // 24] * 2)

    def test_a_curve_of_17_keys_or_more_holds_an_entry_a_run(self):
        """of 16 keys or fewer, an entry a key; of 17 or more, an entry a
        run of keys of the same flags and four numbers"""
        self.assertEqual(write_takes.RUNS_FROM, 17)
        for count in (write_takes.RUNS_FROM - 1, write_takes.RUNS_FROM, 40):
            with self.subTest(count=count):
                curve = AnimCurveData(np.sin(np.arange(float(count))), np.arange(count) * 2, tangents="linear")
                held = curve_record(
                    write_takes.source_keys(curve, write_takes.frame_ticks(curve.times, ONE_24), 24.0, 0.0)
                )
                flags, runs = held.array("KeyAttrFlags").tolist(), held.array("KeyAttrRefCount").tolist()
                self.assertEqual(len(held.array("KeyTime")), count)
                # each key linear to the next, the last cubic: two runs
                if count >= write_takes.RUNS_FROM:
                    self.assertEqual((flags, runs), ([0xC04, 0xC08], [count - 1, 1]))
                else:
                    self.assertEqual((flags, runs), ([0xC04] * (count - 1) + [0xC08], [1] * count))
                self.assertEqual(len(held.array("KeyAttrDataFloat")), 4 * len(flags))

    def test_a_take_of_17_rows_or_more_is_written_an_entry_a_run(self):
        """a file written natively: a curve of rows alike, linear, one entry
        from 17 rows on, an entry a row under"""
        for count in (write_takes.RUNS_FROM - 1, write_takes.RUNS_FROM, 30):
            with self.subTest(count=count):
                nodes               = HierarchyData([TransformData("n")])
                clip                = ClipData(nodes, frames=count, start_frame=1, fps=24.0, take="t")
                clip["n"].translate = np.stack([np.arange(float(count)), np.zeros(count), np.ones(count)], axis=1)
                path                = self.path(f"rows_{count}.fbx")
                save_fbx(path, clip=clip)
                long = 0
                for curve in objects(path, "AnimationCurve"):
                    keys  = len(curve.array("KeyTime"))
                    flags = curve.array("KeyAttrFlags").tolist()
                    runs  = curve.array("KeyAttrRefCount").tolist()
                    if keys == 1:
                        self.assertEqual(runs, [1])
                        continue
                    long += 1
                    self.assertEqual(keys, count)
                    if count >= write_takes.RUNS_FROM:
                        self.assertEqual((flags, runs), ([0x2104], [count]))
                    else:
                        self.assertEqual((flags, runs), ([0x2104] * count, [1] * count))
                self.assertEqual(long, 3)

    def test_source_keys_many_writes_what_source_keys_does(self):
        """curve for curve, to the byte: every rule of tangent, slopes,
        weights, steps, infinities, one key, runs of keys alike"""
        _, made = keyed()
        sources = list(made.values())
        count   = 24
        sources += [
            AnimCurveData(np.cos(np.arange(30.0)), np.arange(30) * 2, tangents="linear"),
            AnimCurveData(np.zeros(20), np.arange(20), tangents="step"),
            AnimCurveData(
                np.sin(np.arange(float(count))),
                np.arange(count) * 3,
                in_slopes   = np.linspace(-1.0, 1.0, count),
                out_slopes  = np.linspace(1.0, -1.0, count),
                in_weights  = np.full(count, 1.5),
                out_weights = np.full(count, 0.75),
            ),
            AnimCurveData([5.0], [3]),
        ]
        items = []
        for at, source in enumerate(sources):
            pre, post = ((None, None), ("cycle", "linear"), ("constant", "oscillate"), ("cycle_relative", None))[at % 4]
            items.append((source, 0.25 * at, pre, post, at % 3 == 1))
        many = write_takes.source_keys_many(items, ONE_24, 24.0)
        self.assertEqual(len(many), len(items))
        self.assertEqual(write_takes.source_keys_many([], ONE_24, 24.0), [])
        for at, ((source, default, pre, post, flat), held) in enumerate(zip(items, many)):
            with self.subTest(at=at):
                ticks  = write_takes.frame_ticks(np.asarray(source.times, dtype=np.float64).tolist(), ONE_24)
                single = write_takes.source_keys(source, ticks, 24.0, default, pre=pre, post=post, flat=flat)
                self.assertEqual(curve_bytes(held), curve_bytes(single))

    def test_of_two_takes_of_one_name_the_first_alone_takes_the_span_of_the_files_takes(self):
        """the Takes section's span goes to the first stack of its name; a
        second stack of that name keeps its own, whatever Takes says"""
        walk     = take(skeleton())
        run      = walk.frames[2:8].copy()
        run.take = "run"
        path     = self.path("two.fbx")
        save_fbx(path, clip=ClipList([walk, run]))
        kids, version, closing = thawed(path)
        top = {kid.name: kid for kid in kids}
        for obj in top["Objects"].kids:
            if obj.name == "AnimationStack" and obj.values[1].startswith("run\x00"):
                obj.values[1] = "walk" + obj.values[1][3:]
        entries = [kid for kid in top["Takes"].kids if kid.name == "Take"]
        self.assertEqual([entry.values[0] for entry in entries], ["walk", "run"])
        for entry, (first, last) in zip(entries, ((990, 1020), (900, 905))):
            entry.values[0] = "walk"
            for kid in entry.kids:
                if kid.name in ("LocalTime", "ReferenceTime"):
                    kid.values[:] = [records.Long(first * FILE_30), records.Long(last * FILE_30)]
        edited = self.path("edited.fbx")
        records.write_file(edited, kids, version, closing)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            back = load_fbx(edited).clip
            self.assertEqual(len(back), 2)
            self.assertEqual(back.take[0], "walk")
            self.assertEqual([(clip.start_frame, clip.frame_count) for clip in back], [(990, 31), (START + 2, 6)])
            np.testing.assert_array_equal(np.asarray(back[1].frames.rotate), at_float32(run.frames.rotate))
            if FBX is not None:
                with backend("sdk"):
                    want = load_fbx(edited).clip
                self.assertEqual(back.take, want.take)
                self.assertEqual((back.start_frame, back.frame_count), (want.start_frame, want.frame_count))

    def test_an_auto_parameter_past_500_adds_to_the_slope(self):
        """past 500 either way an auto key's parameter p adds (|p| - 500)**2
        / 250 to its slope, signed as p on an end key and as p times the
        secant after less the one before on a key between two; 500 adds
        nothing, and the progressive clamp leaves it out (the SDK's slopes,
        to the bit)"""
        rising = [0.0, 1.0, 3.0]
        for label, values, flags, data, right, left in (
            ("every side", rising, [0x108, 0x2108, 0x108], [[520.0, -700.0], [600.0, -510.0], [-530.0, 0.0]],
             (4.599999904632568, 53.5, 6.400000095367432), (4.599999904632568, 175.0, 6.400000095367432)),
            ("500 and -600", rising, [0x108] * 3, [[500.0, -500.0], [-600.0, 0.0], [0.0, 0.0]],
             (3.0, -44.5, 6.0), (3.0, 12.0, 6.0)),
            ("level", [2.0] * 3, [0x108] * 3, [[-600.0, 650.0], [-700.0, 0.0], [0.0, 0.0]],
             (-40.0, -160.0, 0.0), (-40.0, -90.0, 0.0)),
            ("progressive", rising, [0x6108] * 3, [[600.0, -600.0], [600.0, -600.0], [600.0, 0.0]],
             (0.0, 4.5, 0.0), (0.0, 4.5, 0.0)),
        ):
            with self.subTest(label):
                curves = native_keys.Curves([key_record(key_arrays([0, 10, 20], values, flags, data))])
                keys   = curves.keys(0)
                self.assertEqual(bits(curves.right(keys)), bits(right))
                self.assertEqual(bits(curves.left(keys)), bits(left))

    def test_a_level_span_is_minus_0_on_a_keys_left_where_its_secant_is_a_double(self):
        """a linear span and a time independent auto key of no parameter
        work the secant of a level span from the later key back: -0 on a
        key's left, so on the last key's right too; any other auto key's is
        +0 (the SDK's slopes, to the bit)"""
        for flags, right, left in (
            (0x2104, (0.0, 0.0, 0.0, -0.0), (0.0, -0.0, -0.0, -0.0)),
            (0x2108, (0.0, 0.0, 0.0, -0.0), (0.0, -0.0, -0.0, -0.0)),
            (0x108, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
        ):
            with self.subTest(flags=hex(flags)):
                arrays = key_arrays([0, 10, 20, 30], [5.0] * 4, [flags] * 4, [[0.0, 0.0]] * 4)
                curves = native_keys.Curves([key_record(arrays)])
                keys   = curves.keys(0)
                self.assertEqual(bits(curves.right(keys)), bits(right))
                self.assertEqual(bits(curves.left(keys)), bits(left))

    def test_key_arrays_that_do_not_go_together_are_read_as_the_sdk_reads_them(self):
        """an array whose bytes hold another count than it says holds none;
        values of another count than the times are all 0; attribute numbers
        are all 0 unless a quarter of their count, rounded down, is the
        flags' count; run lengths of another count than the flags are one
        key a flag; the keys are as many as the times and the runs both
        hold (the SDK's reads, each the same across runs and neighbouring
        bytes)"""
        frames = [0, 8, 16, 21, 29]
        values = (np.sin(np.arange(5) * 0.7) * 10).astype(np.float32)
        data   = [[2.5, -1.5], [0.0, 0.0], [7.0, 3.0], [0.0, 0.0], [1.25, -0.5]]
        auto   = key_arrays(frames, values, [0x408, 0x2108, 0x408, 0x2108, 0x408], data)
        linear = key_arrays(frames, values, [0x408, 0x2108, 0x408, 0x2104, 0x408], data)
        sound  = ([2.5, 18.477182388305664, 7.0, -15.010651588439941, 0.0],
                  [2.5, 18.391965866088867, 0.0, -13.384249687194824, 0.0])
        level  = ([0.0, 18.477182388305664, 0.0, -15.010651588439941, 0.0],
                  [0.0, 18.477182388305664, 0.0, -15.010651588439941, 0.0])
        for label, arrays, counts, keys, kept, (right, left) in (
            ("attribute numbers one more", auto[:3] + [np.r_[auto[3], 11.0], auto[4]], None, 5, True, sound),
            ("attribute numbers four more", auto[:3] + [np.r_[auto[3], [11.0] * 4], auto[4]], None, 5, True, level),
            ("attribute numbers one less", auto[:3] + [auto[3][:-1], auto[4]], None, 5, True, level),
            ("attribute bytes of another count", auto, {"KeyAttrDataFloat": 1}, 5, True, level),
            ("run bytes of another count", auto, {"KeyAttrRefCount": 1}, 5, True, sound),
            ("times one more", [np.r_[linear[0], 40 * FILE_30]] + linear[1:], None, 5, False,
             ([2.5, 0.0, 7.0, 0.0, -0.0], [2.5, 0.0, 0.0, 3.0, -0.0])),
            ("runs one fewer", linear[:2] + [linear[2][:4], linear[3][:16], linear[4][:4]], None, 4, True,
             ([2.5, 18.477182388305664, 7.0, 3.0], [2.5, 18.391965866088867, 0.0, 3.0])),
            ("runs 3 and 2 of 4 times", [linear[0][:4], linear[1][:4], linear[2][:2], linear[3][:8], [3, 2]], None,
             4, True, ([2.5, 2.5, 2.5, -7.334421157836914], [2.5, -1.5, -1.5, -7.334421157836914])),
        ):
            with self.subTest(label):
                curves = native_keys.Curves([key_record(arrays, counts)])
                got    = curves.keys(0)
                self.assertEqual(len(got), keys)
                self.assertEqual(curves.value32[got].tolist(), values[:keys].tolist() if kept else [0.0] * keys)
                self.assertEqual(bits(curves.right(got)), bits(right))
                self.assertEqual(bits(curves.left(got)), bits(left))
        # no flags, no run lengths or runs of no key: no key
        for label, arrays in (
            ("no flags", auto[:2] + [None] + auto[3:]),
            ("no run lengths", auto[:4] + [None]),
            ("runs of no key", auto[:4] + [[0, 0, 0, 0, 0]]),
        ):
            with self.subTest(label):
                self.assertEqual(native_keys.Curves([key_record(arrays)]).counts.tolist(), [0])
        # a negative run length, which the SDK reads in a way of no rule found, is refused
        with self.assertRaisesRegex(records.FbxFormatError, "the curve 7 holds a run of keys of length -1"):
            native_keys.Curves([key_record(auto[:4] + [[1, -1, 1, 1, 1]])])
        # so is one among runs that sum to their keys
        with self.assertRaisesRegex(records.FbxFormatError, "the curve 7 holds a run of keys of length -1"):
            native_keys.Curves([key_record(auto[:2] + [auto[2][:3], auto[3][:12], [2, -1, 4]])])

    def test_a_header_naming_another_version_is_refused(self):
        """FBXVersion of the header and the version of the first bytes must agree"""
        path = self.path("a.fbx")
        save_fbx(path, skeleton())
        kids, version, closing = thawed(path)
        header = next(kid for kid in kids if kid.name == "FBXHeaderExtension")
        self.assertEqual(header.first("FBXVersion").values, [version])
        for label, said, written in (("header", 7500, version), ("first bytes", version, 7500)):
            with self.subTest(label):
                header.first("FBXVersion").values[0] = said
                edited = self.path(f"{said}_{written}.fbx")
                records.write_file(edited, kids, written, closing)
                with self.assertRaisesRegex(
                    records.FbxFormatError, f"the file's header names version {said}, its first bytes version {written}"
                ):
                    load_fbx(edited)
        # the two agreeing at 7500, the file reads as it did
        header.first("FBXVersion").values[0] = 7500
        records.write_file(self.path("7500.fbx"), kids, 7500, closing)
        self.assertSameSkeleton(load_fbx(self.path("7500.fbx")).hierarchy, load_fbx(path).hierarchy)

    def test_a_file_the_sdk_reads_nothing_of_is_refused_alike_on_both_backends(self):
        """in cgmath's own words, the same class and message on the SDK
        backend, which asks cgmath before the SDK; a file holding no header
        is read"""
        path = self.path("a.fbx")
        save_fbx(path, skeleton())

        def header(kids):
            return next(kid for kid in kids if kid.name == "FBXHeaderExtension")

        def top(name, value):
            def edit(kids):
                next(kid for kid in kids if kid.name == name).values[0] = value
            return edit

        def said(value):
            def edit(kids):
                header(kids).first("FBXVersion").values[0] = value
            return edit

        def unsaid(kids):
            header(kids).kids[:] = [kid for kid in header(kids).kids if kid.name != "FBXVersion"]

        def written(label, edit=None, version=None, cut=None, data=None):
            kids, held, closing = thawed(path)
            if edit is not None:
                edit(kids)
            out = data or records.to_bytes(kids, version or held, closing)
            if cut is not None:
                out = out[:cut]
            name = self.path(label.replace(" ", "_") + ".fbx")
            with open(name, "wb") as stream:
                stream.write(out)
            return name

        with open(path, "rb") as stream:
            data = stream.read()
        held  = records.read_file(path)
        after = held.kids[-1]._end + 25
        # the first record's first child, made to end past its parent
        first = bytearray(data)
        inner = held.kids[0].kids[0]
        struct.pack_into("<Q", first, inner._at - 1 - len(inner.name) - 24, held.kids[0]._end + 8)
        # a value of no type known
        typed            = bytearray(data)
        typed[inner._at] = ord("X")
        for label, made, message in (
            ("version 7250", written("version 7250", said(7250), 7250),
             "the file's first bytes name version 7250: no fbx reader takes it, only versions 7100, 7200, 7300, 7400, "
             "7500, 7600 and 7700"),
            ("header 7500", written("header 7500", said(7500)),
             "the file's header names version 7500, its first bytes version 7700: no fbx reader takes it"),
            ("header double", written("header double", said(7700.0)),
             "the file's header names version 7700.0 as a double, its first bytes version 7700: no fbx reader "
             "takes it"),
            ("header short", written("header short", said(records.Short(7700))),
             "the file's header names version 7700 as a 16-bit int, its first bytes version 7700: no fbx reader "
             "takes it"),
            ("header without version", written("header without version", unsaid),
             "the file's header names no version, its first bytes version 7700: no fbx reader takes it"),
            ("file id of 15 bytes", written("file id of 15 bytes", top("FileId", bytes(15))),
             "the file holds no FileId of 16 raw bytes: no fbx reader takes it"),
            ("creation time as bytes", written("creation time as bytes", top("CreationTime", b"1970")),
             "the file holds no CreationTime string: no fbx reader takes it"),
            ("creation time no time", written("creation time no time", top("CreationTime", "1970-13-01 10:00:00:000")),
             "the file's CreationTime '1970-13-01 10:00:00:000' is no time: no fbx reader takes it"),
            ("another creation time", written("another creation time", top("CreationTime", "1971-01-01 10:00:00:000")),
             "the 16 bytes after the file's records are not the ones its FileId and CreationTime make: no fbx reader "
             "takes it"),
            ("cut after its records", written("cut after its records", cut=after + 8),
             "the file ends 8 bytes after its records, short of the 16 its FileId and CreationTime make: no fbx "
             "reader takes it"),
            ("past its parent", written("past its parent", data=bytes(first)), "outside the list it is in"),
            ("unknown type", written("unknown type", data=bytes(typed)),
             f"a value of unknown type 0x58 at byte {inner._at}, in a record {inner.name!r}: no fbx reader takes it"),
        ):
            with self.subTest(label):
                with self.assertRaises(records.FbxFormatError) as caught:
                    load_fbx(made)
                self.assertIn(message, str(caught.exception))
                if FBX is not None:
                    with backend("sdk"):
                        with self.assertRaises(records.FbxFormatError) as same:
                            load_fbx(made)
                    self.assertEqual(str(same.exception), str(caught.exception))
        # a file holding no header, and one past the 16 bytes after its records cut short, are read
        for label, made in (
            ("no header", written("no header", lambda kids: kids.remove(header(kids)))),
            ("cut past the closing", written("cut past the closing", cut=after + 16)),
        ):
            with self.subTest(label):
                self.assertSameSkeleton(load_fbx(made).hierarchy, load_fbx(path).hierarchy)
                if FBX is not None:
                    with backend("sdk"):
                        self.assertSameSkeleton(load_fbx(made).hierarchy, load_fbx(path).hierarchy)

    def test_the_ticks_a_file_counts(self):
        """a file's ticks, turned into the SDK's, but a file of version 7.6
        and one whose header of version 1004 or more holds OtherFlags with
        no integer TCDefinition of 127: the SDK's own (measured)"""
        cases = (
            (7700, 1004, 127, True), (7700, 1004, 0, False), (7700, 1004, 127.0, False), (7700, 1004, "empty", False),
            (7700, 1004, None, True), (7700, 1003, 0, True), (7100, 1004, 0, False), (7500, 1004, 127, True),
            (7500, 1003, 0, True), (7600, 1003, None, False), (7600, 1004, 127, False), (7600, None, None, False),
            (7100, None, None, True),
        )
        for version, head, flag, converts in cases:
            with self.subTest(version=version, head=head, flag=flag):
                kids = [records.Node("FileId", records.FILE_ID), records.Node("CreationTime", records.CREATION_TIME)]
                if head is not None:
                    inner = [records.Node("FBXHeaderVersion", head), records.Node("FBXVersion", version)]
                    if flag is not None:
                        flags = [] if flag == "empty" else [records.Node("TCDefinition", flag)]
                        inner.append(records.Node("OtherFlags", kids=flags))
                    kids.insert(0, records.Node("FBXHeaderExtension", kids=inner))
                doc = native_document.Document(records.File(records.to_bytes(kids, version)))
                self.assertIs(doc.converts, converts)
        # a clip written at 7.6: both backends read the file's ticks as the SDK's own
        path = self.path("a.fbx")
        save_fbx(path, clip=take(skeleton()))
        kids, version, closing = thawed(path)
        next(kid for kid in kids if kid.name == "FBXHeaderExtension").first("FBXVersion").values[0] = 7600
        records.write_file(self.path("7600.fbx"), kids, 7600, closing)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = load_fbx(self.path("7600.fbx")).clip
            self.assertNotEqual(got.start_frame, START)
            if FBX is not None:
                with backend("sdk"):
                    want = load_fbx(self.path("7600.fbx")).clip
                self.assertEqual((got.start_frame, got.frame_count), (want.start_frame, want.frame_count))


class TestCollectorPaused(unittest.TestCase):
    """_native.collector_paused(): the garbage collector off in the block, as it was found after it"""

    def setUp(self):
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)

    def test_on(self):
        gc.enable()
        with _native.collector_paused():
            self.assertFalse(gc.isenabled())
        self.assertTrue(gc.isenabled())

    def test_off(self):
        gc.disable()
        with _native.collector_paused():
            self.assertFalse(gc.isenabled())
        self.assertFalse(gc.isenabled())

    def test_a_block_that_raises(self):
        for going in (True, False):
            with self.subTest(going=going):
                (gc.enable if going else gc.disable)()
                with self.assertRaisesRegex(KeyError, "inside"):
                    with _native.collector_paused():
                        self.assertFalse(gc.isenabled())
                        raise KeyError("inside")
                self.assertEqual(gc.isenabled(), going)

    def test_a_native_read_that_raises_leaves_it_on(self):
        gc.enable()
        folder = tempfile.mkdtemp(prefix="cgmath_fbx_native_")
        self.addCleanup(shutil.rmtree, folder, True)
        with open(ASSETS[0], "rb") as stream:
            data = stream.read()
        path = os.path.join(folder, "cut.fbx")
        with open(path, "wb") as stream:
            stream.write(data[: len(data) // 2])
        with backend("native"):
            load_fbx(ASSETS[0])
            self.assertTrue(gc.isenabled())
            with self.assertRaises(ValueError):
                load_fbx(path)
        self.assertTrue(gc.isenabled())


if __name__ == "__main__":
    unittest.main()
