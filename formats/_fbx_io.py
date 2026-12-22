"""
The one place cgmath creates an FBX SDK manager.

Every object the SDK hands out (scene, nodes, meshes, takes) belongs to the
``FbxManager`` that read it, and only ``Destroy()`` on that manager frees it:
the Python wrapper going away frees nothing. A reader that forgets the call
leaks the whole scene on every read, so readers open files through
:func:`open_fbx`, which destroys the manager however the ``with`` block ends.

Nothing obtained inside the block may be used after it. Copy what you need
out to numpy arrays and strings first.

This module imports nothing from cgmath, so any module can use it without an
import cycle. The caller passes its own ``fbx`` module, which lets tests swap
a fake SDK in per module; :func:`load_sdk` is how each finds the real one.
"""

import contextlib
import os
import shutil
import tempfile
import warnings

__all__ = [
    "FbxReadError",
    "export_scene",
    "extrapolate",
    "frame_times",
    "import_scene",
    "load_sdk",
    "media_folder",
    "media_named",
    "new_manager",
    "open_fbx",
    "short_path",
    "typed",
]

# IOSettings paths, spelled out: Maya's fbx binding has no IMP_* constants.
# Extraction defaults to on, which writes a <name>.fbm folder beside the file.
EXTRACT_MEDIA  = "Import|AdvOptGrp|FileFormat|Fbx|ExtractEmbeddedData"
EXTRACT_FOLDER = "Import|IncludeGrp|EmbedTexture|ExtractFolder"

SDK_MISSING = "Autodesk FBX Python SDK is not installed"

# classes the Autodesk SDK's module holds, which another module that imports
# as ``fbx`` -- a folder of that name on the path, another package -- does not
SDK_NAMES = ("FbxManager", "FbxScene", "FbxImporter", "FbxExporter", "FbxNode")


class FbxReadError(RuntimeError):
    """the FBX SDK could not open or import a file"""


def load_sdk():
    """
    The Autodesk FBX SDK's ``fbx`` module, or None where it is not installed.
    A module that imports by that name but holds not all of the SDK's five
    classes (:data:`SDK_NAMES`: FbxManager, FbxScene, FbxImporter,
    FbxExporter, FbxNode) -- a folder named ``fbx`` on the path, another
    package, one holding some of them -- is not the SDK, and reads as a
    missing one.
    """
    try:
        import fbx
    except ImportError:
        return None
    return fbx if all(hasattr(fbx, name) for name in SDK_NAMES) else None


def short_path(path):
    """
    ``path`` spelled with the Windows short (8.3) name of each folder that has
    one, which is plain ASCII where the long name may not be. Elsewhere, for a
    path that does not exist, or on a volume that keeps no short names, it
    comes back as given.
    """
    if os.name != "nt":
        return path

    import ctypes
    from ctypes import wintypes

    # a kernel32 of our own, so setting argtypes touches no one else's
    get_short          = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
    get_short.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    get_short.restype  = wintypes.DWORD

    size = get_short(path, None, 0)
    if not size:
        return path
    buffer = ctypes.create_unicode_buffer(size)
    if not get_short(path, buffer, size) or not buffer.value:
        return path
    return buffer.value


def media_folder():
    """
    A new temporary folder for extracted media, by a plain ASCII path: Maya's
    fbx binding cannot hand any other string to the SDK. A temp folder whose
    path is not ASCII is reached through its Windows short (8.3) name; with no
    ASCII one it is None, and media are extracted beside the file.
    """
    folder = tempfile.mkdtemp(prefix="cgmath_fbm_")
    if folder.isascii():
        return _made(folder)

    short = short_path(folder)
    if short.isascii():
        return _made(short)

    os.rmdir(folder)
    warnings.warn(
        f"the FBX SDK cannot use the temp folder {os.path.dirname(folder)!r}, whose "
        "path is not plain ASCII and has no ASCII short (8.3) name, so embedded "
        "media are extracted beside the FBX file instead; point TEMP at an ASCII "
        "folder to avoid it",
        RuntimeWarning,
        stacklevel=3,
    )
    return None


# the folders media_folder() has handed out that are still there
_FOLDERS = set()


def _made(folder: str) -> str:
    """``folder``, noted as one :func:`media_folder` made; the ones gone
    since are let go"""
    _FOLDERS.difference_update([held for held in tuple(_FOLDERS) if not os.path.isdir(held)])
    _FOLDERS.add(folder)
    return folder


def media_named(path: str) -> str:
    """
    ``path`` with the temporary folder :func:`media_folder` made taken off its
    front, where it lies in one: the SDK names a file it extracted
    ``<folder>/<name>.fbm/<file>``, which comes out ``<name>.fbm/<file>``, as
    cgmath's own reader names it, which extracts nothing. Any other path comes
    back as it is.
    """
    if path:
        for folder in tuple(_FOLDERS):
            head = folder.rstrip("\\/") + os.sep
            if os.path.normcase(path[: len(head)]) == os.path.normcase(head):
                return path[len(head):]
    return path


def new_manager(sdk, media=None):
    """
    An ``FbxManager`` with its IO settings. ``media`` says where embedded
    media (textures packed inside the file) are extracted on import: into a
    folder, beside the file as the SDK's own ``<name>.fbm`` when True, or
    nowhere when None.
    """
    manager = sdk.FbxManager.Create()
    try:
        ios = sdk.FbxIOSettings.Create(manager, sdk.IOSROOT)
        ios.SetBoolProp(EXTRACT_MEDIA, media is not None)
        if isinstance(media, str):
            ios.SetStringProp(EXTRACT_FOLDER, media)
        manager.SetIOSettings(ios)
    except BaseException:
        manager.Destroy()
        raise
    return manager


def import_scene(manager, filename, sdk):
    """
    Reads ``filename`` into a new ``FbxScene`` owned by ``manager``. On
    failure nothing is left in the manager and :class:`FbxReadError` names
    the SDK's own error.
    """
    importer = sdk.FbxImporter.Create(manager, "")
    scene    = None
    try:
        if not importer.Initialize(filename, -1, manager.GetIOSettings()):
            raise FbxReadError(
                f"Failed to initialize FBX importer: {importer.GetStatus().GetErrorString()}"
            )

        scene = sdk.FbxScene.Create(manager, "")
        if not importer.Import(scene):
            raise FbxReadError(
                f"Failed to import FBX scene: {importer.GetStatus().GetErrorString()}"
            )
    except BaseException:
        if scene is not None:
            scene.Destroy()
        raise
    finally:
        importer.Destroy()

    return scene


def export_scene(manager, scene, filename, sdk, as_ascii=False, embed=False):
    """
    Writes ``scene`` to ``filename`` through the SDK's own FBX writer, as it
    stands: binary, or ASCII with ``as_ascii``. ``embed`` stores the media
    files the scene names inside the file. RuntimeError names the SDK's own
    error for a write that fails.
    """
    registry    = manager.GetIOPluginRegistry()
    file_format = registry.GetNativeWriterFormat()
    if as_ascii:
        for index in range(registry.GetWriterFormatCount()):
            if registry.WriterIsFBX(index) and "ascii" in str(registry.GetWriterFormatDescription(index)):
                file_format = index
                break

    settings = manager.GetIOSettings()
    settings.SetBoolProp(sdk.EXP_FBX_EMBEDDED, bool(embed))
    exporter = sdk.FbxExporter.Create(manager, "")
    try:
        if not exporter.Initialize(filename, file_format, settings):
            raise RuntimeError(f"Failed to initialize FBX exporter: {exporter.GetStatus().GetErrorString()}")
        if not exporter.Export(scene):
            raise RuntimeError(f"Failed to export FBX scene: {exporter.GetStatus().GetErrorString()}")
    finally:
        exporter.Destroy()


# how a curve goes on past its keys for each infinity of a clip that is not
# constant, by its name in the sdk's EExtrapolationType; relative repetition
# is 5, which the python binding leaves unnamed
EXTRAPOLATION = {"linear": "eKeepSlope", "cycle": "eRepetition", "cycle_relative": 5, "oscillate": "eMirrorRepetition"}

# the count at which an extrapolation goes on for good, and keep slope
# carries the end key's slope on: the one Maya writes
EXTRAPOLATION_ON = 2**32 - 1


def frame_times(frames, mode, sdk) -> list:
    """an ``FbxTime`` per frame number of ``frames`` in time mode ``mode``: a
    whole frame as ``SetFrame`` puts it, a frame between two at its own tick"""
    one = sdk.FbxTime()
    one.SetFrame(1, mode)
    ticks = one.Get()
    times = []
    for frame in frames:
        frame = float(frame)
        when  = sdk.FbxTime()
        if frame.is_integer():
            when.SetFrame(int(frame), mode)
        else:
            when.Set(int(round(frame * ticks)))
        times.append(when)
    return times


def extrapolate(curve, pre: str, post: str, sdk, held: bool = False, flat: bool = False) -> None:
    """
    ``curve`` made to go on before its first key as a clip's infinity
    ``pre`` says and after its last as ``post`` says: ``"linear"`` keep
    slope, ``"cycle"`` a repetition, ``"cycle_relative"`` a relative
    repetition, ``"oscillate"`` a mirrored one, each for good
    (:data:`EXTRAPOLATION_ON`). ``"constant"`` leaves that side as the curve
    has it, which for a curve just made is the end key held. ``held``: the
    curve's keys step, so a linear infinity has no slope to carry on and is
    left out. ``flat``: the curve is of a channel that cannot climb, a
    visibility, a bool or an enum, and a relative cycle is written a plain
    one, as a clip reads it.

    ValueError for ``"cycle_relative"`` on a binding that cannot make the
    sdk's relative repetition.
    """
    kinds = getattr(sdk.FbxAnimCurveBase, "EExtrapolationType", None) or sdk.FbxAnimCurve.EExtrapolationType
    sides = (
        (pre, curve.SetPreExtrapolation, curve.SetPreExtrapolationCount),
        (post, curve.SetPostExtrapolation, curve.SetPostExtrapolationCount),
    )
    for infinity, set_kind, set_count in sides:
        if flat and infinity == "cycle_relative":
            infinity = "cycle"
        name = EXTRAPOLATION.get(infinity)
        if name is None or (held and infinity == "linear"):
            continue
        if isinstance(name, str):
            kind = getattr(kinds, name)
        else:
            try:
                kind = kinds(name)
            except (TypeError, ValueError):
                raise ValueError(
                    f"this fbx sdk's python binding makes no relative repetition: a clip whose infinity is "
                    f"{infinity!r} is not written with it"
                ) from None
        set_kind(kind)
        set_count(EXTRAPOLATION_ON)


def typed(obj, kind, sdk):
    """
    ``obj`` as a ``kind`` wrapper. The binding can hand back a live wrapper
    of another type for an object that sits where a destroyed one did; going
    through ``FbxObject`` re-types it.
    """
    if obj is None or not isinstance(kind, type) or isinstance(obj, kind):
        return obj
    return sdk.cast(sdk.cast(obj, sdk.FbxObject), kind)


@contextlib.contextmanager
def open_fbx(filename, sdk, media=False):
    """
    Yields the ``FbxScene`` read from ``filename``; the manager, and with it
    everything read, is destroyed when the block ends.

    ``media`` extracts embedded media into a temporary folder that goes with
    the scene. Without it they are not extracted at all, so a read never
    writes next to the file.
    """
    if not sdk:
        raise ImportError(SDK_MISSING)

    filename = os.path.expanduser(filename)
    if not os.path.exists(filename):
        raise FileNotFoundError(f"FBX file not found: {filename}")

    folder = media_folder() if media else None
    try:
        manager = new_manager(sdk, (folder or True) if media else None)
        try:
            yield import_scene(manager, filename, sdk)
        finally:
            manager.Destroy()
    finally:
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
            _FOLDERS.discard(folder)
