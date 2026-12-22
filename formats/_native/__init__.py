"""A binary fbx file read and written by cgmath alone, version 7.1 to 7.7.

:mod:`~cgmath.formats._native.records` is the container, a file as its
records; :mod:`~cgmath.formats._native.document` is what the records hold,
objects, their properties and their connections. The readers and writers of
each kind sit on those two and hand back, or take, what the readers and
writers on the Autodesk FBX SDK do: nothing here imports the SDK.

:func:`fbx_backend` says which of the two ``load_fbx`` and ``save_fbx`` go
through.
"""

import contextlib
import gc
import os

__all__ = ["BACKENDS", "ENVIRONMENT", "collector_paused", "fbx_backend"]

# what reads and writes a binary fbx file: cgmath's own code, or the Autodesk FBX SDK
BACKENDS = ("native", "sdk")

# the environment variable that names the backend a process starts with
ENVIRONMENT = "CGMATH_FBX_BACKEND"

# the backend of a process whose environment names none
DEFAULT  = "native"

_backend = None


@contextlib.contextmanager
def collector_paused():
    """Python's garbage collector held off for the block, and set going
    again after it where it was going before. A read and a write make
    records by the ten thousand, none of them garbage, and each pass the
    collector makes in the middle walks every object of the process for
    nothing (measured: 70 to 90 ms of a 210 ms save)"""
    going = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if going:
            gc.enable()


def fbx_backend(name=None) -> str:
    """The backend ``load_fbx`` and ``save_fbx`` read and write a binary fbx
    file by, for the whole process: ``"native"``, cgmath's own reader and
    writer (binary files of version 7.1 to 7.7), or ``"sdk"``, the Autodesk
    FBX SDK. Given a ``name``, that backend is set, and the one it replaces
    handed back; with none, the one in use.

    A process starts on ``"native"``, or on the backend its environment
    names (``CGMATH_FBX_BACKEND``). An ASCII file, and a binary one of a
    version the native reader does not read, go through the SDK whatever
    the backend, and so does ``FbxFile``.

    ValueError for a name that is no backend.
    """
    global _backend
    if _backend is None:
        held = os.environ.get(ENVIRONMENT, "").strip().lower()
        if held and held not in BACKENDS:
            raise ValueError(f"{ENVIRONMENT} is {held!r}: the fbx backends are {' and '.join(BACKENDS)}")
        _backend = held or DEFAULT
    if name is None:
        return _backend
    if name not in BACKENDS:
        raise ValueError(f"the fbx backends are {' and '.join(BACKENDS)}, not {name!r}")
    before, _backend = _backend, name
    return before
