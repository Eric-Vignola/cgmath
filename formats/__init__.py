"""Readers and writers for external asset formats.

``load_fbx`` and ``save_fbx`` read and write a whole fbx file; ``FbxFile``
holds one open, read a kind at a time and saved back with its records'
changes. ``fbx_backend`` says what reads and writes a binary fbx file:
cgmath's own code, or the Autodesk FBX SDK."""

from cgmath.formats._load import FbxContents, load_fbx
from cgmath.formats._write import save_fbx
from cgmath.formats._fbx_file import FbxFile
from cgmath.formats._native import fbx_backend

__all__ = ["FbxContents", "FbxFile", "fbx_backend", "load_fbx", "save_fbx"]
