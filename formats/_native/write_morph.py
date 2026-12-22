"""
A mesh's blend shape targets written as a file's records, by cgmath alone:
the twin of ``cgmath.formats._write._write_morphs``, which builds the same
through the SDK.

A mesh's targets are one ``Deformer`` of subclass ``BlendShape`` tied to the
mesh's ``Geometry``, named after the targets' deformer; one ``Deformer`` of
subclass ``BlendShapeChannel`` (its name ending ``SubDeformer``) tied to it
a channel, the targets of one name, named "deformer.name"; one ``Geometry``
of subclass ``Shape`` tied to its channel a target, in-betweens first by
the weight they are reached at, one at 0.5 named "name_50". Each object is
made, and each tie, in the twin's order: the blend shape before its first
channel, a channel, its shapes each tied to it as it is made, the channel
tied to the blend shape once its shapes are, the blend shape tied to the
mesh last. Nothing is added to the mesh's own records or to its node.

What the SDK's exporter writes for the calls the twin makes (measured, SDK
2020.3.10, on targets built through the binding and read back as records):

- a blend shape's record holds ``Version`` 100 and nothing else;
- a channel's holds ``Version`` 100, a ``Properties70`` holding the row
  ``DeformPercent`` (``Number``, flagged ``A``) where its weight is not 0,
  then ``DeformPercent`` again as a double record, always, and
  ``FullWeights``, the weight times 100 each of its shapes is reached at,
  doubles, in the shapes' order. A weight of -0.0 is 0.0 (the property is
  left as it was, at 0.0: no row, and a record of 0.0); NaN, an infinity, a
  denormal and a weight out of 0 to 1 go out as they are;
- a shape's holds ``Version`` 100, ``Indexes`` (int32), the points whose
  offset from the mesh's point, the shape's point less the mesh's in
  doubles, is more than 1e-6 in size in x, y or z, or NaN, in the mesh's
  order of them, and ``Vertices``, those offsets, three doubles a point; a
  shape moving no point that far lists the point 0, at an offset of zero
  (whatever it moves it by), a shape of a mesh of no point too. Where the
  mesh holds normals, of any kind, ``Normals`` follows, three zeros a point
  listed: the twin sets none on a shape;
- before it subtracts, the SDK multiplies both points through an identity
  matrix (:func:`_through`): a finite offset is the difference to the bit,
  but a NaN or an infinity in one coordinate of either point turns the
  other two NaN (``0 * inf``), with the payload x86 keeps (the first NaN
  of y, x, z; the shape's before the mesh's), measured bit for bit on
  NaNs of several payloads, infinities of both signs, denormals and -0.0;
- a name is cut at its first NUL, as a C string ends, "::" and all else
  kept: a blend shape's, a channel's after "deformer.name" is put together,
  a shape's after "_50" is put on (so "a\\x00b" at 0.5 is "a").
"""

import numpy as np

from cgmath.formats._native.records import Node

__all__ = ["write_morphs"]

# the offset, in x, y or z, from which the SDK's exporter lists a point (measured: 1e-6 is not listed)
TOLERANCE = 1e-6

# the Version record of each of the three records
VERSION = 100

# the bit that makes a NaN quiet, and the NaN of an invalid operation (inf - inf, 0 * inf)
_QUIET       = np.uint64(0x0008000000000000)
_DEFAULT_NAN = np.array([0xFFF8000000000000], dtype=np.uint64).view(np.float64)[0]


def _quiet(values: np.ndarray) -> np.ndarray:
    """``values`` with each NaN made quiet, as an operation on it makes it"""
    bits = values.view(np.uint64)
    return np.where(np.isnan(values), bits | _QUIET, bits).view(np.float64)


def _through(points: np.ndarray) -> np.ndarray:
    """(N, 3) float64: ``points`` multiplied through an identity matrix as
    the SDK's exporter multiplies a point, x' = ((y * 0 + x * 1) + z * 0)
    + 1 * 0 and so on: a finite point as it is (the SDK's -0.0 turns 0.0,
    which no offset tells apart), a NaN or an infinity in one coordinate
    reaching the other two (``0 * inf`` is the default NaN), the NaN kept
    the first of y, x and z (measured)"""
    nan = np.isnan(points)
    inf = np.isinf(points)
    out = points.copy()
    if not (nan.any() or inf.any()):
        return out
    quiet = _quiet(points)
    for j in range(3):
        held = out[:, j]
        # the coordinate of the lowest rank first, so the highest is left
        for k in (2, 0, 1):
            if k == j:
                held = np.where(nan[:, k], quiet[:, k], held)
            else:
                held = np.where(nan[:, k], quiet[:, k], np.where(inf[:, k], _DEFAULT_NAN, held))
        out[:, j] = held
    return out


def _offsets(moved: np.ndarray, points: np.ndarray, through: np.ndarray) -> np.ndarray:
    """(N, 3) float64: each point's offset as the SDK's exporter computes
    it, the shape's point less the mesh's, each first multiplied through
    an identity matrix (:func:`_through`; ``through`` the mesh's points
    so): finite, the difference to the bit; else the shape's NaN, the
    mesh's, or the default NaN of ``inf - inf`` (measured)"""
    with np.errstate(invalid="ignore", over="ignore"):
        if np.isfinite(moved).all() and np.isfinite(points).all():
            return moved - points
        moved = _through(moved)
        raw   = moved - through
    raw = np.where(np.isnan(moved), moved, np.where(np.isnan(through), through, raw))
    return np.where(np.isnan(raw) & ~np.isnan(moved) & ~np.isnan(through), _DEFAULT_NAN, raw)


def _shape_records(target, moved: np.ndarray, points: np.ndarray, through: np.ndarray, normals: bool) -> None:
    """the records of ``target``, a ``Shape`` over ``moved``, its points,
    against ``points``, the mesh's, ``through`` them multiplied through
    the identity (see the module's notes)"""
    offsets = _offsets(moved, points, through)
    listed  = np.flatnonzero(~np.all(np.abs(offsets) <= TOLERANCE, axis=1))
    if listed.size:
        offsets = offsets[listed]
    else:
        listed  = np.zeros(1, dtype=np.int64)
        offsets = np.zeros((1, 3))
    target.head.append(Node("Version", VERSION))
    target.head.append(Node("Indexes", listed.astype(np.int32)))
    target.head.append(Node("Vertices", np.ascontiguousarray(offsets, dtype=np.float64).ravel()))
    if normals:
        target.head.append(Node("Normals", np.zeros(offsets.size)))


def write_morphs(scene, mesh, morphs, shape) -> None:
    """``morphs``, the targets of ``mesh``, on ``shape``, the geometry
    :func:`~cgmath.formats._native.write_mesh.write_mesh` made of it: one
    blend shape named after the targets' deformer, one channel the targets
    of a name, its weight the targets' times 100, one shape a target over
    every point of the mesh moved by its offsets, by the weight it is
    reached at, each reached at that weight times 100; no normals. The twin
    of ``_write._write_morphs``, which says what is written and why"""
    from cgmath.formats._load import WEIGHT_UNIT
    from cgmath.formats._write import _morph_channels

    points  = np.asarray(mesh.points, dtype=np.float64).reshape(-1, 3)
    through = _through(points)
    # the mesh's normal element: _corner_normals gives normals for these
    normals  = mesh.normals is not None or mesh.hard_edges is not None
    deformer = None
    for (_, dname, name), held in _morph_channels(morphs).items():
        if deformer is None:
            deformer = scene.make("FbxBlendShape", dname, sub="BlendShape")
            deformer.head.append(Node("Version", VERSION))
        channel = scene.make("FbxBlendShapeChannel", f"{dname}.{name}", sub="BlendShapeChannel")
        percent = float(held[0].weight) * WEIGHT_UNIT
        # -0.0 leaves the property at its 0.0
        percent = 0.0 if percent == 0.0 else percent
        full    = []
        for morph in sorted(held, key=lambda x: float(x.at)):
            at     = float(morph.at)
            target = scene.make("FbxShape", name if at == 1.0 else f"{name}_{round(at * WEIGHT_UNIT):g}", sub="Shape")
            moved  = points.copy()
            moved[np.asarray(morph.indices, dtype=np.int64)] += np.asarray(morph.offsets, dtype=np.float64)
            _shape_records(target, moved, points, through, normals)
            scene.connect(target, channel)
            full.append(at * WEIGHT_UNIT)
        channel.head.append(Node("Version", VERSION))
        if percent != 0.0:
            channel.add("DeformPercent", "Number", percent, animatable=True)
        channel.tail.append(Node("DeformPercent", percent))
        channel.tail.append(Node("FullWeights", np.array(full, dtype=np.float64)))
        scene.connect(channel, deformer)
    scene.connect(deformer, shape)
