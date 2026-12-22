"""
A mesh's blend shape targets read off a binary fbx file's records: the twin
of ``cgmath.formats._load._read_morphs`` and ``_morph_keys``, which read the
same through the SDK.

A blend shape is a ``Deformer`` of subclass ``BlendShape`` connected to the
mesh's ``Geometry``; its channels are the ``Deformer`` records of subclass
``BlendShapeChannel`` connected to it, each holding its weight,
``DeformPercent``, and ``FullWeights``, the weight each of its targets is
reached at, a target a place; a channel's targets are the ``Geometry``
records of subclass ``Shape`` connected to it. A target holds ``Indexes``,
the points it moves, ``Vertices``, how far it moves each, three doubles a
point, and ``Normals`` (not read). A file of version 7.1 holds no blend shape
object: each target is a ``Shape`` record under the mesh's ``Geometry``
record, named by its value, which the SDK reads as a channel of one target
(:class:`LegacyChannel`), on a blend shape of no name.

What the SDK makes of these records, measured (SDK 2020.3) on files changed
record by record, where the twin's code does not say it:

- a mesh's blend shapes, a blend shape's channels and a channel's targets
  come in the order of the file's connections, not of its objects, each
  once however often it is connected; a blend shape connected to the mesh's
  node and not its ``Geometry``, a target tied to a property of its channel,
  a ``Mesh`` connected to a channel are none; no blend shape object is read
  from a file whose ``Definitions`` declare no ``Deformer`` (a ``Shape``
  record under a mesh is read whatever the file declares, at any version);
- a channel's weight is its ``DeformPercent`` property, from its
  ``Properties70``, else the file's template of the class, else 0: the
  ``DeformPercent`` record the SDK writes beside it is not read. But a
  property of the mesh's ``Geometry`` named after one of the channel's
  targets (the way a 7.1 file keeps a target's weight, and an SDK writes it
  again at any version), case and all, of a double data type (``Number``,
  ``double``, ``Real``), takes over: its value is the weight, the last such
  target's where several are, and its curve is the weight's curve. Such a
  property is taken once, by the first channel naming it, a ``Shape``
  record's before any; one of another data type is not taken. A value is
  read as a double: a double or a float as it is, but -inf, -0.0 and a
  denormal as 0; an int, or any other type, as 0;
- a target's points are those of its base mesh, the first ``Geometry`` of
  the first blend shape of its first channel (connections in the file's
  order, which may be another mesh than the one read), each point it lists
  moved by its vertex in turn: a point listed twice is moved twice, and an
  offset is ``(base + vertex) - base`` in doubles, not the vertex as it is
  stored. A target whose first channel is on no blend shape holds no point;
- a target holding more whole points in ``Vertices`` than it holds
  ``Indexes`` moves no point, and is no target at all where it holds no
  ``Normals`` record; one listing a point outside its base mesh moves none;
  else its first ``len(Vertices) // 3`` indices move. ``Indexes`` are read
  from an int32 array only, ``Vertices`` from a float64 array only;
- a ``Shape`` record under a mesh is read before the mesh's blend shapes,
  as a channel of one target, reached at 1, of a weight only its mesh's
  property gives (no template). It moves as many points as it holds both
  indices and vertices, each by its vertex in turn, an index outside the
  mesh moving the point 0; its name loses whatever runs up to its first
  ``::``;
- the binding hands one full weight a target, read off the channel's
  ``FullWeights`` doubles by the target's place: past the array's end it
  reads whatever memory follows, and with no array (or one of another type)
  it crashes. A target past the array is reached at 1.0 here, the twin's
  own answer for a weight the channel does not hold;
- other names come as the file holds them, ``::`` and all.
"""

import warnings
import weakref

import numpy as np

from cgmath.formats._native.records import Array

__all__ = ["LegacyChannel", "morph_keys", "read_morphs"]

_INT32  = np.dtype("<i4")
_DOUBLE = np.dtype("<f8")

# the smallest normal double: a weight under it in size reads 0
_LEAST = 2.2250738585072014e-308

# whether each document declares Deformer objects, read once
_DECLARED = weakref.WeakKeyDictionary()

# each document's channels by key -> [(object, property name)] that may hold
# the curve of the channel's weight, filled by read_morphs for morph_keys
_HOLDERS = weakref.WeakKeyDictionary()


class LegacyChannel:
    """
    The channel the SDK makes of a ``Shape`` record under a mesh's
    ``Geometry``: ``id`` a key of its own (the mesh's id and the record's
    place), ``name`` the record's name less what runs up to its first
    ``::``, ``record`` the record, ``geometry`` the mesh's object.
    """

    __slots__ = ("id", "name", "record", "geometry")

    def __init__(self, geometry, record, place: int):
        name = record.values[0] if record.values and type(record.values[0]) is str else ""
        if "::" in name:
            name = name.partition("::")[2]
        self.id       = ("Shape", geometry.id, place)
        self.name     = name
        self.record   = record
        self.geometry = geometry

    def __repr__(self):
        return f"<LegacyChannel {self.name!r} of {self.geometry.name!r}>"


def _array(record, name: str, dtype):
    """the array ``record``'s child ``name`` holds, where it is of ``dtype``;
    None for no such child, or one holding anything else"""
    held = record.first(name)
    if held is None or not held.values:
        return None
    value = held.values[0]
    if type(value) is not Array or value.dtype != dtype:
        return None
    return value.get()


def _unique(objects: list) -> list:
    """``objects`` each once, where it comes first"""
    seen = set()
    return [obj for obj in objects if not (obj.id in seen or seen.add(obj.id))]


def _declares(doc) -> bool:
    """whether the file's ``Definitions`` declare ``Deformer`` objects"""
    found = _DECLARED.get(doc)
    if found is None:
        held = doc.file.first("Definitions")
        found = held is not None and any(
            record.name == "ObjectType" and record.values and record.values[0] == "Deformer" for record in held.kids
        )
        _DECLARED[doc] = found
    return found


def _double(row) -> float:
    """the value of a property's row as the SDK reads a double: a double or
    a float as it is, but -inf, -0.0 and a denormal as 0; anything else, or
    no value, as 0"""
    value = row[4] if len(row) > 4 else None
    if type(value) is not float:
        return 0.0
    if value == -np.inf or -_LEAST < value < _LEAST:
        return 0.0
    return value


def _percent(channel) -> float:
    """a channel's own ``DeformPercent`` as the SDK reads it: its row, else
    its template's, else 0; a row of no data type is none"""
    from cgmath.formats._native.datatypes import data_type

    row = channel.rows.get("DeformPercent")
    if row is None or len(row) < 4 or data_type(str(row[1]), str(row[2])) is None:
        cls = channel.sdk_class
        row = channel.doc.template(channel.kind, cls).get("DeformPercent") if cls else None
    return 0.0 if row is None else _double(row)


def _named(geometry, names: list, taken: set):
    """``(row, name)`` of the last property of the mesh ``geometry`` named
    after one of ``names`` that is of a double data type and that no channel
    took before, each such taken now; None for none"""
    from cgmath.formats._native.datatypes import value_type

    found = None
    rows  = geometry.rows
    for name in names:
        row = rows.get(name)
        if row is None or name in taken or len(row) < 4 or value_type(str(row[1]), str(row[2])) != "eFbxDouble":
            continue
        taken.add(name)
        found = (row, name)
    return found


def _kept(target) -> tuple:
    """``(kept, indices, vertices)`` of a ``Shape`` object: whether the SDK
    keeps it on its channel, its indices, every one, and the vertices (n, 3)
    it moves its first n indexed points by; None for none. A target holding
    more whole points than indices moves none, and is dropped where it holds
    no ``Normals``"""
    record   = target.record
    indices  = _array(record, "Indexes", _INT32)
    vertices = _array(record, "Vertices", _DOUBLE)
    count    = 0 if vertices is None else len(vertices) // 3
    listed   = 0 if indices is None else len(indices)
    if count > listed:
        return record.first("Normals") is not None, None, None
    if not count:
        return True, None, None
    return True, indices, vertices[:count * 3].reshape(count, 3)


def _base(doc, target):
    """the ``Geometry`` object the SDK builds a target's points on: the first
    geometry of the first blend shape of its first channel; None for none"""
    for channel, name in doc.targets(target, kind="Deformer", sub="BlendShapeChannel"):
        if name is not None:
            continue
        for deformer, held in doc.targets(channel, kind="Deformer", sub="BlendShape"):
            if held is not None:
                continue
            for geometry, tied in doc.targets(deformer, kind="Geometry"):
                if tied is None and geometry.sub != "Shape":
                    return geometry
            return None
        return None
    return None


def _moved(indices, vertices, base: np.ndarray) -> np.ndarray:
    """(N, 3) float64, a new array: the base mesh's points, the first
    ``len(vertices)`` points a target lists each moved by its vertex in
    turn; none moved where any of its indices falls outside the base mesh"""
    out = np.array(base, dtype=np.float64)
    if indices is None:
        return out
    if int(indices.min()) < 0 or int(indices.max()) >= len(out):
        return out
    indices = indices[:len(vertices)]
    if len(np.unique(indices)) == len(indices):
        out[indices] += vertices
    else:
        # a point listed twice is moved twice, in the file's order
        np.add.at(out, indices, vertices)
    return out


def _legacy_moved(record, base: np.ndarray) -> np.ndarray:
    """(N, 3) float64, a new array: the mesh's points, moved as the SDK
    moves them by a ``Shape`` record under the mesh: as many as it holds
    both indices and vertices, each by its vertex in turn, an index outside
    the mesh moving the point 0"""
    out      = np.array(base, dtype=np.float64)
    indices  = _array(record, "Indexes", _INT32)
    vertices = _array(record, "Vertices", _DOUBLE)
    count    = min(0 if indices is None else len(indices), 0 if vertices is None else len(vertices) // 3)
    if not count or not len(out):
        return out
    at = indices[:count].astype(np.int64)
    np.add.at(out, np.where((at < 0) | (at >= len(out)), 0, at), vertices[:count * 3].reshape(count, 3))
    return out


def _entry(found, name, label, dname, channel, weight, at, diff) -> None:
    """a target's dict, as the twin lays one out, added to ``found``"""
    moved = np.flatnonzero(np.any(diff != 0.0, axis=1))
    found.append({
        "name":     name,
        "label":    f"blend shape target {name!r} of {label}",
        "deformer": dname,
        "channel":  channel,
        "weight":   weight,
        "at":       at,
        "offsets":  diff[moved],
        "indices":  moved.astype(np.int32),
    })


def read_morphs(reading, shape, points, label: str) -> list:
    """the blend shape targets on the mesh (``label``, its ``Geometry``
    object ``shape``, ``points`` its (N, 3) points), deformer by deformer,
    channel by channel, target by target in the file's order: each its name,
    label, deformer's name, channel (its object, or a
    :class:`LegacyChannel`, for :func:`morph_keys`), weight, the weight it
    is reached at, and its offsets from ``points`` at the points it moves.
    ValueError for a target of another point count, or one reached at a
    weight that is not above 0. The twin of ``_load._read_morphs``"""
    from cgmath.formats._load import FORK, WEIGHT_UNIT

    doc     = reading.doc
    found   = []
    holders = _HOLDERS.get(doc)
    if holders is None:
        holders = _HOLDERS[doc] = {}
    taken   = set()
    records = shape.record.all("Shape")
    if records:
        # the blend shape the SDK makes of the Shape records under the mesh
        for c, record in enumerate(records):
            channel = LegacyChannel(shape, record, c)
            name    = channel.name or f"target{c + 1}"
            named   = _named(shape, [channel.name], taken)
            weight  = 0.0 if named is None else _double(named[0])
            diff    = _legacy_moved(record, points) - points
            # where morph_keys looks for the weight's curve
            holders[channel.id] = [] if named is None else [(shape, named[1])]
            _entry(found, name, label, None, channel, weight / WEIGHT_UNIT, 1.0, diff)
    if not _declares(doc):
        return found
    bases = {shape.id: points}
    for deformer in _unique(doc.sources(shape, kind="Deformer", sub="BlendShape")):
        dname = deformer.name or None
        for c, channel in enumerate(_unique(doc.sources(deformer, kind="Deformer", sub="BlendShapeChannel"))):
            cname = channel.name
            if dname and cname.startswith(dname + "."):
                cname = cname[len(dname) + 1:]
            targets = _unique(doc.sources(channel, kind="Geometry", sub="Shape"))
            held    = [(target, *_kept(target)) for target in targets]
            held    = [(target, indices, vertices) for target, kept, indices, vertices in held if kept]
            full    = _array(channel.record, "FullWeights", _DOUBLE)
            weights = [] if full is None else full[:len(held)].tolist()
            named   = _named(shape, [target.name for target, _, _ in held], taken)
            weight  = (_percent(channel) if named is None else _double(named[0])) / WEIGHT_UNIT
            # where morph_keys looks for the weight's curve
            holders[channel.id] = [(channel, "DeformPercent")] + ([] if named is None else [(shape, named[1])])
            for s, (target, indices, vertices) in enumerate(held):
                name = cname or target.name or f"target{c + 1}"
                base = _base(doc, target)
                if base is None:
                    base_points = np.zeros((0, 3))
                else:
                    base_points = bases.get(base.id)
                    if base_points is None:
                        from cgmath.formats._native.read_mesh import Mesh

                        base_points = bases[base.id] = Mesh(base).points()
                count = len(base_points)
                if count != len(points):
                    raise ValueError(
                        f"load_fbx: {label} blend shape target {name!r} holds {count} points, the mesh {len(points)}; "
                        f"{FORK} reads a target over every point of its mesh"
                    )
                at = weights[s] / WEIGHT_UNIT if s < len(weights) else 1.0
                if not at > 0.0:
                    raise ValueError(
                        f"load_fbx: {label} blend shape target {name!r} is reached at weight {at}, which no target is; "
                        f"{FORK} reads a target reached above 0"
                    )
                _entry(found, name, label, dname, channel, weight, at, _moved(indices, vertices, base_points) - points)
    return found


def morph_keys(held: dict, reading) -> None:
    """a blend shape channel's weight the active take keys: every target of
    the channel takes the curve's value at the take's first frame, and one
    warning names them; cgmath reads a weight static. The curve is the one
    on the channel's ``DeformPercent``, else on the mesh's property that
    gave the channel its weight. ``held`` is what
    :func:`cgmath.formats._native.read.read` builds, ``reading`` its read.
    The twin of ``_load._morph_keys``"""
    from cgmath.formats._load import FORK, WEIGHT_UNIT

    takes = held["takes"]
    if not takes:
        return
    take  = takes[held["active"]]
    layer = take["layer"]
    if layer is None:
        return
    tick    = int(take["ticks"][0])
    holders = _HOLDERS.get(reading.doc, {})
    keyed   = []
    values  = {}
    for mesh in held["meshes"]:
        for morph in mesh["morphs"]:
            channel = morph["channel"]
            value   = values.get(channel.id, False)
            if value is False:
                value = None
                for obj, name in holders.get(channel.id, ()):
                    row = layer.row(obj, name) if layer.keyed(obj, name) else None
                    if row is not None:
                        value = layer.value(row, tick)
                        break
                values[channel.id] = value
            if value is None:
                continue
            morph["weight"] = float(value) / WEIGHT_UNIT
            if morph["at"] == 1.0:
                keyed.append(morph["label"])
    if keyed:
        warnings.warn(
            f"load_fbx: {', '.join(keyed)}: the weight is keyed in take {take['name']!r}; {FORK} reads a blend shape "
            f"weight static, at the take's first frame",
            stacklevel=2,
        )
