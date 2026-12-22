"""
A mesh read off a binary fbx file's records: the twin of
``cgmath.formats._load._read_mesh``, ``_read_colors`` and ``_read_uvs``,
which read the same through the SDK, and of the helpers of
``cgmath.geometry.mesh`` they call.

A mesh is a ``Geometry`` of subclass ``Mesh``: ``Vertices`` its points,
three doubles each, ``PolygonVertexIndex`` its faces' corners, a face's last
corner stored as ``-index - 1``, and its layer elements, ``LayerElementNormal``,
``LayerElementUV``, ``LayerElementColor``, ``LayerElementHole`` ..., each a
``MappingInformationType``, a ``ReferenceInformationType``, its values and,
indexed, an index array. A ``Layer`` record lists the elements of one
layer by type and place.

What the SDK makes of these records, measured (SDK 2020.3) on files changed
record by record, and followed here:

- a layer element's ``TypedIndex`` is its place among the records of its
  type, in the file's order, not the number the record holds; the layers are
  numbered by the ``Layer`` records, a mesh holding layer 0 to start with and
  each record naming a layer past the last adding one, no more (a record
  naming one further is passed over); an element named twice in a layer
  replaces the first. The SDK's ``GetElementUV(k)`` and the like give the
  element of the k-th layer holding one;
- the mappings it knows are spelt ``ByVertice``, ``ByPolygonVertex``,
  ``ByPolygon``, ``ByEdge`` and ``AllSame``, case and all; any other is
  ``eNone``, whose values are not read. The references are ``Direct``,
  ``Index`` and ``IndexToDirect``, any other is ``Direct``; the index array is
  read for ``IndexToDirect``, and for ``Index`` too on normals;
- an array of another type than the one it reads (doubles for values, int32
  for indices, bools for holes) is read as empty, and values are read whole,
  ``len // size`` of them: an odd double left over is dropped. Every double
  comes as it is stored, inf, nan and subnormals included, but for a
  colour's, which the SDK holds within 0 and 1: under 0 is 0, over 1 is 1,
  nan and -0.0 left as they are;
- an element whose sizes disagree with its mesh is emptied, values and
  indices: a direct one holding other than one value a point, a corner, a
  face, an ``Edges`` entry or one in all as it is mapped, an indexed one
  whose index array is there and holds other than that many indices, or an
  index outside its values (-1 passes on an element mapped a corner or a
  face). An indexed element with no index array is left as it is;
- a polygon closes at a negative index, a last one left open closes at the
  end; faces of one or two corners are kept;
- a UV or colour set's name loses whatever runs up to its first ``::``;
- the SDK's index arrays read 0 past their end;
- a polygon is a hole by the ``Hole`` bools of the first layer holding a
  ``LayerElementHole``, mapped ``ByPolygon``;
- a mesh holding no point, or a corner naming a point it does not hold, is
  not read at all: its node holds no attribute (:func:`kept`).

The geometric transform the SDK builds from a node's ``GeometricTranslation``,
``GeometricRotation`` (xyz, degrees) and ``GeometricScaling`` is
:func:`offset_matrix`.
"""

import math
import warnings

import numpy as np

from cgmath.formats._native import records

__all__ = [
    "Element",
    "Mesh",
    "face_varying",
    "kept",
    "offset_matrix",
    "read_colors",
    "read_mesh",
    "read_uvs",
    "refuse_offset",
]

# a layer element's MappingInformationType -> the SDK's mapping, as its enum names it
_MAPPINGS = {
    "ByVertice":       "eByControlPoint",
    "ByPolygonVertex": "eByPolygonVertex",
    "ByPolygon":       "eByPolygon",
    "ByEdge":          "eByEdge",
    "AllSame":         "eAllSame",
}

# a layer element's ReferenceInformationType -> the SDK's reference; any other is eDirect
_REFERENCES = {"Direct": "eDirect", "Index": "eIndex", "IndexToDirect": "eIndexToDirect"}

# a layer element's record -> its values' record, their size, their type, its
# index array's record, and the references its index array is read for
_KINDS = {
    "LayerElementNormal": ("Normals", 3, np.float64, "NormalsIndex", ("eIndex", "eIndexToDirect")),
    "LayerElementUV":     ("UV", 2, np.float64, "UVIndex", ("eIndexToDirect",)),
    "LayerElementColor":  ("Colors", 4, np.float64, "ColorIndex", ("eIndexToDirect",)),
    "LayerElementHole":   ("Hole", 1, np.bool_, None, ()),
}

# the kinds whose name the SDK strips of a prefix ending in "::"
_NAMED = ("LayerElementUV", "LayerElementColor")

_EMPTY_INDEX = np.zeros(0, dtype=np.int32)


def _held(record, name: str, dtype):
    """``(there, values)``: whether ``record`` holds a child ``name``, and the
    array it holds as ``dtype``, read only; None for none, or an array of
    another type, which the SDK reads as empty"""
    kid = record.first(name)
    if kid is None:
        return False, None
    values = record.array(name)
    if values is None or values.dtype != dtype:
        return True, None
    return True, values


def _count(record, name: str, dtype) -> int:
    """the count of the array of ``dtype`` that ``record``'s child ``name``
    holds, left packed; 0 for none, or an array of another type"""
    kid  = record.first(name)
    held = kid.values[0] if kid is not None and kid.values else None
    return held.count if type(held) is records.Array and held.dtype == dtype else 0


class Element:
    """a layer element as the SDK holds it once read: ``kind`` its record's
    name, ``name``, ``mapping`` and ``reference`` as the SDK's enums name
    them ("eByPolygonVertex", "eIndexToDirect" ...), ``direct`` its values,
    (count, size), and ``index`` its index array, int32, both read only and
    both empty where the SDK empties an element its mesh disagrees with"""

    __slots__ = ("kind", "name", "mapping", "reference", "direct", "index")

    def __init__(self, record, mesh):
        values_name, size, dtype, index_name, indexed = _KINDS[record.name]
        name = record.value("Name", "")
        name = name if type(name) is str else ""
        if record.name in _NAMED and "::" in name:
            name = name.partition("::")[2]
        self.kind      = record.name
        self.name      = name
        self.mapping   = _MAPPINGS.get(record.value("MappingInformationType", ""), "eNone")
        self.reference = _REFERENCES.get(record.value("ReferenceInformationType", ""), "eDirect")
        direct         = np.zeros(0, dtype=dtype)
        index          = _EMPTY_INDEX
        there          = False
        if self.mapping != "eNone":
            _, values = _held(record, values_name, dtype)
            if values is not None:
                direct = values[:len(values) // size * size]
            if self.reference in indexed:
                there, values = _held(record, index_name, np.int32)
                if values is not None:
                    index = values
        direct = direct.reshape(-1, size) if size > 1 else direct
        if self.mapping != "eNone" and not self._agrees(mesh, len(direct), index, there, self.reference in indexed):
            direct = direct[:0]
            index  = _EMPTY_INDEX
        self.direct = direct
        self.index  = index

    def _agrees(self, mesh, count: int, index, there: bool, indexed: bool) -> bool:
        """whether the SDK keeps the element: its values, or its indices
        where ``indexed`` and its index array is ``there``, one a point, a
        corner, a face, an edge or one in all, as it is mapped, and its
        indices within its values, or -1 for an element mapped a corner or a
        face"""
        mapping = self.mapping
        if mapping == "eByControlPoint":
            wanted = mesh.point_count
        elif mapping == "eByPolygonVertex":
            wanted = len(mesh.indices)
        elif mapping == "eByPolygon":
            wanted = len(mesh.counts)
        elif mapping == "eByEdge":
            wanted = mesh.edge_count
        else:
            wanted = 1
        if indexed:
            if not there:
                return True
            if len(index) != wanted:
                return False
            lowest = -1 if mapping in ("eByPolygonVertex", "eByPolygon") else 0
            return not len(index) or (int(index.min()) >= lowest and int(index.max()) < count)
        return count == wanted


class Mesh:
    """
    A mesh's ``Geometry`` object as the SDK holds it once read: the twin of
    an ``FbxMesh``.

    ``shape`` the :class:`~cgmath.formats._native.document.Obj`,
    ``point_count`` its points, ``counts`` its faces' sizes and ``indices``
    their corners' points (int32 both, as ``_fbx_polygon_streams`` gives
    them), ``edge_count`` its ``Edges`` entries, ``layers`` ``[{kind:
    record}]`` the elements of each layer.
    """

    def __init__(self, shape):
        record = shape.record
        _, vertices = _held(record, "Vertices", np.float64)
        _, stream   = _held(record, "PolygonVertexIndex", np.int32)

        self.shape       = shape
        self.vertices    = np.zeros(0) if vertices is None else vertices
        self.point_count = len(self.vertices) // 3
        self.edge_count  = _count(record, "Edges", np.dtype(np.int32))
        self.layers      = _layers(record)
        self._read       = {}
        self.counts, self.indices = _polygons(_EMPTY_INDEX if stream is None else stream)

    def points(self) -> np.ndarray:
        """(N, 3) float64, a new array: what ``_fbx_control_points`` gives"""
        count = self.point_count
        return np.array(self.vertices[:count * 3], dtype=np.float64).reshape(count, 3)

    def elements(self, kind: str) -> list:
        """the :class:`Element` of each layer holding one of ``kind``
        ("LayerElementUV" ...), in the layers' order: what the SDK's
        ``GetElementUV(k)`` and the like give for k = 0, 1 ..."""
        out = []
        for layer in self.layers:
            record = layer.get(kind)
            if record is None:
                continue
            found = self._read.get(id(record))
            if found is None:
                found = self._read[id(record)] = Element(record, self)
            out.append(found)
        return out

    def holes(self) -> int:
        """the count of faces the SDK's ``GetPolyHoleInfo`` calls holes"""
        held = self.elements("LayerElementHole")
        if not held or held[0].mapping != "eByPolygon":
            return 0
        return int(np.count_nonzero(held[0].direct[:len(self.counts)]))


def _polygons(stream) -> tuple:
    """``(counts, indices)`` of a ``PolygonVertexIndex`` array, int32 both: a
    face closes at a negative index, which stands for ``-index - 1``, a last
    face left open at the end"""
    if not len(stream):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    ends    = stream < 0
    indices = np.where(ends, ~stream, stream).astype(np.int32)
    closing = np.flatnonzero(ends)
    if not ends[-1]:
        closing = np.append(closing, len(stream) - 1)
    counts = np.diff(closing, prepend=-1).astype(np.int32)
    return counts, indices


def _layers(record) -> list:
    """``[{kind: record}]``: the layer elements of each of a mesh's layers,
    as the SDK lays them out (see the module's notes)"""
    typed  = {}
    layers = [{}]
    for kid in record.kids:
        if kid.name.startswith("LayerElement"):
            typed.setdefault(kid.name, []).append(kid)
    for kid in record.kids:
        if kid.name != "Layer":
            continue
        at = kid.values[0] if kid.values else 0
        if type(at) is not int:
            continue
        if not 0 <= at < len(layers):
            layers.append({})
            if not 0 <= at < len(layers):
                continue
        for entry in kid.all("LayerElement"):
            held  = typed.get(entry.value("Type"))
            place = entry.value("TypedIndex")
            if held is not None and type(place) is int and 0 <= place < len(held):
                layers[at][entry.value("Type")] = held[place]
    return layers


def kept(shape) -> bool:
    """whether the SDK reads the mesh of ``Geometry`` object ``shape`` at
    all: it leaves a mesh holding no point, or a corner naming a point it
    does not hold, off its node, which then holds no attribute"""
    mesh = shape if isinstance(shape, Mesh) else Mesh(shape)
    if not mesh.point_count:
        return False
    return not len(mesh.indices) or int(mesh.indices.min()) >= 0 and int(mesh.indices.max()) < mesh.point_count


def _gather(index, at) -> np.ndarray:
    """``index[at]`` as int32, 0 where ``at`` runs past the index array's
    end, as the SDK's ``GetAt`` reads it"""
    if not len(at):
        return np.zeros(0, dtype=np.int32)
    if int(at.max()) < len(index):
        return np.array(index[at], dtype=np.int32)
    out         = np.zeros(len(at), dtype=np.int32)
    inside      = at < len(index)
    out[inside] = index[at[inside]]
    return out


def face_varying(mesh, element, counts) -> np.ndarray:
    """the element's index of each face corner, int32: the twin of
    ``cgmath.geometry.mesh._fbx_face_varying_indices``, its errors included"""
    mapping   = element.mapping
    reference = element.reference
    total     = int(counts.sum())
    if mapping == "eByPolygonVertex":
        if reference == "eIndexToDirect":
            if len(element.index) >= total:
                return np.array(element.index[:total], dtype=np.int32)
            return _gather(element.index, np.arange(total))
        if reference == "eDirect":
            return np.arange(total, dtype=np.int32)
        raise NotImplementedError(f"Unsupported FBX reference mode for ByPolygonVertex: EReferenceMode.{reference}")
    if mapping == "eByControlPoint":
        if not total:
            return np.empty(0, dtype=np.int32)
        corners = mesh.indices[:total]
        if reference == "eIndexToDirect":
            return _gather(element.index, corners)
        if reference == "eDirect":
            return np.array(corners, dtype=np.int32)
        raise NotImplementedError(f"Unsupported FBX reference mode for ByControlPoint: EReferenceMode.{reference}")
    if mapping == "eByPolygon":
        faces = np.repeat(np.arange(len(counts)), counts)
        if reference == "eIndexToDirect":
            return np.array(element.index, dtype=np.int32)[faces]
        if reference == "eDirect":
            return faces.astype(np.int32)
        raise NotImplementedError(f"Unsupported FBX reference mode for ByPolygon: EReferenceMode.{reference}")
    if mapping == "eAllSame":
        if reference == "eIndexToDirect":
            return np.full(total, element.index[0] if len(element.index) else 0, dtype=np.int32)
        if reference == "eDirect":
            return np.zeros(total, dtype=np.int32)
        raise NotImplementedError(f"Unsupported FBX reference mode for AllSame: EReferenceMode.{reference}")
    raise NotImplementedError(f"Unsupported FBX mapping mode: EMappingMode.{mapping}")


def _values(element) -> np.ndarray:
    """the element's values as a new (count, size) float64 array: what
    ``_fbx_direct_array_to_ndarray`` gives"""
    return np.array(element.direct, dtype=np.float64)


def offset_matrix(translate, rotate, scale) -> np.ndarray:
    """the (4, 4) row-vector matrix the SDK's ``FbxAMatrix(T, R, S)`` holds:
    the xyz rotation ``rotate`` (degrees), its rows scaled by ``scale``,
    then moved by ``translate``"""
    x, y, z = (float(angle) * (math.pi / 180.0) for angle in rotate)
    sx, cx  = math.sin(x), math.cos(x)
    sy, cy  = math.sin(y), math.cos(y)
    sz, cz  = math.sin(z), math.cos(z)
    matrix = np.eye(4)

    matrix[0, :3] = (cy * cz, cy * sz, -sy)
    matrix[1, :3] = (sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy)
    matrix[2, :3] = (cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy)
    matrix[3, :3] = [float(value) for value in translate[:3]]

    matrix[:3, :3] *= np.array([float(value) for value in scale[:3]])[:, None]
    return matrix


def refuse_offset(node, label: str, what: str) -> None:
    """ValueError for a node holding a geometric transform, which no field
    holds: ``what`` ("a mesh") is read at its node. The twin of
    ``_load._refuse_offset``"""
    from cgmath.formats._load import FORK, MESH_IDENTITY

    offset = offset_matrix(
        node.vector("GeometricTranslation", (0.0, 0.0, 0.0)),
        node.vector("GeometricRotation", (0.0, 0.0, 0.0)),
        node.vector("GeometricScaling", (1.0, 1.0, 1.0)),
    )
    if np.abs(offset - np.eye(4)).max() > MESH_IDENTITY:
        raise ValueError(
            f"load_fbx: {label} channel 'geometric transform' is {np.round(offset, 12).tolist()} on node "
            f"{node.name!r}, which no field holds; {FORK} reads {what} at its node"
        )


def read_mesh(reading, at: int, parts: dict, cache: dict) -> dict:
    """the mesh on the node at place ``at`` of the file's nodes: its name,
    points, faces, normals, one a face corner, and its UV sets, materials
    and targets where ``parts`` turns them on (``cache`` the read's decoded
    textures by file), ``shape`` its ``Geometry`` object; ValueError for a
    node holding a geometric transform, which no field holds, or a mesh
    holding holes. The twin of ``_load._read_mesh``"""
    from cgmath.formats._load import FORK

    node  = reading.found[at][0]
    shape = reading.attribute(node)
    name  = shape.name or None
    label = f"mesh {name!r}" if name else f"the mesh on node {node.name!r}"
    refuse_offset(node, label, "a mesh")
    mesh  = Mesh(shape)
    holes = mesh.holes()
    if holes:
        raise ValueError(f"load_fbx: {label} holds {holes} polygon holes, which {FORK} does not read")
    counts  = mesh.counts
    indices = mesh.indices
    normals, ids = None, None
    held = mesh.elements("LayerElementNormal")
    if held:
        normals = _values(held[0])
        ids     = face_varying(mesh, held[0], counts)
    points = mesh.points()
    colors, color_ids = read_colors(mesh, counts, label)
    uvs       = read_uvs(label, mesh, counts) if parts["uvs"] else []
    materials = []
    if parts["materials"]:
        from cgmath.formats._native import read_material

        materials = read_material.read_materials(reading, node, shape, counts, label, parts["textures"], cache)
    morphs = []
    if parts["morphs"]:
        from cgmath.formats._native import read_morph

        morphs = read_morph.read_morphs(reading, shape, points, label)
    return {
        "uvs":            uvs,
        "materials":      materials,
        "morphs":         morphs,
        "name":           name,
        "label":          label,
        "node":           at,
        "points":         points,
        "counts":         counts,
        "indices":        indices,
        "normals":        normals,
        "normal_indices": ids,
        "colors":         colors,
        "color_indices":  color_ids,
        "shape":          shape,
    }


def read_colors(mesh, counts, label: str) -> tuple:
    """``(colors, color_indices)`` of the mesh's first vertex colour element,
    eNone elements passed over: its RGBA doubles, held within 0 and 1 as the
    SDK holds them, one a control point
    (``color_indices`` None) or one a face corner through the indices
    :func:`face_varying` gives; a mesh holding several sets gives its first
    with a warning naming the others; ``(None, None)`` for none. ValueError
    for another mapping. ``mesh`` a :class:`Mesh` or a ``Geometry`` object;
    the twin of ``_load._read_colors``"""
    from cgmath.formats._load import FORK

    mesh   = mesh if isinstance(mesh, Mesh) else Mesh(mesh)
    mapped = [element for element in mesh.elements("LayerElementColor") if element.mapping != "eNone"]
    if not mapped:
        return None, None
    element = mapped[0]
    if len(mapped) > 1:
        warnings.warn(
            f"load_fbx: {label} holds the colour sets {[e.name for e in mapped[1:]]} beside "
            f"{element.name!r}; {FORK} reads the first",
            stacklevel=2,
        )
    mode = element.mapping
    if mode not in ("eByControlPoint", "eByPolygonVertex"):
        raise ValueError(
            f"load_fbx: {label} channel 'colors' is mapped {mode}, which {FORK} does not read; "
            f"a colour a vertex or a face corner"
        )
    colors               = _values(element)
    colors[colors < 0.0] = 0.0
    colors[colors > 1.0] = 1.0
    if mode == "eByPolygonVertex":
        return colors, face_varying(mesh, element, counts)
    if element.reference == "eDirect":
        return colors, None
    return colors[np.array(element.index, dtype=np.int64)], None


def read_uvs(label, mesh, counts) -> list:
    """the mesh's UV sets, (name, points, indices) each, in the file's
    order, one index a face corner; a set of no UVs left out, ValueError for
    one leaving faces without UVs. ``mesh`` a :class:`Mesh` or a
    ``Geometry`` object; the twin of ``_load._read_uvs``"""
    from cgmath.formats._load import FORK

    mesh  = mesh if isinstance(mesh, Mesh) else Mesh(mesh)
    total = int(np.sum(counts))
    found = []
    for place, element in enumerate(mesh.elements("LayerElementUV")):
        set_name = element.name or f"map{place + 1}"
        points   = _values(element)
        if not len(points):
            continue
        held = len(element.index)
        if element.mapping == "eByPolygonVertex" and element.reference == "eIndexToDirect" and held != total:
            raise ValueError(
                f"load_fbx: {label} UV set {set_name!r} maps {held} face corners of {total}; {FORK} reads a set "
                f"mapping every face"
            )
        indices = face_varying(mesh, element, counts)
        if indices.size and (indices.min() < 0 or indices.max() >= len(points)):
            unmapped = int(np.count_nonzero(indices < 0))
            why      = f"leaves {unmapped} face corners without UVs" if unmapped else "names UVs it does not hold"
            raise ValueError(f"load_fbx: {label} UV set {set_name!r} {why}; {FORK} reads a set mapping every face")
        found.append((set_name, points, indices))
    return found
