"""
A mesh written as a file's records, by cgmath alone: the twin of
``cgmath.formats._write._write_mesh`` and ``FbxExporter.add_uvs``
(``cgmath.formats.fbx``), which build the same through the SDK, and of the
helpers of ``cgmath.geometry.mesh`` they call (``_corner_normals``,
``_corner_colors``).

A mesh is a ``Geometry`` of subclass ``Mesh`` tied to its node, a ``Model``
of subclass ``Mesh``. Its records, in order: ``Properties70`` where a
property of ``FbxMesh`` is set (none here, and the SDK writes it first),
``Vertices`` (doubles, three a point), ``PolygonVertexIndex`` (int32, a
face's last corner as ``~index``), ``GeometryVersion`` 124, the layer
elements, then one ``Layer`` record a layer. No ``Edges``: the SDK writes
them only for a mesh that built its edge array, which the twin never asks
for, hard edges or not (the normals carry them).

A layer element is a record of its kind (``LayerElementNormal`` ...) whose
value is its place among the elements of its kind, holding ``Version``,
``Name``, ``MappingInformationType``, ``ReferenceInformationType``, then its
arrays. A ``Layer`` record, valued its layer's number, holds ``Version`` 100
and a ``LayerElement`` for each element on it, its ``Type`` and
``TypedIndex``. Later writers put their elements on a geometry made here
through :func:`add_element`, which rebuilds the elements and the ``Layer``
records in the SDK's order.

What the SDK's exporter writes for the calls the SDK path makes (measured,
SDK 2020.3.10, on meshes built through the binding and read back as
records):

- the element records come kind by kind in the order of :data:`RECORDS`,
  each kind layer by layer; a ``Layer`` record lists its elements in the
  order of :data:`LISTED`, which is not the same (a material is the last
  record, and listed right after the normals, binormals and tangents); an
  element's value and its ``TypedIndex`` are its place among its kind, not
  its layer's number (measured on a colour set on layer 1 alone);
- ``CreateElementNormal``, ``CreateElementUV`` and the like put an element
  on the last layer, on a new one when the last holds one of its kind
  already, and give each layer under it holding none an empty one
  (``NoMappingInformation``, ``Direct``, no array); the twin sets the
  colours, and the material writer its element, on layer 0 by hand;
- an array that holds nothing is not written, a ``Vertices``,
  ``PolygonVertexIndex``, ``Normals``, ``UVIndex``... alike; a mesh of no
  point is written as a record holding nothing at all, no
  ``GeometryVersion``, no element and no ``Layer``;
- a normal is written as its three doubles in ``Normals`` and its fourth,
  the 0.0 the twin gives it, in ``NormalsW``; the element's ``Name`` is
  empty, its ``Version`` 102; the colours' and the UVs' ``Version`` 101;
- a colour (``FbxColor``) is held within 0 and 1: under 0 is 0, over 1 is
  1, nan and -0.0 left as they are; every other double, points, normals and
  UVs, goes out bit for bit, nan, inf and subnormals included;
- a face of no corner counts as a face and stops the closing of every face
  after it: from the first such face on, no corner is written negated (the
  writer closes a face at its last corner and waits on a face of none for
  good); a face of one or two corners is written as it is;
- a string ends at its first NUL, as the binding's C string does, an
  object's name too; an element's ``Name`` holding ``::`` goes out as the
  part after its first ``::``, ``\\x00\\x01``, then the part before it
  (``ns::uv`` as ``uv\\x00\\x01ns``), the way a binary file spells
  ``Class::Name``; an object's name goes out as it is.
"""

import numpy as np

from cgmath.formats._native.records import Node

__all__ = [
    "LISTED",
    "RECORDS",
    "add_element",
    "c_string",
    "element",
    "field",
    "polygon_corners",
    "write_mesh",
    "write_uvs",
]

# the kinds of layer element in the order the SDK writes their records
# (measured; LayerElementHole and LayerElementUserData not: the binding makes neither)
RECORDS = (
    "LayerElementNormal",
    "LayerElementBinormal",
    "LayerElementTangent",
    "LayerElementPolygonGroup",
    "LayerElementColor",
    "LayerElementUV",
    "LayerElementSmoothing",
    "LayerElementVisibility",
    "LayerElementEdgeCrease",
    "LayerElementVertexCrease",
    "LayerElementMaterial",
)

# the same kinds in the order a Layer record lists them (measured)
LISTED = (
    "LayerElementNormal",
    "LayerElementBinormal",
    "LayerElementTangent",
    "LayerElementMaterial",
    "LayerElementPolygonGroup",
    "LayerElementColor",
    "LayerElementSmoothing",
    "LayerElementVertexCrease",
    "LayerElementEdgeCrease",
    "LayerElementVisibility",
    "LayerElementUV",
)

# each kind's Version record
VERSIONS = {
    "LayerElementNormal":       102,
    "LayerElementBinormal":     102,
    "LayerElementTangent":      102,
    "LayerElementPolygonGroup": 101,
    "LayerElementColor":        101,
    "LayerElementUV":           101,
    "LayerElementSmoothing":    102,
    "LayerElementVisibility":   101,
    "LayerElementEdgeCrease":   101,
    "LayerElementVertexCrease": 101,
    "LayerElementMaterial":     101,
}

# the SDK's mapping and reference modes as a file spells them
MAPPINGS = {
    "eNone":            "NoMappingInformation",
    "eByControlPoint":  "ByVertice",
    "eByPolygonVertex": "ByPolygonVertex",
    "eByPolygon":       "ByPolygon",
    "eByEdge":          "ByEdge",
    "eAllSame":         "AllSame",
}
REFERENCES = {"eDirect": "Direct", "eIndex": "Index", "eIndexToDirect": "IndexToDirect"}

# the record GeometryVersion holds
GEOMETRY_VERSION = 124


def element(kind: str, name: str, mapping: str, reference: str, *arrays) -> Node:
    """a layer element record of ``kind`` (``LayerElementNormal`` ...),
    named ``name``, ``mapping`` and ``reference`` as the SDK's enums name
    them (``eByPolygonVertex``, ``eIndexToDirect`` ...), then ``arrays``,
    ``(record name, numpy array)`` each in their order, one that holds
    nothing left out as the SDK leaves it; its value is set by
    :func:`add_element`"""
    out = Node(kind, 0)
    out.add("Version", VERSIONS[kind])
    out.add("Name", field(name))
    out.add("MappingInformationType", MAPPINGS[mapping])
    out.add("ReferenceInformationType", REFERENCES[reference])
    for record, values in arrays:
        if values.size:
            out.add(record, values)
    return out


def add_element(shape, record: Node, layer=None) -> None:
    """``record``, a layer element (:func:`element`), put on layer
    ``layer`` of ``shape``, a geometry :func:`write_mesh` made, in the place
    of one of its kind there, the layers under it made as needed (the
    SDK's ``GetLayer(k).Set...``, after ``CreateLayer``); None puts it where
    the SDK's ``CreateElement...`` does: on the last layer, on a new one
    when that holds one of its kind, each layer under it holding none
    given an empty one. The element records and the ``Layer`` records are
    then written again in the SDK's order (see the module's notes). A
    geometry of no point takes nothing: the SDK writes none of it"""
    tail = shape.tail
    if not any(kid.name == "GeometryVersion" for kid in tail):
        return
    kind  = record.name
    kept  = [kid for kid in tail if kid.name != "Layer" and not kid.name.startswith("LayerElement")]
    typed = {}
    for kid in tail:
        if kid.name.startswith("LayerElement"):
            typed.setdefault(kid.name, []).append(kid)
    layers = []
    for kid in tail:
        if kid.name == "Layer":
            held = {}
            for entry in kid.kids:
                if entry.name == "LayerElement":
                    named       = entry.first("Type").values[0]
                    held[named] = typed[named][entry.first("TypedIndex").values[0]]
            layers.append(held)

    if layer is None:
        if not layers or kind in layers[-1]:
            layers.append({})
        for held in layers[:-1]:
            held.setdefault(kind, element(kind, "", "eNone", "eDirect"))
        layers[-1][kind] = record
    else:
        while len(layers) <= layer:
            layers.append({})
        layers[layer][kind] = record

    out = []
    for named in RECORDS:
        for at, kid in enumerate([held[named] for held in layers if named in held]):
            kid.values = [at]
            out.append(kid)
    for number, held in enumerate(layers):
        listed = Node("Layer", number)
        listed.add("Version", 100)
        for named in LISTED:
            if named in held:
                entry = listed.add("LayerElement")
                entry.add("Type", named)
                entry.add("TypedIndex", held[named].values[0])
        out.append(listed)
    tail[:] = kept + out


def c_string(text: str) -> str:
    """``text`` as the SDK holds it once its binding has it: cut at its
    first NUL, as a C string is"""
    return text.partition("\x00")[0]


def field(text: str) -> str:
    """a string record's value as the SDK's writer writes it: a C string
    (:func:`c_string`), and one holding ``::`` as the part after its first
    ``::``, ``\\x00\\x01``, then the part before it, the way a binary file
    spells ``Class::Name``"""
    text = c_string(text)
    if "::" in text:
        head, _, rest = text.partition("::")
        text = rest + "\x00\x01" + head
    return text


def polygon_corners(indices, counts) -> np.ndarray:
    """the ``PolygonVertexIndex`` of faces of ``counts`` corners through
    ``indices``, int32: each face's last corner as ``~index``, as the SDK
    writes it, up to the first face of no corner, from which none is
    (see the module's notes). A negative count, which save_fbx's checks
    let through, is read as the twin reads it: each face the slice
    ``indices[start:start + count]``, ``start`` moved on by every count"""
    corners = np.array(indices, dtype=np.int32).ravel()
    counts  = np.asarray(counts, dtype=np.int64).ravel()
    if (counts < 0).any():
        pieces = []
        start  = 0
        for count in counts.tolist():
            pieces.append(corners[start : start + count])
            start += count
        counts  = np.array([len(piece) for piece in pieces], dtype=np.int64)
        corners = np.concatenate(pieces)
    empty         = np.flatnonzero(counts <= 0)
    closed        = counts[: empty[0]] if empty.size else counts
    ends          = np.cumsum(closed) - 1
    corners[ends] = ~corners[ends]
    return corners


def write_mesh(scene, mesh, node) -> tuple:
    """(the node, the geometry): ``mesh`` as the shape of ``node``, the
    ``Model`` of the transform its ``parent_uuid`` names, or of a new root
    node named after the mesh for None; its points, faces and normals, its
    colours as one set on the first layer; the twin of
    ``_write._write_mesh``, which says what is written and why. The
    geometry's ``tail`` holds its records (see the module's notes).

    Raises ValueError, as the twin does, for colours that fit neither the
    vertices nor ``color_indices`` (``_corner_colors``).
    """
    from cgmath.formats._write import COLOR_SET
    from cgmath.geometry.mesh import _corner_colors, _corner_normals

    if node is None:
        node = scene.node(c_string(mesh.name or "mesh"))
        node.set("InheritType", 1)
        scene.connect(node, None)

    # Maya's FBXExport leaves the FbxMesh unnamed: a mesh of no name reads back with none
    shape   = scene.make("FbxMesh", c_string(mesh.name or ""), sub="Mesh")
    points  = np.asarray(mesh.points, dtype=np.float64).reshape(-1, 3)
    corners = polygon_corners(mesh.indices, mesh.counts)
    normals, ids = _corner_normals(mesh)
    colors, held = _corner_colors(mesh)
    if len(points):
        tail = shape.tail
        tail.append(Node("Vertices", points.ravel()))
        if corners.size:
            tail.append(Node("PolygonVertexIndex", corners))
        tail.append(Node("GeometryVersion", GEOMETRY_VERSION))
        if normals is not None:
            normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
            add_element(shape, element(
                "LayerElementNormal", "", "eByPolygonVertex", "eIndexToDirect",
                ("Normals", normals.ravel()),
                ("NormalsW", np.zeros(len(normals))),
                ("NormalsIndex", np.asarray(ids, dtype=np.int32).ravel()),
            ))
        if colors is not None:
            # on the first layer by hand, as the twin puts it
            per_vertex = mesh.color_indices is None
            colors     = np.asarray(colors, dtype=np.float64).reshape(-1, 4)
            colors     = np.where(colors < 0.0, 0.0, np.where(colors > 1.0, 1.0, colors))
            index      = np.arange(len(colors), dtype=np.int32) if per_vertex else np.asarray(held, dtype=np.int32)
            add_element(shape, element(
                "LayerElementColor", COLOR_SET, "eByControlPoint" if per_vertex else "eByPolygonVertex",
                "eIndexToDirect",
                ("Colors", colors.ravel()),
                ("ColorIndex", index.ravel()),
            ), layer=0)
    scene.attach(node, shape)
    return node, shape


def write_uvs(scene, shape, sets) -> None:
    """UV sets, ``UVData`` each, on ``shape``, a geometry :func:`write_mesh`
    made, in their order, each an element of its own named after its set,
    one a face corner through its ``indices``, each on the layer the SDK's
    ``CreateElementUV`` puts it: the twin of ``FbxExporter.add_uvs``"""
    for uv in sets:
        add_element(shape, element(
            "LayerElementUV", uv.name, "eByPolygonVertex", "eIndexToDirect",
            ("UV", np.asarray(uv.points, dtype=np.float64).reshape(-1, 2).ravel()),
            ("UVIndex", np.asarray(uv.indices, dtype=np.int32).ravel()),
        ))
