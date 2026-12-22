"""
The materials and textures of a mesh, read off a binary fbx file's records
by cgmath alone: the twin of ``cgmath.formats._load._read_materials`` and
``_read_texture``, which read them through the SDK, and laid out as they are.

A mesh's materials are the ``Material`` objects connected to its node
(``OO`` Material -> Model), each at its place among them; which polygons
each covers is its geometry's ``LayerElementMaterial``: ``AllSame`` one
index for the whole mesh, ``ByPolygon`` one a polygon. A texture is
connected to a property of a material (``OP`` Texture -> Material,
"DiffuseColor"), a file texture straight or inside a layered texture; the
``Video`` connected to a file texture names its file and, for a file
embedded in the fbx, holds its bytes in a ``Content`` record.

What the SDK makes of them that no record says (measured, SDK 2020.3):

- a material's class is told by its ``ShadingModel`` record, lower case and
  cut at a NUL: "lambert" a Lambert, "phong" and "blinn" a Phong, any other
  a bare surface material, and a material holding no such record a Phong.
  Its ShadingModel property reads "Lambert", "Phong" or "" by that class,
  unless the material holds a ShadingModel row of its own;
- a property a material leaves out has its class's own default: the file's
  Material template is never applied (a texture's is);
- a material's properties are walked in its class's order, then the rows of
  its own past them in the file's order, a compound's child by its own name
  ("Maya|baseColor" is "baseColor"); a texture connected to a property the
  material does not hold is dropped;
- a file texture's file is its video's ``Path``, else its own ``FileName``;
  its relative name its video's ``RelativeFilename``, else its video's
  ``RelPath``, else its own ``RelativeFilename``;
- a read that extracts embedded media, as every read of the textures does:
  a video holding bytes is written out under its ``Path``'s file name, which
  its texture then names; a video holding none whose file is not there
  takes what its relative name finds beside the fbx, the fbx's own folder
  for an empty one; a texture with no video, what its own relative name
  finds there. The bytes are decoded here as they are, no file written.
"""

import io
import os

import numpy as np

__all__ = ["material_class", "read_materials", "read_texture"]

# a material's ShadingModel record, lower case -> the SDK class it is read
# as; any other model is a bare surface material, no record at all a Phong
_MODELS = {"lambert": "FbxSurfaceLambert", "phong": "FbxSurfacePhong", "blinn": "FbxSurfacePhong"}

# the ShadingModel a material of each class reads, holding no row of its own
_MODEL_NAMES = {"FbxSurfaceLambert": "Lambert", "FbxSurfacePhong": "Phong", "FbxSurfaceMaterial": ""}

# a material element's MappingInformationType -> the name of the SDK's
# mapping mode, spelled as it is ("ByVertex", "ByControlPoint", "allsame"
# are none, measured); any other is none
_MAPPINGS = {
    "NoMappingInformation": "eNone",
    "ByVertice":            "eByControlPoint",
    "ByPolygonVertex":      "eByPolygonVertex",
    "ByPolygon":            "eByPolygon",
    "ByEdge":               "eByEdge",
    "AllSame":              "eAllSame",
}

# a texture's WrapModeU / WrapModeV -> how it wraps; any other repeats
_WRAPS = {0: "repeat", 1: "clamp"}

# the smallest double the SDK reads as it is: one nearer 0 (a denormal) it
# reads as 0, as it reads -inf
_LEAST = 2.0**-1021


def material_class(material) -> str:
    """the SDK class a ``Material`` object is read as: FbxSurfaceLambert,
    FbxSurfacePhong or FbxSurfaceMaterial, by its ShadingModel record"""
    held = material.record.first("ShadingModel")
    if held is None:
        return "FbxSurfacePhong"
    model = _text(held.values[0]) if held.values else ""
    return _MODELS.get(model.partition("\x00")[0].lower(), "FbxSurfaceMaterial")


def _text(value) -> str:
    """a string value as the SDK reads one: "" for a value of another type"""
    return value if type(value) is str else ""


def _double(value) -> float:
    """a double value of a row as the SDK reads one (measured): a double or a
    float as it is, but -inf and a denormal as 0; a value of another type,
    an int among them, as 0"""
    if type(value) is not float:
        return 0.0
    if value == -np.inf or (value != 0.0 and -_LEAST < value < _LEAST):
        return 0.0
    return value


def _enum(value) -> int:
    """an enum value of a row as the SDK reads one (measured): the 32 bits
    the value starts with in the file, an int's own value and a string's
    byte count, 0 for a double holding a whole number; 0 for none. A 16 or 8
    bit int, a bool or a float the SDK reads with the bytes past it: here
    an int as its value, anything else as 0"""
    if type(value) is int:
        return (value + 2**31) % 2**32 - 2**31
    if type(value) is str:
        return len(value.encode("utf-8", "surrogateescape"))
    return 0


def _row(material, cls: str, name: str) -> list:
    """a material's property row ``[name, type, label, flags, value ...]``:
    its own, else its class's default, the file's template never applied"""
    row = material.rows.get(name)
    return material.doc.defaults(cls)[name] if row is None else row


def _number(material, cls: str, name: str) -> float:
    row = _row(material, cls, name)
    return _double(row[4]) if len(row) > 4 else 0.0


def _colour(material, cls: str, name: str, factor=None) -> np.ndarray:
    """a colour property, a value it leaves out 0, times the ``factor``
    property where given"""
    held   = _row(material, cls, name)[4:7]
    values = np.array([_double(x) for x in held] + [0.0] * (3 - len(held)), dtype=np.float64)
    return values if factor is None else values * _number(material, cls, factor)


def _slots(material, cls: str) -> list:
    """[(slot, objects)] of what is connected to the material's properties,
    in the order the SDK walks them: its class's, then its own rows past
    them; a slot is the property's own name, a compound's child's without
    its parent"""
    doc  = material.doc
    held = doc.on_properties(material)
    if not held:
        return []
    names = list(doc.defaults(cls))
    known = set(names)
    names.extend(name for name in material.rows if name not in known)
    return [(name.rpartition("|")[2], held[name]) for name in names if name in held]


def _file_texture(doc, sources) -> tuple:
    """the first file texture of ``sources`` (what feeds a property),
    straight or inside a layered texture, or None; True in the second slot
    when a texture of another kind feeds it alone"""
    other = False
    for obj in sources:
        kind = obj.kind
        if kind == "Texture":
            return obj, False
        if kind == "LayeredTexture":
            for sub in doc.sources(obj):
                if sub.kind == "Texture":
                    return sub, False
            other = True
        elif kind == "ProceduralTexture":
            other = True
    return None, other


def _elements(shape, kind: str) -> list:
    """the shape's layer elements of ``kind`` ("LayerElementMaterial"), one
    a ``Layer`` record that names one by its TypedIndex, in the file's order
    of those records, whatever number they hold (measured): what the SDK's
    ``GetElementMaterial(k)`` walks. An element no layer names is none"""
    held = {}
    for record in shape.record.all(kind):
        if record.values:
            held.setdefault(record.values[0], record)
    if not held:
        return []
    found = []
    for layer in shape.record.all("Layer"):
        element = None
        for entry in layer.all("LayerElement"):
            if entry.value("Type") == kind:
                element = held.get(entry.value("TypedIndex"), element)
        if element is not None:
            found.append(element)
    return found


def _mapping(element) -> str:
    return _MAPPINGS.get(_text(element.value("MappingInformationType", "")), "eNone")


def _indices(element) -> np.ndarray:
    held = element.array("Materials")
    return np.zeros(0, dtype=np.int64) if held is None else np.asarray(held, dtype=np.int64)


def _material_faces(shape, count: int, faces: int, label: str) -> list:
    """[(material index, faces or None)] of the mesh's material element, in
    material order, as ``_load._material_faces`` gives them: an all-same
    element, or none, gives its one material the whole mesh; a by-polygon
    one each material the polygons naming it, every face as None; an eNone
    element padding a layer under the mapped one is passed over. An
    element holding no index at all the SDK reads as all-same on material
    -1 (measured), which names no material. ValueError for another
    mapping, or polygons naming no material of the node's ``count``"""
    from cgmath.formats._load import FORK

    found = _elements(shape, "LayerElementMaterial")
    if not found:
        return [(0, None)]
    held = [(_indices(e), _mapping(e)) for e in found]
    held = [(ids, mode) if ids.size else (np.full(1, -1, dtype=np.int64), "eAllSame") for ids, mode in held]
    indices, mode = next((e for e in held if e[1] != "eNone"), held[0])
    if mode == "eAllSame":
        index = int(indices[0])
        if not 0 <= index < count:
            raise ValueError(f"load_fbx: {label} names material {index} of its node's {count}")
        return [(index, None)]
    if mode != "eByPolygon":
        raise ValueError(
            f"load_fbx: {label} channel 'materials' is mapped {mode}, which {FORK} does not read; "
            f"a material covers the whole mesh or faces of it"
        )
    if indices.size != faces:
        raise ValueError(f"load_fbx: {label} channel 'materials' names a material for {indices.size} faces of {faces}")
    off = np.flatnonzero((indices < 0) | (indices >= count))
    if off.size:
        left = int(np.count_nonzero(indices < 0))
        why  = f"leaves {left} faces without a material"
        if not left:
            why = f"names material {int(indices[off[0]])} of its node's {count}"
        raise ValueError(f"load_fbx: {label} channel 'materials' {why}; {FORK} reads a mesh covered whole")
    # the faces of each material, in face order: a stable sort cut at each material's count
    order  = np.argsort(indices, kind="stable")
    sizes  = np.bincount(indices, minlength=count)
    starts = np.concatenate(([0], np.cumsum(sizes)))
    found  = []
    for index in np.flatnonzero(sizes).tolist():
        if sizes[index] == faces:
            found.append((index, None))
        else:
            found.append((index, order[starts[index]:starts[index + 1]].astype(np.int32)))
    return found


def _content(video):
    """the bytes of the file a video embeds, None for none or none at all"""
    held = video.value("Content")
    if isinstance(held, (bytes, bytearray, memoryview)) and len(held):
        return held
    return None


def _names(reading, texture, video) -> tuple:
    """``(path, relative, content)`` of a file texture as the SDK names it
    in a read that extracts embedded media: ``content`` the bytes its video
    embeds, None for a file on disk, and ``path`` then the extracted file's
    name, its folder left out"""
    directory = os.path.dirname(os.path.abspath(reading.filename))
    own       = _text(texture.value("FileName", ""))
    own_rel   = _text(texture.value("RelativeFilename", ""))
    if video is None:
        if own_rel and not os.path.exists(own):
            joined = os.path.join(directory, own_rel)
            if os.path.exists(joined):
                own = os.path.normpath(joined)
        return own, own_rel, None
    path     = _text(video.get("Path", ""))
    relative = _text(video.value("RelativeFilename", "")) or _text(video.get("RelPath", ""))
    content  = _content(video)
    if content is not None:
        return os.path.basename(path), relative, content
    if not os.path.exists(path):
        # an empty relative name finds the fbx's own folder (measured)
        joined = os.path.join(directory, relative)
        if os.path.exists(joined):
            path = os.path.normpath(joined)
    return path or own, relative or own_rel, None


def read_texture(reading, texture, pixels: bool = True, cache=None) -> dict:
    """a file texture (a ``Texture`` object of ``reading``'s file), as the
    fields of a material: what ``_load._read_texture`` gives, its pixels
    through PIL, its file name, UV set and wrap modes; ``pixels`` None with
    ``missing`` the path when the file is not found, at its own path, by its
    relative name beside the fbx or by its own name there, and ``no_pil``
    True when PIL is not installed. A file the fbx embeds is decoded from
    its bytes. ``pixels`` False names the file and decodes nothing;
    ``cache`` holds the read's decoded files, so a file many materials name
    is decoded once and shared"""
    from cgmath.formats._load import DEFAULT_UV_SET, _pixels
    from cgmath.formats._write import _pil

    video = next(iter(reading.doc.sources(texture, kind="Video")), None)
    path, relative, content = _names(reading, texture, video)
    uv_set = _text(texture.get("UVSet", ""))
    held = {
        "file":    os.path.basename(path if content is not None else path or relative) or None,
        "uv_set":  None if uv_set in ("", DEFAULT_UV_SET) else uv_set,
        "wrap_u":  _WRAPS.get(_enum(texture.get("WrapModeU", 0)), "repeat"),
        "wrap_v":  _WRAPS.get(_enum(texture.get("WrapModeV", 0)), "repeat"),
        "pixels":  None,
        "missing": None,
        "no_pil":  False,
    }
    if not pixels:
        return held
    if content is not None:
        # the SDK extracts the bytes into a folder named after the fbx, <stem>.fbm
        stem   = os.path.splitext(os.path.basename(reading.filename))[0]
        source = None
        key    = ("embedded", video.id)
        if not path:
            # embedded bytes of no file name: the SDK extracts nothing, and
            # names the media folder it would have written them in
            held["missing"] = f"{stem}.fbm/"
            return held
    else:
        beside = os.path.dirname(os.path.abspath(reading.filename))
        tried = (
            path,
            os.path.join(beside, relative) if relative else "",
            os.path.join(beside, os.path.basename(path)) if path else "",
        )
        source = next((x for x in tried if x and os.path.isfile(x)), None)
        if source is None:
            held["missing"] = path or relative
            return held
        key = os.path.normcase(os.path.abspath(source))
    Image = _pil()
    if Image is None:
        held["no_pil"] = True
        return held
    shared = None if cache is None else cache.get(key)
    if shared is None:
        if source is None:
            try:
                image = Image.open(io.BytesIO(content))
            except OSError as error:
                # PIL names what it could not read: the file, as the SDK would extract it
                if not str(error).startswith("cannot identify image file"):
                    raise
                name = f"{stem}.fbm/{path}"
                raise type(error)(f"cannot identify image file {name!r}") from None
        else:
            image = Image.open(source)
        with image:
            shared = np.array(_pixels(image))
        if cache is not None:
            cache[key] = shared
    held["pixels"] = shared
    return held


def read_materials(reading, node, shape, counts, label: str, pixels: bool = True, cache=None) -> list:
    """the materials the mesh's material element assigns faces to, in the
    node's order, as ``_load._read_materials`` gives them: ``node`` the
    mesh's node (its ``Model`` object), ``shape`` its ``Geometry``,
    ``counts`` its polygons' corner counts, ``label`` how a message names
    the mesh. Each material its name, kind, Maya's attributes off the
    file's properties (a colour times its factor, the diffuse colour and
    factor apart), its faces, its colour map and the bump2d's map on its
    NormalMap or Bump slot through :func:`read_texture` (``pixels`` and
    ``cache`` as it takes them), the bump map of a material holding both,
    with its kind and the BumpFactor as ``bump_depth``; a material of
    another shading model a default lambert, flagged ``bare``, but Maya's
    default material, bare on the whole mesh with no map, left out;
    textures on other slots, or that are no file texture, listed in
    ``left`` by slot"""
    from cgmath.formats._load import COLOUR_SLOT, MAYA_DEFAULT_MATERIALS, NORMAL_SLOTS

    doc       = reading.doc
    materials = doc.sources(node, kind="Material")  # one connected twice is twice there (measured)
    count     = len(materials)
    if not count:
        return []
    found = []
    for index, faces in _material_faces(shape, count, len(counts), label):
        material = materials[index]
        name     = material.name or None
        cls      = material_class(material)
        phong    = cls == "FbxSurfacePhong"
        lambert  = phong or cls == "FbxSurfaceLambert"
        fields   = {"kind": "phong" if phong else "lambert"}
        if lambert:
            fields["color"]         = _colour(material, cls, "DiffuseColor")
            fields["diffuse"]       = _number(material, cls, "DiffuseFactor")
            fields["ambient_color"] = _colour(material, cls, "AmbientColor",     "AmbientFactor")
            fields["incandescence"] = _colour(material, cls, "EmissiveColor",    "EmissiveFactor")
            fields["transparency"]  = _colour(material, cls, "TransparentColor", "TransparencyFactor")
            if phong:
                fields["specular_color"] = _colour(material, cls, "SpecularColor", "SpecularFactor")
                fields["cosine_power"]   = _number(material, cls, "ShininessExponent")
                fields["reflectivity"]   = _number(material, cls, "ReflectionFactor")
        # the textures: the colour map and the bump2d's map read, any other slot's noted
        texture = None
        normals = {}
        left    = []
        for slot, sources in _slots(material, cls):
            file, other = _file_texture(doc, sources)
            if slot == COLOUR_SLOT and file is not None:
                texture = read_texture(reading, file, pixels, cache)
            elif slot in NORMAL_SLOTS and file is not None:
                normals[slot] = file
            elif file is not None or other:
                left.append(slot)
        # Maya's importer keeps the bump map of a material holding both (measured)
        normal = kind = None
        if normals:
            slot   = "Bump" if "Bump" in normals else "NormalMap"
            normal = read_texture(reading, normals[slot], pixels, cache)
            kind   = NORMAL_SLOTS[slot]
            left.extend(other_slot for other_slot in normals if other_slot != slot)
        # Maya's default material on the whole mesh, with no map, is the mesh
        # with no material of its own (MAYA_DEFAULT_MATERIALS)
        if not lambert and name in MAYA_DEFAULT_MATERIALS and faces is None and texture is None and normal is None:
            continue
        own = material.rows.get("ShadingModel")
        found.append({
            "name":        name,
            "label":       f"material {name!r}" if name else f"the unnamed material on {label}",
            "model":       _MODEL_NAMES[cls] if own is None else _text(own[4]) if len(own) > 4 else "",
            "bare":        not lambert,
            "fields":      fields,
            "faces":       faces,
            "texture":     texture,
            "normal":      normal,
            "normal_kind": kind,
            "bump_depth":  _number(material, cls, "BumpFactor") if lambert else 1.0,
            "left":        left,
            "id":          material.id,  # the one material, on every node it is on
        })
    return found
