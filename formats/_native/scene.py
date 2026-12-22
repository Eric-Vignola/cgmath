"""
A binary fbx file being written: its objects, what ties one to another, and
the records they come out as. The twin of the scene the SDK path of
``save_fbx`` builds through the Autodesk SDK and hands to its exporter, laid
out as that exporter lays a file out, so a file written here holds, record
for record, what the SDK writes for the same data.

    scene = Scene()
    node  = scene.node("hips")                      # a Model
    bone  = scene.make("FbxSkeleton", sub="LimbNode")
    scene.attach(node, bone)
    scene.connect(node, None)                       # under the scene's root
    node.set("Lcl Translation", 0.0, 90.0, 0.0)
    scene.save(path)

How the SDK's exporter lays a file out (measured, SDK 2020.3.10, on scenes
made in scrambled orders):

- the top records: ``FBXHeaderExtension``, ``FileId``, ``CreationTime``,
  ``Creator``, ``GlobalSettings``, ``Documents``, ``References``,
  ``Definitions``, ``Objects``, ``Connections``, ``Takes``;
- ``Definitions`` lists ``GlobalSettings``, then one ``ObjectType`` a kind
  of object, in the order the first object of each kind was made, with the
  count of its objects and the template of the class of that first object
  (:data:`~cgmath.formats._native.defaults.TEMPLATES`; none for a class
  holding no property of its own);
- ``Objects`` holds the node attributes and geometries, then the nodes, the
  poses, the materials, the skins, their clusters, the blend shapes, their
  channels, the videos, the textures, the animation stacks, the curves,
  the curve nodes and the layers (:data:`FILED`), each group in the order
  its objects were made;
- an object's ``Properties70`` holds the properties of its class whose value
  or flags are not the class's default, in the class's order, an animated
  one's flags marked ``+`` (which alone writes no row), then the properties
  given to it, in the order they were; no ``Properties70`` for none;
- ``Connections`` lists what is tied to each object, object by object in the
  order they were made, the scene's root first: under each, what is tied to
  the object itself in the order the ties were made, then what is tied to
  its properties, property by property in the object's own order of them;
- a time is a count of 1/46186158000 s, the SDK's own tick
  (1/141120000 s) cut toward zero (:func:`file_ticks`).

The file's stamps are fixed, so the same data writes the same bytes:
:data:`~cgmath.formats._native.records.CREATION_TIME`, ``FILE_ID`` and
``CLOSING`` (the three must agree, or the SDK refuses the file), and a
creator naming cgmath.
"""

import os

import numpy as np

from cgmath.formats._native import datatypes, defaults
from cgmath.formats._native.records import (
    CLOSING,
    CREATION_TIME,
    FILE_ID,
    Byte,
    Char,
    Float,
    Long,
    Node,
    Short,
    write_file,
)

__all__ = ["FILED", "Made", "Prop", "Scene", "VERSION", "file_ticks"]

# the file version written: 7.7, the newest, whose times are in the file's own unit
VERSION = 7700

# SDK class -> (its record's name, the class its name ends with, its place
# among the groups of ``Objects``)
FILED = {
    "FbxNull":              ("NodeAttribute", "NodeAttribute", 0),
    "FbxSkeleton":          ("NodeAttribute", "NodeAttribute", 0),
    "FbxCamera":            ("NodeAttribute", "NodeAttribute", 0),
    "FbxLight":             ("NodeAttribute", "NodeAttribute", 0),
    "FbxMesh":              ("Geometry", "Geometry", 0),
    "FbxShape":             ("Geometry", "Geometry", 0),
    "FbxLine":              ("Geometry", "Geometry", 0),
    "FbxNurbsCurve":        ("Geometry", "Geometry", 0),
    "FbxNurbsSurface":      ("Geometry", "Geometry", 0),
    "FbxNode":              ("Model", "Model", 1),
    "FbxPose":              ("Pose", "Pose", 2),
    "FbxSurfaceMaterial":   ("Material", "Material", 3),
    "FbxSurfaceLambert":    ("Material", "Material", 3),
    "FbxSurfacePhong":      ("Material", "Material", 3),
    "FbxSkin":              ("Deformer", "Deformer", 4),
    "FbxCluster":           ("Deformer", "SubDeformer", 5),
    "FbxBlendShape":        ("Deformer", "Deformer", 6),
    "FbxBlendShapeChannel": ("Deformer", "SubDeformer", 7),
    "FbxVideo":             ("Video", "Video", 8),
    "FbxFileTexture":       ("Texture", "Texture", 9),
    "FbxAnimStack":         ("AnimationStack", "AnimStack", 10),
    "FbxAnimCurve":         ("AnimationCurve", "AnimCurve", 11),
    "FbxAnimCurveNode":     ("AnimationCurveNode", "AnimCurveNode", 12),
    "FbxAnimLayer":         ("AnimationLayer", "AnimLayer", 13),
}

# what a node's record names its attribute as, by the attribute's class; a
# skeleton's by its own kind (LimbNode, Root ...), a bare node's Null
_HELD = {
    "FbxNull":         "Null",
    "FbxMesh":         "Mesh",
    "FbxCamera":       "Camera",
    "FbxLight":        "Light",
    "FbxLine":         "Line",
    "FbxNurbsCurve":   "NurbsCurve",
    "FbxNurbsSurface": "NurbsSurface",
}

# the SDK's ticks in a second against a file's: 141120000 to 46186158000, in lowest terms
_PER_TICK = (7697693, 23520)

# how a property's value is stored, by the name of its value type
_STORED = {
    "eFbxChar":      Byte,
    "eFbxUChar":     Byte,
    "eFbxShort":     Short,
    "eFbxUShort":    Short,
    "eFbxInt":       int,
    "eFbxUInt":      int,
    "eFbxBool":      int,
    "eFbxEnum":      int,
    "eFbxLongLong":  Long,
    "eFbxULongLong": Long,
    "eFbxTime":      Long,
    "eFbxFloat":     Float,
    "eFbxHalfFloat": Float,
    "eFbxDouble":    float,
    "eFbxDouble2":   float,
    "eFbxDouble3":   float,
    "eFbxDouble4":   float,
    "eFbxDouble4x4": float,
    "eFbxString":    str,
}

# the value types of a number an animatable user property holds with its
# range: its value, its minimum and its maximum, each the value where no
# limit is set
_RANGED = frozenset(("eFbxChar", "eFbxUChar", "eFbxShort", "eFbxUShort", "eFbxInt", "eFbxUInt",
                     "eFbxLongLong", "eFbxULongLong", "eFbxHalfFloat", "eFbxDouble"))

# the file's settings, in the SDK's order: Maya's Y-up and cm, the axes and
# the unit every cgmath value is in, and no time mode until a take sets one
_SETTINGS = (
    ("UpAxis", "int", "Integer", "", 1),
    ("UpAxisSign", "int", "Integer", "", 1),
    ("FrontAxis", "int", "Integer", "", 2),
    ("FrontAxisSign", "int", "Integer", "", 1),
    ("CoordAxis", "int", "Integer", "", 0),
    ("CoordAxisSign", "int", "Integer", "", 1),
    ("OriginalUpAxis", "int", "Integer", "", -1),
    ("OriginalUpAxisSign", "int", "Integer", "", 1),
    ("UnitScaleFactor", "double", "Number", "", 1.0),
    ("OriginalUnitScaleFactor", "double", "Number", "", 1.0),
    ("AmbientColor", "ColorRGB", "Color", "", 0.0, 0.0, 0.0),
    ("DefaultCamera", "KString", "", "", "Producer Perspective"),
    ("TimeMode", "enum", "", "", 0),
    ("TimeProtocol", "enum", "", "", 2),
    ("SnapOnFrameMode", "enum", "", "", 0),
    ("TimeSpanStart", "KTime", "Time", "", Long(0)),
    ("TimeSpanStop", "KTime", "Time", "", Long(46186158000)),
    ("CustomFrameRate", "double", "Number", "", -1.0),
    ("TimeMarker", "Compound", "", ""),
    ("CurrentTimeMarker", "int", "Integer", "", -1),
)

# the rows of the header's scene info after the two that hold the file's path
_INFO = (
    ("Original", "Compound", "", ""),
    ("Original|ApplicationVendor", "KString", "", "", ""),
    ("Original|ApplicationName", "KString", "", "", ""),
    ("Original|ApplicationVersion", "KString", "", "", ""),
    ("Original|DateTime_GMT", "DateTime", "", "", ""),
    ("Original|FileName", "KString", "", "", ""),
    ("LastSaved", "Compound", "", ""),
    ("LastSaved|ApplicationVendor", "KString", "", "", ""),
    ("LastSaved|ApplicationName", "KString", "", "", ""),
    ("LastSaved|ApplicationVersion", "KString", "", "", ""),
    ("LastSaved|DateTime_GMT", "DateTime", "", "", ""),
)

# the id of the first object made; the scene's root is 0
_FIRST_ID = 1000000


def file_ticks(ticks):
    """a count of the SDK's ticks, 141120000 a second, as a file holds it,
    46186158000 a second: cut toward zero, as the SDK's exporter cuts it
    (measured on 5,989 times of both signs). An int for an int, an int64
    array for an array"""
    if isinstance(ticks, (int, np.integer)):
        size = abs(int(ticks))
        whole, rest = divmod(size, _PER_TICK[1])
        out = whole * _PER_TICK[0] + rest * _PER_TICK[0] // _PER_TICK[1]
        return -out if ticks < 0 else out
    ticks = np.asarray(ticks, dtype=np.int64)
    whole, rest = np.divmod(np.abs(ticks), _PER_TICK[1])
    out = whole * _PER_TICK[0] + rest * _PER_TICK[0] // _PER_TICK[1]
    return np.where(ticks < 0, -out, out)


def creator() -> str:
    """what a file written here names as its writer"""
    import cgmath

    return f"cgmath {getattr(cgmath, '__version__', '')}".strip()


class Prop:
    """a property given to an object, one its class does not hold: ``name``,
    ``dtype`` the name of its data type (``Number``, ``Integer``, ``Vector``,
    ``KString`` ...: :data:`~cgmath.formats._native.datatypes.WRITTEN`),
    ``values``, ``user`` for one flagged user defined, ``animatable``,
    ``animated`` once a curve drives it, ``fields`` an enum's"""

    __slots__ = ("name", "dtype", "values", "user", "animatable", "animated", "fields")

    def __init__(self, name: str, dtype: str, values, user: bool, animatable: bool, fields):
        self.name       = name
        self.dtype      = dtype
        self.values     = tuple(values)
        self.user       = user
        self.animatable = animatable
        self.animated   = False
        self.fields     = fields

    @property
    def stored(self) -> str:
        """the name of the property's value type (``eFbxDouble`` ...)"""
        return datatypes.TYPES[self.dtype][0] if self.dtype in datatypes.TYPES else datatypes.value_type(self.dtype)

    def row(self) -> Node:
        """the property's ``P`` record, as the SDK writes one: its data
        type's name and no label for an animatable one, the type and label
        of :data:`~cgmath.formats._native.datatypes.WRITTEN` for any other"""
        kind, label = (self.dtype, "") if self.animatable else datatypes.WRITTEN[self.dtype]
        flags  = ("A" if self.animatable else "") + ("+" if self.animated else "") + ("U" if self.user else "")
        stored = self.stored
        cast   = _STORED[stored]
        if cast is Byte:
            values = [Byte(int(value) & 0xFF) for value in self.values]
        elif cast is str:
            values = [value for value in self.values]
        else:
            values = [cast(value) for value in self.values]
        if stored == "eFbxEnum" and self.user:
            values.append("~".join(self.fields or ()))
        elif stored in _RANGED and self.user and self.animatable:
            values = values * 3
        return Node("P", self.name, kind, label, flags, *values)


# {class: {property name: (its place, its row)}} of the classes written so far
_CLASS_ROWS = {}


class Made:
    """an object of a file being written: ``id``, ``cls`` its SDK class,
    ``name``, ``sub`` the subclass its record names (``LimbNode``, ``Mesh``
    ...), ``head`` and ``tail`` the records its own holds before and after
    its ``Properties70``, ``props`` the properties given to it
    (:meth:`add`). A property of its class is set by :meth:`set`"""

    __slots__ = ("scene", "id", "cls", "name", "sub", "head", "tail", "props", "order", "_values", "_flags", "_animated")

    def __init__(self, scene, ident: int, cls: str, name: str, sub: str, order: int):
        self.scene     = scene
        self.id        = ident
        self.cls       = cls
        self.name      = name
        self.sub       = sub
        self.order     = order
        self.head      = []
        self.tail      = []
        self.props     = {}
        self._values   = {}
        self._flags    = {}
        self._animated = set()

    @property
    def kind(self) -> str:
        """the name of the object's record: Model, Geometry, Deformer ..."""
        return FILED[self.cls][0]

    def set(self, name: str, *values) -> None:
        """a property of the object's class given ``values``; one given to
        the object (:meth:`add`) takes them too"""
        prop = self.props.get(name)
        if prop is not None:
            prop.values = tuple(values)
        else:
            self._values[name] = tuple(values)

    def get(self, name: str):
        """the values of a property, as a tuple: those set, else its
        class's default; None for a property the object does not hold"""
        prop = self.props.get(name)
        if prop is not None:
            return prop.values
        held = self._values.get(name)
        if held is not None:
            return held
        for row in defaults.TEMPLATES.get(self.cls, ()):
            if row[0] == name:
                return tuple(row[4:])
        return None

    def flags(self, name: str, flags: str) -> None:
        """a property of the object's class given other ``flags`` than its
        class's (``"AL7"`` a locked one ...); the ``+`` of an animated one
        is :meth:`animate`'s"""
        self._flags[name] = flags

    def add(self, name: str, dtype: str, *values, user: bool = False, animatable: bool = False, fields=None) -> Prop:
        """a property given to the object, after those it holds; the property"""
        prop = self.props[name] = Prop(name, dtype, values, user, animatable, fields)
        return prop

    def animate(self, name: str) -> None:
        """a property marked as driven by a curve"""
        prop = self.props.get(name)
        if prop is not None:
            prop.animatable = True
            prop.animated   = True
        else:
            self._animated.add(name)

    def places(self) -> dict:
        """{name: place} of the object's properties, in its own order: its
        class's, then those given to it"""
        held = {row[0]: at for at, row in enumerate(defaults.TEMPLATES.get(self.cls, ()))}
        for name in self.props:
            held.setdefault(name, len(held))
        return held

    def rows(self) -> list:
        """the ``P`` records of the object's ``Properties70``"""
        out = []
        if self._values or self._flags:
            table = _CLASS_ROWS.get(self.cls)
            if table is None:
                table = _CLASS_ROWS[self.cls] = {row[0]: (at, row) for at, row in enumerate(defaults.TEMPLATES.get(self.cls, ()))}
            for name in self._values:
                if name not in table:
                    raise ValueError(f"{self.cls} holds no property {name!r}")
            # the rows touched, in the class's order
            for _, row in sorted(table[name] for name in self._values.keys() | self._flags.keys() if name in table):
                name  = row[0]
                held  = self._values.get(name)
                flags = self._flags.get(name, row[3])
                like  = row[4:]
                if held is None:
                    values = like
                else:
                    if len(held) != len(like):
                        raise ValueError(f"{self.cls}.{name} holds {len(like)} values, got {len(held)}")
                    values = [value if type(old) is str else type(old)(value) for value, old in zip(held, like)]
                    if flags == row[3] and all(new == old for new, old in zip(values, like)):
                        continue
                if held is None and flags == row[3]:
                    continue
                if name in self._animated and "+" not in flags:
                    flags = flags[:1] + "+" + flags[1:] if flags[:1] == "A" else "A+" + flags
                out.append(Node("P", name, row[1], row[2], flags, *values))
        out.extend(prop.row() for prop in self.props.values())
        return out

    def record(self) -> Node:
        """the object's record"""
        kind, ending, _ = FILED[self.cls]
        node = Node(kind, Long(self.id), f"{self.name}\x00\x01{ending}", self.sub, block=True)
        node.kids.extend(self.head)
        rows = self.rows()
        if rows:
            node.kids.append(Node("Properties70", kids=rows, block=True))
        node.kids.extend(self.tail)
        return node


class Scene:
    """a file being written: ``made`` its objects in the order they were
    made, ``settings`` the values of its ``GlobalSettings`` that are not the
    default ({name: values}), ``takes`` its takes as ``(name, start,
    stop)`` in the SDK's ticks, ``active`` the name of its current take"""

    def __init__(self):
        self.settings  = {}
        self.takes     = []
        self.active    = ""
        self._links    = {0: []}
        self._objects  = {}
        self._count    = 0
        self._next     = _FIRST_ID
        self._document = self._id()

    def _id(self) -> int:
        self._next += 1
        return self._next

    @property
    def made(self) -> list:
        return list(self._objects.values())

    # ----------------------------------------------------------- objects

    def make(self, cls: str, name: str = "", sub: str = "", late: bool = False) -> Made:
        """a new object of SDK class ``cls``; ``late`` for one the SDK makes
        as it exports (a texture's video), which comes after every other
        where the order objects were made in counts"""
        if cls not in FILED:
            raise ValueError(f"no record is known for the class {cls!r}")
        # the SDK's names end at a NUL
        made = Made(self, self._id(), cls, name.partition("\x00")[0], sub, self._count + (1 << 40 if late else 0))
        self._count += 1
        self._objects[made.id] = made
        return made

    def node(self, name: str) -> Made:
        """a new node (a ``Model``), bare and tied to nothing: its record's
        version, shading and culling, and the two properties a node the SDK
        makes holds off its class's defaults"""
        node = self.make("FbxNode", name, "Null")
        node.head.append(Node("Version", 232))
        node.tail.append(Node("Shading", Char(89)))
        node.tail.append(Node("Culling", "CullingOff"))
        node.set("ScalingMax", 0.0, 0.0, 0.0)
        return node

    def connect(self, source: Made, target, name=None) -> None:
        """``source`` tied to ``target``, or to its property ``name``;
        ``target`` None is the scene's root"""
        self._links.setdefault(0 if target is None else target.id, []).append([source.id, name])

    def disconnect(self, source: Made, target) -> None:
        """every tie of ``source`` to ``target`` undone"""
        held    = self._links.get(0 if target is None else target.id, [])
        held[:] = [link for link in held if link[0] != source.id]

    def sources(self, target, name=False) -> list:
        """the objects tied to ``target`` (None the root), in the order they
        were; with ``name``, those tied to that property (None: to the
        object itself)"""
        by_id = self._objects
        return [
            by_id[source] for source, prop in self._links.get(0 if target is None else target.id, ())
            if name is False or prop == name
        ]

    def attach(self, node: Made, attribute: Made) -> None:
        """``attribute`` made the node's attribute: the one it held is
        untied; a null, a transform's, goes out of the file, as the SDK path
        destroys it, and the file holds what it holds for a node that never
        had one (measured: objects, Definitions and Connections alike); any
        other stays in the file tied to nothing, as the SDK leaves one it
        replaces. The new one is tied last, after the nodes under the node
        (measured); the node's record names its kind"""
        held = self._links.setdefault(node.id, [])
        for at, link in enumerate(held):
            gone = self._objects.get(link[0]) if link[1] is None else None
            if gone is not None and FILED[gone.cls][2] == 0:
                del held[at]
                if gone.cls == "FbxNull":
                    del self._objects[gone.id]
                    self._links.pop(gone.id, None)
                break
        held.append([attribute.id, None])
        node.sub = attribute.sub if attribute.cls == "FbxSkeleton" else _HELD.get(attribute.cls, "Null")
        node.set("DefaultAttributeIndex", 0)

    # ----------------------------------------------------------- records

    def _definitions(self, ordered) -> Node:
        kinds = {}
        for made in ordered:
            kind = FILED[made.cls][0]
            held = kinds.get(kind)
            if held is None:
                kinds[kind] = [1, made.cls]
            else:
                held[0] += 1
        out = Node("Definitions")
        out.add("Version", 100)
        out.add("Count", 1 + len(ordered))
        out.add("ObjectType", "GlobalSettings").add("Count", 1)
        for kind, (count, cls) in kinds.items():
            held = out.add("ObjectType", kind)
            held.add("Count", count)
            rows = defaults.TEMPLATES.get(cls, ())
            if rows:
                held.add("PropertyTemplate", cls).kids.append(
                    Node("Properties70", kids=[Node("P", *row) for row in rows], block=True)
                )
        return out

    def _header(self, filename: str) -> Node:
        year, month, day = (int(x) for x in CREATION_TIME[:10].split("-"))
        hour, minute, second, milli = (int(x) for x in CREATION_TIME[11:].split(":"))
        out = Node("FBXHeaderExtension")
        out.add("FBXHeaderVersion", 1004)
        out.add("FBXVersion",       VERSION)
        out.add("EncryptionType",   0)
        stamp = out.add("CreationTimeStamp")
        for name, value in (
            ("Version", 1000), ("Year", year), ("Month", month), ("Day", day), ("Hour", hour), ("Minute", minute),
            ("Second", second), ("Millisecond", milli),
        ):
            stamp.add(name, value)
        out.add("Creator", creator())
        out.add("OtherFlags").add("TCDefinition", 127)
        info = out.add("SceneInfo", "GlobalInfo\x00\x01SceneInfo", "UserData")
        info.add("Type", "UserData")
        info.add("Version", 100)
        meta = info.add("MetaData")
        meta.add("Version", 100)
        for name in ("Title", "Subject", "Author", "Keywords", "Revision", "Comment"):
            meta.add(name, "")
        rows = [("DocumentUrl", "KString", "Url", "", filename), ("SrcDocumentUrl", "KString", "Url", "", filename)]
        info.kids.append(Node("Properties70", kids=[Node("P", *row) for row in rows + list(_INFO)], block=True))
        return out

    def records(self, filename: str = "") -> list:
        """the file's top records"""
        ordered = sorted(self._objects.values(), key=lambda made: made.order)
        unknown = set(self.settings) - {row[0] for row in _SETTINGS}
        if unknown:
            raise ValueError(f"GlobalSettings holds no property {sorted(unknown)}")
        settings = Node("GlobalSettings")
        settings.add("Version", 1000)
        settings.kids.append(Node("Properties70", block=True, kids=[
            Node("P", *row[:4], *(type(old)(new) for new, old in zip(self.settings[row[0]], row[4:])))
            if row[0] in self.settings else Node("P", *row)
            for row in _SETTINGS
        ]))

        documents = Node("Documents")
        documents.add("Count", 1)
        document = documents.add("Document", Long(self._document), "", "Scene")
        document.kids.append(Node("Properties70", block=True, kids=[
            Node("P", "SourceObject", "object", "", ""),
            Node("P", "ActiveAnimStackName", "KString", "", "", self.active),
        ]))
        document.add("RootNode", Long(0))

        objects = Node("Objects", block=True)
        objects.kids.extend(made.record() for made in sorted(ordered, key=lambda made: FILED[made.cls][2]))

        connections = Node("Connections", block=True)
        for made in [None] + ordered:
            target = 0 if made is None else made.id
            links  = self._links.get(target, ())
            named  = [link for link in links if link[1] is not None]
            for source, _ in links:
                if _ is None:
                    connections.add("C", "OO", Long(source), Long(target))
            if named:
                places = made.places()
                named.sort(key=lambda link: places.get(link[1], len(places)))
                for source, name in named:
                    connections.add("C", "OP", Long(source), Long(target), name)

        takes = Node("Takes")
        takes.add("Current", self.active)
        for name, start, stop in self.takes:
            span = Long(file_ticks(start)), Long(file_ticks(stop))
            take = takes.add("Take", name)
            take.add("FileName",      "".join("_" if letter in " \t" else letter for letter in name) + ".tak")
            take.add("LocalTime",     *span)
            take.add("ReferenceTime", *span)

        return [
            self._header(filename),
            Node("FileId", FILE_ID),
            Node("CreationTime", CREATION_TIME),
            Node("Creator", creator()),
            settings,
            documents,
            Node("References", block=True),
            self._definitions(ordered),
            objects,
            connections,
            takes,
        ]

    def save(self, filename) -> None:
        """the file written to ``filename``, binary, version 7.7"""
        filename = os.fspath(filename)
        write_file(filename, self.records(os.path.abspath(filename)), version=VERSION, closing=CLOSING)
