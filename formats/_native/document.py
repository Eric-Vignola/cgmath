"""
What a binary fbx file's records hold: its objects, their properties and
their connections.

Every object of a file is a record under ``Objects``: its values are an
id, a name followed by ``\\x00\\x01`` and a class, and a subclass; its
properties are the ``P`` records of its ``Properties70`` child. What ties
the objects together is the ``Connections`` record: ``C: "OO", source,
target`` puts one object under another (a node under its parent, a shape on
its node, a cluster in its skin), and ``C: "OP", source, target, name`` ties
one to a property of another (a curve to a channel, a texture to a
material's colour). The id 0 is the scene's root node, which no record
holds.

A property a file leaves out of an object has the value the SDK would give
it (measured, SDK 2020.3): the one of the file's own template of the
object's class (``Definitions`` holds one template a kind of object, of one
class), else the class's own default
(:mod:`cgmath.formats._native.defaults`). :meth:`Obj.row` follows that rule.
"""

from cgmath.formats._native import records

__all__ = ["Document", "Obj", "TICKS_PER_SECOND", "open_document", "sdk_class"]

# the unit of every time a file holds, a second's share
TICKS_PER_SECOND = 46186158000

# an object's kind (its record's name) and subclass -> the SDK class it is
# read as, whose template and defaults are its own
_CLASSES = {
    ("Model", None):                    "FbxNode",
    ("NodeAttribute", "Null"):          "FbxNull",
    ("NodeAttribute", "LimbNode"):      "FbxSkeleton",
    ("NodeAttribute", "Limb"):          "FbxSkeleton",
    ("NodeAttribute", "Root"):          "FbxSkeleton",
    ("NodeAttribute", "Effector"):      "FbxSkeleton",
    ("NodeAttribute", "Camera"):        "FbxCamera",
    ("NodeAttribute", "Light"):         "FbxLight",
    ("NodeAttribute", "LodGroup"):      "FbxLODGroup",
    ("Geometry", "Mesh"):               "FbxMesh",
    ("Geometry", "NurbsCurve"):         "FbxNurbsCurve",
    ("Geometry", "NurbsSurface"):       "FbxNurbsSurface",
    ("Geometry", "TrimNurbsSurface"):   "FbxTrimNurbsSurface",
    ("Geometry", "Boundary"):           "FbxBoundary",
    ("Geometry", "Line"):               "FbxLine",
    ("Geometry", "Shape"):              "FbxShape",
    ("Texture", None):                  "FbxFileTexture",
    ("LayeredTexture", None):           "FbxLayeredTexture",
    ("Video", None):                    "FbxVideo",
    ("AnimationStack", None):           "FbxAnimStack",
    ("AnimationLayer", None):           "FbxAnimLayer",
    ("AnimationCurveNode", None):       "FbxAnimCurveNode",
    ("AnimationCurve", None):           "FbxAnimCurve",
    ("Deformer", "Skin"):               "FbxSkin",
    ("Deformer", "Cluster"):            "FbxCluster",
    ("Deformer", "BlendShape"):         "FbxBlendShape",
    ("Deformer", "BlendShapeChannel"):  "FbxBlendShapeChannel",
    ("Pose", None):                     "FbxPose",
    ("GlobalSettings", None):           "FbxGlobalSettings",
    ("SceneInfo", None):                "FbxDocumentInfo",
}

# a material's shading model, lower case and cut at a NUL -> its class; any
# other is a bare surface material, and a material holding no ShadingModel
# record at all is a Phong (measured)
_MATERIALS = {"phong": "FbxSurfacePhong", "blinn": "FbxSurfacePhong", "lambert": "FbxSurfaceLambert"}

# the kinds whose objects take nothing from the file's template: the SDK
# reads a material's properties off its own rows and its class alone (measured)
_NO_TEMPLATE = frozenset(("Material",))


def sdk_class(kind: str, sub, record=None):
    """the SDK class an object of that kind and subclass is read as, None
    for a kind this table does not know; a material is told by the
    ``ShadingModel`` its ``record`` holds"""
    if kind == "Material":
        held = None if record is None else record.first("ShadingModel")
        if held is None:
            return "FbxSurfaceMaterial" if record is None else "FbxSurfacePhong"
        model = held.values[0] if held.values and type(held.values[0]) is str else ""
        return _MATERIALS.get(model.partition("\x00")[0].lower(), "FbxSurfaceMaterial")
    found = _CLASSES.get((kind, sub))
    return _CLASSES.get((kind, None)) if found is None else found


class Obj:
    """an object of a file: its ``id``, ``name``, ``kind`` (its record's
    name: Model, Geometry, Deformer ...), ``cls`` (the class its name ends
    with: Model, SubDeformer ...), ``sub`` (its subclass: LimbNode, Mesh,
    Cluster ...) and ``record``"""

    __slots__ = ("id", "name", "kind", "cls", "sub", "record", "doc", "_rows", "_class")

    def __init__(self, doc, record, ident, name, cls, sub, kind=None):
        self.doc    = doc
        self.record = record
        self.id     = ident
        self.name   = name
        self.kind   = record.name if kind is None else kind
        self.cls    = cls
        self.sub    = sub
        self._rows  = None
        self._class = False

    @property
    def rows(self) -> dict:
        """{name: [name, type, label, flags, value ...]} of the properties
        the object's own record holds, in the file's order"""
        if self._rows is None:
            held       = self.record.first("Properties70")
            self._rows = {} if held is None else {kid.values[0]: kid.values for kid in held.kids if kid.name == "P"}
        return self._rows

    @property
    def sdk_class(self):
        """the SDK class the object is read as, None for one of no known class"""
        if self._class is False:
            self._class = sdk_class(self.kind, self.sub, self.record)
        return self._class

    def row(self, name: str):
        """the property's row ``[name, type, label, flags, value ...]``: the
        object's own, else the one of the file's template of its class (a
        material takes none), else its class's default; None for a property
        none of them holds"""
        row = self.rows.get(name)
        if row is not None:
            return row
        cls = self.sdk_class
        if cls is None:
            return None
        if self.kind not in _NO_TEMPLATE:
            row = self.doc.template(self.kind, cls).get(name)
            if row is not None:
                return row
        return self.doc.defaults(cls).get(name)

    def get(self, name: str, default=None):
        """the property's value, its first where it holds several (a user
        number holds its value, then its range); ``default`` for a property
        nothing holds, or one holding no value"""
        row = self.row(name)
        return default if row is None or len(row) < 5 else row[4]

    def vector(self, name: str, default=None):
        """the property's first three values as a tuple; ``default`` for a
        property nothing holds"""
        row = self.row(name)
        return default if row is None or len(row) < 7 else (row[4], row[5], row[6])

    def has(self, name: str) -> bool:
        """whether the object's own record holds the property"""
        return name in self.rows

    def flags(self, name: str) -> str:
        """the property's flags (``A`` animatable, ``+`` animated, ``U`` user
        defined, ``H`` hidden, ``L`` and digits locked members), "" for
        none or no such property"""
        row = self.row(name)
        return "" if row is None else row[3]

    # the object's record, by its children
    def first(self, name: str):
        return self.record.first(name)

    def value(self, name: str, default=None):
        return self.record.value(name, default)

    def array(self, name: str):
        return self.record.array(name)

    def __repr__(self):
        return f"<Obj {self.kind} {self.sub!r} {self.name!r}>"


class Document:
    """a binary fbx file as its objects: ``file`` the records
    (:class:`~cgmath.formats._native.records.File`), ``version``,
    ``objects`` every object by id in the file's order, ``by_kind`` the
    objects of each kind in that order.

    An object is one of the file's only where its ``Definitions`` declare
    its kind (an ``ObjectType`` of that name, whatever its case), as the
    SDK reads a file: it passes over every record of a kind they leave
    out, and reads nothing of a file holding no ``Definitions``; its kind
    is then the ``ObjectType``'s own spelling, the first of that name, so
    a ``Model`` declared as ``model`` is no node. Of two records of one id
    the first is the object (measured)."""

    def __init__(self, file):
        self.file      = file
        self.version   = file.version
        self.objects   = {}
        self.by_kind   = {}
        self._into     = None
        self._out      = None
        self._settings = None
        self._temps    = None
        self._spans    = None
        self._defaults = {}
        declared       = {}
        check(file)
        held = file.first("Definitions")
        if held is not None:
            for kid in held.kids:
                if kid.name == "ObjectType" and kid.values and type(kid.values[0]) is str:
                    declared.setdefault(kid.values[0].lower(), kid.values[0])
        held = file.first("Objects")
        if held is not None:
            objects = self.objects
            by_kind = self.by_kind
            spelled = {}
            for record in held.kids:
                values = record.values
                kind   = spelled.get(record.name)
                if kind is None:
                    kind = spelled[record.name] = declared.get(record.name.lower(), False)
                if kind is False or len(values) < 2 or type(values[0]) is not int or values[0] in objects:
                    continue
                name, _, cls  = values[1].partition("\x00\x01")
                name               = name.partition("\x00")[0]  # the SDK's names end at a NUL
                obj                = Obj(self, record, values[0], name, cls, values[2] if len(values) > 2 else "", kind)
                objects[values[0]] = obj
                found              = by_kind.get(kind)
                if found is None:
                    by_kind[kind] = [obj]
                else:
                    found.append(obj)

    # ------------------------------------------------------- connections

    def _link(self) -> None:
        into = {}
        out  = {}
        held = self.file.first("Connections")
        if held is not None:
            for record in held.kids:
                values = record.values
                if len(values) < 3:
                    continue
                kind = values[0]
                if kind == "OO":
                    name = None
                elif kind == "OP":
                    name = values[3] if len(values) > 3 else None
                else:
                    # a property tied to an object or to a property: none read here
                    continue
                source = values[1]
                target = values[2]
                found  = into.get(target)
                if found is None:
                    into[target] = [(source, name)]
                else:
                    found.append((source, name))
                found = out.get(source)
                if found is None:
                    out[source] = [(target, name)]
                else:
                    found.append((target, name))
        self._into = into
        self._out  = out

    def sources(self, target, kind=None, sub=None, name=None) -> list:
        """the objects connected to ``target`` (an :class:`Obj`, or an id: 0
        is the scene's root), in the file's order: under it with ``name``
        None, on its property of that name otherwise; those of a ``kind``
        and a ``sub`` class where given. An id no object holds is passed
        over"""
        if self._into is None:
            self._link()
        ident   = target if type(target) is int else target.id
        objects = self.objects
        out     = []
        for source, held in self._into.get(ident, ()):
            if held != name:
                continue
            obj = objects.get(source)
            if obj is None or (kind is not None and obj.kind != kind) or (sub is not None and obj.sub != sub):
                continue
            out.append(obj)
        return out

    def targets(self, source, kind=None, sub=None) -> list:
        """[(object, property name or None)] of what ``source`` is connected
        to, in the file's order; those of a ``kind`` and a ``sub`` class
        where given. The scene's root (id 0) comes as None"""
        if self._out is None:
            self._link()
        ident   = source if type(source) is int else source.id
        objects = self.objects
        out     = []
        for target, name in self._out.get(ident, ()):
            obj = objects.get(target)
            if obj is None and target != 0:
                continue
            if obj is None and (kind is not None or sub is not None):
                continue
            if obj is not None and ((kind is not None and obj.kind != kind) or (sub is not None and obj.sub != sub)):
                continue
            out.append((obj, name))
        return out

    def on_properties(self, target) -> dict:
        """{property name: [objects]} of what is connected to ``target``'s
        properties, in the file's order"""
        if self._into is None:
            self._link()
        ident   = target if type(target) is int else target.id
        objects = self.objects
        out     = {}
        for source, name in self._into.get(ident, ()):
            if name is None:
                continue
            obj = objects.get(source)
            if obj is not None:
                out.setdefault(name, []).append(obj)
        return out

    # ---------------------------------------------------------- defaults

    def template(self, kind: str, cls: str) -> dict:
        """{name: row} of the file's own template for the objects of
        ``kind``, {} where it holds none or one of another class than
        ``cls``"""
        if self._temps is None:
            temps = {}
            held  = self.file.first("Definitions")
            if held is not None:
                for record in held.kids:
                    if record.name != "ObjectType" or not record.values:
                        continue
                    for template in record.all("PropertyTemplate"):
                        rows = template.first("Properties70")
                        temps[(record.values[0], template.values[0] if template.values else None)] = (
                            {} if rows is None else {kid.values[0]: kid.values for kid in rows.kids if kid.name == "P"}
                        )
            self._temps = temps
        return self._temps.get((kind, cls), _NONE)

    def defaults(self, cls: str) -> dict:
        """{name: row} of an SDK class's own default properties"""
        found = self._defaults.get(cls)
        if found is None:
            found = self._defaults[cls] = _class_defaults(cls)
        return found

    # ---------------------------------------------------------- settings

    @property
    def settings(self) -> Obj:
        """the file's global settings as an object: its axes, unit and time mode"""
        if self._settings is None:
            record = self.file.first("GlobalSettings")
            if record is None:
                record = records.File(_EMPTY).kids[0]
            self._settings = Obj(self, record, -1, "GlobalSettings", "GlobalSettings", "")
        return self._settings

    def roots(self) -> list:
        """the nodes right under the scene's root, in the file's order"""
        return self.sources(0, kind="Model")

    # -------------------------------------------------------------- time

    @property
    def converts(self) -> bool:
        """whether the file counts its times in a file's ticks,
        46,186,158,000 a second, which the SDK turns into its own on
        reading (:func:`cgmath.formats._native.keys.sdk_ticks`): every file
        but one that says otherwise, and one of version 7.6, whose ticks the
        SDK reads as its own whatever its header says. A file says otherwise
        in its header (measured at every version read): a header of version
        1004 or more holding an ``OtherFlags`` record whose ``TCDefinition``
        is not the integer 127 (a double 127.0 is not), or that holds none,
        counts the SDK's ticks as they are; an older header, one with no
        ``OtherFlags``, and a file with no header count a file's ticks"""
        if self.version == 7600:
            return False
        head = self.file.first("FBXHeaderExtension")
        if head is None:
            return True
        version = head.value("FBXHeaderVersion")
        if type(version) is not int or version < 1004:
            return True
        flags = head.first("OtherFlags")
        if flags is None:
            return True
        held = flags.value("TCDefinition")
        return type(held) is int and held == 127

    def ticks(self, time):
        """a time of the file, or an array of them, in the SDK's ticks"""
        from cgmath.formats._native.keys import sdk_ticks

        return sdk_ticks(time) if self.converts else time

    @property
    def spans(self) -> dict:
        """{take name: (start, stop)} of the ``Takes`` section, in the
        SDK's ticks, the first entry of each name: the span the SDK gives
        the first stack of that name, over the stack's own"""
        if self._spans is None:
            spans = {}
            held  = self.file.first("Takes")
            if held is not None:
                for take in held.all("Take"):
                    local = take.first("LocalTime")
                    if take.values and local is not None and len(local.values) >= 2:
                        spans.setdefault(take.values[0], (self.ticks(int(local.values[0])), self.ticks(int(local.values[1]))))
            self._spans = spans
        return self._spans

    @property
    def active_take(self) -> str:
        """the name of the take the file marks as the one playing, "" for none"""
        held = self.file.first("Documents")
        if held is not None:
            for record in held.all("Document"):
                rows = record.first("Properties70")
                for row in () if rows is None else rows.kids:
                    if row.values and row.values[0] == "ActiveAnimStackName" and len(row.values) > 4:
                        return str(row.values[4])
        return ""

    def __repr__(self):
        return f"<Document version {self.version}, {len(self.objects)} objects>"


_NONE = {}

# the defaults of each SDK class, {name: row}, built the first time it is asked for
_CLASS_ROWS = {}


def _class_defaults(cls: str) -> dict:
    found = _CLASS_ROWS.get(cls)
    if found is None:
        from cgmath.formats._native import defaults

        rows  = {row[0]: list(row) for row in defaults.TEMPLATES.get(cls, ())}
        extra = defaults.EXTRA_DEFAULTS.get(cls, {})
        for name, value in extra.items():
            if name in rows:
                continue
            # None: a property holding no value, a compound or a reference to an object
            held       = [] if value is None else list(value) if isinstance(value, (tuple, list)) else [value]
            rows[name] = [name, "", "", ""] + held
        found = _CLASS_ROWS[cls] = rows
    return found


# a file holding an empty GlobalSettings record, for a file holding none
_EMPTY = records.to_bytes([records.Node("GlobalSettings")])


# how a message names a value of the header's FBXVersion that is no 32 or 64-bit int
_KINDS = {
    records.Short: "a 16-bit int",
    records.Byte:  "a byte",
    records.Char:  "a byte",
    records.Float: "a 32-bit float",
    float: "a double",
    str:   "a string",
    bytes: "raw bytes",
}


def check(file) -> None:
    """
    :class:`~cgmath.formats._native.records.FbxFormatError` for a binary
    file (a :class:`~cgmath.formats._native.records.File`) the SDK reads
    nothing of, in cgmath's own words, with what is wrong (measured, SDK
    2020.3); both backends ask it before a read. In this order:

    - a record that runs outside the list it is in, or holds a value of a
      type of no number known, at any depth
      (:meth:`~cgmath.formats._native.records.File.parse`; "File is
      corrupted");
    - a header (the first ``FBXHeaderExtension``) whose first
      ``FBXVersion`` holds another version than the file's first bytes, or
      holds it as no 32 or 64-bit int, or is not there ("None of the
      registered readers can process the file"; a 64-bit int is read to its
      low 32 bits). A file holding no header at all is read;
    - a file whose first ``FileId`` is no 16 raw bytes, whose first
      ``CreationTime`` is no string, or is one the SDK reads as no time,
      or whose 16 bytes after its last record are not the ones the two
      make (:func:`~cgmath.formats._native.records.closing_of`), or are
      cut short ("File is corrupted").
    """
    file.parse()
    head = file.first("FBXHeaderExtension")
    if head is not None:
        held = head.first("FBXVersion")
        said = held.thaw().values[0] if held is not None and held.values else None
        if type(said) not in (int, records.Long) or said & 0xFFFFFFFF != file.version:
            if said is None:
                named = "no version"
            elif type(said) in (int, records.Long):
                named = f"version {said}"
            else:
                named = f"version {said!r} as {_KINDS.get(type(said), type(said).__name__)}"
            raise records.FbxFormatError(
                f"the file's header names {named}, its first bytes version {file.version}: no fbx reader takes it"
            )
    held  = file.first("FileId")
    ident = held.values[0] if held is not None and held.values else None
    if type(ident) is not bytes or len(ident) != 16:
        raise records.FbxFormatError("the file holds no FileId of 16 raw bytes: no fbx reader takes it")
    held = file.first("CreationTime")
    time = held.values[0] if held is not None and held.values else None
    if type(time) is not str:
        raise records.FbxFormatError("the file holds no CreationTime string: no fbx reader takes it")
    want = records.closing_of(ident, time)
    if want is None:
        raise records.FbxFormatError(f"the file's CreationTime {time!r} is no time: no fbx reader takes it")
    if len(file.closing) < 16:
        raise records.FbxFormatError(
            f"the file ends {len(file.closing)} bytes after its records, short of the 16 its FileId and CreationTime "
            "make: no fbx reader takes it"
        )
    if file.closing != want:
        raise records.FbxFormatError(
            "the 16 bytes after the file's records are not the ones its FileId and CreationTime make: no fbx reader "
            "takes it"
        )


def open_document(path) -> Document:
    """the binary fbx file at ``path`` as a :class:`Document`;
    :class:`~cgmath.formats._native.records.FbxFormatError` for a file that
    is none, of a version outside 7100 to 7700, or one the SDK reads nothing
    of (:func:`check`)"""
    return Document(records.read_file(path))
