"""
What a binary fbx file holds that cgmath does not read and ``save_fbx``
would not write, counted from its records: the twin of
``cgmath.formats._load.unread``, which counts the same on the SDK's scene,
in the same words and to the same numbers.

The twin walks every object of the scene: the records under ``Objects``
the SDK makes an object of, its own root node and evaluator, and the global
settings, whose properties are the rows of the top record
``GlobalSettings``. The SDK reads a record under ``Objects`` where
``Definitions`` holds an ``ObjectType`` of its kind (the record's name),
told apart ignoring case, and as the class that type names, spelled as the
first one of that name spells it: a kind it does not spell as an SDK class
is read as a bare FbxObject, which counts no more than its user
properties. The type ``Character`` (a HumanIK character's, whose record is
a ``Constraint``) stands for ``Constraint`` where no type of that kind is
there in any case. The class is told by the subclass, the record's third
value, matched as spelled (:data:`_KINDS`, :data:`_SUBCLASSES`); of
several records of one id the SDK reads the first.
What is counted, and how a file holds it:

- a constraint: a ``Constraint`` of any subclass but ``Character``
  ("Parent-Child", "Aim", "Position From Positions", "Rotation From
  Rotations", "Scale From Scales", "Single Chain IK"; another is a bare
  FbxConstraint, which counts too). Its ``Type`` child plays no part;
- a HumanIK character: a ``Constraint`` of subclass ``Character``, and a
  ``Pose`` of subclass ``CharacterPose`` holding its pose in a
  ``PoseScene`` child (an FbxCharacterPose, whose class name begins with
  the twin's "FbxCharacter"); a character pose with no ``PoseScene`` is no
  object;
- a display layer: a ``CollectionExclusive`` of subclass ``DisplayLayer``;
  a selection set: a ``Collection`` of subclass ``SelectionSet`` (its
  members, ``SelectionNode`` records, are not);
- a LOD group: a ``NodeAttribute`` of subclass ``LodGroup``;
- a rest pose: a ``Pose`` of subclass ``RestPose``. The subclass tells a
  bind pose (``BindPose``) from a rest pose whatever its ``Type`` child
  says; a pose of any other subclass is no object;
- a keyed animation layer after a take's first: for each animation stack,
  the animation layers put under it (``C: "OO"``) that an animation curve
  node is put under, past the first;
- a user property: a ``P`` row of an object's ``Properties70`` whose flags
  hold ``U``, on any object but those of the twin's ``_NO_USER`` classes (a
  node, a cluster, an animation curve, curve node, layer or stack), and on
  the global settings, which also take the rows of every ``GlobalSettings``
  record under ``Objects``. A row makes a property only where its label or
  type names a data type
  (:func:`~cgmath.formats._native.datatypes.data_type`), and a row named
  ``parent|child`` only where its parent is a property already, made by a
  row before it or one of the object's class; a row of a name met before
  makes no other property, and the flags are the last row's. A layered
  texture holding no ``LayeredTexture`` child makes no property of its
  rows, nor does a template of ``Definitions``.

The twin lists what it counts in the order of the last object that adds to
each, as it walks the scene's objects, then the rest poses, then the keyed
layers. The scene holds its root node, its evaluator and the global
settings first, then the objects of the file by kind, each kind's in the
file's order: node attributes, nodes, materials, procedural textures,
textures and videos, whatever ``Definitions`` says; then every other kind
in the order of its ``ObjectType`` there; constraints and HumanIK
characters last (measured: ``Definitions`` and ``Objects`` reversed and
shuffled, on scenes of every kind above).

Measured with SDK 2020.3.10 on scenes built through it (constraints of
each kind, characters and character poses, display layers, selection sets,
a LOD group, rest and bind poses, stacks of several keyed layers, user
properties on objects of 43 classes, objects tied to nothing, which the
scene holds) and on their records changed by hand: kinds and subclasses
the SDK does not know, in other cases, with and without their
``ObjectType``, poses of every subclass and ``Type``, rows of every flag,
type and hierarchy, records of a repeated id, files holding no
``Definitions``. A ``VertexCacheDeformer`` holding no ``Version`` child
makes the SDK crash: no count was taken of one.
"""

from cgmath.formats._native import datatypes, document

__all__ = ["unread"]

# a kind as Definitions spells it -> the SDK class its records are read as,
# None for no object; FbxObject for a kind not here. Of a material only its
# being no node is told here
_KINDS = {
    "AnimationCurve":       "FbxAnimCurve",
    "AnimationCurveNode":   "FbxAnimCurveNode",
    "AnimationLayer":       "FbxAnimLayer",
    "AnimationStack":       "FbxAnimStack",
    "Audio":                "FbxAudio",
    "AudioLayer":           "FbxAudioLayer",
    "BindingOperator":      "FbxBindingOperator",
    "BindingTable":         "FbxBindingTable",
    "Cache":                "FbxCache",
    "Collection":           "FbxCollection",
    "CollectionExclusive":  "FbxObject",
    "Constraint":           "FbxConstraint",
    "ControlSetPlug":       None,
    "Deformer":             "FbxDeformer",
    "Document":             "FbxDocument",
    "Geometry":             "FbxGeometry",
    "GeometryWeightedMap":  "FbxGeometryWeightedMap",
    "GlobalSettings":       "FbxGlobalSettings",
    "Implementation":       "FbxImplementation",
    "LayeredTexture":       "FbxLayeredTexture",
    "Material":             "FbxSurfaceMaterial",
    "Model":                "FbxNode",
    "NodeAttribute":        "FbxNodeAttribute",
    "Pose":                 None,
    "ProceduralTexture":    "FbxProceduralTexture",
    "Scene":                "FbxScene",
    "SceneInfo":            None,
    "SceneReference":       None,
    "SelectionNode":        "FbxSelectionNode",
    "Texture":              "FbxFileTexture",
    "Thumbnail":            "FbxThumbnail",
    "Video":                "FbxVideo",
}

# (kind, subclass) -> the SDK class, for the subclasses read as another
# class than their kind's, or as none (None)
_SUBCLASSES = {
    ("Collection", "SelectionSet"):           "FbxSelectionSet",
    ("CollectionExclusive", ""):              "FbxCollectionExclusive",
    ("CollectionExclusive", "DisplayLayer"):  "FbxDisplayLayer",
    ("Constraint", "Character"):              "FbxCharacter",
    ("ControlSetPlug", "ControlSetPlug"):     "FbxControlSetPlug",
    ("Deformer", "Cluster"):                  "FbxCluster",
    ("Geometry", "Nurb"):                     None,
    ("NodeAttribute", "LodGroup"):            "FbxLODGroup",
    ("Pose", "BindPose"):                     "FbxPose",
    ("Pose", "CharacterPose"):                "FbxCharacterPose",
    ("Pose", "RestPose"):                     "FbxPose",
}

# the kinds the SDK's scene holds ahead of the others, in this order, and
# the one it holds after them; the others go in the order of Definitions
_FIRST = {"nodeattribute": 0, "model": 1, "material": 2, "proceduraltexture": 3, "texture": 4, "video": 5}
_LAST  = "constraint"

_USERS = (
    "user property on a shape, a material or another object that is no node",
    "user properties on shapes, materials or other objects that are no nodes",
)
_RESTS  = ("rest pose", "rest poses")
_LAYERS = ("keyed animation layer after a take's first", "keyed animation layers after a take's first")


def _spellings(file) -> dict:
    """{kind in lower case: the kind as the first ObjectType of that name
    spells it}; None for a file holding no Definitions"""
    held = file.first("Definitions")
    if held is None:
        return None
    out  = {}
    hiks = False
    for record in held.kids:
        if record.name == "ObjectType" and record.values and type(record.values[0]) is str:
            name = record.values[0]
            if name == "Character":
                hiks = True
            else:
                out.setdefault(name.lower(), name)
    if hiks:
        # the type of a HumanIK character, whose record is a Constraint: where
        # no type of that kind comes before or after it
        out.setdefault("constraint", "Constraint")
    return out


def _read_as(spelling: str, sub, record):
    """the SDK class a record of a kind so spelled and that subclass is read
    as, None for no object"""
    key = (spelling, sub)
    if key in _SUBCLASSES:
        found = _SUBCLASSES[key]
        if found == "FbxCharacterPose" and record.first("PoseScene") is None:
            return None
        return found
    return _KINDS.get(spelling, "FbxObject")


def _objects(file, spellings: dict) -> list:
    """[(id, class, spelling, subclass, record)] of the records under
    ``Objects`` the SDK makes an object of, in the file's order"""
    held = file.first("Objects")
    if held is None or spellings is None:
        return []
    seen = set()
    out  = []
    for record in held.kids:
        values = record.values
        if len(values) < 2 or type(values[0]) is not int or values[0] in seen:
            continue
        kind     = record.name.lower()
        spelling = spellings.get(kind)
        if spelling is None:
            continue
        seen.add(values[0])
        sub = values[2] if len(values) > 2 else ""
        cls = _read_as(spelling, sub, record)
        if cls is not None:
            out.append((values[0], cls, spelling, sub, record))
    return out


def _scene_order(objects: list, spellings: dict) -> list:
    """``objects`` (:func:`_objects`) in the order the SDK's scene holds
    them: the kinds of :data:`_FIRST` in that order, then the other kinds in
    the order of ``spellings`` (Definitions'), :data:`_LAST` after them;
    each kind's objects in the file's order"""
    rank = {kind: at for at, kind in enumerate(spellings or ())}

    def place(item):
        at, held = item
        kind = held[2].lower()
        if kind in _FIRST:
            return 0, _FIRST[kind], at
        if kind == _LAST:
            return 2, 0, at
        return 1, rank.get(kind, len(rank)), at

    return [held for _, held in sorted(enumerate(objects), key=place)]


def _users(doc, cls: str, spelling: str, sub, records) -> int:
    """how many user properties the SDK makes of the rows of an object's
    records, read in turn"""
    made = {}
    for record in records:
        held = record.first("Properties70")
        if held is None:
            continue
        for row in held.kids:
            values = row.values
            if row.name != "P" or len(values) < 4 or type(values[0]) is not str:
                continue
            name = values[0]
            if name not in made:
                if datatypes.data_type(values[1], values[2]) is None:
                    continue
                parent, bar, _ = name.rpartition("|")
                if bar and parent not in made and parent not in doc.defaults(
                    document.sdk_class(spelling, sub, record) or cls
                ):
                    continue
            made[name] = values[3]
    return sum(1 for flags in made.values() if type(flags) is str and "U" in flags)


def _links(file) -> dict:
    """{target id: [source ids]} of the file's ``C: "OO"`` connections"""
    into = {}
    held = file.first("Connections")
    if held is not None:
        for record in held.kids:
            values = record.values
            if len(values) >= 3 and values[0] == "OO":
                into.setdefault(values[2], []).append(values[1])
    return into


def unread(doc) -> dict:
    """
    {what: how many} of what a file holds that cgmath does not read and
    ``save_fbx`` would not write, in the words of
    ``cgmath.formats._load.unread``: constraints, HumanIK characters,
    display layers, selection sets, LOD groups, rest poses, keyed animation
    layers after a take's first, and user properties on anything but a
    node. ``doc`` is the file's
    :class:`~cgmath.formats._native.document.Document`; {} for a file
    holding none.
    """
    # the twin's own tables, imported here as read.py imports from _load
    from cgmath.formats._load import _NO_USER, _UNREAD

    found = {}

    def count(one: str, many: str, by: int = 1) -> None:
        held                              = found.pop(one, 0) + found.pop(many, 0) + by
        found[one if held == 1 else many] = held

    file      = doc.file
    spellings = _spellings(file)
    objects   = _scene_order(_objects(file, spellings), spellings)
    settings  = [doc.settings.record] + [held[4] for held in objects if held[1] == "FbxGlobalSettings"]
    users     = _users(doc, "FbxGlobalSettings", "GlobalSettings", "", settings)
    if users:
        count(*_USERS, users)
    by_class = {}
    rests    = 0
    for ident, cls, spelling, sub, record in objects:
        if cls == "FbxGlobalSettings":
            continue
        by_class.setdefault(cls, set()).add(ident)
        for prefix, one, many in _UNREAD:
            if cls.startswith(prefix):
                count(one, many)
        if cls not in _NO_USER and (cls != "FbxLayeredTexture" or record.first("LayeredTexture") is not None):
            users = _users(doc, cls, spelling, sub, [record])
            if users:
                count(*_USERS, users)
        if cls == "FbxPose" and sub == "RestPose":
            rests += 1
    if rests:
        count(*_RESTS, rests)
    into   = _links(file)
    layers = by_class.get("FbxAnimLayer", set())
    nodes  = by_class.get("FbxAnimCurveNode", set())
    for ident, cls, *_ in objects:
        if cls == "FbxAnimStack":
            under = {layer for layer in into.get(ident, ()) if layer in layers}
            keyed = sum(1 for layer in under if any(node in nodes for node in into.get(layer, ())))
            if keyed > 1:
                count(*_LAYERS, keyed - 1)
    return found
