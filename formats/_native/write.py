"""
A binary fbx file written from cgmath's own data, by cgmath alone: the twin
of what ``cgmath.formats.save_fbx`` does through the Autodesk SDK once its
arguments are checked, step for step, so the file holds the records the
SDK's exporter writes for the same data
(:mod:`cgmath.formats._native.scene` says how a file is laid out).

    from cgmath.formats._native import write
    write.save(filename, written=hierarchy, clip=clips, meshes=meshes, ...)

``save`` takes what ``save_fbx`` holds after its checks: ``written`` the
nodes that go into the file (the hierarchy, or the active take's first
frame), ``clip`` a ClipList or None, ``hierarchy`` the bind pose a skin
comes with, and each list of shapes or None. The nodes, their user defined
attributes and the takes are written here and in
:mod:`~cgmath.formats._native.write_takes`; each kind of shape by its own
module, ``write_mesh``, ``write_material``, ``write_morph``,
``write_skin``, ``write_view`` and ``write_nurbs``, loaded when a file
holds one.

What the node writing mirrors (``cgmath.formats.fbx.FbxExporter.add_skeleton``):
every node a ``Model`` made after its parent, a joint's attribute a limb
node (``FbxSkeleton``), a transform's and a locator's an ``FbxNull`` told
apart by its look; rotation active and the inherit type on every node, a
joint orient as the pre rotation, the rotate axis as the inverse post
rotation, the scale as Maya's evaluation holds it; the user defined
attributes as properties flagged user defined, and cgmath's own hidden
properties after them.
"""

import logging
import os
import re

import numpy as np

from cgmath.formats._native.scene import Scene

__all__ = ["save", "write_nodes"]

# the fbx writer's logger: its warnings and save_fbx's are one stream
LOGGER = logging.getLogger("cgmath.formats.fbx")

# the hidden properties cgmath keeps on a node, as cgmath.formats.fbx.FbxExporter names them
USER_ATTR_SPECS = "cgmath:userAttributes"
ROTATE_AXIS     = "cgmath:rotateAxis"
NEGATIVE_ZEROS  = "cgmath:negativeZeros"
RADIUS          = "cgmath:radius"
DRAW_STYLE      = "cgmath:drawStyle"

# a rotate order of cgmath's, Maya's, as the number of the SDK's EFbxRotationOrder
_ROTATE_ORDERS = {0: 0, 1: 2, 2: 4, 3: 1, 4: 3, 5: 5}

# a user defined attribute's type -> the name of the data type its property
# is written as, the types Maya's own FBX plugin writes
# (cgmath.formats.fbx.FbxExporter._USER_ATTR_TYPE_MAP)
_USER_TYPES = {
    "string":       "KString",
    "stringArray":  "KString",
    "bool":         "Bool",
    "short":        "Short",
    "int":          "Integer",
    "long":         "Integer",
    "byte":         "UByte",
    "char":         "Byte",
    "enum":         "Enum",
    "float":        "Number",
    "double":       "Number",
    "doubleAngle":  "Number",
    "doubleLinear": "Number",
    "double3":      "Vector",
    "float3":       "Vector",
}


def post_rotation(rotate_axis) -> tuple:
    """the post rotation a node of ``rotate_axis`` is written with, in
    degrees: fbx composes it as its inverse, so the xyz angles of the
    rotation that undoes it, as the SDK's ``FbxAMatrix.Inverse().GetR()``
    gives them, to the bit"""
    from cgmath.formats._native.read import inverse_angles

    return inverse_angles(rotate_axis)


def _user_properties(item, skipped) -> tuple:
    """a node's user defined attrs as fbx properties, nothing written yet:
    ``([(name, data type, values, enum fields, keyable), ...], specs)``,
    ``specs`` the json of the attrs' specs for USER_ATTR_SPECS, or None.
    What has no fbx type is counted in ``skipped``. The twin of
    ``FbxExporter._user_properties``.

    Raises ValueError when a string is not plain ASCII, or a spec does not
    go to json.
    """
    from cgmath.formats.fbx import _ascii_json, _ascii_read_back, _kept_spec, _user_property_value
    from cgmath.hierarchy.hierarchy import _FLOAT_TYPES, _compound_children, _enum_fields

    attrs = item.user_defined_attributes or {}
    # a double3 or float3 is one vector of its three children, as Maya's own
    # FBX plugin writes it; any other compound's children go on their own
    vectors = {}
    for name, spec in attrs.items():
        if spec.get("attributeType") not in ("double3", "float3") or spec.get("multi"):
            continue
        children = _compound_children(attrs, name)
        if len(children) == 3 and all(
            attrs[child].get("attributeType") in _FLOAT_TYPES
            and attrs[child].get("value") is not None
            and not attrs[child].get("multi")
            for child in children
        ):
            vectors[name] = children
    held  = {child for children in vectors.values() for child in children}
    props = []
    specs = {}
    for name, spec in attrs.items():
        if name in held:
            continue
        if "attributeType" in spec:
            attr_type = spec["attributeType"]
        else:
            attr_type = spec["dataType"]
        dtype = _USER_TYPES.get(attr_type)
        value = spec.get("value")
        if attr_type in ("double3", "float3") and name not in vectors:
            dtype = None
        # skip what Maya's own FBX plugin does not write either: unmapped
        # types, multi attrs and compound parents (no value). a string
        # with no value, as Maya leaves one it has not set, is written empty
        if spec.get("multi"):
            attr_type = f"{attr_type}[]"
        unset = value is None and name not in vectors
        if dtype is None or spec.get("multi") or (unset and attr_type not in ("string", "stringArray")):
            skipped[attr_type] = skipped.get(attr_type, 0) + 1
            continue
        if isinstance(value, str) and not value.isascii():
            # the first character that is not, the string can be long
            at = re.search(r"[^\x00-\x7f]", value).start()
            raise ValueError(
                f"user defined attr {item.name}.{name} can't be written to fbx: "
                f"its character {value[at]!r} (U+{ord(value[at]):04X}) at index "
                f"{at} is not plain ASCII, the only text the FBX SDK takes"
            )
        # the spec comes back as it is, its value from the property, but
        # for one the property can't give back: no value, an enum value that
        # is no field's index, what an ASCII .fbx changes
        fields = []
        keep   = unset
        if name in vectors:
            written = tuple(float(attrs[child]["value"]) for child in vectors[name])
        else:
            written = _user_property_value(spec, value)
            keep    = keep or _ascii_read_back(written, attr_type) != written
            written = (written,)
        if attr_type == "enum":
            pairs  = _enum_fields(spec.get("enumName", ""))
            fields = [field for field, _ in pairs]
            keep   = keep or value not in [index for _, index in pairs]
        props.append((name, dtype, written, fields, bool(spec.get("keyable"))))
        # a child of a compound left out comes back on its own
        specs[name] = _kept_spec(spec, keep)
        specs[name].pop("parent", None)
        for child in vectors.get(name, ()):
            number       = attrs[child]["value"]
            kind         = attrs[child]["attributeType"]
            specs[child] = _kept_spec(attrs[child], _ascii_read_back(number, kind) != number)
    if not specs:
        return props, None
    try:
        return props, _ascii_json(specs)
    except TypeError as error:
        raise ValueError(f"the user defined attrs of {item.name} can't be written to fbx: {error}") from None


def write_nodes(scene, skeleton) -> dict:
    """every node of ``skeleton`` added to the scene, each after its
    parent, whatever order the component lists them in; a node whose parent
    it leaves out hangs from the scene root. ``{id(item): its node}``. The
    twin of ``FbxExporter.add_skeleton``, which says what is written and
    why; the same warnings are logged.

    Raises ValueError, before anything is added, when a user defined string
    attr is not plain ASCII or a node's user defined attr specs do not go
    to json.
    """
    from cgmath.formats.fbx import _negative_zeros
    from cgmath.hierarchy import SUPPORTED_NODE_TYPES
    from cgmath.hierarchy.hierarchy import TransformList, _fbx_maya_scale

    # user defined attrs with no fbx data type, and nodes that can't be
    # exported (constraints, ikHandles, etc.), skipped along with what is
    # under them, and reported once
    skipped       = {}
    skipped_nodes = {}
    dropped       = set()
    members       = list(skeleton)
    items         = [members[i] for i in TransformList._owning_parent_first(members, within=True)]

    # every node's user defined attrs are worked out first, so one that
    # can't be written raises before anything is added
    kept = []
    for item in items:
        supported = item.node_type in SUPPORTED_NODE_TYPES
        if not supported or id(item.get_parent()) in dropped:
            dropped.add(id(item))
            skipped_nodes[item.node_type] = skipped_nodes.get(item.node_type, 0) + 1
            continue
        kept.append((item, _user_properties(item, skipped)))

    made = {}
    for item, (props, specs) in kept:
        node = made[id(item)] = scene.node(item.name)
        node.set("Lcl Translation", *(float(x) for x in item.translate))
        node.set("Lcl Rotation",    *(float(x) for x in item.rotate))
        node.set("Lcl Scaling",     *(float(x) for x in _fbx_maya_scale(item.scale)))
        node.set("RotationOrder",   _ROTATE_ORDERS[int(item.rotate_order)])
        node.set("RotationActive",  1)
        node.set("InheritType",     2 if item.segment_scale_compensate else 1)
        # a parent the export leaves out makes the node a root
        scene.connect(node, made.get(id(item.get_parent())))
        orient = item.joint_orient if item.node_type == "joint" else (0.0, 0.0, 0.0)
        node.set("PreRotation", *(float(x) for x in orient))
        node.set("PostRotation", *post_rotation(item.rotate_axis))

        attribute = None
        if item.node_type == "joint":
            attribute = scene.make("FbxSkeleton", sub="LimbNode")
            attribute.tail.append(_type_flags("Skeleton"))
        elif item.node_type == "transform":
            attribute = scene.make("FbxNull", sub="Null")
            attribute.tail.append(_type_flags("Null"))
            attribute.set("Look", 0)
        elif item.node_type == "locator":
            attribute = scene.make("FbxNull", sub="Null")
            attribute.tail.append(_type_flags("Null"))
            attribute.set("Look", 1)

        for name, dtype, values, fields, keyable in props:
            node.add(name, dtype, *values, user=True, animatable=keyable, fields=fields)
        # not flagged user defined: Maya's importer makes no attr of it
        if specs is not None:
            node.add(USER_ATTR_SPECS, "KString", specs)
        if np.any(np.signbit(item.rotate_axis) | (np.asarray(item.rotate_axis) != 0.0)):
            node.add(ROTATE_AXIS, "Vector", *(float(x) for x in item.rotate_axis))
        # a vector of zeros is left out, -0.0 among them, which then reads
        # 0.0: which of them are -0.0
        signs = _negative_zeros(item)
        if signs:
            node.add(NEGATIVE_ZEROS, "KString", signs)

        node.set("Visibility", 1.0 if item.visibility else 0.0)
        if item.node_type == "joint":
            radius = float(item.radius)
            attribute.set("Size", radius * (100.0 / 3.0))
            node.set("Show", int(int(item.draw_style) != 2))
            if radius * (100.0 / 3.0) * 3.0 / 100.0 != radius:
                node.add(RADIUS, "Number", radius)
            if int(item.draw_style) not in (0, 2):
                node.add(DRAW_STYLE, "Integer", int(item.draw_style))
        elif item.node_type == "locator":
            node.set("Show", int(bool(item.visibility)))
        if attribute is not None:
            scene.attach(node, attribute)

    if skipped_nodes:
        counts = ", ".join(f"{v} {k}" for k, v in sorted(skipped_nodes.items()))
        LOGGER.warning(f"skipped nodes that can't be exported: {counts}")
    if skipped:
        counts = ", ".join(f"{v} {k}" for k, v in sorted(skipped.items()))
        LOGGER.warning(f"skipped user defined attrs with no fbx type: {counts}")
    LOGGER.info(f"added skeleton: {skeleton}")
    return made


def _type_flags(name: str):
    from cgmath.formats._native.records import Node

    return Node("TypeFlags", name)


def index(node, place: int) -> None:
    """the node's place in the hierarchy's list, kept on it (``_write._index``)"""
    from cgmath.formats._write import ORDER_PROPERTY

    node.add(ORDER_PROPERTY, "Integer", int(place))


def save(
    filename,
    written   = None,
    clip      = None,
    hierarchy = None,
    meshes    = None,
    uvs       = None,
    skins     = None,
    cameras   = None,
    lights    = None,
    materials = None,
    morphs    = None,
    curves    = None,
    surfaces  = None,
) -> None:
    """the file written, binary, from what ``save_fbx`` holds once its
    arguments are checked; see the module's notes"""
    scene = Scene()
    nodes = []
    if written is not None:
        made  = write_nodes(scene, written)
        nodes = [made[id(node)] for node in written]
    for place, node in enumerate(nodes):
        index(node, place)
    if clip is not None:
        from cgmath.formats._native import write_takes

        write_takes.write_takes(scene, nodes, clip)
    by_uuid = {node.uuid: made for node, made in zip(written, nodes)} if written is not None else {}
    # the nodes made for shapes that hang from no node of the hierarchy, by the shape's uuid
    made = {}
    if meshes is not None:
        from cgmath.formats._native import write_mesh

        shapes = {}
        for mesh in meshes:
            node, shape = write_mesh.write_mesh(scene, mesh, by_uuid.get(mesh.parent_uuid))
            if mesh.parent_uuid not in by_uuid:
                index(node, len(nodes) + len(made))
                made[mesh.uuid] = node
            shapes[mesh.uuid] = (node, shape)
        if uvs is not None:
            for mesh in meshes:
                sets = [uv for uv in uvs if uv.mesh_uuid == mesh.uuid]
                if sets:
                    write_mesh.write_uvs(scene, shapes[mesh.uuid][1], sets)
        if materials is not None:
            from cgmath.formats._native import write_material

            state = {}  # what the material writer keeps from one mesh to the next
            for mesh in meshes:
                held = [material for material in materials if material.mesh_uuid == mesh.uuid]
                if held:
                    write_material.write_materials(scene, mesh, held, *shapes[mesh.uuid], state)
            # the textures name their PNGs beside the file being written
            write_material.finish(scene, state, filename)
        if morphs is not None:
            from cgmath.formats._native import write_morph

            for mesh in meshes:
                held = [morph for morph in morphs if morph.mesh_uuid == mesh.uuid]
                if held:
                    write_morph.write_morphs(scene, mesh, held, shapes[mesh.uuid][1])
        if skins is not None:
            from cgmath.formats._native import write_skin

            column = {node.uuid: i for i, node in enumerate(hierarchy)}
            placed = {mesh.uuid: column.get(mesh.parent_uuid) for mesh in meshes}
            for skin in skins:
                write_skin.write_skin(scene, *shapes[skin.mesh_uuid], skin, hierarchy, nodes, placed[skin.mesh_uuid])
            roots = [made[skin.mesh_uuid] for skin in skins if skin.mesh_uuid in made]
            write_skin.write_bind_pose(scene, nodes, hierarchy, roots)
    if cameras is not None or lights is not None:
        from cgmath.formats._native import write_view

        worlds = {node.uuid: np.asarray(node.world_matrix, dtype=np.float64) for node in written} if written is not None else {}
        views  = [(camera, write_view.write_camera) for camera in cameras or []]
        views += [(light, write_view.write_light) for light in lights or []]
        for shape, write in views:
            node = write(scene, shape, by_uuid.get(shape.parent_uuid), worlds.get(shape.parent_uuid, np.eye(4)))
            if shape.parent_uuid not in by_uuid:
                index(node, len(nodes) + len(made))
                made[shape.uuid] = node
    if curves is not None or surfaces is not None:
        from cgmath.formats._native import write_nurbs

        write_nurbs.write_shapes(scene, curves, surfaces, by_uuid, made, len(nodes))
    filename = os.fspath(filename)
    folder   = os.path.dirname(os.path.abspath(filename))
    os.makedirs(folder, exist_ok=True)
    scene.save(filename)
    LOGGER.info(f"exported to: {filename}")
