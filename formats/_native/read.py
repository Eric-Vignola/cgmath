"""
A binary fbx file read into what ``load_fbx`` builds from, by cgmath alone:
the twin of ``cgmath.formats._load._read``, which reads the same through the
SDK. Both fill one dict, and everything past it is shared.

:class:`Reading` is one read of a file: its document, its nodes in the
order the SDK walks them, and what each holds. The readers of each kind
(:mod:`~cgmath.formats._native.read_mesh` and the modules beside it) take
one and a node's place, as their SDK twins take a scene and a node.
"""

import math
import os

import numpy as np

from cgmath.formats._native import document

__all__ = ["Reading", "open_reading", "read"]

# a node's attribute, by its record's name and subclass -> what the node holds
_HOLDS = {
    ("Geometry", "Mesh"):              "mesh",
    ("Geometry", "NurbsCurve"):        "curve",
    ("Geometry", "Line"):              "line",
    ("Geometry", "NurbsSurface"):      "surface",
    ("Geometry", "TrimNurbsSurface"):  "trimmed",
    ("NodeAttribute", "LimbNode"):     "skeleton",
    ("NodeAttribute", "Limb"):         "skeleton",
    ("NodeAttribute", "Root"):         "skeleton",
    ("NodeAttribute", "Effector"):     "skeleton",
    ("NodeAttribute", "Null"):         "null",
    ("NodeAttribute", "Camera"):       "camera",
    ("NodeAttribute", "Light"):        "light",
}

# the hidden properties save_fbx keeps on a node (cgmath.formats.fbx.FbxExporter,
# cgmath.formats._write.ORDER_PROPERTY)
USER_ATTR_SPECS = "cgmath:userAttributes"
ROTATE_AXIS     = "cgmath:rotateAxis"
NEGATIVE_ZEROS  = "cgmath:negativeZeros"
RADIUS          = "cgmath:radius"
DRAW_STYLE      = "cgmath:drawStyle"
ORDER_PROPERTY  = "cgmath:index"

# a light's LightType -> what it is
_LIGHTS = {0: "point", 1: "directional", 2: "spot", 3: "area", 4: "volume"}

# a node's InheritType -> how it takes its parent's scale; 0 is RrSs
_INHERIT = {1: "RSrs", 2: "Rrs"}


class Reading:
    """
    One read of a binary fbx file.

    ``doc`` the file's :class:`~cgmath.formats._native.document.Document`,
    ``filename`` its path, ``found`` ``[(node, parent place or -1)]`` of
    every node under the scene's root, depth first, each parent ahead of
    its children, in the file's order: a node is the
    :class:`~cgmath.formats._native.document.Obj` of its ``Model`` record,
    and its place in ``found`` is how every reader names it. ``place`` is
    ``{node id: place}``.
    """

    def __init__(self, doc, filename: str = ""):
        self.doc      = doc
        self.filename = filename
        self.found    = []
        self.place    = {}
        self._held    = {}
        sources       = doc.sources
        pending       = [(node, -1) for node in reversed(sources(0, kind="Model"))]
        seen          = set()
        while pending:
            node, parent = pending.pop()
            if node.id in seen:
                # a node under two parents, or under itself: read where it comes first
                continue
            seen.add(node.id)
            self.place[node.id] = here = len(self.found)
            self.found.append((node, parent))
            for child in reversed(sources(node, kind="Model")):
                pending.append((child, here))

    def attribute(self, node):
        """what sits on a node, the first of its attributes in the file's
        order (a ``Geometry`` or a ``NodeAttribute`` object), None for a
        bare node. A mesh the SDK does not read (``read_mesh.kept``: no
        point, or a corner naming a point it does not hold) is no object of
        its scene, so it is passed over; so is a NURBS curve, a line or a
        NURBS surface it does not read (``read_nurbs.kept``)"""
        held = self._held.get(node.id, False)
        if held is False:
            held = None
            for source in self.doc.sources(node):
                if source.kind == "Geometry" and source.sub == "Mesh":
                    from cgmath.formats._native import read_mesh

                    if not read_mesh.kept(source):
                        continue
                elif source.kind == "Geometry" and source.sub in _NURBS:
                    from cgmath.formats._native import read_nurbs

                    if not read_nurbs.kept(source):
                        continue
                if source.kind == "Geometry" or source.kind == "NodeAttribute":
                    held = source
                    break
            self._held[node.id] = held
        return held

    def holds(self, node):
        """what a node's attribute is: "mesh", "curve", "line", "surface",
        "trimmed", "skeleton", "null", "camera", "light", "other" for any
        other attribute, None for a bare node"""
        held = self.attribute(node)
        if held is None:
            return None
        return _HOLDS.get((held.kind, held.sub), "other")


# the subclasses of a ``Geometry`` that ``read_nurbs`` reads
_NURBS = ("NurbsCurve", "Line", "NurbsSurface")


def open_reading(filename) -> Reading:
    """the binary fbx file at ``filename``, opened for a read"""
    filename = os.fspath(filename)
    return Reading(document.open_document(filename), filename)


def light_kind(attribute) -> str:
    """what a light's attribute is: point, directional, spot, area or volume
    by its type, ambient for a point light that casts no light, as Maya's
    exporter writes an ambient light"""
    from cgmath.formats._native import read_view

    return read_view.light_kind(attribute)


def _vector(node, name: str, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    return np.array(node.vector(name, default), dtype=np.float64)


# a degree in radians and a radian in degrees, as the SDK holds them, and
# the least reach of a matrix's first row over x and y under which its
# angles are taken as locked (16 times the float32 epsilon)
_DEGREE = 0.017453292519943295
_RADIAN = 57.29577951308232
_LOCKED = 16.0 * 1.1920928955078125e-07


def inverse_angles(angles) -> tuple:
    """the xyz angles, in degrees, of the rotation that undoes the one
    ``angles`` make: the SDK's ``FbxAMatrix().SetR(angles).Inverse().GetR()``
    to the bit, a zero's sign included (measured on 2,533 rotations, the
    locked ones among them). The matrix is the product of the three turns,
    its inverse its adjugate times one over its determinant, worked out
    down its first column; each row is divided by its length, and the
    angles are read off it as Shoemake's "Euler angle conversion" reads
    them, the turn about z being 0 where the first row leaves x and y"""
    x, y, z = (float(angle) * _DEGREE for angle in angles)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        # the SDK takes angles that are no numbers as no turn at all: the identity's own angles
        return (0.0, -0.0, 0.0)
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    a, b, c = cy * cz, cy * sz, -sy
    d, e, f = sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy
    g, h, i = cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy
    over = 1.0 / (a * (e * i - f * h) - d * (b * i - c * h) + g * (b * f - c * e))
    rows = (
        ((e * i - f * h) * over, -(b * i - c * h) * over, (b * f - c * e) * over),
        (-(d * i - f * g) * over, (a * i - c * g) * over, -(a * f - c * d) * over),
        ((d * h - e * g) * over, -(a * h - b * g) * over, (a * e - b * d) * over),
    )
    unit = []
    for row in rows:
        size = math.sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2])
        unit.append((row[0] / size, row[1] / size, row[2] / size))
    reach = math.sqrt(unit[0][0] * unit[0][0] + unit[0][1] * unit[0][1])
    if reach > _LOCKED:
        turned = (math.atan2(unit[1][2], unit[2][2]), math.atan2(-unit[0][2], reach), math.atan2(unit[0][1], unit[0][0]))
    else:
        turned = (math.atan2(-unit[2][1], unit[1][1]), math.atan2(-unit[0][2], reach), 0.0)
    return (turned[0] * _RADIAN, turned[1] * _RADIAN, turned[2] * _RADIAN)


def _inverse_euler(angles) -> tuple:
    """:func:`inverse_angles` as the read takes a post rotation: no zero is negative"""
    return tuple(angle + 0.0 for angle in inverse_angles(angles))


def _written_axis(node, axis) -> tuple:
    """the rotate axis save_fbx kept on ``node`` where it turns as ``axis``,
    within 1e-9; else ``axis``"""
    from cgmath.hierarchy.hierarchy import _eulers_to_matrices

    if not node.has(ROTATE_AXIS):
        return axis
    kept = tuple(float(x) for x in node.vector(ROTATE_AXIS, (0.0, 0.0, 0.0)))
    gap  = np.abs(_eulers_to_matrices(kept, 0) - _eulers_to_matrices(axis, 0)).max()
    return kept if gap <= 1e-9 else axis


def _negative_zeros(node) -> dict:
    """{channel: (3,) bool} the -0.0 save_fbx noted on ``node`` for each
    channel of zeros, which a file's own values do not keep"""
    if not node.has(NEGATIVE_ZEROS):
        return {}
    held = {}
    for entry in str(node.get(NEGATIVE_ZEROS, "")).split(";"):
        parts = entry.split()
        if len(parts) == 4 and parts[0] in ("translate", "rotate", "joint_orient"):
            held[parts[0]] = np.array([part == "1" for part in parts[1:]])
    return held


def _joint_look(node, attribute) -> tuple:
    """(radius, draw_style) of a skeleton node as Maya's importer reads
    them: its Size * 3 / 100, and None (2) where Show is off, else 0; or
    what save_fbx kept in cgmath:radius and cgmath:drawStyle, where the
    file agrees with it"""
    size   = float(attribute.get("Size", 100.0))
    radius = size * 3.0 / 100.0
    shown  = bool(node.get("Show", 1))
    style  = 0 if shown else 2
    if node.has(RADIUS):
        value = float(node.get(RADIUS))
        if value * (100.0 / 3.0) == size:
            radius = value
    if node.has(DRAW_STYLE) and shown:
        style = int(node.get(DRAW_STYLE))
    return radius, style


def read_nodes(reading: Reading, uuids=None) -> list:
    """every node of the file as ``load_fbx`` builds one from, in the
    file's own axes and unit: the nodes pass of ``_load._read``"""
    from cgmath.formats._load import FORK
    from cgmath.formats._native.user import user_attributes
    from cgmath.hierarchy.hierarchy import _FBX_ROTATE_ORDERS, _FBX_VISIBLE, generate_uuid

    nodes = []
    for at, (node, parent) in enumerate(reading.found):
        name      = node.name
        attribute = reading.attribute(node)
        kind      = reading.holds(node)
        joint     = kind == "skeleton"
        # a null drawn as a cross is a locator, as Maya's own export writes
        # one; a bare null is a group
        locator = kind == "null" and int(attribute.get("Look", 1)) == 1
        view    = None
        if kind == "camera":
            view = "camera"
        elif kind == "light":
            view = light_kind(attribute)
        active = bool(node.get("RotationActive", 0))
        stored = int(node.get("RotationOrder", 0))
        signs  = _negative_zeros(node)

        translate = _vector(node, "Lcl Translation")
        rotate    = _vector(node, "Lcl Rotation")
        scale     = _vector(node, "Lcl Scaling", (1.0, 1.0, 1.0))
        orient    = np.zeros(3)
        axis      = np.zeros(3)
        if active:
            orient = _vector(node, "PreRotation")
            axis   = np.array(_written_axis(node, _inverse_euler(node.vector("PostRotation", (0.0, 0.0, 0.0)))))
        for channel, value in (("translate", translate), ("rotate", rotate), ("joint_orient", orient)):
            if channel in signs and not value.any():
                value[...] = np.where(signs[channel], -0.0, value)

        if not joint and np.any(orient != 0.0):
            raise ValueError(
                f"load_fbx: node {name!r} channel 'joint_orient' is a pre rotation on a transform, which Maya "
                f"folds into its rotate and {FORK} does not read"
            )
        pivots = np.array(
            [node.vector(prop, (0.0, 0.0, 0.0)) for prop in ("RotationPivot", "ScalingPivot", "RotationOffset", "ScalingOffset")],
            dtype=np.float64,
        )
        if not np.any(pivots != 0.0):
            pivots = None
        elif joint:
            raise ValueError(
                f"load_fbx: joint {name!r} channel 'pivots' holds pivots or offsets, which {FORK} folds on a transform, not on "
                f"a joint"
            )

        entry = {
            "name":         name,
            "parent":       parent,
            "uuid":         generate_uuid() if uuids is None else uuids[at],
            "node_type":    "joint" if joint else "locator" if locator else "transform",
            "view":         view,
            "translate":    translate,
            "rotate":       rotate,
            "scale":        scale,
            "rotate_order": _FBX_ROTATE_ORDERS[stored if active else 0],
            "joint_orient": orient,
            "rotate_axis":  axis,
            "inherit":      _INHERIT.get(int(node.get("InheritType", 0)), "RrSs"),
            "visibility":   float(node.get("Visibility", 1.0)) > _FBX_VISIBLE,
            "attrs":        user_attributes(node),
            "pivots":       pivots,
            "index":        None,
            "id":           node.id,
        }
        if joint:
            entry["radius"], entry["draw_style"] = _joint_look(node, attribute)
        if node.has(ORDER_PROPERTY):
            entry["index"] = int(node.get(ORDER_PROPERTY))
        nodes.append(entry)
    return nodes


def scene_axes(doc) -> tuple:
    """a file's axis system, ``(up axis, up sign, front axis, front sign,
    right handed)``, the axes 0, 1 and 2 for x, y and z and the signs 1 or
    -1, as the SDK's ``FbxAxisSystem`` holds the file's settings"""
    settings           = doc.settings
    up                 = int(settings.get("UpAxis", 1))
    front              = int(settings.get("FrontAxis", 2))
    side               = int(settings.get("CoordAxis", 0))
    signs              = [1 if int(settings.get(name, 1)) > 0 else -1 for name in ("UpAxisSign", "FrontAxisSign", "CoordAxisSign")]
    upward             = np.zeros(3)
    forward            = np.zeros(3)
    sideways           = np.zeros(3)
    upward[up % 3]     = signs[0]
    forward[front % 3] = signs[1]
    sideways[side % 3] = signs[2]
    right              = float(np.dot(np.cross(sideways, upward), forward)) > 0.0
    return up, signs[0], front, signs[1], right


def axes(doc, filename: str) -> tuple:
    """``(turn, cm)``: the (3, 3) rotation from the file's axes to Maya's
    Y-up, None for a file whose up axis is y, which Maya's importer leaves
    in its own axes whatever its front, and the centimeters one of the
    file's units holds; ValueError for a left handed file, which no
    rotation turns"""
    from cgmath.formats._load import FORK

    up, up_sign, front, front_sign, right = scene_axes(doc)
    if not right:
        raise ValueError(
            f"load_fbx: {filename!r} is in a left handed axis system, which no rotation turns into Maya's Y-up; "
            f"{FORK} reads right handed files"
        )
    turn = None
    if up != 1:
        upward         = np.zeros(3)
        forward        = np.zeros(3)
        upward[up]     = float(up_sign)
        forward[front] = float(front_sign)
        turn           = np.array([np.cross(upward, forward), upward, forward]).T
        if np.array_equal(turn, np.eye(3)):
            turn = None
    return turn, float(doc.settings.get("UnitScaleFactor", 1.0))


def read(reading: Reading, parts: dict, uuids=None) -> dict:
    """everything the build needs, out of the file as python and numpy, in
    Maya's Y-up and cm: what ``cgmath.formats._load._read`` hands back, and
    laid out as it is"""
    from cgmath.formats import _load
    from cgmath.formats._load import FORK

    found    = reading.found
    shapes   = []
    cameras  = []
    lights   = []
    curves   = []
    surfaces = []
    cache    = {}
    binds    = bool(parts.get("binds")) and not parts["meshes"]
    if binds or any(parts[kind] for kind in ("meshes", "cameras", "lights", "curves", "surfaces")):
        for at, (node, _) in enumerate(found):
            kind = reading.holds(node)
            if kind == "mesh" and parts["meshes"]:
                from cgmath.formats._native import read_mesh, read_skin

                mesh         = read_mesh.read_mesh(reading, at, parts, cache)
                shape        = mesh.pop("shape")
                mesh["skin"] = read_skin.read_skin(reading, at, mesh["label"], shape) if parts["skins"] else None
                shapes.append(mesh)
            elif kind == "mesh" and binds:
                from cgmath.formats._native import read_skin

                bound = read_skin.read_bind(reading, at)
                if bound is not None:
                    shapes.append(bound)
            elif kind == "camera" and parts["cameras"]:
                from cgmath.formats._native import read_view

                cameras.append(read_view.read_camera(reading, at))
            elif kind == "light" and parts["lights"]:
                from cgmath.formats._native import read_view

                lights.append(read_view.read_light(reading, at))
            elif kind == "curve" and parts["curves"]:
                from cgmath.formats._native import read_nurbs

                curves.append(read_nurbs.read_curve(reading, at))
            elif kind == "line" and parts["curves"]:
                from cgmath.formats._native import read_nurbs

                curves.extend(read_nurbs.read_lines(reading, at))
            elif kind == "surface" and parts["surfaces"]:
                from cgmath.formats._native import read_nurbs

                surfaces.append(read_nurbs.read_surface(reading, at))
            elif kind == "trimmed" and parts["surfaces"]:
                raise ValueError(
                    f"load_fbx: the surface on node {node.name!r} is trimmed, which {FORK} does not read; "
                    f"load_fbx(..., surfaces=False) reads the file without its surfaces"
                )

    nodes = read_nodes(reading, uuids)
    held = {
        "nodes":    nodes,
        "takes":    None,
        "active":   0,
        "meshes":   shapes,
        "cameras":  cameras,
        "lights":   lights,
        "curves":   curves,
        "surfaces": surfaces,
    }
    if parts["takes"]:
        from cgmath.formats._native import takes

        held["takes"], held["active"] = takes.read_takes(reading, nodes)
    _load._fold_pivots(held)
    _load._turn_views(held)
    if cameras or lights:
        from cgmath.formats._native import read_view

        read_view.view_keys(held, reading)
    if any(mesh.get("morphs") for mesh in shapes):
        from cgmath.formats._native import read_morph

        read_morph.morph_keys(held, reading)
    _load._convert(held, *axes(reading.doc, reading.filename))
    return held
