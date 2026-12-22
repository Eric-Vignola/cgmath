"""
The cameras and lights of a binary fbx file, read off its records by
cgmath alone: the twin of ``cgmath.formats._load._read_camera``,
``_read_light`` and ``_view_keys``, which read them through the SDK, and
laid out as they are.

A camera or a light is a ``NodeAttribute`` object of subclass ``Camera`` or
``Light`` connected to its node (``OO`` NodeAttribute -> Model); what it
holds is the rows of its ``Properties70``, a row it leaves out the file's
template's or its class's (:meth:`~cgmath.formats._native.document.Obj.row`).
A take keys one of its properties by a curve node on it (``OP``
AnimationCurveNode -> NodeAttribute, "FocalLength"), one curve a channel,
``d|X``, ``d|Y`` and ``d|Z`` on a colour.

What the SDK makes of them that no row says (measured, SDK 2020.3):

- a number is read off a double or a float as it is, but -inf and one
  nearer 0 than 2**-1021 (the denormals, and the least normals) as 0; off
  a value of another type, an int among them, or a row holding no value,
  as 0. A colour's three numbers are its row's first three, 0 for each it
  leaves out;
- an enum or a bool is read off an int as it is, off a 64-bit int or a
  double as the int its low 32 bits make, off a string or raw bytes as its
  length, off a row holding no value as 0; a bool is that int not being 0.
  An enum outside its values is kept as it is. (Off a bool, a byte or a
  16-bit int it reads 32 bits from the value's place on, past its end: not
  reproduced, its own number is taken);
- a camera's OrthoZoom is its own row's, else its record's
  ``CameraOrthoZoom`` (a number as above), else 1: the file's template
  never gives it;
- a light of a file older than version 7.3 names its inner and outer angles
  ``HotSpot`` and ``Cone angle``: a light whose InnerAngle reads 0 takes
  its HotSpot, one whose OuterAngle reads 45 (the class's default) its
  Cone angle, the light's own row or the file's light template's. A take
  of such a file keys HotSpot and Cone angle, which the SDK never moves
  onto InnerAngle and OuterAngle: no angle reads keyed;
- a name is cut at its first NUL;
- the SDK computes nothing else the twin reads: a field of view, a film
  format or an aspect ratio leaves the focal length and the film back as
  the rows hold them, and the twin's own lens from the view is the same
  sum here (a view of 0 divides by zero on both sides);
- a curve evaluated (``FbxAnimCurve.Evaluate``) is a 32-bit number worked
  out in the SDK's own arithmetic, which
  :meth:`~cgmath.formats._native.takes.Layer.value` repeats bit for bit,
  but off a weighted span, where the two part by a few 32-bit steps.
"""

import math
import struct
import warnings

__all__ = ["light_kind", "read_camera", "read_light", "view_keys"]

# a camera's ApertureMode -> the SDK's name for it; any other is the focal length
_MODES = {0: "eHorizAndVert", 1: "eHorizontal", 2: "eVertical", 3: "eFocalLength"}

# a camera's GateFit -> Maya's film fit: fbx's none and stretch fill, as any other
_FITS = {0: "fill", 1: "vertical", 2: "horizontal", 3: "fill", 4: "overscan", 5: "fill"}

# a camera's CameraProjectionType of an orthographic camera
_ORTHOGONAL = 1

# a light's LightType -> what it is; any other is a point
_LIGHTS = {0: "point", 1: "directional", 2: "spot", 3: "area", 4: "volume"}

# the least number the SDK reads off a double as it is: one nearer 0 it reads as 0
_LEAST = 2.0**-1021

# the file version from which a light's angles are InnerAngle and OuterAngle,
# HotSpot and Cone angle before it; and the defaults those take over from
_ANGLES_FROM = 7300
_INNER_ALONE = 0.0
_OUTER_ALONE = 45.0

_DOUBLE = struct.Struct("<d")
_LOW    = struct.Struct("<iI")


def _double(value) -> float:
    """a number as the SDK reads it off a row's value"""
    if not isinstance(value, float):
        # an int, a bool, a string, anything but a double or a float is 0
        return 0.0
    value = float(value)
    if value == -math.inf or (value != 0.0 and -_LEAST < value < _LEAST):
        return 0.0
    return value


def _whole(value) -> int:
    """an enum or a bool as the SDK reads it off a row's value: the int its
    first 32 bits make"""
    if isinstance(value, float):
        return _LOW.unpack(_DOUBLE.pack(value))[0]
    if isinstance(value, int):
        value = int(value) & 0xFFFFFFFF
        return value - (1 << 32) if value >= 1 << 31 else value
    if isinstance(value, str):
        return len(value.encode("utf-8", "surrogateescape"))
    if isinstance(value, bytes):
        return len(value)
    return 0


def _name(obj) -> str:
    """an object's name as the SDK reads it: cut at its first NUL"""
    return obj.name.partition("\x00")[0]


def _number(obj, name: str) -> float:
    """a number property of ``obj``, 0 for a row holding no value"""
    row = obj.row(name)
    return 0.0 if row is None or len(row) < 5 else _double(row[4])


def _enum(obj, name: str) -> int:
    """an enum or bool property of ``obj``, 0 for a row holding no value"""
    row = obj.row(name)
    return 0 if row is None or len(row) < 5 else _whole(row[4])


def _colour(obj, name: str) -> list:
    """a colour property of ``obj``: its first three numbers, 0 for each it leaves out"""
    row  = obj.row(name)
    held = [] if row is None else row[4:7]
    return [_double(x) for x in held] + [0.0] * (3 - len(held))


def light_kind(light) -> str:
    """what a light's attribute is, as ``_load._light_kind`` reads it:
    point, directional, spot, area or volume by its type, ambient for a
    point light that casts no light"""
    kind = _LIGHTS.get(_enum(light, "LightType"), "point")
    if kind == "point" and not _enum(light, "CastLightOnObject"):
        return "ambient"
    return kind


def _angles(light) -> tuple:
    """``(inner, outer)``: a light's inner and outer angles, those of a file
    older than version 7.3 out of its HotSpot and Cone angle"""
    inner = _number(light, "InnerAngle")
    outer = _number(light, "OuterAngle")
    if light.doc.version < _ANGLES_FROM:
        if inner == _INNER_ALONE and light.row("HotSpot") is not None:
            inner = _number(light, "HotSpot")
        if outer == _OUTER_ALONE and light.row("Cone angle") is not None:
            outer = _number(light, "Cone angle")
    return inner, outer


def _ortho_zoom(camera) -> float:
    """a camera's OrthoZoom: its own row's, else its CameraOrthoZoom record's, else 1"""
    if camera.has("OrthoZoom"):
        return _number(camera, "OrthoZoom")
    held = camera.record.first("CameraOrthoZoom")
    if held is None:
        return 1.0
    return _double(held.values[0]) if held.values else 0.0


def read_camera(reading, at: int) -> dict:
    """the camera on the node at place ``at`` of the file's nodes, as
    ``_load._read_camera`` reads it: the focal length as the file holds it,
    or the one its field of view gives on its film back where its aperture
    mode holds the view, the film back and offsets in inches, the gate fit
    as the film fit, the clip planes and the orthographic width"""
    from cgmath.formats._load import ORTHO_UNIT

    node, _ = reading.found[at]
    camera = reading.attribute(node)
    name   = _name(camera) or None
    label  = f"camera {name!r}" if name else f"the camera on node {_name(node)!r}"
    width  = _number(camera, "FilmWidth")
    height = _number(camera, "FilmHeight")
    focal  = _number(camera, "FocalLength")
    mode   = _MODES.get(_enum(camera, "ApertureMode"), "eFocalLength")
    if mode != "eFocalLength":
        # the view is the file's word: the lens that gives it on the film back
        if mode == "eVertical":
            view, aperture = _number(camera, "FieldOfView"), height
        elif mode == "eHorizontal":
            view, aperture = _number(camera, "FieldOfView"), width
        else:
            view, aperture = _number(camera, "FieldOfViewX"), width
        focal = aperture * 25.4 / (2.0 * math.tan(math.radians(view) / 2.0))
    ortho = _enum(camera, "CameraProjectionType") == _ORTHOGONAL
    return {
        "node":      at,
        "name":      name,
        "label":     label,
        "attribute": camera,
        "fields": {
            "focal_length": focal,
            "horizontal_film_aperture": width,
            "vertical_film_aperture": height,
            "film_fit": _FITS.get(_enum(camera, "GateFit"), "fill"),
            "film_offset": [_number(camera, "FilmOffsetX"), _number(camera, "FilmOffsetY")],
            "lens_squeeze_ratio": _number(camera, "FilmSqueezeRatio"),
            "camera_scale": 1.0,
            "near_clip_plane": _number(camera, "NearPlane"),
            "far_clip_plane": _number(camera, "FarPlane"),
            "orthographic": ortho,
            # the ortho zoom means nothing on a perspective camera: Maya's default width then
            "orthographic_width": _ortho_zoom(camera) * ORTHO_UNIT if ortho else 10.0,
        },
    }


def read_light(reading, at: int) -> dict:
    """the light on the node at place ``at`` of the file's nodes, as
    ``_load._read_light`` reads it: its kind (:func:`light_kind`), colour,
    the intensity over ``INTENSITY_UNIT``, the decay type as the decay rate,
    and a spot's inner angle as its cone, half the outer angle's excess as
    its penumbra"""
    from cgmath.formats._load import INTENSITY_UNIT

    node, _ = reading.found[at]
    light = reading.attribute(node)
    name  = _name(light) or None
    kind  = light_kind(light)
    # the cone is a spot's; any other kind keeps Maya's defaults
    inner, outer = _angles(light) if kind == "spot" else (40.0, 40.0)
    return {
        "node":      at,
        "name":      name,
        "label":     f"{kind} light {name!r}" if name else f"the {kind} light on node {_name(node)!r}",
        "attribute": light,
        "kind":      kind,
        "fields": {
            "kind":           kind,
            "color":          _colour(light, "Color"),
            "intensity":      _number(light, "Intensity") / INTENSITY_UNIT,
            "decay_rate":     min(max(_enum(light, "DecayType"), 0), 3),
            "cone_angle":     inner,
            "penumbra_angle": (outer - inner) / 2.0,
            "dropoff":        0.0,
        },
    }


def view_keys(held: dict, reading) -> None:
    """a camera or light property the active take keys: the shape takes the
    value its curve holds at the take's first frame, and one warning names
    the shape and its keyed properties, as ``_load._view_keys`` does"""
    from cgmath.formats._load import _CAMERA_KEYS, _LIGHT_KEYS, FORK, INTENSITY_UNIT, ORTHO_UNIT

    takes = held["takes"]
    if not takes:
        return
    take  = takes[held["active"]]
    layer = take["layer"]
    if layer is None:
        return
    tick = int(take["ticks"][0])

    def value(row) -> float:
        """the curve's value at the take's first frame, the 32-bit number the SDK's Evaluate hands back"""
        return layer.value(row, tick)

    for shapes, keys in ((held["cameras"], _CAMERA_KEYS), (held["lights"], _LIGHT_KEYS)):
        for shape in shapes:
            attribute = shape["attribute"]
            fields    = shape["fields"]
            keyed     = []
            for prop_name, field in keys.items():
                if not layer.keyed(attribute, prop_name):
                    continue
                keyed.append(prop_name)
                if prop_name == "Color":
                    rows = [layer.row(attribute, prop_name, component) for component in "XYZ"]
                    fields["color"] = [
                        value(row) if row is not None else old for row, old in zip(rows, fields["color"])
                    ]
                    continue
                row = layer.row(attribute, prop_name)
                if row is None:
                    continue
                first = value(row)
                if prop_name == "FilmOffsetX":
                    fields["film_offset"][0] = first
                elif prop_name == "FilmOffsetY":
                    fields["film_offset"][1] = first
                elif prop_name == "OrthoZoom":
                    fields["orthographic_width"] = first * ORTHO_UNIT
                elif prop_name == "Intensity":
                    fields["intensity"] = first / INTENSITY_UNIT
                elif prop_name == "InnerAngle":
                    fields["penumbra_angle"] += (fields["cone_angle"] - first) / 2.0
                    fields["cone_angle"] = first
                elif prop_name == "OuterAngle":
                    fields["penumbra_angle"] = (first - fields["cone_angle"]) / 2.0
                else:
                    fields[field] = first
            if keyed:
                warnings.warn(
                    f"load_fbx: {shape['label']} keys {keyed} in take {take['name']!r}; {FORK} reads a camera or "
                    f"light static, at the take's first frame",
                    stacklevel=2,
                )
