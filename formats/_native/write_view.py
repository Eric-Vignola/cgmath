"""
The cameras and lights of a file being written, by cgmath alone: the twin
of ``cgmath.formats._write._write_camera``, ``_write_light`` and
``_view_node``, which make the same objects through the SDK.

A camera or a light is a ``NodeAttribute`` of subclass ``Camera`` or
``Light`` tied to its node, which names it as its own subclass. Its node is
the one of the hierarchy its ``parent_uuid`` names, or a new root node
named after it; a camera's node turned to fbx's camera axes by a post
rotation of (0, -90, 0), a directional or spot light's by (-90, -0, -0),
as Maya's exporter writes them. The node's ``FbxNull`` the camera or light
takes the place of goes out of the file, as the SDK path destroys it
(:meth:`~cgmath.formats._native.scene.Scene.attach`).

What the SDK writes for the calls the SDK path makes (measured, SDK
2020.3.10, on 1,651 random cameras and 1,674 lights in 100 files, both
kinds of camera, every kind of light, on nodes of a hierarchy, on new root
nodes, under a take, NaN, infinities, denormals and -0.0 among the values,
written through that path and read back as records):

- every value goes into the file as it was set, bit for bit: the SDK
  computes no field of view, film format or aspect ratio off a focal length
  or a film back set as a property, clamps no angle, plane or ratio, and
  keeps NaN, an infinity and a denormal as they are;
- a property equal to its class's default writes no row, -0.0 against a
  default of 0.0 among them (an inner angle of -0.0, a film offset of
  -0.0); NaN always writes one;
- a name is cut at its first NUL, as a C string ends: the attribute's, and
  the new node's after the shape's name or "camera" / "light" is taken;
- a camera's record holds, after its ``Properties70``, ``TypeFlags``
  "Camera", ``GeometryVersion`` 124, and the camera's position, up vector
  and interest again as ``Position``, ``Up`` and ``LookAt``, then
  ``ShowInfoOnMoving``, ``ShowAudio``, ``AudioColor`` and its ortho zoom as
  ``CameraOrthoZoom``: the values of those properties, written whatever
  they are;
- a light's record holds ``TypeFlags`` "Light" and ``GeometryVersion`` 124;
- the two post rotations are the SDK's own ``FbxAMatrix.Inverse().GetR()``
  of (0, 90, 0) and (90, 0, 0), bit for bit.
"""

import numpy as np

from cgmath.formats._native.records import Node

__all__ = ["write_camera", "write_light"]

# the post rotation of a camera's node and of a directional or spot light's,
# as the SDK hands back the inverse of the rotate axis (0, 90, 0) and (90, 0, 0)
_CAMERA_POST = (0.0, -90.0, 0.0)
_LIGHT_POST  = (-90.0, -0.0, -0.0)

# the version of a camera's or light's record
_GEOMETRY_VERSION = 124

# Maya's film fit -> the SDK's EGateFit
_FITS = {"fill": 3, "horizontal": 2, "vertical": 1, "overscan": 4}

# the SDK's EApertureMode eFocalLength, EProjectionType ePerspective and eOrthogonal
_FOCAL_LENGTH = 3
_PERSPECTIVE  = 0
_ORTHOGONAL   = 1

# a light's kind -> the SDK's EType; its decay rate -> EDecayType
_KINDS = {"point": 0, "directional": 1, "spot": 2}
_DECAY = {0: 0, 1: 1, 2: 2, 3: 3}


def _name(text: str) -> str:
    """a name as the SDK takes it: cut at its first NUL, its end as a C string"""
    return text.partition("\x00")[0]


def _view_node(scene, shape, node, post):
    """the node a camera or light goes on: ``node``, or a new root node at
    identity named after the shape for None, rotation active and inheriting
    as Maya's nodes do; turned to fbx's camera or light axes by the post
    rotation ``post``, None for none. The twin of ``_write._view_node``"""
    if node is None:
        node = scene.node(_name(shape.name or ("camera" if type(shape).__name__ == "CameraData" else "light")))
        node.set("InheritType", 1)
        node.set("RotationActive", 1)
        scene.connect(node, None)
    if post is not None:
        node.set("PostRotation", *post)
    return node


def write_camera(scene, camera, node, world):
    """``camera`` as the attribute of ``node``, or of a new root node for
    None, as ``_write._write_camera`` writes it: the focal length and film
    back as they are, the gate fit for the film fit, the ortho zoom as the
    orthographic width over 30, the position, up vector and interest 5
    units down the view from ``world``, the (4, 4) world matrix of the
    node; the node"""
    node  = _view_node(scene, camera, node, _CAMERA_POST)
    shape = scene.make("FbxCamera", _name(camera.name or ""), "Camera")
    shape.set("FocalLength", float(camera.focal_length))
    shape.set("FilmWidth", float(camera.horizontal_film_aperture))
    shape.set("FilmHeight", float(camera.vertical_film_aperture))
    shape.set("FilmAspectRatio", float(camera.horizontal_film_aperture / camera.vertical_film_aperture))
    shape.set("FilmOffsetX", float(camera.film_offset[0]))
    shape.set("FilmOffsetY", float(camera.film_offset[1]))
    shape.set("FilmSqueezeRatio", float(camera.lens_squeeze_ratio))
    shape.set("ApertureMode", _FOCAL_LENGTH)
    shape.set("GateFit", _FITS[camera.film_fit])
    shape.set("NearPlane", float(camera.near_clip_plane))
    shape.set("FarPlane", float(camera.far_clip_plane))
    shape.set("CameraProjectionType", _ORTHOGONAL if camera.orthographic else _PERSPECTIVE)
    if camera.orthographic:
        # Maya writes the ortho zoom of an orthographic camera alone (measured)
        shape.set("OrthoZoom", float(camera.orthographic_width) / 30.0)
    eye      = np.asarray(world, dtype=np.float64)[3, :3]
    up       = np.asarray(world, dtype=np.float64)[1, :3]
    forward  = -np.asarray(world, dtype=np.float64)[2, :3]
    interest = eye + 5.0 * forward / max(float(np.linalg.norm(forward)), 1e-12)
    shape.set("Position",         *eye.tolist())
    shape.set("UpVector",         *(up / max(float(np.linalg.norm(up)), 1e-12)).tolist())
    shape.set("InterestPosition", *interest.tolist())
    shape.tail.append(Node("TypeFlags", "Camera"))
    shape.tail.append(Node("GeometryVersion", _GEOMETRY_VERSION))
    shape.tail.append(Node("Position", *(float(x) for x in shape.get("Position"))))
    shape.tail.append(Node("Up", *(float(x) for x in shape.get("UpVector"))))
    shape.tail.append(Node("LookAt", *(float(x) for x in shape.get("InterestPosition"))))
    shape.tail.append(Node("ShowInfoOnMoving", int(shape.get("ShowInfoOnMoving")[0])))
    shape.tail.append(Node("ShowAudio", int(shape.get("ShowAudio")[0])))
    shape.tail.append(Node("AudioColor", *(float(x) for x in shape.get("AudioColor"))))
    shape.tail.append(Node("CameraOrthoZoom", float(shape.get("OrthoZoom")[0])))
    scene.attach(node, shape)
    return node


def write_light(scene, light, node, world):
    """``light`` as the attribute of ``node``, or of a new root node for
    None, as ``_write._write_light`` writes it: the type, the colour, the
    intensity times 100, the decay rate as the decay type, a spot's cone as
    the inner angle and its cone plus twice its penumbra as the outer;
    ``world`` is not read. The node"""
    node  = _view_node(scene, light, node, None if light.kind == "point" else _LIGHT_POST)
    shape = scene.make("FbxLight", _name(light.name or ""), "Light")
    shape.set("LightType",         _KINDS[light.kind])
    shape.set("Color",             *(float(x) for x in light.color))
    shape.set("Intensity",         float(light.intensity) * 100.0)
    shape.set("DecayType",         _DECAY[int(light.decay_rate)])
    shape.set("CastLightOnObject", 1)
    if light.kind == "spot":
        shape.set("InnerAngle", float(light.cone_angle))
        shape.set("OuterAngle", float(light.cone_angle) + 2.0 * float(light.penumbra_angle))
    shape.tail.append(Node("TypeFlags", "Light"))
    shape.tail.append(Node("GeometryVersion", _GEOMETRY_VERSION))
    scene.attach(node, shape)
    return node
