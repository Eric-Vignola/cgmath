"""
The materials of a mesh and their textures, written as a file's records by
cgmath alone: the twin of ``cgmath.formats._write._write_materials`` and
``_surface``, which build the same through the SDK, of ``_write_png`` and
``_png_name``, and of what ``save_fbx`` asks of the SDK's exporter for
them, the PNGs embedded in the file (``EXP_FBX_EMBEDDED``).

A material is a ``Material`` object of an ``FbxSurfaceLambert`` or an
``FbxSurfacePhong``, tied to the node of each mesh it covers (``OO``), one
a uuid however many meshes it covers. A texture is a ``Texture`` object of
an ``FbxFileTexture`` tied to the material's property it feeds (``OP``,
"DiffuseColor", "NormalMap" or "Bump"); the PNG it names is a ``Video``
tied to the texture (``OO``), which holds the PNG's bytes. Which faces a
material covers is the geometry's ``LayerElementMaterial`` on layer 0,
added through :func:`~cgmath.formats._native.write_mesh.add_element`.

What the SDK writes for the calls the SDK path makes (measured, SDK
2020.3.10, Maya 2025 and 2027, on 1,000 random cases of 1 to 3 meshes, up
to 4 materials a mesh, lambert and phong, colour and normal maps of 1 to 4
channels and 1 to 512 pixels a side, shared materials, clashing names, NaN,
infinities, denormals and -0.0 among the values, read back as records):

- a material's record holds ``Version`` 102, ``ShadingModel`` its class's
  shading model in lower case ("lambert", "phong") and ``MultiLayer`` 0,
  then the properties of its class off their default, then, added by the
  writer, ``Emissive``, ``Ambient`` and ``Diffuse`` (each colour times its
  factor), a phong's ``Specular`` (the same) and ``Shininess`` (its
  shininess exponent), ``Opacity`` (1 less the sum of the transparent
  colour's three over 3, times its factor) and a phong's ``Reflectivity``
  (the reflection colour's the same way, times its factor: 0, -0.0 or
  NaN, the twin's reflection colour being 0), in that order, whatever
  their value;
- a property equal to its class's default writes no row, -0.0 against a
  default of 0.0 among them; NaN always writes one;
- a material on two meshes is one record tied to both nodes; one uuid on
  one mesh twice (records covering other faces) is tied to that node
  twice, as ``AddMaterial`` ties it, and the faces of the second record
  name the second tie;
- a texture's record holds ``Type`` "TextureVideoClip", ``Version`` 202,
  ``TextureName``, its properties, then ``Media`` (its video's name), its
  file's path as ``FileName`` and ``RelativeFilename``,
  ``ModelUVTranslation`` 0 0, ``ModelUVScaling`` 1 1,
  ``Texture_Alpha_Source`` "None" and ``Cropping`` 0 0 0 0; the twin's
  calls leave its properties at their defaults but ``UseMaterial`` (1),
  ``UVSet`` and the wrap modes; the UV set's name is cut at a NUL and one
  holding ``::`` is spelled as a binary file spells ``Class::Name``, as a
  layer element's name is (:func:`~cgmath.formats._native.write_mesh.field`);
- the videos are made by the exporter, one a texture, named as it, after
  every object the twin made; a video's record holds ``Type`` "Clip", its
  file's path as its ``Path`` and ``RelPath`` properties, ``UseMipMap`` 0,
  the path again as ``Filename`` and ``RelativeFilename``, then the file's
  bytes as ``Content``;
- a path is the one the texture was given, as it was spelled, and a
  relative one from the fbx's folder, spelled with backslashes;
- a mesh of no point takes no material element (nor any other), its node
  the material all the same.

A UV set name that is not ASCII the SDK path cannot write (the binding's
``FbxString`` raises a SystemError on it): save_fbx refuses a map of one
(``_write._check_materials``).

The twin writes each PNG into a temporary folder the SDK embeds it from,
gone once the file is written, then names each PNG in the file as the SDK
names a PNG beside the fbx (``_write._beside``); a file written here names
it the same way: the video's ``Path`` and ``Filename`` and the texture's
``FileName`` the fbx's folder joined to the PNG's name, the video's
``RelPath`` and ``RelativeFilename`` and the texture's ``RelativeFilename``
the bare name (:func:`finish`). The bytes are the PNG ``_write_png``
writes, encoded by the same PIL calls.
"""

import io
import os

import numpy as np

from cgmath.formats._native.records import Node

__all__ = ["finish", "png_bytes", "write_materials"]

# the Version record of a material and of a texture
_MATERIAL_VERSION = 102
_TEXTURE_VERSION  = 202

# a wrap of cgmath's -> the SDK's EWrapMode
_WRAPS = {"repeat": 0, "clamp": 1}

# a PNG's channels -> the PIL mode it is written in (_write._write_png)
_MODES = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}


def png_bytes(pixels) -> bytes:
    """the bytes of the PNG ``_write._write_png`` writes for ``pixels``, an
    (H, W, C) uint8 array: L, LA, RGB or RGBA by its channels, encoded by
    the same PIL calls"""
    from cgmath.formats._write import _pil

    Image  = _pil()
    pixels = np.ascontiguousarray(np.asarray(pixels, dtype=np.uint8))
    mode   = _MODES[pixels.shape[2]]
    image  = Image.fromarray(pixels[:, :, 0] if mode == "L" else pixels, mode)
    held   = io.BytesIO()
    image.save(held, format="PNG")
    return held.getvalue()


def _floats(values) -> list:
    """a colour's values as the doubles the twin hands the SDK"""
    return [float(x) for x in values]


def _file_texture(scene, material, pixels, file, fallback, state):
    """the texture of ``pixels`` and its video, the PNG named as
    ``_png_name`` names it among the names ``state`` holds taken; the
    texture. The twin of ``file_texture`` in ``_write._surface``"""
    from cgmath.formats._native.write_mesh import field
    from cgmath.formats._write import _png_name

    content = png_bytes(pixels)
    name    = _png_name(file, fallback, state["taken"])
    stem    = os.path.splitext(name)[0]
    texture = scene.make("FbxFileTexture", stem)
    texture.head.append(Node("Type", "TextureVideoClip"))
    texture.head.append(Node("Version", _TEXTURE_VERSION))
    texture.head.append(Node("TextureName", f"{stem}\x00\x01Texture"))
    texture.set("UseMaterial", 1)
    if material.uv_set:
        texture.set("UVSet", field(material.uv_set))
    texture.set("WrapModeU", _WRAPS[material.wrap_u])
    texture.set("WrapModeV", _WRAPS[material.wrap_v])

    # the exporter makes the video as it embeds the PNG, after every object the twin made
    video = scene.make("FbxVideo", stem, sub="Clip", late=True)
    video.head.append(Node("Type", "Clip"))
    video.set("Path", name)
    video.set("RelPath", name)
    named = Node("Filename", name)
    video.tail.append(Node("UseMipMap", 0))
    video.tail.append(named)
    video.tail.append(Node("RelativeFilename", name))
    video.tail.append(Node("Content", content))
    scene.connect(video, texture)

    own = Node("FileName", name)
    texture.tail.append(Node("Media", f"{stem}\x00\x01Video"))
    texture.tail.append(own)
    texture.tail.append(Node("RelativeFilename", name))
    texture.tail.append(Node("ModelUVTranslation", 0.0, 0.0))
    texture.tail.append(Node("ModelUVScaling", 1.0, 1.0))
    texture.tail.append(Node("Texture_Alpha_Source", "None"))
    texture.tail.append(Node("Cropping", 0, 0, 0, 0))
    state["files"].append((name, video, named, own))
    return texture


def _surface(scene, material, state):
    """the material of ``material``, its textures and their videos, as the
    twin's ``_surface`` makes them, with the properties the writer adds"""
    phong = material.kind == "phong"
    made  = scene.make("FbxSurfacePhong" if phong else "FbxSurfaceLambert", material.name or "")
    made.head.append(Node("Version", _MATERIAL_VERSION))
    made.head.append(Node("ShadingModel", "phong" if phong else "lambert"))
    made.head.append(Node("MultiLayer", 0))
    color       = _floats(material.color)
    diffuse     = float(material.diffuse)
    ambient     = _floats(material.ambient_color)
    emissive    = _floats(material.incandescence)
    transparent = _floats(material.transparency)
    made.set("DiffuseColor",       *color)
    made.set("DiffuseFactor",      diffuse)
    made.set("AmbientColor",       *ambient)
    made.set("AmbientFactor",      1.0)
    made.set("EmissiveColor",      *emissive)
    made.set("EmissiveFactor",     1.0)
    made.set("TransparentColor",   *transparent)
    made.set("TransparencyFactor", 1.0)
    if phong:
        specular     = _floats(material.specular_color)
        shininess    = float(material.cosine_power)
        reflectivity = float(material.reflectivity)
        made.set("SpecularColor",     *specular)
        made.set("SpecularFactor",    1.0)
        made.set("ShininessExponent", shininess)
        made.set("ReflectionColor", 0.0, 0.0, 0.0)
        made.set("ReflectionFactor", reflectivity)

    if material.texture is not None:
        texture = _file_texture(scene, material, material.texture, material.texture_file, material.name, state)
        scene.connect(texture, made, "DiffuseColor")
    if material.normal_map is not None:
        slot     = "NormalMap" if material.normal_map_kind == "tangent" else "Bump"
        fallback = f"{material.name or 'texture'}_normal"
        texture  = _file_texture(scene, material, material.normal_map, material.normal_map_file, fallback, state)
        scene.connect(texture, made, slot)
        made.set("BumpFactor", float(material.bump_depth))

    # what the writer adds for readers of older files, off the values above:
    # each colour times its factor, the twin's factors 1 but the diffuse's
    # and the reflection's, whose colour is 0
    made.add("Emissive", "Vector", *(x * 1.0 for x in emissive))
    made.add("Ambient",  "Vector", *(x * 1.0 for x in ambient))
    made.add("Diffuse",  "Vector", *(x * diffuse for x in color))
    if phong:
        made.add("Specular", "Vector", *(x * 1.0 for x in specular))
        made.add("Shininess", "Number", shininess)
    made.add("Opacity", "Number", 1.0 - (transparent[0] + transparent[1] + transparent[2]) / 3.0 * 1.0)
    if phong:
        made.add("Reflectivity", "Number", 0.0 * reflectivity)
    return made


def write_materials(scene, mesh, materials, node, shape, state) -> None:
    """``materials``, the ones covering ``mesh``, on ``node`` in their
    order, and the material element of ``shape``, the node and geometry
    :func:`~cgmath.formats._native.write_mesh.write_mesh` made: all-same for
    one material covering the whole mesh, by-polygon for materials covering
    faces, on the geometry's first layer. One material a uuid: ``state``,
    the dict one save hands every call, holds the ones made so far by uuid
    (``shaders``), the PNG names taken so far (``taken``) and the records
    naming each PNG's path (``files``, for :func:`finish`). The twin of
    ``_write._write_materials``, which says what is written and why"""
    from cgmath.formats._native.write_mesh import add_element, element

    shaders = state.setdefault("shaders", {})
    state.setdefault("taken", set())
    state.setdefault("files", [])
    for material in materials:
        made = None if material.uuid is None else shaders.get(material.uuid)
        if made is None:
            made = _surface(scene, material, state)
            if material.uuid is not None:
                shaders[material.uuid] = made
        scene.connect(made, node)

    if len(materials) == 1 and materials[0].faces is None:
        mapping = "eAllSame"
        indices = np.zeros(1, dtype=np.int32)
    else:
        mapping = "eByPolygon"
        indices = np.zeros(len(mesh.counts), dtype=np.int32)
        for place, material in enumerate(materials):
            indices[np.asarray(material.faces, dtype=np.int64)] = place
    add_element(shape, element("LayerElementMaterial", "", mapping, "eIndexToDirect", ("Materials", indices)), layer=0)


def finish(scene, state, filename) -> None:
    """the paths of the PNGs the textures of one save embed, named as the
    SDK names a PNG beside ``filename``, the file being written: the
    file's folder joined to the PNG's name, the name alone as the relative
    path (see the module's notes). Until it is called a texture names its
    PNG by its name alone"""
    folder = os.path.dirname(os.path.abspath(os.fspath(filename)))
    for name, video, named, own in state.get("files", ()):
        path = os.path.join(folder, name)
        video.set("Path", path)
        named.values = [path]
        own.values   = [path]
