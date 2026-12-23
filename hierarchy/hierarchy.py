from __future__ import annotations

import copy
import inspect
import itertools
import bisect
import json
import operator
import os
import re
import sys
import threading
import urllib.parse
import uuid
import warnings
import weakref
from collections import deque
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any, List, Optional, overload, Union

import numpy as np
from cgmath.data import (
    _NoRoute,
    FORWARD_MARK,
    ITEMS_KEY,
    Array,
    Data,
    DataList,
    ImmutableArray as numpy_array,
    _as_declared,
    _class_attribute,
    _dropped,
    _forward_doc,
    _retired,
    _mask_to_indices,
    _NO_DEFAULT,
    _arrays_back,
    _plain,
    _refusal,
    _tree_copy,
    forward,
)
from cgmath.formats import save_fbx as _save_fbx
from cgmath.formats._fbx_io import load_sdk, open_fbx, typed
from cgmath.formats.glb import load_model
from cgmath.hierarchy.anim_curve import _INFINITY_CODES as _CURVE_INFINITIES
from cgmath.hierarchy.anim_curve import CLAMP_TOLERANCE, CLAMP_TOLERANCE_DEGREES, AnimCurveData
from cgmath.transforms import (
    euler_filter,
    euler_reorder,
    euler_slerp,
    euler_to_matrix,
    matrix_local as local_matrix,
    matrix_multiply,
    matrix_to_euler,
    matrix_to_quaternion,
    quaternion_conjugate as q_conjugate,
    quaternion_multiply as q_multiply,
    quaternion_normalize as q_normalize,
    quaternion_slerp as q_slerp,
    quaternion_to_euler,
    quaternion_to_matrix,
)
from cgmath.transforms.main import _euler_filter_by


try:
    from pygltflib import GLTF2
except ImportError:
    GLTF2 = None

# None without the SDK, or for a module named fbx that is not it (load_sdk)
FBX = load_sdk()
if FBX is not None:
    from cgmath.formats.fbx import LOGGER as _FBX_LOGGER, FbxExporter, _ascii_read_back, _user_property_value
else:
    FbxExporter          = None
    _FBX_LOGGER          = None
    _ascii_read_back     = None
    _user_property_value = None


__all__ = [
    "AnimCurveData",
    "ClipData",
    "ClipList",
    "HierarchyData",
    "PerTake",
    "TransformData",
    "TransformList",
    "MAYA_ATTRIBUTE_MAP",
    "SUPPORTED_NODE_TYPES",
    "generate_uuid",
    "load",
    "load_fbx",
    "load_glb",
    "validate_uuid",
]


# attribute names mapped against Autodesk Maya
MAYA_ATTRIBUTE_MAP = {
    "_scale": "scale",
    "_shear": "shear",
    "_rotate": "rotate",
    "_translate": "translate",
    "_rotate_order": "rotateOrder",
    "_rotate_axis": "rotateAxis",
    "_joint_orient": "jointOrient",
    "_segment_scale_compensate": "segmentScaleCompensate",
    "_radius": "radius",
    "_visibility": "visibility",
    "_draw_style": "drawStyle",
}

# the node types a TransformData can describe.
# anything else (constraints, ikHandles, etc.) is only a transform by inheritance,
# it can't be rebuilt nor exported from this data and is skipped along with its children.
SUPPORTED_NODE_TYPES = ("transform", "joint", "locator")

# what a reader or a writer does not do names the package that does not
_FORK = "cgmath"

# ---------------------------------------------------------------------------- #


def _fbx_enum(owner, scope: str, name: str):
    """reads an fbx sdk enum through either of its two spellings

    Newer bindings nest the values in a scope class, ``FbxNodeAttribute.EType
    .eSkeleton``, where older ones hang them straight off the owner.
    """
    return getattr(getattr(owner, scope, owner), name)


def _duplicate_leaf(node, nodes) -> bool:
    """whether a glb node is a childless copy of its own parent

    three.js writes every joint of a skinned rig twice: the joint itself, and
    a childless node of the same name parented straight underneath it. The two
    collide by name in a dcc, which cannot then say which one a parent
    reference means, and the copy is never the one an animation targets.

    ``parent_index`` is set on every node by ``order_nodes_root_first``, which
    ``load_model`` runs before it returns.
    """
    if node.children or node.parent_index < 0:
        return False

    return bool(node.name) and node.name == nodes[node.parent_index].name


def _glb_node_type(node, nodes) -> Optional[str]:
    """the node type ``load_glb`` reads a glb node as, None for one it skips

    A momentum file says what each node is, and only its joints and locators
    are kept. Anything else is read style2: every node is a joint but one
    holding a mesh. That node is told by its mesh, not its name: a namespaced
    name such as "ns:body" says nothing about what the node holds.
    """
    if (
        not node.name
        or node.skin is not None
        or node.name == "RootNode"
        or _duplicate_leaf(node, nodes)
    ):
        return None

    # momentum skeleton, only keep joints and locators
    if node.extensions and "FB_momentum" in node.extensions:
        momentum = node.extensions["FB_momentum"]
        if "limitOrigin" in momentum:
            return None
        if momentum["type"] == "skeleton_joint":
            return "joint"
        if momentum["type"] == "locator":
            return "locator"
        return None

    # style2, everything's a joint but a node holding a mesh
    return "joint" if node.mesh is None else None


def _glb_columns(model, rig, filename: str) -> dict:
    """pairs a glb's node indexes with the rows of a rig read from it

    A file addresses nodes by index, and it can hold two nodes under the same
    name -- a rig exported once per mesh carries the whole skeleton twice --
    so the pairing is positional rather than by name. The rig is built from
    the same parent first walk of the file and only drops the nodes
    ``_glb_node_type`` skips, so walking that order over the nodes it keeps
    pairs them, and names are read to confirm the walk stayed in step rather
    than to do the matching. A skipped node never takes a row: a mesh named
    like a joint would otherwise hand that joint its animation.
    """
    column    = {}
    cursor    = 0
    rig_names = list(rig.name)

    for index in model.ordered_node_indexes:
        node = model.nodes[index]
        if _glb_node_type(node, model.nodes) is None:
            continue

        if cursor < len(rig_names) and node.name == rig_names[cursor]:
            column[index] = cursor
            cursor += 1

    if cursor != len(rig_names):
        raise ValueError(
            f"{filename!r} does not line up with the rig read from it: "
            f"matched {cursor} of {len(rig_names)} nodes"
        )

    return column


def _sample_gltf(sampler, times: np.ndarray, width: int) -> np.ndarray:
    """resamples one gltf sampler onto ``times``

    glTF keys every property on its own timeline, so a frame grid has to be
    interpolated rather than read off. Outside the authored range the first
    and last keys hold.

    A held (STEP) key shows from the frame it was keyed for. glTF stores
    key times as float32 seconds, and the rounding of a key and of the
    grid's first key can put a key on a frame up to one float32 spacing
    after that frame's time, so a time within one spacing before a key, the
    spacing taken at the key time, counts as on the key; of two keys on one
    time that way, the later shows. A key exactly on a time, on the time's
    own float32 value whichever side of the time float32 put it, keeps it,
    as glTF's own sampler gives for a key at or before the time, though a
    second key sits a spacing after it, and of two keys on that value the
    later shows. A key further off, half a frame say, shows from the next
    time on. Linear and cubic samplers are read at the times as given.
    """
    keys   = np.asarray(sampler.keyframe_times, dtype=float).ravel()
    values = np.asarray(sampler.keyframe_values, dtype=float)
    cubic  = sampler.interpolation == "CUBICSPLINE"

    # a cubic key is three values wide: in tangent, value, out tangent
    values = values.reshape(len(keys), 3, width) if cubic else values.reshape(-1, width)

    if len(keys) == 1:
        single = values[0, 1] if cubic else values[0]
        return np.repeat(single[None, :], len(times), axis=0)

    clamped = np.clip(times, keys[0], keys[-1])
    right   = np.clip(np.searchsorted(keys, clamped, side="right"), 1, len(keys) - 1)
    left    = right - 1

    span    = keys[right] - keys[left]
    safe    = np.where(span > 0.0, span, 1.0)
    weight  = np.where(span > 0.0, (clamped - keys[left]) / safe, 0.0)

    if sampler.interpolation == "STEP":
        # a held key owns the instant it lands on, including the last one,
        # so this indexes the key rather than the segment ahead of it, and
        # the times up to one float32 spacing of the key time before it.
        # The times go in unclamped: one before the first key shows that
        # key, even with a second key within a spacing of it. A key on a
        # time's own float32 value is exactly on it, whichever side of the
        # time float32 put it, and keeps it, though a second key sits a
        # spacing after it
        early = keys - np.spacing(np.abs(keys).astype(np.float32)).astype(float)
        snapped = np.clip(
            np.searchsorted(early, times, side="right") - 1, 0, len(keys) - 1
        )
        exact = times.astype(np.float32).astype(float)
        plain = np.clip(
            np.searchsorted(keys, exact, side="right") - 1, 0, len(keys) - 1
        )
        return values[np.where(keys[plain] == exact, plain, snapped)]

    if cubic:
        # the spec scales the tangents by the segment length
        u   = weight[:, None]
        uu  = u * u
        uuu = uu * u
        return (
            (2.0 * uuu - 3.0 * uu + 1.0) * values[left, 1]
            + (uuu - 2.0 * uu + u) * (span[:, None] * values[left, 2])
            + (-2.0 * uuu + 3.0 * uu) * values[right, 1]
            + (uuu - uu) * (span[:, None] * values[right, 0])
        )

    if width == 4:
        # a component wise lerp of two quaternions is not a rotation
        return q_slerp(values[left], values[right], weight)

    return values[left] + (values[right] - values[left]) * weight[:, None]


def _glb_rig(cls, data, scale_factor: float) -> tuple:
    """the rig a parsed glb, ``data`` (``load_model``'s), holds, as ``cls``,
    and each node's dict, None for a node skipped, as
    :meth:`HierarchyData.load_glb` reads them"""
    # None stands for a node skipped; _glb_columns skips the same ones.
    # glTF gives a node a matrix or translation, rotation and scale; a
    # matrix is split once the hierarchy is built
    node_list = []
    matrices  = {}
    for node in data.nodes:
        node_list.append(None)

        node_type = _glb_node_type(node, data.nodes)
        if node_type is not None:
            new_node              = {"name": node.name}
            new_node["node_type"] = node_type
            new_node["uuid"]      = generate_uuid()

            if node.matrix:
                matrices[new_node["uuid"]] = node.matrix

            if node.scale:
                new_node["scale"] = node.scale

            if node.rotation:
                new_node["rotate"] = node.rotation

            if node.translation:
                new_node["translate"] = node.translation

            if node.children:
                new_node["children"] = node.children

            node_list[-1] = new_node

    # convert the dict so it matches the TransformData class properties
    hierarchy_data = {}

    # load_model already walked the file's tree parent first. The node
    # array itself carries no such promise -- exporters write it leaf
    # first often enough -- and a dcc has to create a parent before it
    # can parent anything to it.
    for position in data.ordered_node_indexes:
        node = node_list[position]
        if node is not None:
            # convert children to parent_uuid
            if "children" in node:
                for index in node.pop("children", None):
                    if node_list[index] is not None:
                        node_list[index]["parent_uuid"] = node["uuid"]

            # convert rotation to joint_orient
            if "rotate" in node:
                Q                    = node.pop("rotate", None)
                node["joint_orient"] = np.degrees(quaternion_to_euler(Q, 0)[0])

            # convert translation to translate
            if "translate" in node:
                node["translate"] = np.array(node["translate"]) * scale_factor

            hierarchy_data[node["uuid"]] = node

    # set the pose_frame if requested
    hierarchy_data                          = cls.from_dict(hierarchy_data)
    hierarchy_data.segment_scale_compensate = False

    # glTF's column major numbers are the rows of a row vector matrix.
    # The turn then goes on joint_orient in xyz, rotate 0, as a node's
    # quaternion does, so either form of a node holds the same channels
    by_uuid = {node.uuid: node for node in hierarchy_data}
    for uuid, matrix in matrices.items():
        M = np.array(matrix, dtype=float).reshape(4, 4)
        M[3, :3] *= scale_factor
        node              = by_uuid[uuid]
        node.matrix       = M
        Q                 = node.quaternion
        node.rotate       = np.zeros(3, dtype=float)
        node.rotate_axis  = np.zeros(3, dtype=float)
        node.joint_orient = np.degrees(quaternion_to_euler(Q, 0)[0])
    return hierarchy_data, node_list


def _glb_take_clip(cls, model, rig, column, animations, animation, scale_factor, fps, start_frame, take):
    """``animations[animation]`` of a parsed glb, ``model``, as ``cls``, a
    ClipData named ``take``, on ``rig`` (the file's rig) through ``column``
    (:func:`_glb_columns`), as :meth:`ClipData.load_glb` reads it"""
    channels = []
    for channel in animations[animation].channels if animations else []:
        if channel.path not in ("scale", "rotation", "translation"):
            continue
        if channel.node not in column:
            continue

        channels.append((channel, column[channel.node]))

    # the grid spans the channels actually used: a sampler belonging to a
    # node the rig dropped would otherwise stretch it
    spans = [
        np.asarray(
            animations[animation].samplers[channel.sampler].keyframe_times,
            dtype=float,
        ).ravel()
        for channel, _ in channels
    ]
    spans = [keys for keys in spans if keys.size]

    if not spans:
        return cls(rig, frames=1, start_frame=start_frame, fps=fps, take=take)

    first  = min(keys[0] for keys in spans)
    last   = max(keys[-1] for keys in spans)

    frames = _glb_frame_count(first, last, fps)
    grid   = first + np.arange(frames) / fps
    times  = grid.copy()
    if frames > 1:
        # the last frame can fall a hair before the last key: float32
        # stored the key a hair late, or float64 rounded the frame's time
        # a hair short of it. That frame samples the key itself, so a
        # held last key still shows, unless a held channel's own key sits
        # exactly on the frame's time (below)
        times[-1] = max(times[-1], last)

    clip = cls(rig, frames=frames, start_frame=start_frame, fps=fps, take=take)

    # seeded with the rest pose, which is what unanimated nodes keep
    scale     = np.array(clip.frames.scale)
    rotate    = np.array(clip.frames.rotate)
    translate = np.array(clip.frames.translate)

    for channel, index in channels:
        sampler = animations[animation].samplers[channel.sampler]

        # a held key exactly on the last frame's time, its float32 value,
        # keeps that frame, as on any other frame, though a second key
        # sits a spacing after it: that channel reads the last frame on
        # the grid
        at = times
        if sampler.interpolation == "STEP":
            held = np.asarray(sampler.keyframe_times, dtype=float)
            if np.any(held == float(np.float32(grid[-1]))):
                at = grid

        if channel.path == "translation":
            translate[:, index] = _sample_gltf(sampler, at, 3) * scale_factor
        elif channel.path == "scale":
            scale[:, index] = _sample_gltf(sampler, at, 3)
        else:
            # the rest branch puts the node's orientation in joint_orient,
            # so rotate carries the delta from it and nothing else
            node = clip[index]
            delta = q_multiply(
                q_conjugate(node.quaternion),
                q_normalize(_sample_gltf(sampler, at, 4)),
            )
            rotate[:, index] = np.degrees(
                quaternion_to_euler(delta, node.rotate_order)
            )

    orders                = np.asarray(clip.rotate_order, dtype=np.intp)
    clip.frames.scale     = scale
    clip.frames.rotate    = np.degrees(euler_filter(np.radians(rotate), orders))
    clip.frames.translate = translate
    clip.frame            = 0
    return clip


def _glb_frame_count(first: float, last: float, fps: float) -> int:
    """the frames a glTF animation from ``first`` to ``last`` seconds spans at
    ``fps``, both ends included

    glTF stores key times as float32 seconds, so keys on whole frames read
    back a hair off them: frames 0 and 1 at 24 fps are 1.00000003 frames
    apart, which a plain ceil counts as 3 frames. A span within one float32
    spacing of a whole number of frames, the spacing taken at the larger in
    size of the first and last key times (the last key's for any clip from
    0 on), is that whole number, and its last whole frame can fall a hair
    before the last key: on two frames or more the caller samples that
    frame on the key itself, unless a held channel's own key sits exactly
    on the frame, on its float32 time, and keys within one spacing of each
    other give one frame, on the first. Any other span rounds up, so its
    last key falls inside the grid rather than past its end. The spacing
    grows with the time, so the snap reaches further on a key minutes in
    than on one near zero.
    """
    span  = float(last - first) * fps
    whole = round(span)
    grain = float(np.spacing(np.float32(max(abs(first), abs(last))))) * fps

    if abs(span - whole) <= grain:
        return whole + 1
    return int(np.ceil(span)) + 1


def _is_sequence(obj, ndim: int = 1) -> bool:
    """tests if given input is a sequence matching the desired dimension number"""
    if isinstance(obj, Iterable) and not isinstance(obj, (str, bytes, dict, set)):
        obj = np.asarray(obj)
        return obj.ndim == ndim
    return False


def _square_rows(rows: np.ndarray) -> np.ndarray:
    """whether each (..., 3, 3) stack of unit rows is square: no pair's
    cosine, what the shear entries read to first order, past 1e-12. A row
    that is not finite shows no shear, so it reads square"""
    a, b, c = rows[..., 0, :], rows[..., 1, :], rows[..., 2, :]
    off = (
        (np.abs(np.einsum("...i,...i", a, b)) > 1e-12)
        | (np.abs(np.einsum("...i,...i", a, c)) > 1e-12)
        | (np.abs(np.einsum("...i,...i", b, c)) > 1e-12)
    )
    return ~off


def _rigid_rows(block: np.ndarray) -> np.ndarray:
    """whether each (..., 3, 3) block is one length times a rotation: rows
    square and of one length, each within 1e-12"""
    length = np.einsum("...ij,...ij->...i", block, block) ** 0.5
    top    = length.max(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        even  = (np.abs(length / top - 1.0) <= 1e-12).all(axis=-1)
        plain = _square_rows(block / length[..., None])
    return even & plain


def _gram_schmidt(rows: np.ndarray, least) -> tuple:
    """the rows of (m, 3, 3) ``rows`` squared in x, y, z order, each row less
    what the ones above it hold, a row at most ``least`` long (m, 1) set to 0"""
    def unit(row):
        size = np.einsum("...i,...i", row, row)[..., None] ** 0.5
        on   = size > least
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(on, row / size, 0.0), np.where(on, row, 0.0)

    def less(row, u):
        return row - np.einsum("...i,...i", row, u)[..., None] * u

    # twice: one pass leaves a row off square by what the rows' condition
    # number makes of round-off, and a world can hold 1e10 of it
    u0, r0 = unit(rows[:, 0])
    u1, r1 = unit(less(less(rows[:, 1], u0), u0))
    v2 = less(less(rows[:, 2], u0), u1)
    u2, r2 = unit(less(less(v2, u0), u1))
    return np.stack([u0, u1, u2], axis=-2), np.stack([r0, r1, r2], axis=-2)


def _unit_rows(block: np.ndarray) -> np.ndarray:
    """(..., 3, 3): the rows at length 1; where a pair's cosine passes 1e-12,
    Maya's orientation of the block, rows x, y, z by Gram-Schmidt. A mirror
    stays in it: :func:`_no_mirror` is the caller's. An element that is not
    finite keeps its rows"""
    length = np.einsum("...ij,...ij->...i", block, block) ** 0.5
    rows   = block / length[..., None]
    plain  = _square_rows(rows)
    if plain.all():
        return rows
    off = ~plain & np.isfinite(rows).all(axis=(-2, -1))
    if off.any():
        rows[off] = _gram_schmidt(rows[off], 0.0)[0]
    return rows


def _no_mirror(rows: np.ndarray) -> np.ndarray:
    """(..., 3, 3) orthonormal rows, row z negated where their determinant is
    negative: Maya's mirror on z. A determinant that is not finite stays"""
    rows            = np.array(rows, dtype=float)
    z               = rows[..., 2, :]
    rows[..., 2, :] = np.where(np.linalg.det(rows)[..., None] < 0, -z, z)
    return rows


# --- aiming: the axes a node turns to, as Maya's aimConstraint and its
# orient joint build them --- #

# a node's own axes by name, for aim_axis and up_axis
_AXIS_NAMES = {
    "x":  (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y":  (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "z":  (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}

# two directions whose angle has a sine under this run along one line: an
# up along the aim gives no direction across it and a target straight
# behind has no shortest turn
_ALONG = 1e-9

# a bone turning from the one before it by an angle whose sine is under
# this, 0.1 degree, about 1 mm over a 50 cm bone, runs straight on:
# orient_chain reads no bend from it, the noise of nodes placed in a line
# by hand, where a pre-bend is a degree or more
_STRAIGHT = float(np.sin(np.radians(0.1)))


def _axis_vector(axis, what: str) -> np.ndarray:
    """``axis``, one of a node's own axes, as a unit (3,) vector: X, Y or Z
    (0, 1, 2), "x", "+x" or "-x" ... "-z", or any (3,) vector. ValueError
    names ``what`` for anything else: a bool, another int, a zero vector"""
    hint = f"{what} takes X, Y or Z (0, 1, 2), 'x', '-x' ... '-z', or a (3,) vector"
    if isinstance(axis, (bool, np.bool_)):
        raise ValueError(f"{hint}, not {axis!r}")
    if isinstance(axis, str):
        vector = _AXIS_NAMES.get(axis.strip().lower())
        if vector is None:
            raise ValueError(f"{hint}, not {axis!r}")
        return np.array(vector)
    if isinstance(axis, (int, np.integer)):
        if not 0 <= axis <= 2:
            raise ValueError(f"{hint}, not {axis!r}: a negative axis is '-x', '-y' or '-z'")
        return np.eye(3)[int(axis)]
    try:
        vector = np.asarray(axis, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{hint}, not {axis!r}") from None
    if vector.shape != (3,) or not np.isfinite(vector).all() or not vector.any():
        raise ValueError(f"{hint}, finite and not zero, not {axis!r}")
    return vector / np.linalg.norm(vector)


def _aim_axes(aim_axis, up_axis) -> tuple:
    """(aim, up), the node's own axes that aim and lean up, unit (3,)
    vectors, the up made square to the aim. ValueError when the two run
    along one line, which leaves the up no direction across the aim"""
    aim  = _axis_vector(aim_axis, "aim_axis")
    up   = _axis_vector(up_axis, "up_axis")
    side = up - np.dot(up, aim) * aim
    if np.linalg.norm(side) < _ALONG:
        raise ValueError(f"aim_axis {aim.tolist()} and up_axis {up.tolist()} run along one line")
    return aim, side / np.linalg.norm(side)


def _half_turn(aim: np.ndarray) -> np.ndarray:
    """(3, 3): the half turn, in the node's own axes, that points ``aim``
    straight back, about the axis Maya's aimConstraint and orient joint
    pick: the aim crossed with the axis before its largest component, z
    before x, x before y, y before z"""
    i    = int(np.argmax(np.abs(aim)))
    axis = np.cross(aim, np.eye(3)[(i - 1) % 3])
    axis = axis / np.linalg.norm(axis)
    return 2.0 * np.outer(axis, axis) - np.eye(3)


def _shortest_turn(start: np.ndarray, aim: np.ndarray, toward: np.ndarray) -> np.ndarray:
    """(..., 3, 3): the axes ``start`` (rows) turned the shortest way that
    takes the node's ``aim`` axis onto ``toward``; where ``toward`` runs
    straight back, Maya's half turn (:func:`_half_turn`)"""
    start  = np.asarray(start, dtype=float)
    toward = np.asarray(toward, dtype=float)
    toward = toward / np.linalg.norm(toward, axis=-1, keepdims=True)
    now    = np.einsum("j,...jk->...k", aim, start)
    cos    = np.einsum("...k,...k->...", now, toward)
    k      = np.cross(now, toward)  # the turn's axis, at the length of its sine
    sine   = np.linalg.norm(k, axis=-1)
    unit   = np.where(sine[..., None] > 0.0, k / np.where(sine > 0.0, sine, 1.0)[..., None], 0.0)

    # Rodrigues for row vectors: v -> v cos + k x v + (1 - cos) (v . u) u
    cross            = np.zeros(k.shape[:-1] + (3, 3))
    cross[..., 0, 1] = k[..., 2]
    cross[..., 0, 2] = -k[..., 1]
    cross[..., 1, 0] = -k[..., 2]
    cross[..., 1, 2] = k[..., 0]
    cross[..., 2, 0] = k[..., 1]
    cross[..., 2, 1] = -k[..., 0]
    turn             = cos[..., None, None] * np.eye(3) + cross
    turn += (1.0 - cos)[..., None, None] * unit[..., :, None] * unit[..., None, :]
    turned = start @ turn

    behind = (sine < _ALONG) & (cos < 0.0)
    if behind.any():
        turned[behind] = _half_turn(aim) @ start[behind]
    return turned


def _aim_turns(aim, up, toward, up_toward, start, now) -> tuple:
    """(axes, moved): the (..., 3, 3) world axes (rows) that point the
    node's ``aim`` axis along ``toward`` with its ``up`` axis, square to the
    aim, leaning toward ``up_toward``, and where they are new.

    Gram-Schmidt of both pairs, as Maya's aimConstraint builds them. Where
    ``up_toward`` gives no direction across ``toward``, along it or zero,
    the shortest turn from ``start``, the parent's axes, as Maya turns;
    ``up_toward`` None turns the shortest way from ``now``, the axes the
    node has, its roll kept. A ``toward`` of zero keeps ``now``."""
    toward = np.asarray(toward, dtype=float)
    now    = np.asarray(now, dtype=float)
    length = np.linalg.norm(toward, axis=-1)
    moved  = length > 0.0
    axes   = now.copy()
    if not moved.any():
        return axes, moved

    if up_toward is None:
        axes[moved] = _shortest_turn(now[moved], aim, toward[moved])
        return axes, moved

    A      = toward / np.where(moved, length, 1.0)[..., None]
    U      = np.asarray(up_toward, dtype=float)
    reach  = np.linalg.norm(U, axis=-1)
    U      = U - np.einsum("...k,...k->...", U, A)[..., None] * A
    across = np.linalg.norm(U, axis=-1)
    framed = moved & (across > _ALONG * reach)
    if framed.any():
        U            = U[framed] / across[framed][..., None]
        world        = np.stack([A[framed], U, np.cross(A[framed], U)], axis=-2)
        local        = np.array([aim, up, np.cross(aim, up)])
        axes[framed] = local.T @ world

    fallen = moved & ~framed
    if fallen.any():
        axes[fallen] = _shortest_turn(np.asarray(start, dtype=float)[fallen], aim, toward[fallen])
    return axes, moved


def _parent_axes(node) -> np.ndarray:
    """(3, 3): the axes of ``node``'s parent, the world's for a root, as
    Maya's orientation reads them: what a node turns from when its up gives
    no direction"""
    parent = node.get_parent()
    if not isinstance(parent, TransformData):
        return np.eye(3)
    return _no_mirror(_unit_rows(parent.world_matrix[:3, :3]))


def _as_quaternion(axes: np.ndarray) -> np.ndarray:
    """(..., 3, 3) axes (rows) as (..., 4) quaternions, what match_rotate takes"""
    axes              = np.asarray(axes, dtype=float)
    lead              = axes.shape[:-2]
    matrix            = np.zeros((int(np.prod(lead, dtype=int)), 4, 4))
    matrix[:, :3, :3] = axes.reshape(-1, 3, 3)
    matrix[:, 3, 3]   = 1.0
    return matrix_to_quaternion(matrix).reshape(lead + (4,))


def _is_above(above, node) -> bool:
    """whether ``above`` is one of ``node``'s ancestors"""
    lookups, seen = _Lookups(), set()
    current = lookups.parent(node)
    while isinstance(current, TransformData) and id(current) not in seen:
        if current is above:
            return True
        seen.add(id(current))
        current = lookups.parent(current)
    return False


def _aim_node(node, value, what: str):
    """the node ``value`` names for ``node`` to aim with: a TransformData,
    or the name or uuid of a node of ``node``'s hierarchy; None for a value
    that is a position or a vector. TypeError for a clip or a part of one,
    which holds every frame"""
    if isinstance(value, (_Part, _Frames, _FrameAxis)):
        raise TypeError(
            f"{what} is a clip, which holds every frame: aim the clip with clip.aim_at, "
            "or aim at a node of one frame, eg clip.frames[i]['hip']"
        )
    if isinstance(value, TransformData):
        return value
    if isinstance(value, str):
        owner = node._hierarchy
        if owner is None:
            raise ValueError(f"{what} {value!r} names a node of {node.name!r}'s hierarchy, and it is in none")
        return _held_node(owner, value)
    return None


def _point3(value, what: str) -> np.ndarray:
    """``value`` as a finite (3,) float array; ValueError otherwise"""
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{what} takes a node, a name, a uuid or a (3,) value, not {value!r}") from None
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"{what} takes a node, a name, a uuid or a finite (3,) value, not {value!r}")
    return point


def _aim_per_node(nodes, value, what: str, allow_none: bool) -> list:
    """``value`` as one (node, (3,) value) pair a node, the other None: one
    node, name, uuid or (3,) value for every node, or one each, (n, 3)
    values or a list; None for every node or in the list where
    ``allow_none``"""
    count = len(nodes)

    def one(node, item):
        if item is None:
            if allow_none:
                return None, None
            raise ValueError(f"{what} is None for {node.name!r}")
        found = _aim_node(node, item, what)
        return (found, None) if found is not None else (None, _point3(item, what))

    if value is None or isinstance(value, (TransformData, str, _Part, _Frames, _FrameAxis)):
        return [one(node, value) for node in nodes]

    if isinstance(value, (TransformList, list, tuple)) and any(
        item is None or isinstance(item, (TransformData, str, _Part, _Frames, _FrameAxis)) for item in value
    ):
        if len(value) != count:
            raise ValueError(f"expected one {what} for each of the {count} nodes, got {len(value)}")
        return [one(node, item) for node, item in zip(nodes, value)]

    try:
        values = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{what} takes nodes, names, uuids or (3,) values, not {value!r}") from None
    if values.shape == (3,):
        return [one(node, values) for node in nodes]
    if values.shape == (count, 3):
        return [one(node, row) for node, row in zip(nodes, values)]
    raise ValueError(f"{what} takes one (3,) value or one a node, ({count}, 3), not shape {values.shape}")


def _waves(needs: list, what: str) -> list:
    """each entry's wave: 0 for one that needs none of the others, else one
    past the latest it needs; ValueError naming ``what`` where the needs
    close a loop"""
    count = len(needs)
    wave  = [0] * count
    users = [[] for _ in range(count)]
    left  = [len(need) for need in needs]
    for i, need in enumerate(needs):
        for j in need:
            users[j].append(i)

    queue = deque(i for i in range(count) if not left[i])
    done  = 0
    while queue:
        j = queue.popleft()
        done += 1
        for i in users[j]:
            wave[i] = max(wave[i], wave[j] + 1)
            left[i] -= 1
            if not left[i]:
                queue.append(i)
    if done < count:
        raise ValueError(f"{what} close a loop: a node's target turns with a node that aims at it")
    return wave


def _refuse_clip(nodes, what: str) -> None:
    """TypeError when any of ``nodes`` is a clip's or a frame of one's: an
    edit of the rest pose a clip is made from"""
    for owner, _ in _by_owner(nodes):
        if isinstance(owner, _FramePose) or getattr(owner, "_blocks", None):
            raise TypeError(
                f"{what} edits the rest pose a clip is made from: "
                "run it on the HierarchyData before making the clip"
            )


def _keep_world(node, world: np.ndarray) -> None:
    """puts ``node`` back at ``world`` under its parent as it stands now, as
    Maya's orient joint puts back a child it leaves alone: a joint keeps its
    rotate, rotate_axis, scale and shear, its translate and joint_orient
    rewritten; a node that is no joint goes through the world_matrix setter,
    its translate and rotate rewritten"""
    if node.node_type != "joint":
        node.world_matrix = world
        return

    # the local matrix is S * Sh * RO * R * JO * IS * T: the translate is
    # its last row, and JO what is left of its block once the rest is
    # divided out
    local = np.dot(world, np.linalg.inv(node.get_parent_matrix()))
    head  = node.scale_matrix @ node.shear_matrix @ node.rotate_axis_matrix @ node.rotate_matrix
    IS    = node.parent_scale_inverse_matrix
    JO    = np.eye(4)

    JO[:3, :3]        = np.linalg.inv(head[:3, :3]) @ local[:3, :3] @ np.linalg.inv(IS[:3, :3])
    node.translate    = local[3, :3]
    node.joint_orient = np.degrees(matrix_to_euler(JO, 0))[0]


def _invertible(block: np.ndarray) -> np.ndarray:
    """whether each (..., 3, 3) block has a finite inverse to take, by the
    pivots np.linalg.inv itself meets"""
    det = np.linalg.det(block)
    return (det != 0.0) & np.isfinite(det)


def _permuted_signs(scale, rotation, shear, wanted) -> tuple:
    """a split's (..., 3) scale and shear and (..., 3, 3) rotation, its mirror
    moved to the axes the signs of ``wanted`` hold it on

    [S][Sh][Q] is [S D][D Sh D][D Q] for any D of +-1, the block unchanged,
    and an even count of -1 leaves Q a rotation. The signs of a block and of
    ``wanted`` part on an even count of rows, but a flat row reads no sign of
    its own: the shortest row takes the one left over.
    """
    flip = np.where(scale * wanted < 0.0, -1.0, 1.0)
    odd  = flip.prod(axis=-1, keepdims=True) < 0.0
    flip = np.where(odd & np.eye(3, dtype=bool)[np.abs(scale).argmin(axis=-1)], -flip, flip)
    x, y, z = flip[..., 0], flip[..., 1], flip[..., 2]
    shear = shear * np.stack([x * y, x * z, y * z], axis=-1)
    return scale * flip, rotation * flip[..., None], shear


def _rotation(matrix: np.ndarray) -> np.ndarray:
    """returns a copy of 4x4 matrices holding only their rotation

    scale is divided out of the rotation block and the translation row is
    zeroed, so the result composes as a pure orientation. Rows that are not
    square give Maya's orientation of the block (:func:`_unit_rows`), so a
    world that shears has the rotation Maya's split reads off it.
    """
    matrix              = np.array(matrix, dtype=float)
    matrix[..., :3, :3] = _unit_rows(matrix[..., :3, :3])
    matrix[..., 3, :3]  = 0.0
    return matrix


def _scale_and_rotation(block: np.ndarray, current: np.ndarray) -> tuple:
    """splits a 3x3 [S][Q] block into its signed scale S and rotation Q

    each row of the block is a scale times a row of Q, so the row lengths
    are the scale. a mirror (a negative determinant) goes on scale z, the
    way Maya splits a matrix. a zero scale flattens its row, so the block
    says nothing of where that row points: it comes from ``current``, the
    orientation the node has now, squared to the rows the block does set.
    """
    scale = np.einsum("...i,...i", block, block) ** 0.5
    held  = scale > 1e-12 * scale.max()

    if held.all():
        if np.linalg.det(block) < 0:
            scale[2] = -scale[2]
        return scale, block / scale[:, None]

    rotation       = np.array(current, dtype=float)
    rotation[held] = block[held] / scale[held, None]

    if held.sum() == 2:
        # one zero scale: its row closes the right handed frame
        i           = np.flatnonzero(~held)[0]
        rotation[i] = np.cross(rotation[(i + 1) % 3], rotation[(i + 2) % 3])

    elif held.sum() == 1:
        # two zero scales: the current row that leans least on the held one
        # is squared to it, and the last row closes the right handed frame
        i = np.flatnonzero(held)[0]
        j, k = (i + 1) % 3, (i + 2) % 3
        u = rotation[i]
        if abs(np.dot(rotation[j], u)) <= abs(np.dot(rotation[k], u)):
            v           = rotation[j] - np.dot(rotation[j], u) * u
            rotation[j] = v / np.linalg.norm(v)
            rotation[k] = np.cross(u, rotation[j])
        else:
            v           = rotation[k] - np.dot(rotation[k], u) * u
            rotation[k] = v / np.linalg.norm(v)
            rotation[j] = np.cross(rotation[k], u)

    # three zero scales leave the current orientation as it is
    return scale, rotation


def _scale_shear_and_rotation(block, current, held) -> tuple:
    """splits a 3x3 [S][Sh][Q] block into its signed scale, rotation and
    shear, ``(scale, rotation, shear)``, as Maya's xform -m does

    Maya's split is Gram-Schmidt on rows x, y, z, a mirror on scale z, xz and
    yz signed by it. A row-length split whose rows come out square within
    1e-12 is that split already, so a block with no shear in it is
    :func:`_scale_and_rotation`'s to the bit, shear 0. Any other block is a
    stack of one for :func:`_scales_shears_and_rotations`.

    A row at most 1e-12 of the longest row long is flat: its direction comes
    from ``current`` and the shear entries it defines, xy for row y, xz and
    yz for row z, keep what ``held`` holds. A block that is not finite is
    square here and every row of it flat.
    """
    scale, rotation = _scale_and_rotation(block, current)
    lengths = np.abs(scale)
    least   = 1e-12 * lengths.max()
    y, z = lengths[1] > least, lengths[2] > least

    if _square_rows(rotation):
        shear = np.zeros(3)
        if not y:
            shear[0] = held[0]
        if not z:
            shear[1:] = held[1:]
        return scale, rotation, shear

    # the stack's split on a stack of one: near gimbal the last bit of a
    # rotation picks the euler branch, so the two routes share every bit
    s, r, h = _scales_shears_and_rotations(
        block[None], np.asarray(current, dtype=float)[None], np.asarray(held, dtype=float)[None]
    )
    return s[0], r[0], h[0]


def _same_transform(A: np.ndarray, B: np.ndarray) -> bool:
    """whether two 4x4 matrices hold the same transform, up to round-off

    a matrix that came through a product or an inverse differs in its last
    bits from the one the channels compute. taking that for a change would
    rebuild the channels from it, and rotate can come back as other angles
    for the same rotation. the band is a fixed size: np.allclose's default
    band grows with the value, so a small move far from the origin fell
    inside it and was dropped.
    """
    return np.allclose(A, B, rtol=0.0, atol=1e-8)


def _axis_permutation(axis0: int, axis1: int, negate: bool) -> np.ndarray:
    """4x4 signed permutation swapping two axes, with a determinant of +1

    swapping two rows on its own flips the determinant, so exactly one row
    has to change sign to keep the frame right handed. with ``negate`` that
    row is ``axis0``, which leaves the third axis pointing where it was;
    without it the third axis flips, which makes the swap its own inverse.
    """
    for axis in (axis0, axis1):
        if axis not in (0, 1, 2):
            raise ValueError(f"axes must be 0, 1 or 2, got {axis}")
    if axis0 == axis1:
        raise ValueError(f"axes must differ, got {axis0} twice")

    P               = np.eye(4)
    other           = 3 - axis0 - axis1
    P[axis0, axis0] = P[axis1, axis1] = 0.0
    P[axis0, axis1] = -1.0 if negate else 1.0
    P[axis1, axis0] = 1.0
    P[other, other] = 1.0 if negate else -1.0
    return P


# {(axis0, axis1, negate): (gather, flips)}, as :func:`_turned_axes` gives them
_TURNED_AXES = {}


def _turned_axes(axis0: int, axis1: int, negate: bool) -> tuple:
    """
    How ``P R P^T`` turns the axes of a rotation ``R``, ``P`` the swap of
    :func:`_axis_permutation`: ``(gather, flips)``, both (3,). A turn about
    one axis becomes a turn about another by the same angle or its
    opposite, so euler angles follow the swap exactly when their rotate
    order follows it too: the angle about new axis ``j`` is the angle about
    old axis ``gather[j]`` times ``flips[j]``, read in the order
    :func:`_turned_order` gives.
    """
    key  = (int(axis0), int(axis1), bool(negate))
    held = _TURNED_AXES.get(key)
    if held is None:
        P      = _axis_permutation(axis0, axis1, negate)
        gather = np.zeros(3, dtype=np.intp)
        flips  = np.zeros(3, dtype=np.float64)
        angle  = 0.5
        for old in range(3):
            turn         = np.zeros((1, 3))
            turn[0, old] = angle
            M            = P @ euler_to_matrix(turn, 0)[0] @ P.T
            for new, sign in itertools.product(range(3), (1.0, -1.0)):
                turn         = np.zeros((1, 3))
                turn[0, new] = sign * angle
                if np.abs(euler_to_matrix(turn, 0)[0] - M).max() < 1e-12:
                    gather[new], flips[new] = old, sign
        gather.setflags(write=False)
        flips.setflags(write=False)
        held = _TURNED_AXES[key] = (gather, flips)
    return held


def _turned_order(gather, order: int) -> int:
    """the rotate order, 0..5, that reads the angles :func:`_turned_axes`
    turned as ``order`` read them before: each axis of it renamed as the
    swap renames it"""
    place = {int(old): new for new, old in enumerate(gather)}
    names = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")
    return names.index("".join("xyz"[place["xyz".index(axis)]] for axis in names[int(order)]))


def _component_property(channel: str, axis: str) -> property:
    """builds a vectorized accessor for one component of a vector channel

    there are eighteen of these (scale_x .. rotate_axis_z, shear_xy ..
    shear_yz) and they only differ by which TransformData property they
    forward to, so they are generated rather than written out eighteen times.
    """
    name = f"{channel}_{axis}"

    def getter(self) -> np.ndarray:
        return np.array([getattr(node, name) for node in self])

    def setter(self, value) -> None:
        if _is_sequence(value):
            for i, node in enumerate(self):
                setattr(node, name, value[i])
        else:
            for node in self:
                setattr(node, name, value)

    getter.__name__ = name
    setter.__name__ = name
    return property(getter, setter, doc=f"vectorized {name}")


# Maya's short attribute names, as cmds.attributeQuery(<long>, node=<joint>,
# shortName=True) gives them in Maya 2025, to the name each stands for. A
# short name reads and writes its long name itself, so it does whatever the
# class does with it: its conversions and errors, a clip's frame, an SDF
# primitive's radius. Never saved: a file keeps the long names. Maya's
# inverseScale is "is", a Python keyword, so it has none here
_SHORT_NAMES = {
    "t":    "translate",
    "tx":   "translate_x",
    "ty":   "translate_y",
    "tz":   "translate_z",
    "r":    "rotate",
    "rx":   "rotate_x",
    "ry":   "rotate_y",
    "rz":   "rotate_z",
    "s":    "scale",
    "sx":   "scale_x",
    "sy":   "scale_y",
    "sz":   "scale_z",
    "sh":   "shear",
    "shxy": "shear_xy",
    "shxz": "shear_xz",
    "shyz": "shear_yz",
    "jo":   "joint_orient",
    "jox":  "joint_orient_x",
    "joy":  "joint_orient_y",
    "joz":  "joint_orient_z",
    "ra":   "rotate_axis",
    "rax":  "rotate_axis_x",
    "ray":  "rotate_axis_y",
    "raz":  "rotate_axis_z",
    "ro":   "rotate_order",
    "ssc":  "segment_scale_compensate",
    "v":    "visibility",
    "radi": "radius",
    "ds":   "draw_style",
    "m":    "matrix",
    "wm":   "world_matrix",
    "pm":   "parent_matrix",
    "im":   "inverse_matrix",
    "wim":  "world_inverse_matrix",
    "pim":  "parent_inverse_matrix",
}

# the names that became built in after a file could carry them as user
# attributes, the short names, the four matrices that came with them and
# aim_at: a file's user attribute carrying one loads all the same, hidden by
# the built-in, and is warned of
_TAKEN_NAMES = frozenset(_SHORT_NAMES) | {
    "shear",
    "shear_xy",
    "shear_xz",
    "shear_yz",
    "shear_matrix",
    "parent_matrix",
    "inverse_matrix",
    "world_inverse_matrix",
    "parent_inverse_matrix",
    "aim_at",
}


def _short_name(short: str, long: str, writable: bool) -> property:
    """Maya's short name ``short`` for the property ``long``: reads and,
    when ``writable``, writes ``long`` itself, by name, so a subclass's own
    ``long`` is the one it reads"""

    def getter(self):
        return getattr(self, long)

    def setter(self, value) -> None:
        setattr(self, long, value)

    getter.__name__ = setter.__name__ = short
    getter.__doc__  = f"Maya's short name for {long}"
    return property(getter, setter if writable else None)


def _add_short_names(cls) -> None:
    """gives ``cls`` the short name of every long name it has as a
    property, read only where the long name is"""
    for short, long in _SHORT_NAMES.items():
        held = getattr(cls, long, None)
        if isinstance(held, property):
            alias = _short_name(short, long, held.fset is not None)
            setattr(cls, short, alias)
            # named as a class body names it, for the error a write to a read
            # only one raises; python 3.9's property has no __set_name__
            named = getattr(alias, "__set_name__", None)
            if named is not None:
                named(cls, short)


def _inverse(matrices: np.ndarray, what: str, names) -> np.ndarray:
    """the inverse of each (4, 4) of ``matrices``, (4, 4), (n, 4, 4) or
    (F, n, 4, 4), ``what`` matrices of the n nodes ``names()`` names

    A true inverse, as Maya's: matrix_inverse takes the rows for a scale
    times a rotation, which a non-uniform scale under a rotation shears.

    Raises
    ------
    numpy.linalg.LinAlgError
        A matrix has no inverse, a zero scale: the first such is named.
    """
    try:
        return np.linalg.inv(matrices)
    except np.linalg.LinAlgError:
        flat     = np.asarray(matrices).reshape(-1, 4, 4)
        singular = np.flatnonzero(np.linalg.det(flat) == 0.0)
        if not len(singular):
            raise
        place = np.unravel_index(int(singular[0]), np.shape(matrices)[:-2] or (1,))
        frame = f" on frame {place[0]}" if len(place) == 2 else ""
        raise np.linalg.LinAlgError(
            f"the {what} of {names()[place[-1]]!r}{frame} has no inverse: a zero scale flattens it"
        ) from None


class _HiddenUserAttrs(threading.local):
    """for each load of nodes running in this thread, the user attributes it
    read that a built-in name hides, each attribute's name to the (uuid,
    name) of the nodes carrying it, for one warning a name once the
    outermost is done; and the copies running, which warn of nothing, the
    copy of a node a load warned of already"""

    def __init__(self):
        self.loads  = []
        self.copies = 0


_HIDDEN = _HiddenUserAttrs()


class _NodesLoad:
    """a load of nodes, a hierarchy or a list: the user attributes a built-in
    name hides that its nodes carry warn once a name, at its end; one inside
    another hands them on, a node the outer load counted already, by its
    uuid, counting once, as a clip's rest pose holds the clip's nodes again"""

    def __enter__(self) -> None:
        _HIDDEN.loads.append({})

    def __exit__(self, kind, error, trace) -> None:
        found = _HIDDEN.loads.pop()
        if found and kind is None:
            _hidden_found(found, nested=True)


class _Copying:
    """a copy: its load warns of no user attribute a built-in name hides"""

    def __enter__(self) -> None:
        _HIDDEN.copies += 1

    def __exit__(self, kind, error, trace) -> None:
        _HIDDEN.copies -= 1


def _hidden_noted(node: "TransformData") -> "TransformData":
    """``node``, just loaded, its user attributes a built-in name hides
    noted for the warning: for the load of nodes running to give, or now
    for a node loaded on its own; not for a copy"""
    attrs = node.__dict__.get("user_defined_attributes")
    if attrs and not _TAKEN_NAMES.isdisjoint(attrs) and not _HIDDEN.copies:
        _hidden_found({name: [(node.uuid, node.name)] for name in attrs if name in _TAKEN_NAMES})
    return node


def _hidden_found(found: dict, nested: bool = False) -> None:
    """``found``, the (uuid, name) of the nodes a load read with a user
    attribute a built-in name hides, by attribute: handed to the load of
    nodes running it is part of, or warned of, one warning a name, filed
    under the first caller outside cgmath. ``nested``, the nodes of a load
    of nodes inside that one: a node whose uuid it counted for that name
    already is not counted again"""
    loads = _HIDDEN.loads
    if loads:
        for name, nodes in found.items():
            counted = loads[-1].setdefault(name, [])
            if nested and counted:
                seen  = {uuid for uuid, _ in counted if uuid is not None}
                nodes = [node for node in nodes if node[0] not in seen]
            counted.extend(nodes)
        return

    level, frame = 2, sys._getframe(1)
    while frame is not None and not _outside_cgmath(frame.f_code.co_filename):
        frame = frame.f_back
        level += 1
    for name, nodes in found.items():
        long  = _SHORT_NAMES.get(name)
        what  = f"Maya's short name for {long}" if long else "a built-in"
        other = len(nodes) - 1
        more  = f" and {other} other node{'s' * (other > 1)}" if other else ""
        warnings.warn(
            f"user attribute {name!r} of {nodes[0][1]!r}{more} loaded into "
            f"user_defined_attributes[{name!r}]: node.{name} is {what}, which hides it",
            stacklevel=level,
        )


def generate_uuid() -> str:
    """generates a new unique uuid"""
    value = str(uuid.uuid4()).upper()

    # a uuid by construction: a parent_uuid written with it is not checked
    # (_is_uuid), as a loop chaining nodes just made writes each one once
    if len(_UUIDS_SEEN) >= _UUIDS_KEPT:
        _UUIDS_SEEN.clear()
    _UUIDS_SEEN.add(value)
    return value


def validate_uuid(uuid_string: str) -> bool:
    """validates a uuid string"""
    try:
        uuid.UUID(uuid_string)
        return True
    except (ValueError, TypeError, AttributeError):
        return False


# user defined attribute types, by the cmds.addAttr() name, grouped by how a
# value converts to them
_FLOAT_TYPES  = ("double", "float", "doubleAngle", "doubleLinear")
_INT_TYPES    = ("long", "short", "byte", "char")
_NUMBER_TYPES = _FLOAT_TYPES + _INT_TYPES

# the types add_user_attribute() creates, as attributeType then as dataType
_NEW_ATTRIBUTE_TYPES = _NUMBER_TYPES + ("bool", "enum")
_NEW_DATA_TYPES = (
    "string",
    "stringArray",
    "doubleArray",
    "floatArray",
    "Int32Array",
    "vectorArray",
    "pointArray",
)


def _enum_fields(enum_name: str) -> list:
    """Splits a Maya enumName ("a=1:b=5:c") into (field, index) pairs.

    A field without an explicit index follows the previous one, the way
    Maya numbers them. As in Maya 2025's addAttr, a token is a field and
    its index only when its "=" splits it into a name and a whole number,
    spaces or tabs around it; a run of "=", or one at either end, splits
    nothing, so "k==2" and "=k=2" are field k at index 2. Any other token
    is the field's whole name: "size=small", "a=1=2", "=3".
    """
    fields = []
    index  = -1
    for token in enum_name.split(":"):
        # Maya splits at "=" the way C's strtok does, skipping empty pieces
        pieces = [piece for piece in token.split("=") if piece]
        if len(pieces) == 2 and re.fullmatch(r"[ \t]*[+-]?[0-9]+[ \t]*", pieces[1]):
            name, index = pieces[0], int(pieces[1])
        else:
            name, index = token, index + 1
        fields.append((name, index))
    return fields


def _user_attr_type(spec: dict) -> str:
    """the cmds.addAttr() type name of a user defined attribute spec"""
    return spec.get("attributeType", spec.get("dataType"))


def _to_float(value, label: str) -> float:
    if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        return float(value)
    raise TypeError(f"{label} takes a number, got {value!r}")


def _to_int(value, label: str) -> int:
    if isinstance(value, (bool, int, np.bool_, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            return int(value)
        raise ValueError(f"{label} takes a whole number, got {value!r}")
    raise TypeError(f"{label} takes a whole number, got {value!r}")


def _to_bool(value, label: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"{label} takes True, False, 0 or 1, got {value!r}")
    raise TypeError(f"{label} takes True, False, 0 or 1, got {value!r}")


def _to_enum(value, enum_name: Optional[str], label: str) -> int:
    fields = _enum_fields(enum_name) if enum_name else []
    if isinstance(value, str):
        for field, index in fields:
            if field == value:
                return index
        raise ValueError(
            f"{label} has no field {value!r}, its fields are {enum_name!r}"
        )
    index = _to_int(value, label)
    if fields and index not in {i for _, i in fields}:
        raise ValueError(f"{label} has no field {index}, its fields are {enum_name!r}")
    return index


def _to_list(value, label: str) -> list:
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    raise TypeError(f"{label} takes a list, got {value!r}")


def _to_rows(value, size: int, label: str) -> list:
    rows = []
    for item in _to_list(value, label):
        row = [_to_float(x, label) for x in _to_list(item, label)]
        if len(row) != size:
            raise ValueError(f"{label} takes rows of {size} numbers, got {item!r}")
        rows.append(row)
    return rows


def _convert_one(kind: str, spec: dict, value, label: str):
    """``value`` converted to one value of a user defined attribute of ``kind``;
    a kind without a rule is stored as given"""
    if kind in _FLOAT_TYPES:
        return _to_float(value, label)
    if kind in _INT_TYPES:
        return _to_int(value, label)
    if kind == "bool":
        return _to_bool(value, label)
    if kind == "enum":
        return _to_enum(value, spec.get("enumName"), label)
    if kind == "string":
        if isinstance(value, str):
            return str(value)
        raise TypeError(f"{label} takes a string, got {value!r}")
    if kind == "stringArray":
        items = _to_list(value, label)
        if all(isinstance(x, str) for x in items):
            return [str(x) for x in items]
        raise TypeError(f"{label} takes a list of strings, got {value!r}")
    if kind in ("doubleArray", "floatArray"):
        return [_to_float(x, label) for x in _to_list(value, label)]
    if kind == "Int32Array":
        return [_to_int(x, label) for x in _to_list(value, label)]
    if kind == "vectorArray":
        return _to_rows(value, 3, label)
    if kind == "pointArray":
        return _to_rows(value, 4, label)
    if kind == "matrix":
        rows = _to_list(value, label)
        if len(rows) == 4:
            rows = [x for row in _to_rows(rows, 4, label) for x in row]
        if len(rows) != 16:
            raise ValueError(f"{label} takes 16 numbers or 4 rows of 4, got {value!r}")
        return [_to_float(x, label) for x in rows]
    return value


def _convert_user_value(spec: dict, value, label: str):
    """``value`` converted to what the user defined attribute ``spec`` stores; a
    multi attribute stores ``[[index, value], ...]``"""
    kind = _user_attr_type(spec)
    if not spec.get("multi"):
        return _convert_one(kind, spec, value, label)

    pairs = []
    for pair in _to_list(value, label):
        if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
            raise TypeError(f"{label} takes [[index, value], ...], got {value!r}")
        index = _to_int(pair[0], label)
        if index < 0:
            raise ValueError(f"{label} takes indices from 0, got {index}")
        pairs.append([index, _convert_one(kind, spec, pair[1], label)])
    return pairs


def _compound_children(attrs: dict, name: str) -> list:
    """the names of a compound user attribute's children, in order"""
    return [child for child, spec in attrs.items() if spec.get("parent") == name]


def _user_value(attrs: dict, name: str):
    """a user defined attribute's value; a compound parent's comes from its
    children, as an array when they are all numbers, else as a tuple"""
    spec = attrs[name]
    if "numberOfChildren" not in spec:
        return spec.get("value")

    children = _compound_children(attrs, name)
    values   = [_user_value(attrs, child) for child in children]
    numeric = all(
        _user_attr_type(attrs[child]) in _NUMBER_TYPES
        and "numberOfChildren" not in attrs[child]
        and not attrs[child].get("multi")
        for child in children
    )
    return np.array(values) if children and numeric else tuple(values)


def _user_writes(attrs: dict, name: str, value, owner: str) -> list:
    """the (spec, converted value) pairs that setting ``name`` to ``value``
    stores, all converted before anything is written; a compound parent takes
    one value per child"""
    spec  = attrs[name]
    label = f"{owner}.{name}"
    if "numberOfChildren" not in spec:
        return [(spec, _convert_user_value(spec, value, label))]

    children = _compound_children(attrs, name)
    items    = _to_list(value, label)
    if len(items) != len(children):
        raise ValueError(
            f"{label} takes {len(children)} values, one per child, got {len(items)}"
        )
    writes = []
    for child, item in zip(children, items):
        writes.extend(_user_writes(attrs, child, item, owner))
    return writes


def _has_user_attr(node: "TransformData", name: str) -> bool:
    """whether ``node`` has a user attribute ``name`` a built-in does not hide"""
    attrs = node.user_defined_attributes
    return name in attrs and not node._is_builtin_attr(name)


def _infer_user_attr_type(value) -> str:
    """the type a new user attribute takes from its first value"""
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if isinstance(value, (int, np.integer)):
        return "long"
    if isinstance(value, (float, np.floating)):
        return "double"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple, np.ndarray)) and len(value):
        items   = list(value)
        numbers = (int, float, np.integer, np.floating)
        flags   = (bool, np.bool_)
        if all(isinstance(x, str) for x in items):
            return "stringArray"
        if all(isinstance(x, numbers) and not isinstance(x, flags) for x in items):
            return "doubleArray"
    raise TypeError(
        f"cannot tell a user attribute type from {value!r}, pass attribute_type"
    )


def _new_user_attr(
    value, attribute_type: Optional[str], keyable: bool, enum_names, label: str
) -> dict:
    """the spec of a new user defined attribute, in the form
    ``user_defined_attributes`` holds"""
    kind = attribute_type or _infer_user_attr_type(value)
    if kind in _NEW_ATTRIBUTE_TYPES:
        spec = {"attributeType": kind}
    elif kind in _NEW_DATA_TYPES:
        spec = {"dataType": kind}
    else:
        raise ValueError(f"add_user_attribute cannot create a {kind!r} attribute")

    if kind == "enum":
        if not enum_names:
            raise ValueError(
                "an enum user attribute needs enum_names, e.g. 'a=1:b=5:c'"
            )
        spec["enumName"] = enum_names

    # Maya can not key strings or arrays
    spec["value"]       = _convert_user_value(spec, value, label)
    spec["keyable"]     = bool(keyable) and "attributeType" in spec
    spec["channel_box"] = False
    return spec


def _prefixed(name: str, prefix: str) -> str:
    """``name`` with ``prefix`` on its own part, after its namespace"""
    head, colon, short = name.rpartition(":")
    return head + colon + prefix + short


# which node is whose child follows every node's parent_uuid and uuid, and
# what each hierarchy lists. A hierarchy counts the edits to those among its
# own nodes: the index it keeps (HierarchyData._rig_index) and its nodes'
# cached world matrices hold the count they were built at, so an edit
# retires them in its own rig and nowhere else. Every count is drawn from
# one sequence, so no two rigs, or two edits, ever share one. A node added
# or given another parent_uuid patches a current index instead, and drops
# only the world matrices it moves (a node inserted ahead of the end, only
# when a lookup fetched the index since the last such insert). A name links
# no node to another: a rename changes the index's name table alone
_structure_ticks = itertools.count(1)


def _structure_changed(owner, index_only: bool = False) -> None:
    """an edit may have given some node of ``owner`` another parent or
    other children; a node no hierarchy owns has neither, so None counts
    nothing. ``index_only``: an edit that moves no node retires the index
    alone"""
    if owner is not None:
        tick                 = next(_structure_ticks)
        owner._index_version = tick
        if not index_only:
            owner._structure_version = tick


def _worlds_moved(owner) -> None:
    """an edit the index was patched for may have moved nodes it did not
    look for: the cached world matrices of ``owner`` go, the index stays"""
    # straight to the instance, as _index_patched writes: a loop of
    # parent_uuid writes runs this once a node
    owner.__dict__["_structure_version"] = next(_structure_ticks)


def _kept(owner) -> Optional["_RigIndex"]:
    """the index ``owner`` keeps while it is current, for an edit to patch;
    None when it keeps none, or none that is current"""
    kept = getattr(owner, "_kept_index", None)
    return None if kept is None else kept()


def _listed_by(node, rig) -> None:
    """``rig``, a HierarchyData, lists ``node`` without owning it, as an item
    assignment lists one, or may: a rig popping a node it listed twice, or
    losing it to another rig, lists it still in the other place. A uuid
    written on the node retires the index and the uuid counts of ``rig``
    too, as it retires its owner's. Held weakly, so a node keeps no rig
    alive"""
    listers = node._listers
    for lister in listers:
        if lister() is rig:
            return
    if listers:
        listers = tuple(lister for lister in listers if lister() is not None)
    node.__dict__["_listers"] = listers + (weakref.ref(rig),)


def _uuids_counted(counts: dict, nodes, step: int) -> dict:
    """``counts``, the count of each uuid a list holds, with the uuids of
    ``nodes`` put in (``step`` 1) or taken out (-1)"""
    for node in nodes:
        uuid = getattr(node, "uuid", None)
        if isinstance(uuid, str):
            left = counts.get(uuid, 0) + step
            if left > 0:
                counts[uuid] = left
            else:
                counts.pop(uuid, None)
    return counts


# a uuid as uuid.UUID writes it, in either case: what generate_uuid gives,
# and every uuid a file reader writes
_UUID_TEXT = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
)

# the texts _is_uuid has found to be uuids, and the uuids generate_uuid
# made, so that a loop writing one parent_uuid over and over checks it
# once; emptied past _UUIDS_KEPT
_UUIDS_SEEN = set()
_UUIDS_KEPT = 1 << 16


def _is_uuid(value) -> bool:
    """validate_uuid(value) for a string, False for anything else

    The usual form is matched without a parse, as a loop of parent_uuid
    writes checks every one, and a text found to be a uuid is kept for the
    next check; any other form is parsed, from 32 characters on, the hex
    digits a uuid takes.
    """
    try:
        if value in _UUIDS_SEEN:
            return True
    except TypeError:
        return False  # unhashable, no string
    if not isinstance(value, str):
        return False
    if not (
        (len(value) == 36 and _UUID_TEXT.fullmatch(value) is not None)
        or (len(value) >= 32 and validate_uuid(value))
    ):
        return False
    if len(_UUIDS_SEEN) >= _UUIDS_KEPT:
        _UUIDS_SEEN.clear()
    _UUIDS_SEEN.add(value)
    return True


def _not_a_parent_uuid(cls, value) -> ValueError:
    """the error a parent_uuid that is not a uuid raises, naming set_parent
    for a name"""
    hint = f"; set_parent({value!r}) parents by name" if isinstance(value, str) else ""
    return ValueError(f"{cls.__name__}.parent_uuid takes a uuid or None, not {value!r}{hint}")


# cgmath's folder, and its tests' in it: a warning is filed under the first
# frame outside cgmath, its tests being outside
_PACKAGE_DIR = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_TESTS_DIR   = os.path.join(_PACKAGE_DIR, "_tests")

# _outside_cgmath's answer for each file met: a warning asks it of each frame
# it walks, some 0.9 us of path work a frame, 0.05 once the answer is kept
_OUTSIDE = {}


def _outside_cgmath(filename: str) -> bool:
    """whether code in ``filename`` is the caller's rather than cgmath's"""
    outside = _OUTSIDE.get(filename)
    if outside is None:
        path               = os.path.normcase(os.path.abspath(filename))
        outside            = not path.startswith(_PACKAGE_DIR + os.sep) or path.startswith(_TESTS_DIR + os.sep)
        _OUTSIDE[filename] = outside
    return outside


def _uuid_of(parent) -> str:
    """``parent``'s uuid, as a child's parent_uuid takes it

    Raises
    ------
    ValueError
        ``parent`` carries no uuid: a node no hierarchy gave one, or whose
        uuid was written as something else.
    """
    uuid = parent.uuid
    if not _is_uuid(uuid):
        raise ValueError(f"{parent.name!r} can not be a parent: its uuid {uuid!r} is not a uuid")
    return uuid


def _parent_written(node, ref) -> None:
    """``node``'s parent_uuid is about to become ``ref``

    When its hierarchy keeps a current index the index is patched rather
    than retired, and only what the new parent moves is dropped: nothing
    when ``ref`` names the parent the old one named, the node's own cached
    world matrix when nothing hangs below it, which is how a rig is built
    node by node; a node with a branch retires the rig's cached world
    matrices, rather than walking the branch. Without such an index the
    structure count retires both, as any other edit does.
    """
    owner = node._hierarchy
    if owner is None:
        return

    # owner._kept_index() and index.position(node) written out, the rows
    # moved and the parents compared in place: a loop of parent_uuid writes
    # runs this once a node
    nodes = owner.list
    cache = owner._rig_index_cache
    if (
        cache is None
        or cache[3] is None
        or cache[0] != owner._index_version
        or cache[1] is not nodes
        or cache[2] != len(nodes)
    ):
        _structure_changed(owner)
        return

    index = cache[3]
    uuids = index.uuids
    uuid  = node.uuid
    try:
        at = uuids.get(uuid)
    except TypeError:
        at = None

    # an index that does not hold the node where it is, or does not have it
    # holding its parent_uuid -- one written past __setattr__ -- is out of
    # date: retired
    old  = node.parent_uuid
    refs = index.refs
    if at is None or nodes[at] is not node or not _remove_row(refs, old, at):
        _structure_changed(owner)
        return
    _insort_row(refs, ref, at)

    # the parent rows read from the index go; the list is as long as it was
    owner.__dict__["_parent_rows_cache"] = None

    # the positions of the parents named before and after, None for none or
    # one the hierarchy does not hold
    if (None if old is None else uuids.get(old)) == (None if ref is None else uuids.get(ref)):
        return
    if uuid is not None and uuid in refs:
        _worlds_moved(owner)
    else:
        # its world matrix alone, as the structure count drops it: a
        # parent_uuid written never called _transform_changed, which a
        # subclass extends (an SDF primitive marks its field dirty)
        node.__dict__["_world_matrix"] = None


def _renamed(owner, index: "_RigIndex", node, value) -> None:
    """``node`` of ``owner``, which keeps ``index`` (current or not), is
    about to be named ``value``

    A name links no node to another, so no node changes parent: the index
    the rig keeps stands, each node's unique_name is worked out again on
    its next read, and the name table, once a lookup by name has built one
    (:meth:`_RigIndex.named`), follows the rename of the one node carrying
    a name, the new name's first node being known. A rename of a node whose
    name other nodes may carry, or one the table is out of step with (a
    name written past __setattr__), drops the table for the next lookup by
    name to build again. A name the index can not key on retires it.
    TransformData.__setattr__ writes the common cases out.
    """
    if value.__class__ is not str and not isinstance(value, _INDEX_KEYS):
        _structure_changed(owner, index_only=True)
        return

    index._holders = None
    names          = index.names
    if names is None:
        return

    # an index an edit has retired is patched too, which does no harm, as
    # the next lookup builds another. The table has the node at its position
    # when it is the first node of its name: the table follows a rename of
    # the one node carrying a name. Of a name other nodes may carry, the node
    # left first is not known; nor is the node renamed when the table has
    # another first of its name -- an earlier node of a repeated name, or a
    # name written past __setattr__ -- or none: the table goes
    old   = node.name
    nodes = index.nodes
    at    = names.get(old)
    if at is None or at >= len(nodes) or nodes[at] is not node or old in index.repeated:
        index.names = None
        return
    del names[old]

    first = names.get(value)
    if first is None:
        names[value] = at
    else:
        index.repeated.add(value)
        if at < first:
            names[value] = at


class _LegacyParents(threading.local):
    """for each HierarchyData load running in this thread, the nodes it read
    with a parent named under "parent_node", a file older than parent_uuid:
    (node, name) pairs, given a uuid once every node is in"""

    def __init__(self):
        self.loads = []


_LEGACY_PARENTS = _LegacyParents()


def _structure_stamp(node) -> int:
    """the structure count ``node``'s world matrix holds while it is
    current: its hierarchy's, 0 for a node no hierarchy owns"""
    owner = node._hierarchy
    return 0 if owner is None else owner._structure_version


@dataclass(repr=False, eq=False)
class TransformData(Data):
    # name, node_type, uuid, and parent_uuid: the uuid of the parent node,
    # None for a root. Only a uuid or None: set_parent() parents by name
    name:        str = None
    node_type:   Optional[str] = "transform"
    uuid:        Optional[str] = None
    parent_uuid: Optional[str] = None

    # general transform attributes
    _scale:        Array(np.float64, 3) = numpy_array([1.0, 1.0, 1.0])
    _rotate:       Array(np.float64, 3) = numpy_array([0.0, 0.0, 0.0])
    _translate:    Array(np.float64, 3) = numpy_array([0.0, 0.0, 0.0])
    _rotate_order: Optional[int] = 0  # xyz, yzx, zxy, xzy, yxz, zyx
    _rotate_axis:  Array(np.float64, 3) = numpy_array([0.0, 0.0, 0.0])
    _shear:        Array(np.float64, 3) = numpy_array([0.0, 0.0, 0.0])

    # attributes specific to joints as defined by Maya
    _joint_orient:             Array(np.float64, 3) = numpy_array([0.0, 0.0, 0.0])
    _visibility:               Optional[bool] = True
    _segment_scale_compensate: Optional[bool] = False
    _radius:                   Optional[float] = 1.0
    _draw_style:               Optional[int] = 0

    # user defined attributes, each node its own dict
    user_defined_attributes: dict = field(default_factory=dict)

    # --- cached attributes --- #
    _hierarchy     = None  # HierarchyData reference pointer
    _world_matrix  = None  # cached world matrix
    _world_version = None  # its rig's structure count it was cached at, and its link
    _listers       = ()    # weak references to the rigs that may list it, not owning it

    # the private state a node holds beside its fields: the caches above
    _STATE = ("_hierarchy", "_world_matrix", "_world_version", "_listers")

    def __init__(
        self,
        name:                     str,
        node_type:                Optional[str]        = "transform",
        uuid:                     Optional[str]        = None,
        parent_uuid:              Optional[str]        = None,
        scale:                    Optional[np.ndarray] = None,
        rotate:                   Optional[np.ndarray] = None,
        translate:                Optional[np.ndarray] = None,
        rotate_order:             Optional[int]        = None,
        rotate_axis:              Optional[np.ndarray] = None,
        joint_orient:             Optional[np.ndarray] = None,
        visibility:               Optional[bool]       = None,
        segment_scale_compensate: Optional[bool]       = None,
        radius:                   Optional[float]      = None,
        draw_style:               Optional[int]        = None,
        user_defined_attributes:  Optional[dict]       = None,
        shear:                    Optional[np.ndarray] = None,
    ):
        """a node named ``name``; ``parent_uuid`` is the uuid of its parent,
        None for a root. A uuid.UUID, given as either uuid, is kept as its
        text

        Raises
        ------
        ValueError
            ``parent_uuid`` is not a uuid: a name is parented through
            :meth:`set_parent` once the node is in its hierarchy.
        """
        # set the variables
        self.name = str(name)

        if node_type is not None:
            self.node_type = str(node_type)

        if uuid is not None:
            self.uuid = str(uuid)

        if parent_uuid is not None:
            self.parent_uuid = parent_uuid

        # each node owns its channels: a channel write is in place, so a node
        # holding the caller's array would write through to it
        if scale is not None:
            self._scale = np.array(scale, dtype=float)
        else:
            self._scale = np.ones(3, dtype=float)

        if rotate is not None:
            self._rotate = np.array(rotate, dtype=float)
        else:
            self._rotate = np.zeros(3, dtype=float)

        if translate is not None:
            self._translate = np.array(translate, dtype=float)
        else:
            self._translate = np.zeros(3, dtype=float)

        if rotate_order is not None:
            self._rotate_order = int(rotate_order)
        else:
            self._rotate_order = 0  # xyz default

        if rotate_axis is not None:
            self._rotate_axis = np.array(rotate_axis, dtype=float)
        else:
            self._rotate_axis = np.zeros(3, dtype=float)

        if shear is not None:
            self._shear = np.array(shear, dtype=float)
        else:
            self._shear = np.zeros(3, dtype=float)

        if joint_orient is not None:
            self._joint_orient = np.array(joint_orient, dtype=float)
        else:
            self._joint_orient = np.zeros(3, dtype=float)

        if visibility is not None:
            self._visibility = bool(visibility)
        else:
            self._visibility = True

        if segment_scale_compensate is not None:
            self._segment_scale_compensate = bool(segment_scale_compensate)
        else:
            self._segment_scale_compensate = False

        if radius is not None:
            self._radius = float(radius)
        else:
            self._radius = 1.0

        if draw_style is not None:
            self._draw_style = int(draw_style)
        else:
            self._draw_style = 0

        if user_defined_attributes is not None:
            # its own, as the channels are: a write to one node's attribute
            # would otherwise reach every node built from the caller's dict
            self.user_defined_attributes = copy.deepcopy(user_defined_attributes)
        else:
            self.user_defined_attributes = {}

    def _write_channel(self, name: str, value: np.ndarray) -> None:
        """writes a vector channel into the storage it already holds

        The write is in place, so a channel bound to a view keeps writing
        through it. The class level default is one array the class shares,
        so a node ever left holding it takes its own copy first.

        A value is written the way numpy writes into a (3,) array: one number
        sets all three components, and a (1, 3) row, the shape a transforms
        function returns for one matrix, writes its row. A value numpy can
        not write there raises ValueError naming the channel, as the field
        does, rather than numpy's broadcast error.
        """
        cls   = type(self)
        spec  = cls._array_specs()[name]
        label = cls._field_label(name)
        try:
            value = np.asarray(value, dtype=float)
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from None

        shaped = np.empty(spec.shape)
        try:
            shaped[...] = value
        except ValueError:
            raise ValueError(f"{label} must have shape {spec.describe()}, got {value.shape}") from None

        value   = shaped
        current = getattr(self, name)

        # any difference is a change: a tolerance relative to the value would
        # miss a small move far from the origin and keep a stale world matrix
        if not np.array_equal(current, value):
            self._reset_branch_world_matrices()

        if current is getattr(type(self), name, None):
            setattr(self, name, np.array(value, dtype=float))
        else:
            current[...] = value
            # a channel bound to a clip's frame: a write at the playhead
            # animates a constant channel
            if current.base is not None:
                owner = self._hierarchy
                if isinstance(owner, (_Clip, _FramePose)):
                    owner._played(self, name)

    @property
    def shear(self) -> np.ndarray:
        """Maya's shearXY, shearXZ and shearYZ, the components xy, xz and yz

        ``matrix`` puts them between scale and rotate, S * Sh * RO * ..., as
        Maya does on a transform and a joint alike: ``Sh`` is the identity
        with xy in row y, column x, and xz and yz in row z, columns x and y
        (:attr:`shear_matrix`). A segment scale compensated child divides by
        its parent's scale alone, so a parent's shear passes into its world.
        """
        return np.array(self._shear, dtype=float)

    @shear.setter
    def shear(self, value: np.ndarray) -> None:
        self._write_channel("_shear", value)

    @property
    def shear_xy(self) -> float:
        return self.shear[0]

    @shear_xy.setter
    def shear_xy(self, value: float) -> None:
        h          = self.shear
        h[0]       = value
        self.shear = h

    @property
    def shear_xz(self) -> float:
        return self.shear[1]

    @shear_xz.setter
    def shear_xz(self, value: float) -> None:
        h          = self.shear
        h[1]       = value
        self.shear = h

    @property
    def shear_yz(self) -> float:
        return self.shear[2]

    @shear_yz.setter
    def shear_yz(self, value: float) -> None:
        h          = self.shear
        h[2]       = value
        self.shear = h

    @property
    def scale(self) -> np.ndarray:
        return np.array(self._scale, dtype=float)

    @property
    def scale_x(self) -> float:
        return self.scale[0]

    @property
    def scale_y(self) -> float:
        return self.scale[1]

    @property
    def scale_z(self) -> float:
        return self.scale[2]

    @scale.setter
    def scale(self, S: np.ndarray) -> None:
        self._write_channel("_scale", S)

    @scale_x.setter
    def scale_x(self, S: float) -> None:
        s          = self.scale
        s[0]       = S
        self.scale = s

    @scale_y.setter
    def scale_y(self, S: float) -> None:
        s          = self.scale
        s[1]       = S
        self.scale = s

    @scale_z.setter
    def scale_z(self, S: float) -> None:
        s          = self.scale
        s[2]       = S
        self.scale = s

    @property
    def rotate(self) -> np.ndarray:
        return np.array(self._rotate, dtype=float)

    @property
    def rotate_x(self) -> float:
        return self.rotate[0]

    @property
    def rotate_y(self) -> float:
        return self.rotate[1]

    @property
    def rotate_z(self) -> float:
        return self.rotate[2]

    @rotate.setter
    def rotate(self, R: np.ndarray) -> None:
        self._write_channel("_rotate", R)

    @rotate_x.setter
    def rotate_x(self, R: float) -> None:
        r           = self.rotate
        r[0]        = R
        self.rotate = r

    @rotate_y.setter
    def rotate_y(self, R: float) -> None:
        r           = self.rotate
        r[1]        = R
        self.rotate = r

    @rotate_z.setter
    def rotate_z(self, R: float) -> None:
        r           = self.rotate
        r[2]        = R
        self.rotate = r

    @property
    def translate(self) -> np.ndarray:
        return np.array(self._translate, dtype=float)

    @property
    def translate_x(self) -> float:
        return self.translate[0]

    @property
    def translate_y(self) -> float:
        return self.translate[1]

    @property
    def translate_z(self) -> float:
        return self.translate[2]

    @translate.setter
    def translate(self, T: np.ndarray) -> None:
        self._write_channel("_translate", T)

    @translate_x.setter
    def translate_x(self, T: float) -> None:
        t              = self.translate
        t[0]           = T
        self.translate = t

    @translate_y.setter
    def translate_y(self, T: float) -> None:
        t              = self.translate
        t[1]           = T
        self.translate = t

    @translate_z.setter
    def translate_z(self, T: float) -> None:
        t              = self.translate
        t[2]           = T
        self.translate = t

    @property
    def rotate_order(self) -> int:
        """the rotate order, 0..5: xyz, yzx, zxy, xzy, yxz, zyx

        Setting it changes the order alone, as Maya's setAttr does: rotate
        keeps its three angles, which now read in the new order, so the node
        turns and its children move with it. :meth:`set_rotate_order` keeps
        the pose instead.
        """
        return int(self._rotate_order)

    @rotate_order.setter
    def rotate_order(self, order: int) -> None:
        order = int(order)
        if self._rotate_order != order:
            self._reset_branch_world_matrices()
        self._rotate_order = order

    @property
    def rotate_axis(self) -> np.ndarray:
        return np.array(self._rotate_axis, dtype=float)

    @property
    def rotate_axis_x(self) -> float:
        return self.rotate_axis[0]

    @property
    def rotate_axis_y(self) -> float:
        return self.rotate_axis[1]

    @property
    def rotate_axis_z(self) -> float:
        return self.rotate_axis[2]

    @rotate_axis.setter
    def rotate_axis(self, axis: np.ndarray) -> None:
        self._write_channel("_rotate_axis", axis)

    @rotate_axis_x.setter
    def rotate_axis_x(self, R: float) -> None:
        r                = self.rotate_axis
        r[0]             = R
        self.rotate_axis = r

    @rotate_axis_y.setter
    def rotate_axis_y(self, R: float) -> None:
        r                = self.rotate_axis
        r[1]             = R
        self.rotate_axis = r

    @rotate_axis_z.setter
    def rotate_axis_z(self, R: float) -> None:
        r                = self.rotate_axis
        r[2]             = R
        self.rotate_axis = r

    @property
    def joint_orient(self) -> np.ndarray:
        return np.array(self._joint_orient, dtype=float)

    @property
    def joint_orient_x(self) -> float:
        return self.joint_orient[0]

    @property
    def joint_orient_y(self) -> float:
        return self.joint_orient[1]

    @property
    def joint_orient_z(self) -> float:
        return self.joint_orient[2]

    @joint_orient.setter
    def joint_orient(self, JO: np.ndarray) -> None:
        self._write_channel("_joint_orient", JO)

    @joint_orient_x.setter
    def joint_orient_x(self, JO: float) -> None:
        jo                = self.joint_orient
        jo[0]             = JO
        self.joint_orient = jo

    @joint_orient_y.setter
    def joint_orient_y(self, JO: float) -> None:
        jo                = self.joint_orient
        jo[1]             = JO
        self.joint_orient = jo

    @joint_orient_z.setter
    def joint_orient_z(self, JO: float) -> None:
        jo                = self.joint_orient
        jo[2]             = JO
        self.joint_orient = jo

    @property
    def segment_scale_compensate(self) -> bool:
        return bool(self._segment_scale_compensate)

    @segment_scale_compensate.setter
    def segment_scale_compensate(self, SSC: bool) -> None:
        SSC = bool(SSC)
        if self._segment_scale_compensate != SSC:
            self._reset_branch_world_matrices()
        self._segment_scale_compensate = SSC

    @property
    def parent_scale_inverse(self) -> np.ndarray:
        # an unresolved parent counts as no parent, matching get_parent_matrix
        parent = self.get_parent()
        if isinstance(parent, TransformData):
            return parent.scale

        return np.ones(3, dtype=float)

    @property
    def visibility(self) -> bool:
        return bool(self._visibility)

    @visibility.setter
    def visibility(self, value: bool) -> None:
        # a clip holding visibility frame by frame: on every frame
        owner = self._hierarchy
        if getattr(owner, "_visible", None) is not None:
            owner._shown_everywhere(self, bool(value))
        self._visibility = bool(value)

    @property
    def radius(self) -> float:
        return float(self._radius)

    @radius.setter
    def radius(self, value: float) -> None:
        self._radius = float(value)

    @property
    def draw_style(self) -> int:
        return int(self._draw_style)

    @draw_style.setter
    def draw_style(self, value: int) -> None:
        self._draw_style = int(value)

    # --- methods --- #
    def _transform_changed(self) -> None:
        """this node's transform, or a parent's, has changed: drops the
        cached world matrix

        A subclass that keeps something else built from its transform
        extends this to drop that too.
        """
        self._world_matrix = None

    def _reset_branch_world_matrices(self):
        """resets the world matrix of this node and all its decendents, and
        anything else they built from their transform

        The branch is walked through the index the hierarchy keeps. When an
        edit has retired it since, one scan first tells whether the node has
        children at all: a leaf written after every edit that retires it
        would otherwise rebuild the index on each write.
        """
        hierarchy = self._hierarchy
        if hierarchy is not None:
            current = getattr(hierarchy, "_rig_index_is_current", None)
            if (current is None or not current()) and not self._scan_children():
                self._transform_changed()
                return

        for node in _walk((self,), _Lookups()):
            node._transform_changed()

    def __eq__(self, other):
        """use assigned uuid for equality"""

        if validate_uuid(self.uuid):
            if isinstance(other, str):
                if validate_uuid(other):
                    return self.uuid == other

                # if we're given a name, retrieve the uuid from the hierarchy
                if self._hierarchy is not None:
                    other = self._hierarchy[other]

            return self.uuid == other.uuid

        # use parent class equality test
        return super().__eq__(other)

    def to_attributes(self, mapping: dict = MAYA_ATTRIBUTE_MAP) -> dict:
        """returns a dict mapped against expected DCC node attributes

        Each field ``mapping`` names goes under the attribute name it maps
        to. ``mapping`` names a field as a file saves it, ``"translate"``, or
        by its own name, ``"_translate"``. On an SDFSphere or SDFCylinder the
        two spellings of a radius differ: ``"radius"`` is the primitive's
        radius, as its file saves it, and only ``"_radius"`` names the joint
        radius. A public name that is no field of the node maps nothing.

        Raises
        ------
        ValueError
            ``mapping`` names one field both ways.
        """
        cls     = type(self)
        mapping = cls._as_fields(mapping, "the mapping")
        return {
            mapping[key]: value if not isinstance(value, np.ndarray) else value.tolist()
            for key, value in self.__dict__.items()
            if key in mapping
        }

    def get_parent(self) -> Union["TransformData", str, None]:
        """returns this TransformData's parent TransformData, by its parent_uuid

        The first node of its hierarchy carrying the parent_uuid; None for a
        root and for a node no hierarchy owns. A parent_uuid no node of the
        hierarchy carries -- the parent was taken out with del or remove(),
        or the uuid was written so -- comes back as the uuid.
        """
        owner = self._hierarchy
        if owner is None:
            return None  # raise RuntimeError("undefined hierarchy")

        ref = self.parent_uuid
        if ref is None:
            return None

        # read from the index the hierarchy keeps while it is current, where
        # the scan below costs the hierarchy's size; with none, one is built
        # once a few lookups have scanned (HierarchyData._index_for_lookup)
        if isinstance(ref, str):
            index = _kept(owner)
            if index is None:
                built = getattr(owner, "_index_for_lookup", None)
                index = None if built is None else built()
            if index is not None:
                return index.resolve(ref)

        for node in owner.list:
            if node.uuid == ref:
                return node
        return ref

    @property
    def parent_name(self) -> Optional[str]:
        """the name of the node's parent, None for a root; read only

        ``get_parent().name``, None too for a node no hierarchy owns and for a
        parent_uuid no node of its hierarchy carries. Never saved: parent_uuid
        is the link, and set_parent() parents by name.
        """
        parent = self.get_parent()
        return parent.name if isinstance(parent, TransformData) else None

    def get_parent_matrix(self) -> np.ndarray:
        """returns the parent's worldspace matrix

        A node whose parent_uuid no node of its hierarchy carries -- the
        parent was taken out with del or remove() -- is treated as a root,
        the same answer a node with no hierarchy at all already gets.
        ``get_parent`` still hands back the uuid there, so the unresolved
        reference stays visible.
        """
        parent = self.get_parent()
        if isinstance(parent, TransformData):
            return parent.world_matrix

        return np.eye(4)

    def set_rotate_to_joint_orient(self) -> None:
        """sets rotate and rotate_axis to 0 and applies all rotation to joint_orient

        On a clip every frame is solved at once and joint_orient's curves
        go through euler_filter, frame 0 kept.
        """
        if self.node_type == "joint":
            frames, row = _clip_row(self)
            if frames is not None:
                _orient_rows(frames, [row], into_rotate=False)
                return

            # quaternion captures the full RO * R * JO orientation, so rotate
            # AND rotate_axis must both be zeroed or RO would be double-applied
            Q                 = self.quaternion
            self.rotate       = np.zeros(3, dtype=float)
            self.rotate_axis  = np.zeros(3, dtype=float)
            self.joint_orient = np.degrees(quaternion_to_euler(Q, 0)[0])

    def set_joint_orient_to_rotate(self) -> None:
        """sets joint_orient and rotate_axis to 0 and applies all rotation to rotate

        On a clip every frame is solved at once and rotate's curves go
        through euler_filter in this node's rotate order, frame 0 kept.
        """
        if self.node_type == "joint":
            frames, row = _clip_row(self)
            if frames is not None:
                _orient_rows(frames, [row], into_rotate=True)
                return

            # quaternion captures the full RO * R * JO orientation, so
            # joint_orient AND rotate_axis must both be zeroed or RO would be
            # double-applied
            Q                 = self.quaternion
            self.joint_orient = np.zeros(3, dtype=float)
            self.rotate_axis  = np.zeros(3, dtype=float)
            self.rotate       = np.degrees(quaternion_to_euler(Q, self.rotate_order)[0])

    def set_rotate_order(self, order: Union[int, str]) -> None:
        """
        Changes the rotate order and keeps the pose.

        As Maya's ``xform -rotateOrder <order> -preserve`` does: ``order`` is
        0..5 or the axes as a string, eg: ``"zyx"``, and only rotate changes.
        It is re-expressed in the new order, picking the solution Maya
        picks, so no world matrix moves. joint_orient and rotate_axis
        are built in xyz whatever the rotate order, so they are kept.
        Setting the order it already has changes nothing.

        On a clip every frame is re-expressed at once and the curves go
        through euler_filter in the new order, frame 0 kept.

        Assigning ``rotate_order`` directly changes the order alone, as
        Maya's setAttr does, and the node turns.
        """
        order = _rotate_order_index(order)
        frames, row = _clip_row(self)
        if frames is not None:
            _reorder_rows(frames, [row], [order])
            return

        if order != self.rotate_order:
            rotate            = _reorder_like_maya(self.rotate, self.rotate_order, order)
            self.rotate       = rotate
            self.rotate_order = order

    def set_node_type(self, node_type: str) -> None:
        """
        Sets the node type.

        A joint that becomes another type sheds its joint-only attributes
        and keeps its pose: joint_orient is folded into rotate (rotate_axis
        is kept), segment_scale_compensate is turned off, radius and
        draw_style go back to 1.0 and 0. Turning segment_scale_compensate
        off moves the node when its parent is scaled, since it no longer
        cancels that scale. Any other change only sets the type.

        On a clip every frame with a joint_orient is folded at once, and the
        rotate curves rebuilt go through euler_filter, frame 0 kept.

        Assigning ``node_type`` directly sets the type and nothing else.
        """
        self._set_node_type(node_type, fold=True)

    def _set_node_type(self, node_type: str, fold: bool) -> None:
        """set_node_type; ``fold`` False when a clip's joint_orient curves
        were already folded, every node of a selection in one batch"""
        node_type = str(node_type)
        if self.node_type == "joint" and node_type != "joint":
            frames, row = _clip_row(self) if fold else (None, None)
            if frames is not None:
                _fold_orient_rows(frames, [row])

            elif fold and np.any(self.joint_orient != 0.0):
                # the orientation chain is RO * R * JO, so R * JO as the new
                # rotate leaves the local matrix as it was once JO is zero
                RJ                = np.dot(self.rotate_matrix, self.joint_orient_matrix)
                self.rotate       = np.degrees(matrix_to_euler(RJ, self.rotate_order))[0]
                self.joint_orient = np.zeros(3, dtype=float)

            self.segment_scale_compensate = False
            self.radius                   = 1.0
            self.draw_style               = 0

        self.node_type = node_type

    def match_translate(
        self,
        other: "TransformData" | np.ndarray,
        x:     bool                         = True,
        y:     bool                         = True,
        z:     bool                         = True,
    ):
        """matches the world position of a TransformData object"""
        M0 = self.world_matrix

        # other is a xyz translation
        if _is_sequence(other, ndim=1):
            M1        = M0.copy()
            M1[3, :3] = other
        else:
            M1 = other.world_matrix

        # match the translate
        axes              = np.array([x, y, z, False], dtype=bool)
        M0[3, axes]       = M1[3, axes]
        self.world_matrix = M0

    def match_rotate(self, other: "TransformData" | np.ndarray):
        """matches the world rotation of a TransformData object

        Writes rotate alone. The orientation of this node's world, as Maya's
        split reads it, Gram-Schmidt on its rows, lands on the target's: this
        node's scale and shear drop out of that orientation exactly, where
        its scale is positive or mirrored on z. A mirror of its own on x or
        y, and a mirror on one side alone of a parent world that is one
        length times a rotation, stay off by that mirror: rotate is all it
        writes.
        """

        # convert the input to world matrix
        if _is_sequence(other, ndim=1):
            # set world matrix from euler rotation expressed in degrees
            if len(other) == 3:
                M = euler_to_matrix(np.radians(other), self.rotate_order)[0]

            # set world matrix from quaternion rotation
            elif len(other) == 4:
                M = quaternion_to_matrix(other)[0]

            # anything else is not a valid rotation
            else:
                raise ValueError(
                    "match_rotate expects a length-3 euler (degrees) or "
                    f"length-4 quaternion sequence, got length {len(other)}"
                )

        # get the world matrix
        else:
            M = other.world_matrix

            # its orientation, as Maya's split reads it
            M[:3, :3] = _unit_rows(M[:3, :3])

        # the world orientation is RO * R * JO * IS * P with the scale
        # divided out, so the pure rotate is R = inv(RO) * M * inv(JO * IS * P).
        # leaving RO out applies rotate_axis twice, as the quaternion setter
        # explains; leaving IS out lets a compensated parent scale skew it.
        # a Y = JO * IS * P that is no one length times a rotation or a mirror
        # holds shear: it takes a true inverse, and what that leaves is
        # squared, a mirror on z, as Maya's split reads this node's world. Y
        # with no inverse stays on the first path, whose frame reads NaN
        P  = self.get_parent_matrix()
        RO = self.rotate_axis_matrix
        JO = matrix_multiply(
            np.dot(self.joint_orient_matrix, self.parent_scale_inverse_matrix), P
        )
        Y = np.reshape(JO, (4, 4))[:3, :3]
        if _rigid_rows(Y) or not _invertible(Y):
            L = local_matrix(np.dot(np.linalg.inv(RO), M), JO)
        else:
            Q         = np.eye(4)
            Q[:3, :3] = _no_mirror(_unit_rows(np.dot(M[:3, :3], np.linalg.inv(Y))))
            L         = np.dot(np.linalg.inv(RO), Q)

        # set the rotate value
        self.rotate = np.degrees(matrix_to_euler(L, self.rotate_order))[0]

    def match_matrix(self, other: "TransformData"):
        """matches the world matrix of a TransformData object
        """
        M                 = other.world_matrix
        self.world_matrix = M

    def swapaxes(self, axis0: int, axis1: int, negate: bool = False, swap_rotate_order: bool = False) -> None:
        """swaps two of this node's local axes without moving its children

        ``axis0`` takes ``axis1``'s place and ``axis1`` takes ``axis0``'s, so
        ``swapaxes(0, 1)`` on a joint aiming down +X leaves it aiming down +Y.
        one axis has to flip sign to keep the frame right handed: with
        ``negate`` that is ``axis0``, a 90 degree roll leaving the third axis
        alone; without it the third axis flips and the swap undoes itself.

        the position never moves and direct children keep their world matrix,
        so only this node's frame changes. the swap lands in joint_orient, so
        an unposed joint keeps a rotate of zero. a node holding shear, a joint
        too, has its [S][Sh][RO][R] block split again with P on both sides,
        rotate_axis conjugated and kept, so its scale, shear and rotate all
        change and its world is still P * W. nothing is solved to a target
        here: a joint's shear only changes where it holds one.

        a mirror stays on the axes the swap puts it on, whether or not the
        node holds shear: the split's signs go back, [S][Sh][Q] being [S D],
        [D Sh D], [D Q] for any D of +-1, so a frame holding a noise shear
        reads as the frames around it, and one holding a keyed shear keeps
        their mirror. this is swapaxes' own: the matrix setters still put a
        mirror on scale z, as Maya's split does.

        the exceptions: a child is put back through the matrix setter, which
        puts a mirror on scale z, the way Maya splits a matrix. a child with a
        mirror of its own on x or y comes back with it on z, its scale signs
        moved, so a segment scale compensated child of it, and the nodes
        below, move with it. a joint child holding shear with a mirror of its
        own on x or y can move too, as xform -m moves it: the mirror goes to
        z and its shear stays. a segment scale compensated joint child of a
        node holding shear moves too: the split's scale is no permutation of
        the old one, so the child's block asks a shear a joint does not take.
        a segment scale compensated transform child takes that shear and
        keeps its world, but its own scale moves, so a segment scale
        compensated child of it moves.

        on a clip every frame is solved at once, and every curve rebuilt --
        this node's rotate, rotate_axis and joint_orient, its children's
        rotate -- goes through euler_filter, frame 0 kept.

        ``swap_rotate_order`` lets the rotate order follow the swap, so
        that rotate is not solved again: the swap renames the axes, a
        turn about x becoming one about y, so the three angles change
        place, one of them its sign, and read in the order renamed the
        same way, xyz as yxz for ``swapaxes(0, 1)``, they are the same
        rotation exactly. A rotate curve then keeps its shape, each key
        its value, where the default, which leaves the skeleton's rotate
        orders alone, solves the angles again in the order kept. A joint
        child takes the swap in its joint_orient and its translate, its
        rotate untouched; a child that is no joint has none, so its
        rotate is solved again as ever, as is the rotate of a node
        holding shear. On a clip the curves its channels are baked from
        follow where the channel does (:attr:`ClipData.curves`).
        """
        P = _axis_permutation(axis0, axis1, negate)
        frames, row = _clip_row(self)
        if frames is not None:
            _swap_rows(frames, [row], axis0, axis1, negate, swap_rotate_order)
            return

        Pi = P.T  # a signed permutation is orthogonal, so the inverse is the transpose

        # children are positioned relative to this frame, so snapshot their
        # world matrices and put them back once the frame has changed
        children = self.get_children()
        snapshot = [child.world_matrix for child in children]

        # scale permutes exactly, because P is an axis permutation and
        # therefore P * S is S with its components swapped, times P
        scale                 = np.array(self.scale, dtype=float)
        scale[[axis0, axis1]] = scale[[axis1, axis0]]

        # the orientation chain is [RO][R][JO]. conjugating RO and R and
        # left multiplying JO reproduces P * [RO][R][JO] exactly, which keeps
        # the rest orientation in joint_orient and the pose in rotate
        RO = self.rotate_axis_matrix
        R  = self.rotate_matrix
        JO = self.joint_orient_matrix

        turned = np.dot(np.dot(P, R), Pi)
        axis   = np.dot(np.dot(P, RO), Pi)
        if self._shear.any():
            # P S Sh Pi is no S Sh: the block is split again, as the setter
            # splits one, rotate_axis conjugated and kept, and its mirror goes
            # back where the permuted scale holds it
            head = np.dot(self.scale_matrix, self.shear_matrix)
            C    = np.dot(np.dot(np.dot(np.dot(P, head), RO), R), Pi)
            now  = np.dot(axis, turned)
            scale, rotation, shear = _permuted_signs(
                *_scale_shear_and_rotation(C[:3, :3], now[:3, :3], self._shear), scale
            )
            turned         = np.eye(4)
            turned[:3, :3] = rotation
            turned         = np.dot(np.linalg.inv(axis), turned)
            self.shear     = shear

        if swap_rotate_order:
            # the order follows the swap, and with it the angles, which no
            # split of a block has touched, change place and sign alone
            gather, flips = _turned_axes(axis0, axis1, negate)
            order = _turned_order(gather, self.rotate_order)
            split = bool(self._shear.any())
            if split:
                rotate = np.degrees(matrix_to_euler(turned, order))[0]
            else:
                rotate = np.array(self.rotate, dtype=float)[gather] * flips + 0.0
            joints = [
                child.node_type == "joint" and not (split and child.segment_scale_compensate) for child in children
            ]
            orient = [child.joint_orient_matrix for child in children]
            offset = [np.array(child.translate, dtype=float) for child in children]

        self.scale       = scale
        self.rotate_axis = np.degrees(matrix_to_euler(axis, 0))[0]
        if swap_rotate_order:
            self.rotate_order = order
            self.rotate       = rotate
        else:
            self.rotate = np.degrees(matrix_to_euler(turned, self.rotate_order))[0]
        self.joint_orient = np.degrees(matrix_to_euler(np.dot(P, JO), 0))[0]

        for at, (child, world) in enumerate(zip(children, snapshot)):
            if swap_rotate_order and joints[at]:
                # [JO][IS][T] Pi is [JO Pi][P IS Pi][P T Pi]: the parent's
                # scale is permuted already, and rotate stays as it is
                child.joint_orient = np.degrees(matrix_to_euler(np.dot(orient[at], Pi), 0))[0]
                child.translate    = np.dot(offset[at], Pi[:3, :3])
            else:
                child.world_matrix = world

    def aim_at(
        self,
        target:   Union["TransformData", str, np.ndarray],
        aim_axis: Union[int, str, np.ndarray]                   = 0,
        up_axis:  Union[int, str, np.ndarray]                   = 1,
        up:       Union["TransformData", str, np.ndarray, None] = (0.0, 1.0, 0.0),
    ) -> "TransformData":
        """turns this node so its ``aim_axis`` points at ``target`` and its
        ``up_axis`` leans toward ``up``, as Maya's aimConstraint turns it;
        returns the node

        ``target`` is a world position, a node, or the name or uuid of a
        node of this node's hierarchy. ``aim_axis`` and ``up_axis`` are the
        node's own axes: X, Y or Z (0, 1, 2), "x", "-x" ... "-z", or any
        (3,) vector, (0, 0, -1) for a camera. ``up`` is a world vector; a
        node, its name or its uuid, which the up axis then leans toward; or
        None, the shortest turn from where the node points now, its roll
        kept, which is not Maya's worldUpType none.

        Writes rotate alone, as :meth:`match_rotate`: translate, scale,
        shear, rotate_axis and joint_orient are kept, and the children turn
        with the node. The node's own axes land on the target, its
        rotate_axis included, which Maya's aimConstraint does not read. A
        target on the node leaves it as it is. Where ``up`` gives no
        direction across the aim, along the line to the target, the node
        turns the shortest way from its parent's axes, the world's for a
        root, as Maya does, and from straight behind half a turn about the
        axis Maya picks.

        Raises ValueError when ``aim_axis`` and ``up_axis`` run along one
        line, and when ``target`` or ``up`` is a node below this one, which
        would move as it turns.
        """
        aim, side = _aim_axes(aim_axis, up_axis)
        world = self.world_matrix
        here  = world[3, :3]

        def reach(value, what: str):
            node = _aim_node(self, value, what)
            if node is None:
                return _point3(value, what), False
            if _is_above(self, node):
                raise ValueError(f"{what} {node.name!r} is below {self.name!r} and would move as it turns")
            return node.world_matrix[3, :3], True

        point, _ = reach(target, "target")
        if up is None:
            up_toward = None
        else:
            value, at = reach(up, "up")
            up_toward = (value - here if at else value)[None]

        axes, moved = _aim_turns(
            aim,
            side,
            (point - here)[None],
            up_toward,
            _parent_axes(self)[None],
            _no_mirror(_unit_rows(world[:3, :3]))[None],
        )
        if moved[0]:
            self.match_rotate(_as_quaternion(axes[0]))
        return self

    @property
    def unique_name(self):
        """returns True if no other node has this name"""

        if self._hierarchy is None:
            raise RuntimeError("undefined hierarchy")

        for x in self._hierarchy:
            if x.name == self.name and x.uuid != self.uuid:
                return False
        return True

    @property
    def index(self) -> int:
        """return's the node's index in the assigned hierarchy"""
        if self._hierarchy is None:
            raise ValueError(f"TransformData {self} not part of NodeList class")

        return self._hierarchy.index(self)

    def _cached_world(self) -> Optional[np.ndarray]:
        """the cached world matrix, None when there is none or when the
        rig's structure has changed since it was cached

        A channel write clears its branch's caches, but a structural edit --
        a parent_uuid or uuid written, a node added, removed, replaced or
        reordered -- can give any node of its rig another parent, and
        finding the nodes it moves would cost a walk of the rig per edit. The
        cache holds its rig's structure version instead, so one built before
        such an edit in its own rig is not trusted. An edit in another rig,
        or on a node no rig owns, leaves it alone, and so does a rename,
        which moves no node. An edit that patches the rig's index finds the
        nodes it moves there, and drops those alone when it can: a node
        added that no node names, a new parent_uuid on a node with nothing
        below it. A node below one its rig lists but does not own, which an
        edit of another rig or of no rig's node moves, holds that node's
        world matrix too, and is trusted while that node has it cached
        (_linked_world).
        """
        # _structure_stamp, written out: this is every world read's first step
        owner   = self._hierarchy
        version = self._world_version
        if version != (0 if owner is None else owner._structure_version):
            return None if version.__class__ is not tuple else _linked_world(self)
        return self._world_matrix

    @property
    def world_matrix(self):
        """compute a world matrix

        Up the parents to the first one whose world matrix is cached, or to
        a root, then back down, caching each node's on the way: a read after
        a structural edit fills its chain once, and a chain deeper than the
        recursion limit reads as any other. Below a node its rig lists but
        does not own (``rig[i] = node``, another rig's or no rig's), a
        cache stands while that node's does, so what moves that node shows.
        """
        world = self._cached_world()
        if world is None:
            world = _world_down(self)
        return world.copy()

    @world_matrix.setter
    def world_matrix(self, M: np.ndarray) -> None:
        """sets the world matrix, solving the local matrix under the parent

        Solved under the parent, then split as the matrix setter says: on a
        node that is no joint the world matrix reads back as written,
        whatever shear the parent's world puts in the local matrix.
        """
        M      = np.asarray(M, dtype=float).reshape(4, 4)
        cached = self._cached_world()
        if cached is None or not _same_transform(cached, M):
            W = self.get_parent_matrix()
            # a true inverse is required: a scaled parent's world matrix has
            # non-orthogonal rows, and matrix_local's fast affine inverse
            # (which assumes scale*rotation) would compute the wrong local
            self.matrix = np.dot(M, np.linalg.inv(W))

    @property
    def rotate_axes(self) -> str:
        """returns the rotate order as a string"""
        return ["xyz", "yzx", "zxy", "xzy", "yxz", "zyx"][self.rotate_order]

    @property
    def rotate_axis_matrix(self) -> np.ndarray:
        return euler_to_matrix(np.radians(self.rotate_axis), 0)[0]

    @property
    def rotate_matrix(self) -> np.ndarray:
        return euler_to_matrix(np.radians(self.rotate), self.rotate_order)[0]

    @property
    def quaternion(self) -> np.ndarray:
        """rotation as a quaterion"""
        # matrix = [S] * [Sh] * [RO] * [R] * [JO] * [IS] * [T]
        RO = self.rotate_axis_matrix
        R  = self.rotate_matrix
        JO = self.joint_orient_matrix

        M  = np.eye(4)
        for mat in [RO, R, JO]:
            M = np.dot(M, mat)
        return matrix_to_quaternion(M)[0]

    @quaternion.setter
    def quaternion(self, Q: np.ndarray) -> None:
        """sets rotation as a quaternion, preserve rotate_axis and joint_orient"""
        Q = np.asarray(Q, dtype=float)
        M = quaternion_to_matrix(Q)[0]

        # the orientation chain is RO * R * JO, so solve for the pure rotate
        # R = inv(RO) * M * inv(JO); ignoring RO leaves rotate_axis double-applied
        RO          = self.rotate_axis_matrix
        JO          = self.joint_orient_matrix
        L           = local_matrix(np.dot(np.linalg.inv(RO), M), JO)
        self.rotate = np.degrees(matrix_to_euler(L, self.rotate_order))[0]

        # reset the branch cached world_matrix
        self._reset_branch_world_matrices()

    @property
    def joint_orient_matrix(self) -> np.ndarray:
        return euler_to_matrix(np.radians(self.joint_orient), 0)[0]

    @property
    def scale_matrix(self) -> np.ndarray:
        S = np.eye(4)
        S[:3, :3] *= self.scale
        return S

    @property
    def shear_matrix(self) -> np.ndarray:
        """the shear factor alone, Sh of S * Sh * RO * ...: the identity
        with xy in row y, column x, and xz and yz in row z, columns x and y"""
        xy, xz, yz = self._shear
        Sh       = np.eye(4)
        Sh[1, 0] = xy
        Sh[2, 0] = xz
        Sh[2, 1] = yz
        return Sh

    @property
    def parent_scale_inverse_matrix(self) -> np.ndarray:
        IS = np.eye(4)
        if self.segment_scale_compensate:
            IS[:3, :3] /= self.parent_scale_inverse
        return IS

    @property
    def translate_matrix(self) -> np.ndarray:
        T        = np.eye(4)
        T[3, :3] = self.translate
        return T

    @property
    def matrix(self) -> np.ndarray:
        """computes the local transform matrix"""

        # matrix = [S] * [Sh] * [RO] * [R] * [JO] * [IS] * [T]; a node with
        # no shear skips the product
        S = self.scale_matrix
        if self._shear.any():
            S = np.dot(S, self.shear_matrix)
        RO = self.rotate_axis_matrix
        R  = self.rotate_matrix
        JO = self.joint_orient_matrix
        IS = self.parent_scale_inverse_matrix
        T  = self.translate_matrix

        M  = np.eye(4)
        for mat in [S, RO, R, JO, IS, T]:
            M = np.dot(M, mat)

        return M

    @matrix.setter
    def matrix(self, M: np.ndarray) -> None:
        """sets the local transform matrix

        Split as Maya's xform -m splits a matrix: Gram-Schmidt on the rows of
        [S][Sh][RO][R], a mirror on scale z. Scale, rotate and translate are
        solved, and on a node that is no joint shear, so the matrix reads back
        as written; rotate_axis, joint_orient and segment_scale_compensate
        are kept as they are.

        A joint takes the split's scale and rotate and keeps the shear it
        holds, as xform -m leaves it, so a target with another shear lands
        off by xform -m's own numbers. So can a target with the 3x3 it has,
        where it holds shear and mirrors x or y: the mirror moves to z and
        the shear stays. On a compensated joint under an uneven parent IS is
        stripped from the right, which is not Maya's.

        A matrix with no shear in it splits by row length, to the bit. What a
        zero scale leaves of the rotation is kept from the current one, and
        of the shear from the shear the node holds; so does a row parallel
        to the rows above it, its scale 1e-12 of the longest row's.
        """
        M = np.asarray(M, dtype=float).reshape(4, 4)

        # trigger the update only if the matrix has changed
        if not _same_transform(self.matrix, M):
            # the local matrix is [S][Sh][RO][R][JO][IS][T]; strip the joint
            # orient AND parent-scale-inverse factors (JO * IS) from the right
            # to recover the [S][Sh][RO][R] block.
            # ignoring IS here corrupts the decomposition whenever the parent
            # has non-unit scale and this node is segment-scale-compensated.
            # NOTE: a true inverse is required -- IS carries a scale, so JO * IS
            # has non-orthogonal rows and matrix_local's fast affine inverse
            # (which assumes scale*rotation) would invert it incorrectly.
            JO = self.joint_orient_matrix
            IS = self.parent_scale_inverse_matrix
            B  = np.dot(M, np.linalg.inv(np.dot(JO, IS)))

            # split the [S][Sh][RO][R] block into the signed scale, the
            # shear and the orientation [RO][R]; the current one fills what a
            # zero scale leaves out, and a joint keeps its shear
            RO      = self.rotate_axis_matrix
            current = np.dot(RO, self.rotate_matrix)[:3, :3]
            scale, rotation, shear = _scale_shear_and_rotation(B[:3, :3], current, self._shear)
            self.scale = scale
            if self.node_type != "joint" and (shear.any() or self._shear.any()):
                self.shear = shear

            # rotate: rotate_axis is kept, so R = inv(RO) * [RO][R], the way
            # the quaternion setter solves it
            RR          = np.eye(4)
            RR[:3, :3]  = rotation
            R           = np.dot(np.linalg.inv(RO), RR)
            self.rotate = np.degrees(matrix_to_euler(R, self.rotate_order))[0]

            # translate
            self.translate = M[3, :3]

            # reset the branch cached world_matrix
            self._reset_branch_world_matrices()

    # --- Maya's parent and inverse matrices, read only --- #
    @property
    def parent_matrix(self) -> np.ndarray:
        """the parent's world matrix, Maya's parentMatrix; read only

        get_parent_matrix() as a property: identity for a root, and for a
        node whose parent its hierarchy does not hold.
        """
        return self.get_parent_matrix()

    @property
    def inverse_matrix(self) -> np.ndarray:
        """the inverse of matrix, Maya's inverseMatrix; read only

        A true inverse. A zero scale has none: numpy.linalg.LinAlgError
        names the node (Maya holds a zero scale at 1e-12, and inverts that).
        """
        return _inverse(self.matrix, "matrix", lambda: [self.name])

    @property
    def world_inverse_matrix(self) -> np.ndarray:
        """the inverse of world_matrix, Maya's worldInverseMatrix; read only

        A true inverse, as inverse_matrix.
        """
        return _inverse(self.world_matrix, "world_matrix", lambda: [self.name])

    @property
    def parent_inverse_matrix(self) -> np.ndarray:
        """the inverse of parent_matrix, Maya's parentInverseMatrix; read only

        Identity for a root. A true inverse, as inverse_matrix.
        """
        return _inverse(self.parent_matrix, "parent_matrix", lambda: [self.name])

    # --- hierarchy queries --- #

    def get_root(self) -> "TransformList":
        """returns a NodeList of the branch from root to self"""
        branch_list = [self]
        while True:
            node = branch_list[-1].get_parent()
            if node is None:
                break
            branch_list.append(node)

        return _selection(self, branch_list[::-1])

    def get_children(self) -> "TransformList":
        """returns the node's children, the nodes whose parent_uuid is its uuid

        They come in hierarchy order, from the index the hierarchy keeps
        until its structure changes, not from a scan of every node, so a
        branch walk, and with it every channel write, costs the size of the
        branch.
        """
        return _selection(self, _Lookups().children(self))

    def _scan_children(self) -> list:
        """:meth:`get_children` by a scan of every node of the hierarchy: for
        a hierarchy the index can not stand for, and for a reset whose index
        an edit has just retired"""
        owner, uuid = self._hierarchy, self.uuid
        if owner is None or uuid is None:
            return []

        # the plain list rather than the hierarchy's item access: a reset runs
        # this on a node whose index an edit has just retired
        return [node for node in owner.list if node.parent_uuid == uuid]

    def get_branch(self) -> "TransformList":
        """returns a recursive NodeList from of all decendents

        This node, then each child followed by that child's own branch.
        Walked with a stack rather than by recursion, so a chain deeper than
        Python's recursion limit is walked too, and a node is listed once
        even when a cyclic parent_uuid leads back to it.
        """
        return _selection(self, _walk((self,), _Lookups()))

    def set_parent(
        self,
        parent:      Union["TransformData", str, None],
        world_space: bool                              = True,
    ) -> None:
        """reparents node to a given parent and resets internal SRTs

        ``parent`` is a node of this node's hierarchy, its uuid, or a name:
        the first node of the hierarchy carrying it. None puts the node at
        the world. Whichever way it is given, the node keeps the parent's
        uuid in ``parent_uuid``, so a later rename moves nothing.

        With ``world_space`` the node keeps its world matrix: scale, rotate,
        translate and, on a node that is no joint, shear are solved under the
        new parent, as Maya's parent solves a transform. A joint keeps the
        shear it holds and takes the split's scale and rotate, so under an
        uneven turned parent it lands off the world it had: Maya's parent
        keeps that world by inserting a transform above the joint, and this
        adds no node. A joint holding shear with a mirror of its own on x or
        y can land off under any parent, the mirror going to z and its shear
        staying, as xform -m leaves it. So can a joint holding xz or yz
        moved to a parent world of the other handedness, a mirror on one or
        three axes against none or two, an even parent included: the mirror
        of its block moves, the split signs those two entries and the joint
        keeps them, as xform -ws -m leaves it. On a clip that holds for
        every frame, all solved at once, and a rotate curve the solve
        rebuilds goes through euler_filter, frame 0 kept; one that already
        held its world on every frame keeps its keys as they are. Without
        it the channels are left as they are and the node moves with its
        new parent. A parent in the node's own branch, the node itself
        included, would close a loop: it raises ValueError before anything
        moves, and so does a parent the hierarchy does not hold.
        """

        # raise error if _hierarchy is missing
        if self._hierarchy is None:
            raise RuntimeError("undefined hierarchy")

        # an unknown parent, or one in this node's own branch, raises before
        # anything moves
        above = ref = None
        if parent is not None:
            above = _held_node(self._hierarchy, parent)
            if above is self:
                raise ValueError(f"{self.name!r} can not be its own parent")
            _refuse_a_cycle([self], above)
            ref = _uuid_of(above)

        # grab the original world_matrix ahead of time, every frame of a clip
        frames, row = _clip_row(self) if world_space else (None, None)
        if frames is not None:
            M      = frames.world([row])
            before = frames.read("_rotate", [row])
        else:
            M = self.world_matrix

        # set new parent_uuid
        self.parent_uuid = ref

        # --- recompute matrices if world_space is True --- #
        if frames is not None:
            up = -1 if above is None else frames.row_of(above)
            _write_solved(frames, [row], _solve_under(frames, [row], M, -1 if up is None else up))
            _filter_rotate(frames, [row], before)
            frames.finish()
        elif world_space:
            self._world_matrix = None
            self.world_matrix  = M
        else:
            # parent_uuid changed without restoring world space, so any
            # cached world matrices on this node and its branch are now
            # stale and must be invalidated
            self._reset_branch_world_matrices()

        self._to_the_end()

    def _to_the_end(self) -> None:
        """moves the node and all its decendents to the end of the list"""
        _to_the_end(self._hierarchy, [self])

    def add_prefix(self, prefix: str) -> None:
        """adds a prefix to the node's name

        The prefix goes on the node's own name, after its namespace: ``"L_"``
        turns ``A:B:root`` into ``A:B:L_root``.
        """
        self.name = _prefixed(self.name, prefix)

    def add_suffix(self, suffix: str) -> None:
        """adds a suffix to the node's name"""
        self.name = self.name + suffix

    def _namespace_peers(self):
        """the node's hierarchy: a stripped name must not take its nodes' names"""
        return self._hierarchy if self._hierarchy is not None else ()

    # --- user defined attributes, as properties --- #

    def _is_builtin_attr(self, name: str) -> bool:
        """whether ``name`` is a field, property or method of the class"""
        return hasattr(type(self), name) or name in self._dataclass_field_names()

    def __getattr__(self, name: str):
        """a user defined attribute's value, read as ``node.heroHeight``

        Only reached when normal lookup fails, so built-in names always win.
        """
        attrs = self.__dict__.get("user_defined_attributes")
        if attrs and not name.startswith("_") and name in attrs:
            return _user_value(attrs, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __setattr__(self, name: str, value) -> None:
        """sets a user defined attribute the node has, as ``node.heroHeight =
        3.1416``, converted to its type; anything else goes to Data, which
        raises on names the class does not declare. ``user_defined_attributes
        = None`` stores an empty dict. ``parent_uuid`` takes a uuid or None,
        and raises ValueError on anything else, a name included."""
        # a rename: the name table of the index the hierarchy keeps follows
        # it, and nothing else does, as a name links no node to another. It
        # comes first, as a loop of renames runs it once a node; name is a
        # plain field, which Data.__setattr__ would hand to object.__setattr__
        # too, and no user attribute carries it
        if name == "name":
            owner = self._hierarchy
            if owner is not None:
                cache = owner._rig_index_cache
                index = None if cache is None else cache[3]
                if index is not None:
                    # _renamed's common cases written out: no name table
                    # built, or a name no other node carries, before the
                    # rename or after
                    names = index.names
                    if value.__class__ is not str:
                        _renamed(owner, index, self, value)
                    elif names is None:
                        index._holders = None
                    elif not index.spare:
                        # renamed through its spare with no lookup by name
                        # between: the table lapses, for the next to build
                        index.names    = None
                        index._holders = None
                    else:
                        index.spare -= 1
                        old   = self.name
                        at    = names.get(old)
                        nodes = index.nodes
                        if (
                            at is not None
                            and at < len(nodes)
                            and nodes[at] is self
                            and old not in index.repeated
                            and value not in names
                        ):
                            index._holders = None
                            del names[old]
                            names[value] = at
                        else:
                            _renamed(owner, index, self, value)
            object.__setattr__(self, "name", value)
            return

        # a new parent_uuid or uuid can move a node of the rig to another
        # parent, so the rig's index of its children and its cached world
        # matrices have to go: a new parent_uuid patches the index
        # (_parent_written), a new uuid retires both. Written past
        # Data.__setattr__ too, as a loop of parent_uuid writes runs it once
        # a node. A uuid.UUID is kept as its text, as the uuid keyword is
        if name == "parent_uuid":
            if value is not None and not _is_uuid(value):
                if not isinstance(value, uuid.UUID):
                    raise _not_a_parent_uuid(type(self), value)
                value = str(value)
            _parent_written(self, value)
            object.__setattr__(self, "parent_uuid", value)
            return

        if not name.startswith("_"):
            if name == "uuid":
                _structure_changed(self._hierarchy)
                # and each rig listing the node without owning it
                for lister in self._listers:
                    _structure_changed(lister())

            attrs = self.__dict__.get("user_defined_attributes")
            if attrs and name in attrs and not self._is_builtin_attr(name):
                writes = _user_writes(attrs, name, value, self.name)
                owner  = self._hierarchy
                if isinstance(owner, _FramePose) or (isinstance(owner, _Clip) and owner._blocks):
                    owner._user_played(self, name, writes)
                    return
                for spec, converted in writes:
                    spec["value"] = converted
                return

        # no attributes is an empty dict, never None: every node holds its own
        if name == "user_defined_attributes" and value is None:
            value = {}

        try:
            super().__setattr__(name, value)
        except AttributeError as error:
            # a user attribute is public, and never a name the class has
            if name.startswith("_") or self._is_builtin_attr(name):
                raise
            raise AttributeError(
                f"{error}; add_user_attribute() creates a user attribute"
            ) from None

    @classmethod
    def _from_state(cls, data: dict) -> "TransformData":
        # a file older than parent_uuid saved it as "parent_node", a uuid or
        # a name. A uuid is read as parent_uuid; a name is left to the
        # hierarchy loading the node (HierarchyData._from_state), which gives
        # it the uuid of the first node of that name, and a node loaded on
        # its own has no hierarchy to look in: a root. A user attribute a
        # built-in name hides is warned of (_hidden_noted)
        if "parent_node" not in data:
            return _hidden_noted(super()._from_state(data))

        legacy = data.pop("parent_node")
        if "parent_uuid" in data:
            raise ValueError(
                f"{cls.__name__}.parent_uuid is given twice in the data, as "
                f"'parent_node' and 'parent_uuid'"
            )
        named = legacy is not None and not _is_uuid(legacy)
        if legacy is not None and not named:
            data["parent_uuid"] = legacy

        node    = super()._from_state(data)
        pending = _LEGACY_PARENTS.loads
        if named and pending:
            pending[-1].append((node, legacy))
        return _hidden_noted(node)

    def copy(self) -> "TransformData":
        """returns a deep copy of self: the object a save and load gives back

        But for the load's warnings: the node's own load gave them.
        """
        with _Copying():
            return super().copy()

    def __dir__(self):
        attrs = self.__dict__.get("user_defined_attributes") or {}
        return sorted(set(super().__dir__()) | set(attrs))

    def _check_new_user_attr(self, name: str) -> None:
        """raises ValueError when ``name`` can not be a new user attribute"""
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            raise ValueError(f"{name!r} is not a valid user attribute name")
        if self._is_builtin_attr(name):
            long = _SHORT_NAMES.get(name)
            hint = f", Maya's short name for {long}" if long else ""
            raise ValueError(
                f"{name!r} is a built-in attribute of {type(self).__name__}{hint}"
            )
        if name in self.user_defined_attributes:
            raise ValueError(f"{self.name} already has a user attribute {name!r}")

    def add_user_attribute(
        self,
        name:           str,
        value:          Any,
        attribute_type: Optional[str] = None,
        keyable:        bool          = True,
        enum_names:     Optional[str] = None,
    ) -> None:
        """creates a user defined attribute, then read and set as ``node.name``

        ``attribute_type`` is a cmds.addAttr() type: double, float, doubleAngle,
        doubleLinear, long, short, byte, char, bool, enum, string, stringArray,
        doubleArray, floatArray, Int32Array, vectorArray or pointArray. Without
        one it comes from ``value``: bool, long, double, string, stringArray or
        doubleArray. An enum needs ``enum_names``, e.g. ``"a=1:b=5:c"``, read
        as Maya reads it: a "=" gives an index only when it splits the field
        into a name and a whole number, and a run of "=", or one at either
        end, splits nothing, so ``"size=small"`` and ``"=3"`` are one field
        each and ``"k==2"`` is field k at index 2. String and array
        attributes are never keyable, as in Maya.

        Raises ValueError when the name exists, is built in (Maya's short
        names, ``tx`` or ``wm``, included) or is not a valid attribute name,
        and TypeError or ValueError when the value does not fit the type.
        """
        self._check_new_user_attr(name)
        spec = _new_user_attr(
            value, attribute_type, keyable, enum_names, f"{self.name}.{name}"
        )
        self.user_defined_attributes[name] = spec


# Maya's short names, t for translate to wm for world_matrix
_add_short_names(TransformData)


def _fbx_user_attributes(node) -> dict:
    """the user defined attributes of an fbx node, as specs, parents first

    A node FbxExporter wrote comes back with the specs it had, kept in a
    hidden property, its values read from the properties, or kept there too
    for a value a property can't give back. Any other property reads the way
    Maya's own FBX importer reads it.

    A property whose name, string or enum field is not UTF-8, which the fbx
    binding can't read, is left out, and so is an enum with a field an
    enumName can't hold, with a warning.
    """
    user_defined = FBX.FbxPropertyFlags.EFlags.eUserDefined
    written      = _fbx_written_specs(node)
    attrs        = {}

    prop = node.GetFirstProperty()
    while prop.IsValid():
        if prop.GetFlag(user_defined):
            # an older exporter's Latin-1 text loses this property only, not
            # the whole load, nor the clip and skin loads that walk it too
            try:
                name = str(prop.GetName())
                attrs.update(
                    _fbx_written_attr(prop, name, written)
                    or _fbx_inferred_attr(prop, name, node)
                )
            except UnicodeDecodeError:
                pass
        prop = node.GetNextProperty(prop)

    return attrs


def _fbx_written_specs(node) -> dict:
    """the specs FbxExporter kept on a node, by name; {} for one it did not write"""
    prop = node.FindProperty(FbxExporter._USER_ATTR_SPECS)
    if not prop.IsValid():
        return {}

    # FbxExporter %-escapes the json, see _ascii_json
    try:
        specs = json.loads(urllib.parse.unquote(str(FBX.FbxPropertyString(prop).Get())))
    except ValueError:
        return {}
    if not isinstance(specs, dict):
        return {}
    return {
        name: spec
        for name, spec in specs.items()
        if isinstance(spec, dict) and isinstance(_user_attr_type(spec), str)
    }


def _fbx_written_axis(node, axis) -> tuple:
    """the rotate axis save_fbx kept on ``node`` where it turns as ``axis``,
    the angles its post rotation reads as, within 1e-9; else ``axis``"""
    if FbxExporter is None:
        return axis
    prop = node.FindProperty(FbxExporter._ROTATE_AXIS)
    if not prop.IsValid():
        return axis
    kept = tuple(float(x) for x in FBX.FbxPropertyDouble3(prop).Get())
    gap  = np.abs(_eulers_to_matrices(kept, 0) - _eulers_to_matrices(axis, 0)).max()
    return kept if gap <= 1e-9 else axis


def _fbx_negative_zeros(node) -> dict:
    """{channel: (3,) bool} the -0.0 save_fbx noted on ``node`` for each
    channel of zeros, which the sdk leaves out of a file
    (``cgmath.formats.fbx._negative_zeros``)"""
    if FbxExporter is None:
        return {}
    prop = node.FindProperty(FbxExporter._NEGATIVE_ZEROS)
    if not prop.IsValid():
        return {}
    held = {}
    for entry in str(FBX.FbxPropertyString(prop).Get()).split(";"):
        parts = entry.split()
        if len(parts) == 4 and parts[0] in ("translate", "rotate", "joint_orient"):
            held[parts[0]] = np.array([part == "1" for part in parts[1:]])
    return held


def _fbx_joint_look(node) -> tuple:
    """(radius, draw_style) of a skeleton node as Maya's importer reads them:
    its Size * 3 / 100, and None (2) where Show is off, else 0; or what
    save_fbx kept in cgmath:radius and cgmath:drawStyle, where the file
    agrees with it"""
    attr   = typed(node.GetNodeAttribute(), FBX.FbxSkeleton, FBX)
    found  = attr.FindProperty("Size") if attr else None
    size   = float(FBX.FbxPropertyDouble1(found).Get()) if found is not None and found.IsValid() else 100.0
    radius = size * 3.0 / 100.0
    shown  = bool(node.Show.Get())
    style  = 0 if shown else 2
    if FbxExporter is not None:
        kept = node.FindProperty(FbxExporter._RADIUS)
        if kept.IsValid():
            value = float(FBX.FbxPropertyDouble1(kept).Get())
            if value * (100.0 / 3.0) == size:
                radius = value
        kept = node.FindProperty(FbxExporter._DRAW_STYLE)
        if kept.IsValid() and shown:
            style = int(FBX.FbxPropertyInteger1(kept).Get())
    return radius, style


def _fbx_value(prop, kind: str):
    """a user defined fbx property's value, as a ``kind`` attribute holds it;
    raises UnicodeDecodeError for a string that is not UTF-8"""
    if kind in _FLOAT_TYPES:
        return float(FBX.FbxPropertyDouble1(prop).Get())
    if kind == "bool":
        return bool(FBX.FbxPropertyBool1(prop).Get())
    if kind in ("string", "stringArray"):
        return str(FBX.FbxPropertyString(prop).Get())
    if kind in ("double3", "float3"):
        return [float(x) for x in FBX.FbxPropertyDouble3(prop).Get()]

    # whole numbers, and an enum's position in its field list
    return int(FBX.FbxPropertyInteger1(prop).Get())


def _fbx_string_array(text: str) -> Optional[list]:
    """the list a stringArray's string holds, None for any other string"""
    mark = FbxExporter._STRING_ARRAY_MARK
    if not text.startswith(mark):
        return None

    # FbxExporter %-escapes the json, see _string_array_text
    try:
        items = json.loads(urllib.parse.unquote(text[len(mark) :]))
    except ValueError:
        return None
    if isinstance(items, list) and all(isinstance(x, str) for x in items):
        return items
    return None


def _fbx_written_attr(prop, name: str, written: dict) -> Optional[dict]:
    """a property FbxExporter wrote, as ``{name: spec}``, a double3 or float3
    with its three children; None when its spec is missing or no longer fits"""
    spec = written.get(name)
    kind = _user_attr_type(spec) if spec else None
    want = FbxExporter._USER_ATTR_TYPE_MAP.get(kind)
    if want is None or want.GetType() != prop.GetPropertyDataType().GetType():
        return None

    raw = _fbx_value(prop, kind)
    if kind not in ("double3", "float3"):
        attr = _fbx_kept_attr(spec, raw)
        return None if attr is None else {name: attr}

    children = [child for child, entry in written.items() if entry.get("parent") == name]
    if len(children) != 3 or any(
        _user_attr_type(written[child]) not in _FLOAT_TYPES for child in children
    ):
        return None

    attrs = {name: dict(spec)}
    for child, number in zip(children, raw):
        attrs[child] = _fbx_kept_attr(written[child], number)
    if "value" in spec:
        attrs[name]["value"] = [attrs[child]["value"] for child in children]
    return attrs


def _fbx_kept_attr(spec: dict, raw) -> Optional[dict]:
    """a spec FbxExporter kept, with its value from a property read as ``raw``;
    None for a stringArray whose string is not one

    A value the property can't give back is kept in the spec as ``[value]``,
    and taken while the property still holds what FbxExporter wrote for it,
    as a binary or an ASCII .fbx gives it back: one changed since wins.
    """
    kept = spec.get("value")
    if isinstance(kept, list) and len(kept) == 1:
        if _fbx_holds(spec, kept[0], raw):
            return {**spec, "value": kept[0]}
    elif "value" not in spec and _fbx_holds(spec, None, raw):
        return dict(spec)  # a string Maya has not set, still empty

    kind  = _user_attr_type(spec)
    value = raw
    if kind == "stringArray":
        value = _fbx_string_array(raw)
        if value is None:
            return None
    elif kind == "enum":
        # fbx keeps the position in the field list, Maya its own index
        enum_name = spec.get("enumName")
        fields    = _enum_fields(enum_name) if isinstance(enum_name, str) else []
        if 0 <= raw < len(fields):
            value = fields[raw][1]
    return {**spec, "value": value}


def _fbx_holds(spec: dict, value, raw) -> bool:
    """whether a property read as ``raw`` holds what FbxExporter wrote for the
    user defined attr ``spec`` holding ``value``, binary or ASCII"""
    held = _user_property_value(spec, value)
    return raw in (held, _ascii_read_back(held, _user_attr_type(spec)))


def _fbx_inferred_attr(prop, name: str, node) -> dict:
    """a user defined property of ``node`` with no spec, as ``{name: spec}`` the
    way Maya's own FBX importer reads it; {} for a type it makes no attribute
    of, and, with a warning, for an enum with a field an enumName can't hold"""
    kinds = {
        "eFbxDouble":  "double",
        "eFbxFloat":   "float",
        "eFbxInt":     "long",
        "eFbxShort":   "short",
        "eFbxUChar":   "byte",
        "eFbxChar":    "char",
        "eFbxBool":    "bool",
        "eFbxEnum":    "enum",
        "eFbxString":  "string",
        "eFbxDouble3": "double3",
    }
    kinds = {
        _fbx_enum(FBX, "EFbxType", fbx_type): attr_type
        for fbx_type, attr_type in kinds.items()
    }

    data_type = prop.GetPropertyDataType()
    kind      = kinds.get(data_type.GetType())
    if kind is None:
        return {}

    keyable = prop.GetFlag(FBX.FbxPropertyFlags.EFlags.eAnimatable)
    value   = _fbx_value(prop, kind)

    def spec(attr_type, held, parent=None, **extra):
        """a spec laid out as ``user_defined_attributes`` holds one"""
        if attr_type in _NEW_DATA_TYPES:
            made = {"dataType": attr_type}
        else:
            made = {"attributeType": attr_type}
        if held is not None:
            made["value"] = held
        made.update(extra)
        if parent is not None:
            made["parent"] = parent
        made["keyable"]     = keyable
        made["channel_box"] = False
        return made

    if kind == "string":
        items = _fbx_string_array(value)
        if items is not None:
            return {name: spec("stringArray", items)}
    elif kind == "enum":
        fields = [str(prop.GetEnumValue(i)) for i in range(prop.GetEnumCount())]

        # an enumName splits fields at ":" and reads "k=2", or "k==2", as field
        # k, index 2: a file's field like that would come back as other fields,
        # so its enum is left out. Maya's importer keeps such a field, but its
        # own enumName of it reads back as other fields too
        lost = [field for field in fields if _enum_fields(field) != [(field, 0)]]
        if lost:
            warnings.warn(
                f"user defined enum {node.GetName()}.{name} left out: its field "
                f"{lost[0]!r} holds ':' or reads as a field and its index, which "
                "an enumName can't hold"
            )
            return {}
        return {name: spec("enum", value, enumName=":".join(fields))}
    elif kind == "double3":
        # a color is a float3 of R, G and B, any other vector a double3 of 0, 1, 2
        if str(data_type.GetName()) == "Color":
            kind, child, suffixes = "float3", "float", "RGB"
        else:
            kind, child, suffixes = "double3", "double", "012"

        attrs = {name: spec(kind, None, numberOfChildren=3)}
        for suffix, number in zip(suffixes, value):
            attrs[name + suffix] = spec(child, number, parent=name)
        return attrs

    return {name: spec(kind, value)}


# the sdk's euler orders (xyz, xzy, yzx, yxz, zxy, zyx) as rotate_order
_FBX_ROTATE_ORDERS = {0: 0, 2: 1, 4: 2, 1: 3, 3: 4, 5: 5}


# the names node_types takes, the kinds of node the fbx loaders can keep: an
# eSkeleton is a joint, an eMarker or a null drawn as a cross a locator, any
# other null a transform (a group), and an eMesh a mesh, read as a transform
_FBX_NODE_TYPES = ("joint", "locator", "transform", "mesh")


def _fbx_check_node_types(node_types) -> Optional[frozenset]:
    """the kinds ``node_types`` keeps (:data:`_FBX_NODE_TYPES`), None for
    every one of them; refuses anything else"""
    if node_types is None:
        return None
    if isinstance(node_types, str) or not isinstance(node_types, Iterable):
        raise TypeError(
            f"node_types takes a tuple of names, such as ('joint',), or None, not {node_types!r}"
        )

    names = tuple(node_types)
    for name in names:
        if not (isinstance(name, str) and name in _FBX_NODE_TYPES):
            known = ", ".join(repr(x) for x in _FBX_NODE_TYPES)
            raise ValueError(f"node_types names {known}, not {name!r}")
    if not names:
        raise ValueError("node_types keeps no node; None keeps every kind")
    return frozenset(names)


class _FbxTree:
    """what :func:`_fbx_fold` reads of a scene: the nodes :func:`_walk_fbx`
    keeps and every node above one of them, the scene root included, in the
    order the walk met them, so a parent comes before its children

    Per node, (n,) or (n, 3) arrays: ``parent``, its parent's position, -1
    for the scene root; ``kept``, its column among the walk's dicts, -1 for
    a node the walk drops; ``joint``, whether it is a joint, and
    ``compensate``, whether it is a joint that divides its parent's scale
    out (``eInheritRrs``, segment scale compensate); ``orders``, its rotate
    order as rotate_order, the one it turns in: xyz where the read takes no
    pre rotation (below), as the sdk turns a node whose rotation is
    inactive; ``blend``, the fbx rotate order the sdk blends a rotation by
    layer in (:func:`_fbx_blend`): the stored one, rotation active or not,
    but xyz at a root of the file, kept or dropped, that the read turns in
    xyz where it turns the file into Maya's axes, as the sdk's ConvertScene
    turns such a root's rotation on in xyz (a node kept under a dropped
    root is none); its own ``translate`` (times the scale factor),
    ``rotate`` and ``scale``; ``pre``, its pre rotation, and ``axis``, the
    inverse of its post rotation, as euler angles in xyz, 0 where the sdk
    applies none (rotation inactive) and on a light, whose post rotation is
    fbx's view axis; on a camera, what its post rotation turns beyond fbx's
    view axis, (0, -90, 0), which Maya's camera holds as its rotate axis
    (:data:`_FBX_CAMERA_AXIS`), all of it where Maya reads no post rotation.
    A camera's or a light's pre rotation and rotate order, and a camera's
    post rotation, are read as Maya's importer reads them, rotation active
    or not, but for a root with its rotation inactive in a file whose up
    axis is x or z, which reads none of them; and ``pivots`` (n, 4, 3), its
    rotate pivot, scale pivot, rotate offset and scale offset, times the
    scale factor. ``nodes`` holds each one's ``FbxNode``, ``columns`` the
    position of each kept column's node and ``above`` each kept column's
    nearest kept ancestor's column, -1 for a root.

    What Maya's import reads (:func:`_fbx_scene_worlds`): ``inherit`` (n,),
    how a node inherits its parent, 0 eInheritRSrs, 1 eInheritRrSs, 2
    eInheritRrs; ``folds`` (n,), whether its import folds a pre rotation on
    the node, one that is no joint with a pre rotation, or a root of a file
    whose up axis is x or z, right handed, whose turn ``axis_turn`` (3, 3)
    holds, None on any other file (:func:`_fbx_converted_turn`), whatever
    axis_system the read asks for; ``skinned`` (n,), whether a mesh stored
    eInheritRrSs or eInheritRrs has a skin with a cluster; ``null_joint``
    (n,), whether a node with no node attribute sits under a skeleton node,
    which Maya's import makes a joint, and ``null_pre`` (n, 3) the pre
    rotation such a joint keeps as its joint orient where its rotation is
    inactive, 0 elsewhere; ``camera_skins`` (n,), whether a mesh with a
    skin of at least one cluster sits under a camera root of a file
    ``axis_turn`` turns whose post rotation turns past fbx's view axis
    (``axis``, :func:`_fbx_camera_skins`); ``cameras``, ``(views, rows)``,
    the file's cameras and every node above one as a tree of their own, read
    as these nodes are, and the cameras' positions in it, None in a file
    with no camera (:func:`_fbx_sheared_cameras`). A clip's read sets three
    more (:func:`_fbx_clip_bakes`): ``keyed`` (n,), whether a node has a curve
    in the take, in a layer that is not muted or in any layer past the
    first; ``mixed``, {i: (axes, values, level)}, the rotate axes the sdk's
    conversion empties on a node that Maya's own solve then takes
    (:func:`_fbx_mixed_angles`), which no file whose up vector points down
    (``up_down``) does, both None before it; and ``loose``, the keyed nodes
    of ``folds`` that conversion leaves as the file keys them, their keys
    all before the whole frame their first key truncates to, empty before
    it.

    The scale factor is the node's own (:class:`_FbxUnits`): ``lengths``
    (n,) holds what its translate, curves included, is multiplied by, the
    file's unit in cm, but 1 under a unit root, and ``unit_scale`` (n, 3)
    what its scale, curves included, is divided by, the unit root's own
    scale on that root and on each node under it that does not inherit its
    parent's scale, 1 elsewhere; ``unit_roots`` (n,) says which nodes are
    unit roots, whose curves only a take's first layer converts
    (:func:`_fbx_sample_take`). ``translate``, ``scale`` and ``pivots``
    hold them applied, a unit root's pivots as :func:`_walk_fbx` reads them.
    """

    __slots__ = (
        "nodes",
        "parent",
        "kept",
        "columns",
        "above",
        "joint",
        "compensate",
        "orders",
        "blend",
        "translate",
        "rotate",
        "scale",
        "pre",
        "axis",
        "pivots",
        "lengths",
        "unit_scale",
        "unit_roots",
        "inherit",
        "folds",
        "axis_turn",
        "keyed",
        "mixed",
        "skinned",
        "up_down",
        "null_joint",
        "null_pre",
        "loose",
        "camera_skins",
        "camera_spans",
        "cameras",
        "binds",
        "bind_static",
        "rotate_keys",
        "bind_scales",
        "bind_axes",
    )


# the slots of _FbxTree that hold a row per node (_fbx_subtree)
_FBX_NODE_SLOTS = (
    "parent",
    "kept",
    "joint",
    "compensate",
    "orders",
    "blend",
    "translate",
    "rotate",
    "scale",
    "pre",
    "axis",
    "pivots",
    "lengths",
    "unit_scale",
    "unit_roots",
    "inherit",
    "folds",
    "skinned",
    "null_joint",
    "null_pre",
    "camera_skins",
    "camera_spans",
)


def _fbx_subtree(tree: _FbxTree, rows) -> _FbxTree:
    """the nodes ``rows`` of ``tree``, positions in order, each one's parent
    among them but the first's, as a tree of their own: every row of a node
    taken as it is, each parent renumbered, the rest of the tree shared"""
    rows     = np.asarray(rows, dtype=np.intp)
    at       = np.full(len(tree.parent), -1, dtype=np.intp)
    at[rows] = np.arange(len(rows))
    out      = _FbxTree()
    for name in _FbxTree.__slots__:
        if name in _FBX_NODE_SLOTS:
            setattr(out, name, getattr(tree, name)[rows])
        elif hasattr(tree, name):
            setattr(out, name, getattr(tree, name))
    up         = tree.parent[rows]
    out.nodes  = [tree.nodes[i] for i in rows.tolist()]
    out.parent = np.where(up >= 0, at[up], -1).astype(np.intp)
    return out


# the post rotation Maya's exporter writes on a camera, (0, -90, 0), fbx's
# view axis, as a row vector matrix: Maya's importer keeps what a camera's
# post rotation P turns beyond it as the camera's rotate axis, this @ P^-1,
# which a camera's children follow (post (0, 0, 0) gives a rotate axis of
# (0, -90, 0), (0, -90, 20) one of (-20, 0, 0))
_FBX_CAMERA_AXIS = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


def _walk_fbx(
    scene,
    units:      "_FbxUnits",
    node_types: Optional[frozenset] = None,
    turned:     bool                = False,
    bakes:      bool                = True,
):
    """walks an open fbx scene's nodes into TransformData dicts

    Keeps the joints, locators, groups and meshes (a mesh read as a
    transform), or the kinds ``node_types`` names
    (:func:`_fbx_check_node_types`), and drops every other node: one of
    another kind, one with no node attribute, and the scene root. A kept
    node's parent is its nearest kept ancestor. What the nodes dropped
    between them hold, and the pivots, offsets and the pre and post rotation
    of a node that is no joint, which its channels can't hold, are folded
    into its channels (:func:`_fbx_fold`), so its world matrix is the one
    Maya's FBXImport gives it with animation off, what that import bakes
    among it (:func:`_fbx_static_bakes`), which ``bakes`` False leaves out
    for a read of names alone, the skin read's. ``turned`` says the read
    turns the file into Maya's axes (:func:`_fbx_axis_turn`), which only the
    orders a take's layers blend in follow (``blend``, :class:`_FbxTree`).
    ``units`` (:func:`_fbx_units`) says what each node's lengths are multiplied
    by and its scale divided by. A unit root's pivots are read through the
    scale it holds, 1/s of the one it loads with: the rotate pivot and both
    offsets are in the file's unit, the scale pivot in the root's own space, in
    cm, and the scale offset takes what the scale pivot, applied on either side
    of that scale, moves, ``so s + sp (s - 1)``, so its local matrix is the
    file's with the unit taken out.

    Hands back the dicts, the ``FbxNode`` behind each uuid, because an
    animated read has to sample those same objects and fbx lets two nodes
    share a name, so pairing them up afterwards by name would be ambiguous,
    and the :class:`_FbxTree` the fold read, which a clip folds again on
    every frame.

    The nodes live only as long as the ``open_fbx`` block the scene came from.
    """
    skeleton     = _fbx_enum(FBX.FbxNodeAttribute, "EType",         "eSkeleton")
    marker       = _fbx_enum(FBX.FbxNodeAttribute, "EType",         "eMarker")
    null         = _fbx_enum(FBX.FbxNodeAttribute, "EType",         "eNull")
    mesh         = _fbx_enum(FBX.FbxNodeAttribute, "EType",         "eMesh")
    skin_kind    = _fbx_enum(FBX.FbxDeformer,      "EDeformerType", "eSkin")
    camera       = _fbx_enum(FBX.FbxNodeAttribute, "EType",         "eCamera")
    light        = _fbx_enum(FBX.FbxNodeAttribute, "EType",         "eLight")
    cross        = _fbx_enum(FBX.FbxNull,          "ELook",         "eCross")
    source_pivot = _fbx_enum(FBX.FbxNode,          "EPivotSet",     "eSourcePivot")
    inherit_rrs  = _fbx_enum(FBX.FbxTransform,     "EInheritType",  "eInheritRrs")
    inherit_rrss = _fbx_enum(FBX.FbxTransform,     "EInheritType",  "eInheritRrSs")

    # Maya's importer reads a camera's or a light's pre rotation and rotate
    # order, and a camera's post rotation, whether its rotation is active or
    # not, but on a root of a file whose up axis is x or z: it turns that
    # file into its Y-up with the sdk's ConvertScene, which drops a root's
    # pre and post rotation where its rotation is inactive, and turns that
    # root in xyz
    up, _ = scene.GetGlobalSettings().GetAxisSystem().GetUpVector()
    converts = int(getattr(up, "value", up)) != 2

    # every node, parents first, in the order the walk has always met them:
    # a node, then each of its children's branches in turn
    found, parents, kinds, views, bare = [], [], [], [], []
    stack = [(scene.GetRootNode(), -1)]
    while stack:
        node, parent = stack.pop()
        attr = node.GetNodeAttribute() if parent >= 0 else None
        kind = None
        view = None
        if attr:
            attr_type = attr.GetAttributeType()
            if attr_type == skeleton:
                kind = "joint"
            elif attr_type == marker:
                kind = "locator"
            # a null drawn as a cross is a locator, a bare one is a group,
            # which is how Maya's own FBX plugin tells them apart
            elif attr_type == null:
                kind = "locator" if typed(attr, FBX.FbxNull, FBX).Look.Get() == cross else "transform"
            elif attr_type == mesh:
                kind = "mesh"
            elif attr_type == camera:
                view = "camera"
            elif attr_type == light:
                view = "light"

        found.append(node)
        parents.append(parent)
        kinds.append(kind)
        views.append(view)
        bare.append(not attr)
        here = len(found) - 1
        stack.extend((node.GetChild(i), here) for i in reversed(range(node.GetChildCount())))

    keeps = [kind is not None and (node_types is None or kind in node_types) for kind in kinds]

    # the tree: the kept nodes and every node above one, renumbered; read
    # with them, the cameras and every node above one, split off after into
    # a tree of their own for the warning of a camera scaled unevenly or
    # sheared (_fbx_sheared_cameras), so the tree holds what it held
    needed = list(keeps)
    for index in reversed(range(len(found))):
        if needed[index] and parents[index] >= 0:
            needed[parents[index]] = True
    viewing = [False] * len(found)
    for index in [index for index, view in enumerate(views) if view == "camera"]:
        while index >= 0 and not viewing[index]:
            viewing[index] = True
            index          = parents[index]
    place = np.cumsum([a or b for a, b in zip(needed, viewing)]) - 1
    rows  = [index for index in range(len(found)) if needed[index] or viewing[index]]

    tree              = _FbxTree()
    tree.nodes        = [found[index] for index in rows]
    tree.parent       = np.array([place[parents[i]] if parents[i] >= 0 else -1 for i in rows], dtype=np.intp)
    tree.kept         = np.full(len(rows), -1, dtype=np.intp)
    tree.joint        = np.array([kinds[i] == "joint" for i in rows], dtype=bool)
    tree.compensate   = np.zeros(len(rows), dtype=bool)
    tree.orders       = np.zeros(len(rows), dtype=np.intp)
    tree.blend        = np.zeros(len(rows), dtype=np.intp)
    tree.translate    = np.zeros((len(rows), 3))
    tree.rotate       = np.zeros((len(rows), 3))
    tree.scale        = np.ones((len(rows), 3))
    tree.pre          = np.zeros((len(rows), 3))
    tree.axis         = np.zeros((len(rows), 3))
    tree.pivots       = np.zeros((len(rows), 4, 3))
    tree.lengths      = np.full(len(rows), units.factor)
    tree.unit_scale   = np.ones((len(rows), 3))
    tree.unit_roots   = np.zeros(len(rows), dtype=bool)
    tree.inherit      = np.zeros(len(rows), dtype=np.intp)
    tree.folds        = np.zeros(len(rows), dtype=bool)
    tree.axis_turn    = _fbx_converted_turn(scene)
    tree.keyed        = None
    tree.mixed        = None
    tree.skinned      = np.zeros(len(rows), dtype=bool)
    tree.up_down      = _fbx_scene_axes(scene)[1] < 0
    tree.loose        = frozenset()
    tree.null_pre     = np.zeros((len(rows), 3))
    tree.camera_skins = np.zeros(len(rows), dtype=bool)
    tree.camera_spans = np.zeros(len(rows), dtype=bool)
    tree.cameras      = None
    tree.binds        = {}
    tree.bind_static  = None
    tree.rotate_keys  = {}
    tree.bind_scales  = {}
    tree.bind_axes    = set()

    # Maya's import makes a node with no node attribute a joint where its
    # parent is a skeleton node
    tree.null_joint = np.array([parents[i] > 0 and kinds[parents[i]] == "joint" and bare[i] for i in rows], dtype=bool)

    # the nodes inside a unit root hold cm already: the lengths under them
    # are read as they are, and the scale of each that holds the unit is
    # divided by the root's
    ids    = [node.GetUniqueID() for node in found] if units.inner else None
    inside = [uid in units.inner for uid in ids] if units.inner else None

    hierarchy_data = {}
    nodes          = {}
    uuids          = {}  # a tree position's uuid, for the kept nodes
    above          = []

    for position, index in enumerate(rows):
        node = found[index]
        if inside is not None:
            if parents[index] >= 0 and inside[parents[index]]:
                tree.lengths[position] = 1.0
            if ids[index] in units.reset:
                tree.unit_scale[position] = units.reset[ids[index]]
        length = tree.lengths[position]

        # fbx ignores the rotate order and the pre and post rotation entirely
        # unless rotationActive is on: the sdk turns such a node in xyz.
        # Maya's importer reads a view's order and pre rotation as if it were
        # on, and so does the read. On any other node it drops the pre and
        # post rotation too, but turns the node by neither order: it keeps
        # the stored order on the xyz angles of that order's turn, where the
        # read keeps the sdk's xyz
        active = node.GetRotationActive() or (views[index] is not None and not (converts and parents[index] == 0))

        # rotate_order, which newer bindings hand back as an enum
        stored                = node.GetRotationOrder(source_pivot)
        stored                = int(getattr(stored, "value", stored))
        tree.orders[position] = _FBX_ROTATE_ORDERS[stored if active else 0]

        # the sdk blends a rotation by layer in the stored order, rotation
        # active or not; but where the read turns the file into Maya's axes
        # it stands for ConvertScene, which turns on, in xyz, the rotation of
        # a root of the file whose rotation is inactive, kept or dropped (a
        # node kept under a dropped root is none), in every axis system but
        # Maya's Y-up, and the sdk then blends that root as an xyz node. A
        # view whose order the read keeps blends in it
        tree.blend[position] = 0 if turned and not active and parents[index] == 0 else stored

        # get SRT
        tree.scale[position]     = np.array(tuple(node.LclScaling.Get())[:3]) / tree.unit_scale[position]
        tree.rotate[position]    = tuple(node.LclRotation.Get())[:3]
        tree.translate[position] = np.array(tuple(node.LclTranslation.Get())[:3]) * length
        signs                    = _fbx_negative_zeros(node)
        for name, block in (("translate", tree.translate), ("rotate", tree.rotate)):
            if name in signs and not block[position].any():
                block[position] = np.where(signs[name], -0.0, block[position])

        # pivots and offsets turn and scale the node about other points than
        # its origin, rotation active or not
        for k, pivot in enumerate(
            (
                node.GetRotationPivot(source_pivot),
                node.GetScalingPivot(source_pivot),
                node.GetRotationOffset(source_pivot),
                node.GetScalingOffset(source_pivot),
            )
        ):
            tree.pivots[position, k] = np.array(tuple(pivot)[:3]) * length

        # a unit root's scale pivot is in its own space, in cm, and applied
        # on either side of the 1/s scale the file holds: its scale offset
        # takes what that moves (_walk_fbx)
        if inside is not None and ids[index] in units.roots:
            tree.unit_roots[position] = True
            sp                        = np.array(tuple(node.GetScalingPivot(source_pivot))[:3])
            tree.pivots[position, 1]  = sp
            tree.pivots[position, 3]  = tree.pivots[position, 3] + sp * (length - 1.0)

        # the pre rotation where the read takes it, as above; the joint Maya
        # makes of a node of null_joint keeps it as its joint orient, rotation
        # active or not
        if active:
            tree.pre[position] = tuple(node.GetPreRotation(source_pivot))[:3]
            if "joint_orient" in signs and not tree.pre[position].any():
                tree.pre[position] = np.where(signs["joint_orient"], -0.0, tree.pre[position])
        elif tree.null_joint[position]:
            tree.null_pre[position] = tuple(node.GetPreRotation(source_pivot))[:3]

        # fbx composes the post rotation as its inverse. A light's is fbx's
        # view axis, which Maya places its children without; a camera's turns
        # them by what it adds to that view axis, as Maya's importer reads it,
        # all of it where it reads no post rotation
        if (active and not views[index]) or views[index] == "camera":
            post = FBX.FbxAMatrix()
            if active:
                post.SetR(node.GetPostRotation(source_pivot))
            axis = tuple(post.Inverse().GetR())[:3]
            if active and not views[index]:
                # the inverse of no turn reads -0.0: 0.0, as written
                axis = _fbx_written_axis(node, tuple(x + 0.0 for x in axis))
            if views[index] == "camera":
                turn = _FBX_CAMERA_AXIS @ _eulers_to_matrices(axis, 0)[:3, :3]
                axis = 0.0 if np.abs(turn - np.eye(3)).max() <= _FBX_FOLD_BAND else _matrices_to_eulers(turn, 0)
            tree.axis[position] = axis

        inherit = node.GetTransformationInheritType()
        if inherit == inherit_rrs:
            tree.inherit[position] = 2
        elif inherit == inherit_rrss:
            tree.inherit[position] = 1
        if kinds[index] == "joint":
            tree.compensate[position] = inherit == inherit_rrs
        elif parents[index] >= 0:
            turns                = tree.axis_turn is not None and parents[index] == 0
            tree.folds[position] = turns or bool(np.any(tree.pre[position] != 0.0))
        # a mesh under a camera root of a file ConvertScene turns, whose
        # post rotation turns past fbx's view axis (_fbx_camera_skins); one
        # under any other root, the span rule alone
        under  = False
        rooted = bakes and kinds[index] == "mesh" and parents[index] > 0
        if rooted:
            root = index
            while parents[root] > 0:
                root = parents[root]
            under = views[root] == "camera" and tree.axis_turn is not None and bool(np.any(tree.axis[place[root]] != 0.0))
        if bakes and kinds[index] == "mesh" and (tree.inherit[position] != 0 or rooted):
            # a skin holding no cluster is none to Maya's import
            attribute = typed(node.GetNodeAttribute(), FBX.FbxMesh, FBX)
            skins     = range(attribute.GetDeformerCount(skin_kind))
            skinned = any(
                typed(attribute.GetDeformer(k, skin_kind), FBX.FbxSkin, FBX).GetClusterCount() > 0 for k in skins
            )
            tree.skinned[position]      = skinned and tree.inherit[position] != 0
            tree.camera_skins[position] = skinned and under
            tree.camera_spans[position] = skinned and rooted and not under

        if not keeps[index]:
            continue

        # a node the walk drops has no uuid to hand down, so its children take
        # the nearest ancestor it kept rather than falling to the world
        up = parents[index]
        while up >= 0 and not keeps[up]:
            up = parents[up]
        above.append(tree.kept[place[up]] if up >= 0 else -1)

        # basics
        unique_id    = generate_uuid()
        data         = {}
        data["name"] = node.GetName()
        data["uuid"] = unique_id
        if up >= 0:
            data["parent_uuid"] = uuids[place[up]]

        data["rotate_order"] = int(tree.orders[position])
        data["scale"]        = tree.scale[position].copy()
        data["rotate"]       = tree.rotate[position].copy()
        data["translate"]    = tree.translate[position].copy()

        # if joint, get joint_orient
        if kinds[index] == "joint":
            data["node_type"] = "joint"
            if node.GetRotationActive():
                data["joint_orient"] = tree.pre[position].copy()
                data["rotate_axis"]  = tree.axis[position].copy()
            data["segment_scale_compensate"] = bool(tree.compensate[position])
        elif kinds[index] == "locator":
            data["node_type"] = "locator"
        else:
            data["node_type"] = "transform"

        data["visibility"] = float(node.Visibility.Get()) > _FBX_VISIBLE
        if kinds[index] == "joint":
            data["radius"], data["draw_style"] = _fbx_joint_look(node)

        attrs = _fbx_user_attributes(node)
        if attrs:
            data["user_defined_attributes"] = attrs

        tree.kept[position]       = len(hierarchy_data)
        uuids[position]           = unique_id
        hierarchy_data[unique_id] = data
        nodes[unique_id]          = node

    # the cameras split off: the tree keeps the kept nodes and those above
    if any(viewing):
        aside        = np.flatnonzero([viewing[index] for index in rows])
        cameras      = [position for position, index in enumerate(rows) if views[index] == "camera"]
        views_tree   = _fbx_subtree(tree, aside)
        tree         = _fbx_subtree(tree, np.flatnonzero([needed[index] for index in rows]))
        tree.cameras = (views_tree, np.searchsorted(aside, cameras).tolist())

    tree.columns = np.flatnonzero(tree.kept >= 0)
    tree.above   = np.array(above, dtype=np.intp)

    # a mesh a bind pose lists goes where Maya's import puts it
    # (_fbx_mesh_binds); a file whose bind poses list no mesh takes no
    # camera rule, one whose bind poses list a mesh keeps it for the others
    if bakes:
        tree.binds, held, listed = _fbx_mesh_binds(scene, tree, units)
        if held and not listed:
            tree.camera_skins = np.zeros(len(tree.parent), dtype=bool)
            tree.camera_spans = np.zeros(len(tree.parent), dtype=bool)
        elif tree.binds:
            placed                    = [i for i, entry in tree.binds.items() if entry[0] is not None]
            tree.camera_skins         = tree.camera_skins.copy()
            tree.camera_spans         = tree.camera_spans.copy()
            tree.camera_skins[placed] = False
            tree.camera_spans[placed] = False

    # what the file holds that the dicts can't: folded in, on the static values
    baked = _fbx_static_bakes(tree) if bakes else None
    translate, rotate, scale, joint_orient, changed, shear, axes = _fbx_fold(
        tree, tree.translate[None], tree.rotate[None], tree.scale[None], baked
    )
    for column, data in enumerate(hierarchy_data.values()):
        if data["node_type"] != "joint":
            data["rotate_axis"]  = axes[column]
            data["joint_orient"] = joint_orient[0, column]
        if not changed[column]:
            continue
        # what the fold works out holds no -0.0: a file holds the value
        data["translate"] = translate[0, column] + 0.0
        data["rotate"]    = rotate[0, column] + 0.0
        data["scale"]     = scale[0, column] + 0.0
        if shear[0, column].any():
            data["shear"] = shear[0, column] + 0.0
        if data["node_type"] == "joint":
            data["joint_orient"] = joint_orient[0, column] + 0.0

    return hierarchy_data, nodes, tree


# a 3x3 block this close to a rotation, or to a rotation times one scale, as
# a fraction of its size, is one: the products of rotations a fold forms are
# a few ulps off one
_FBX_FOLD_BAND = 1e-12

# how far off one scale and no shear a parent's world can sit and Maya still
# leave an eInheritRrSs node under it unbaked (_fbx_even), each entry of GS:
# 2,100 random parents, a fresh import each: unbaked at most 9.999e-5, baked
# from 1.0006e-4. An exact 1 + 1e-4 stays unbaked, 1 + 1.00005e-4 bakes
FBX_EVEN_BAND = 1.00001e-4

# how far a scale curve on or above a parent can leave its first key's value
# and Maya still leave that eInheritRrSs node unbaked: base 1, 83 float32
# units (9.89e-6) stay, 84 (1.0014e-5) bake
FBX_FLAT_CURVE = 1e-5

# the value and derivative tolerance of the sdk's
# FbxAnimCurveFilterConstantKeyReducer at its defaults, which Maya's fold of
# a pre rotation runs on each curve (_fbx_left_keys). No relation to
# FBX_FLAT_CURVE, which is Maya's own scale test
_FBX_KEY_TOLERANCE = 0.009


def _fbx_fold_split(block: np.ndarray) -> tuple:
    """(F, 3, 3) blocks as ``(U, s, uneven)``: where a block is a rotation U
    times one positive scale s, those, s exactly 1 for a rotation; anywhere
    else (``uneven`` (F,)) the rotation nearest the block and s 1, and NaN
    for a block holding a value that is not finite, which has no nearest
    rotation (a file can carry one)"""
    finite = np.isfinite(block).all(axis=(-2, -1))
    with np.errstate(invalid="ignore"):
        gram  = block @ np.swapaxes(block, -1, -2)
        size  = np.trace(gram, axis1=-2, axis2=-1) / 3.0
        eye   = np.eye(3)
        turns = _det3(block) > 0.0
        even  = turns & (np.abs(gram - size[:, None, None] * eye).max(axis=(-2, -1)) <= _FBX_FOLD_BAND * size)
        exact = turns & (np.abs(gram - eye).max(axis=(-2, -1)) <= _FBX_FOLD_BAND)

    s     = np.where(exact, 1.0, np.sqrt(np.where(even, size, 1.0)))
    U     = block / s[:, None, None]
    solve = ~even & finite
    if solve.any():
        # the rotation nearest an uneven block, a mirror in it left to the scale
        w, _, vt = np.linalg.svd(block[solve])
        w[..., 2] *= np.sign(_det3(w @ vt))[:, None]
        U[solve] = w @ vt
    U[~finite] = np.nan
    return U, s, ~even


def _fbx_fold(tree: _FbxTree, translate, rotate, scale, baked: Optional[dict] = None) -> tuple:
    """the kept nodes' channels, (F, k, 3) each, from those of every node of
    ``tree`` as the file holds them, (F, n, 3) each, every frame at once:
    ``(translate, rotate, scale, joint_orient, changed, shear)``, ``changed``
    (k,) saying which kept nodes the fold moved off the file's values, and
    ``baked``, {i: (F, 4, 4)}, the local matrices Maya's import bakes
    (:func:`_fbx_static_bakes`, :func:`_fbx_clip_bakes`), which no joint is

    Row vectors. The sdk composes a node's local matrix as Sp^-1 S Sp Soff
    Rp^-1 RA R JO Rp Roff T: Sp and Rp the scale and rotate pivots, Soff and
    Roff the offsets, RA the inverse of the post rotation and JO the pre
    rotation, both only with rotation active, and a joint that compensates
    its parent's scale divides it out of its 3x3 block. The pivots and
    offsets come to a translation, translate + Roff + Rp + (Soff + Sp - Rp -
    Sp S) Q with Q = RA R JO, which a kept node takes in its translate, on
    every frame. A kept node's local matrix under its nearest kept ancestor
    is its own times those of the nodes dropped between, D: its translate
    becomes t D + d, d D's translation, and E, the 3x3 block D leaves (the
    compensated scale the fbx parent and the kept parent divide out traded),
    goes on the rotation:

    - a joint keeps its scale, rotate axis and rotate, and takes E in its
      joint orient, JO E, the way the turn to Maya's axes goes on a joint
      root, so its rotate curves stay as authored;
    - any other node, which the walk gives no rotate axis or joint orient,
      takes RA R JO E in its rotate, solved again in its rotate order;
    - E a rotation U times one scale s puts s on the node's scale. Any other
      block goes through the split the matrix setters make
      (:func:`_scales_shears_and_rotations`). A node that is no joint holds
      its whole block, its scale times RA R JO E, as scale, shear and rotate,
      and hands nothing on, but on a frame a row of its scale sits at most
      1e-12 of the largest: the split fills that row from the current
      rotation, so the node hands on what it should hold times the inverse
      of what it holds, as a joint does. A joint takes what ``xform -m``
      gives one, which leaves a joint's shear alone: E's nearest rotation in
      place of U in its joint orient, its scale and rotate out of the rest,
      its own scaled rotation times E with that joint orient taken out, the
      shear thrown away. What it drops, the block it should hold times the
      inverse of the one it holds (:func:`_fbx_fold_shear`), goes on the
      kept nodes under it, so they stay where Maya puts them, under a scale
      under 1e-12 too: a node that is no joint takes it in its block as a
      dropped node's matrix and stops it, a joint that compensates its
      parent's scale too, split again; any other joint keeps the channels it
      holds without it, takes it in its translate alone, and hands on what it
      should hold times the inverse of what it holds (:func:`_fbx_hand_on`).
      On a frame the node is scaled exactly 0 along an axis the shear has no
      inverse and stays out of them.

    A node of ``baked`` holds the block Maya baked, S Sh R T, split the same
    way, its rotate the file's where a row is flat and through euler_filter
    along the frames, its rotate order and its pivots' own; what the nodes
    dropped above it move goes on that block, and a dropped one is folded
    into those under it as any dropped node's matrix. A node of
    ``tree.folds`` with a negative axis holds Maya's scale, S Sig, and turns
    by Sig R (:func:`_fbx_flips`), so ``sized`` stands for the file's scale
    wherever the fold reads one, and one of ``tree.mixed`` takes Maya's solve
    of the axes the sdk's conversion emptied (:func:`_fbx_mixed_angles`). One
    of ``tree.loose`` turns by its keys alone, its pre and post rotation, and
    a root's axis turn, lost. One of ``tree.null_joint`` keeps no pivot or
    offset, as the joint Maya makes of it; where it does not bake it turns
    by its pre rotation twice, Maya's fold and Maya's joint orient, and with
    its rotation inactive once, its joint orient (``tree.null_pre``), and of
    ``tree.loose`` by RA R JO, the pre and post rotation the conversion
    leaves kept as Maya's joint orient and rotate axis; one that bakes,
    stored eInheritRrs, divides its parent's scale attribute out of its bake
    on every frame. A joint with a pre or a post rotation, or a joint root of
    a file ConvertScene turns, whose axis turn is a pre rotation there, turns
    its pivots by its rotate alone and its scale offset by RA R JO, as Maya's
    translate does: t + Roff + Rp + (Sp - Sp S - Rp) R + Soff Q. A parent's
    scale a compensating joint divides out is Maya's attribute: S, S Sig on a
    node with a pre rotation, the split's on a baked node.

    A scale under 1e-12 in size is read as 1e-12, as Maya's evaluation holds
    it (:func:`_fbx_maya_scale`), wherever the fold multiplies or divides by
    one Maya holds: a dropped node's own, and the scale of a dropped parent
    that a compensating joint divides out, with the kept parent's it is then
    traded for. So a joint that compensates a dropped node scaled to 0 keeps
    its axes and sits on that node's position, and a node that does not
    collapses onto it, its axes 1e-12 long, as Maya places them; the sdk's
    own evaluation gives NaN there. A kept node's own scale keeps the file's
    value, 0 included, and a joint compensating it, dropped or kept, divides
    out that value, which world_matrix multiplies by, 0 dividing nothing; a
    kept one is traded for the kept node's scale out of the fold as it is,
    so what the fold put on that scale, a dropped node's above it, stays in
    the joint, as in Maya, where the kept node's held scale cancels. So the
    joints and nodes under a kept node scaled under 1e-12 sit where Maya
    puts them, down to about 1e-154, under which the fold's products
    overflow; along an axis it is scaled exactly 0, those under a dropped
    joint collapse onto it (Maya holds 1e-12 there, which the kept node does
    not) and a kept joint's world_matrix is NaN. A rotation solved again
    goes through euler_filter along the frames, frame 0 as solved. A kept
    node nothing moves keeps the file's values to the bit, and so does every
    node of a file whose dropped nodes, pivots and offsets hold the
    identity, nothing of ``baked``, ``tree.mixed``, ``tree.loose`` or a
    negative axis on a node of ``tree.folds`` among them, no node of
    ``tree.null_joint`` with a pre rotation or pivots, no node of a clip
    held below the whole frame its first key truncates to
    (:func:`_fbx_clip_bakes`), and no joint with both a pre or post
    rotation and pivots, nor a joint root with pivots in a file
    ConvertScene turns. The kept nodes go parents first, so a compensating
    joint divides out its kept parent's scale as the fold leaves it.
    """
    frames  = len(translate)
    kept    = tree.kept
    parent  = tree.parent
    columns = tree.columns
    count   = len(columns)
    eye     = np.eye(3)

    # a kept node that is no joint keeps its post rotation as its rotate
    # axis, as Maya's import does, and takes the rest of its turn, its pre
    # rotation among it, in its rotate: no joint orient, but the zeros of
    # one the file notes (cgmath:negativeZeros). One baked or flipped takes
    # all of it there
    other          = np.zeros(len(kept), dtype=bool)
    other[columns] = ~tree.joint[columns]
    zero           = ~np.any(tree.pre != 0.0, axis=1)

    out_translate  = translate[:, columns].copy()
    out_rotate     = rotate[:, columns].copy()
    out_scale      = scale[:, columns].copy()
    out_orient     = np.repeat(np.where((tree.joint | zero)[columns, None], tree.pre[columns], 0.0)[None], frames, axis=0)
    out_axis       = tree.axis[columns].copy()
    out_shear      = np.zeros((frames, count, 3))
    changed        = np.zeros(count, dtype=bool)
    baked          = {} if baked is None else baked

    pivoted = np.any(tree.pivots != 0.0, axis=(1, 2)) & ~tree.null_joint
    turned  = np.any(tree.pre != 0.0, axis=1) | np.any(tree.axis != 0.0, axis=1) | np.any(tree.null_pre != 0.0, axis=1)
    folding = np.any(tree.pre != 0.0, axis=1) | np.any(tree.null_pre != 0.0, axis=1)
    rest    = np.where(other, folding, turned)

    # Maya's scale attribute: a mirrored node with a pre rotation re-splits
    # all negative, S Sig, and turns by Sig R; a baked node's is its split's
    flip  = _fbx_flips(tree, scale)
    sized = scale if flip is None else scale * flip
    attr  = sized
    if baked:
        attr = sized.copy()
        for i, matrix in baked.items():
            attr[:, i] = _scales_shears_and_rotations(
                matrix[:, :3, :3], np.broadcast_to(eye, (frames, 3, 3)), np.zeros((frames, 3))
            )[0]
            if i in tree.bind_scales:
                attr[:, i] = tree.bind_scales[i]

        # a node with no attribute under a skeleton node, stored eInheritRrs,
        # is a joint that compensates in Maya: it divides out its parent's
        # scale attribute on each frame, past its bake
        baked = dict(baked)
        for i in [i for i in baked if tree.null_joint[i] and tree.inherit[i] == 2 and parent[i] > 0]:
            matrix            = baked[i].copy()
            matrix[:, :3, :3] = matrix[:, :3, :3] / _fbx_maya_scale(attr[:, parent[i]])[:, None, :]
            baked[i]          = matrix

    # the scale a node's own block divides out: its parent's, when it
    # compensates, held as Maya holds a scale, so a joint compensating a
    # node scaled to 0 divides out 1e-12 and keeps its axes, as in Maya. One
    # under a kept node, kept or dropped, divides out that node's own scale,
    # which the kept node keeps and world_matrix multiplies by, 0 dividing
    # nothing: the 1e-12 would cancel Maya's held scale, which no kept node
    # holds
    divided           = np.ones((frames, len(kept), 3))
    rows              = np.flatnonzero(tree.compensate & (parent >= 0))
    divided[:, rows]  = _fbx_maya_scale(attr[:, parent[rows]])
    under             = rows[kept[parent[rows]] >= 0]
    own               = attr[:, parent[under]]
    divided[:, under] = np.where(own == 0.0, 1.0, own)
    maya_scale        = _fbx_maya_scale(sized)

    # a dropped node that holds the identity on every frame moves nothing
    still = (
        (kept < 0)
        & ~pivoted
        & ~turned
        & np.all(translate == 0.0, axis=(0, 2))
        & np.all(rotate == 0.0, axis=(0, 2))
        & np.all(scale == 1.0, axis=(0, 2))
        & np.all(divided == 1.0, axis=(0, 2))
    )
    for i in baked:
        still[i] = False

    def orientations(i: int) -> np.ndarray:
        """(F, 3, 3) RA R JO of node i"""
        R = _eulers_to_matrices(rotate[:, i], tree.orders[i])[:, :3, :3]
        if tree.null_pre[i].any():
            # rotation inactive: Maya's joint keeps the pre rotation as its
            # joint orient all the same
            return R @ _eulers_to_matrices(tree.null_pre[i], 0)[:3, :3]
        if i in tree.loose:
            # the conversion leaves it its keys and no pre or post rotation;
            # on a root the read turns, the turn it held as one is lost too,
            # and the joint Maya makes of a node with no attribute keeps them
            # as its rotate axis and joint orient
            if tree.null_joint[i]:
                RA, JO = _eulers_to_matrices(np.array([tree.axis[i], tree.pre[i]]), 0)[:, :3, :3]
                return RA @ R @ JO
            return R if tree.axis_turn is None or parent[i] != 0 else R @ tree.axis_turn.T
        if flip is not None:
            R = flip[:, i, :, None] * R
        if tree.mixed and i in tree.mixed:
            pre    = _fbx_pre_turn(tree, i)
            angles = _fbx_mixed_angles(R @ pre, tree.orders[i], *tree.mixed[i])
            R      = _eulers_to_matrices(angles, tree.orders[i])[:, :3, :3] @ pre.T
        if not turned[i]:
            return R
        RA, JO = _eulers_to_matrices(np.array([tree.axis[i], tree.pre[i]]), 0)[:, :3, :3]
        if tree.null_joint[i]:
            # Maya's import folds the pre rotation into the rotate, then
            # keeps it as the joint orient of the joint it makes too
            return RA @ R @ JO @ JO
        return RA @ R @ JO

    def offset(i: int, Q: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """(F, 3) node i's translate with its pivots and offsets in it, for
        its scale ``sizes``"""
        if not pivoted[i]:
            return translate[:, i]
        rp, sp, ro, so = tree.pivots[i]
        rooted = tree.axis_turn is not None and parent[i] == 0
        if tree.joint[i] and (turned[i] or rooted):
            # Maya turns a joint's pivots by its rotate alone, the scale
            # offset by RA R JO; a root's axis turn is a pre rotation there,
            # which the turn into Maya's axes puts back on the rotate's term
            R     = _eulers_to_matrices(rotate[:, i], tree.orders[i])[:, :3, :3]
            alone = np.einsum("fi,fij->fj", (sp - rp) - sp * sizes[:, i], R)
            return (
                translate[:, i]
                + (ro + rp)
                + (alone @ tree.axis_turn.T if rooted else alone)
                + np.einsum("i,fij->fj", so, Q)
            )
        moved = (so + sp - rp) - sp * sizes[:, i]
        return translate[:, i] + ((ro + rp) + np.einsum("fi,fij->fj", moved, Q))

    def local(i: int) -> np.ndarray:
        """(F, 4, 4) dropped node i's local matrix, its parent's scale
        divided out, its scales as Maya holds them"""
        if i in baked:
            return baked[i]
        Q                 = orientations(i)
        matrix            = np.zeros((frames, 4, 4))
        matrix[:, :3, :3] = maya_scale[:, i, :, None] * Q / divided[:, i, None, :]
        matrix[:, 3, :3]  = offset(i, Q, maya_scale)
        matrix[:, 3, 3]   = 1.0
        return matrix

    # each dropped node's matrix times those of the dropped nodes above it,
    # up to the nearest kept one: None for the identity
    chain = {}
    for i in np.flatnonzero(kept < 0).tolist():
        up    = parent[i]
        upper = chain.get(up) if up >= 0 and kept[up] < 0 else None
        if still[i]:
            chain[i] = upper
        else:
            chain[i] = local(i) if upper is None else local(i) @ upper

    # the shear a kept node's split drops, per column, (F, 4, 4), on the
    # frames it drops any: the kept nodes under it take it as they take a
    # dropped node's matrix, so they stay where Maya puts them
    sheared = {}

    for column, i in enumerate(columns.tolist()):
        up       = parent[i]
        ancestor = tree.above[column]
        D        = chain.get(up) if up >= 0 and kept[up] < 0 else None

        # the shear the kept parent's split dropped: a node that is no joint
        # takes it in its block and stops it, with shear, a compensating
        # joint too, split again; any other joint keeps the channels it
        # holds without it, takes it in its translate alone and hands it on,
        # so its rotate and scale stay the file's
        lost = sheared.get(ancestor)
        if lost is not None and (tree.compensate[i] or not tree.joint[i]):
            D, lost = (lost if D is None else D @ lost), None
        moved = D if lost is None else (lost if D is None else D @ lost)
        block = None if D is None else D[:, :3, :3]

        # a compensating joint divides its fbx parent's scale out, which the
        # dicts trade for its kept parent's, as the fold leaves it. Where the
        # fbx parent is that kept parent, as it is, 0 as 1: the joint divides
        # out the parent's own scale, as world_matrix multiplies by it, and
        # what the fold put on that scale, a dropped node's above it, stays
        # in the joint, as in Maya, where the parent's held scale cancels;
        # under a dropped fbx parent, as Maya holds it
        if tree.compensate[i]:
            if ancestor < 0:
                held = np.ones((frames, 3))
            elif kept[up] >= 0:
                held = np.where(out_scale[:, ancestor] == 0.0, 1.0, out_scale[:, ancestor])
            else:
                held = _fbx_maya_scale(out_scale[:, ancestor])
            if block is not None or not np.array_equal(divided[:, i], held):
                block = (eye if block is None else block) / divided[:, i, :, None] * held[:, None, :]

        level   = block is None or bool(np.all(block == eye))
        flipped = (flip is not None and bool(np.any(flip[:, i] != 1.0))) or bool(tree.mixed and i in tree.mixed)
        flipped = flipped or i in tree.loose
        if not (
            pivoted[i]
            or moved is not None
            or not level
            or (rest[i] and not tree.joint[i])
            or flipped
            or i in baked
        ):
            continue

        if i in baked:
            # the block Maya baked, S Sh R T, with what the nodes dropped
            # above it move, shear and all: lost is in D on a node that
            # is no joint, so moved and block go together
            matrix = baked[i]
            t      = matrix[:, 3, :3]
            whole  = matrix[:, :3, :3]
            if moved is not None:
                t     = np.einsum("fi,fij->fj", t, moved[:, :3, :3]) + moved[:, 3, :3]
                whole = whole @ block
            order   = tree.orders[i]
            current = _eulers_to_matrices(rotate[:, i], order)[:, :3, :3]
            # a mesh a bind pose places, unbaked, keeps its rotate axis and
            # solves its rotate under it, as Maya's import does
            axial = not tree.joint[i] and i in tree.bind_axes and bool(np.any(tree.axis[i] != 0.0))
            if axial:
                RA      = _eulers_to_matrices(tree.axis[i], 0)[:3, :3]
                current = RA @ current
            size_i, turn, sh = _scales_shears_and_rotations(whole, current, np.zeros((frames, 3)))
            if axial:
                turn = RA.T @ turn
            out_translate[:, column] = t
            out_scale[:, column]     = size_i
            out_shear[:, column]     = sh
            out_rotate[:, column]    = _filtered(_matrices_to_eulers(turn, order)[:, None], [order])[:, 0]
            out_orient[:, column]    = np.where(tree.joint[i], out_orient[:, column], 0.0)
            out_axis[column]         = out_axis[column] if tree.joint[i] or axial else 0.0
            changed[column]          = True
            continue

        Q = orientations(i)
        t = offset(i, Q, sized)
        if moved is not None:
            t = np.einsum("fi,fij->fj", t, moved[:, :3, :3]) + moved[:, 3, :3]
        out_translate[:, column] = t
        changed[column]          = True

        if level and (tree.joint[i] or not rest[i]) and not flipped:
            if lost is not None:
                _fbx_hand_on(sheared, column, sized[:, i, :, None] * Q @ moved[:, :3, :3], sized[:, i], Q)
            continue

        U, s, uneven = _fbx_fold_split(np.broadcast_to(eye, (frames, 3, 3)) if block is None else block)
        order = tree.orders[i]
        if uneven.any():
            whole = (sized[uneven, i, :, None] * Q[uneven]) @ block[uneven]
        if tree.joint[i]:
            # the joint orient takes the turn, the scale its size
            JO                    = _eulers_to_matrices(tree.pre[i], 0)[:3, :3] @ U
            out_orient[:, column] = _filtered(_matrices_to_eulers(JO, 0)[:, None], [0])[:, 0]
            out_scale[:, column]  = scale[:, i] * s[:, None]
            if uneven.any():
                RA      = _eulers_to_matrices(tree.axis[i], 0)[:3, :3]
                current = RA @ _eulers_to_matrices(rotate[uneven, i], order)[:, :3, :3]
                whole   = whole @ np.swapaxes(JO[uneven], -1, -2)
                size_i, turn, _ = _scales_shears_and_rotations(whole, current, np.zeros((len(whole), 3)))
                out_scale[uneven, column]  = size_i
                out_rotate[uneven, column] = _matrices_to_eulers(RA.T @ turn, order)
                out_rotate[:, column]      = _filtered(out_rotate[:, column][:, None], [order])[:, 0]
        else:
            # the rotate takes the pre rotation and the turn, the post
            # rotation too on a node baked or flipped: RA^-1 Q U JO^-1, RA
            # and JO what the node holds
            held = None
            if flipped:
                out_orient[:, column] = 0.0
                out_axis[column]      = 0.0
            elif np.any(tree.axis[i]):
                held = _eulers_to_matrices(np.array([tree.axis[i], out_orient[0, column]]), 0)[:, :3, :3]

            def unheld(block):
                return block if held is None else held[0].T @ block @ held[1].T

            solved = _matrices_to_eulers(unheld(Q @ U), order)
            size_i = sized[:, i] * s[:, None]
            if uneven.any():
                size_i[uneven], turn, sh = _scales_shears_and_rotations(whole, Q[uneven], np.zeros((len(whole), 3)))
                solved[uneven]            = _matrices_to_eulers(unheld(turn), order)
                out_shear[uneven, column] = sh
            out_scale[:, column]  = size_i
            out_rotate[:, column] = _filtered(solved[:, None], [order])[:, 0]
            if uneven.any():
                # a flat row's direction is the split's own: what it leaves
                # goes on the kept nodes under it, a joint's hand-on
                sizes = np.abs(size_i[uneven])
                flat  = (sizes <= 1e-12 * sizes.max(axis=-1, keepdims=True)).any(axis=-1)
                if flat.any():
                    short = np.zeros(frames, dtype=bool)
                    short[np.flatnonzero(uneven)[flat]] = True
                    shear = _scale_shears(np.ones_like(sh[flat]), sh[flat])[..., :3, :3]
                    lost  = _fbx_fold_shear(whole[flat], size_i[uneven][flat], turn[flat], frames, short, shear)
                    if lost is not None:
                        sheared[column] = lost
            continue

        if lost is not None:
            # the rotation the joint holds, rotate axis and joint orient in
            RA    = _eulers_to_matrices(tree.axis[i], 0)[:3, :3]
            holds = _eulers_to_matrices(out_rotate[:, column], order)[:, :3, :3]
            holds = RA @ holds @ _eulers_to_matrices(out_orient[:, column], 0)[:, :3, :3]
            _fbx_hand_on(sheared, column, sized[:, i, :, None] * Q @ moved[:, :3, :3], out_scale[:, column], holds)
        elif uneven.any():
            # the rotation the joint holds, its joint orient left out
            holds = RA @ _eulers_to_matrices(out_rotate[uneven, column], order)[:, :3, :3]
            lost  = _fbx_fold_shear(whole, out_scale[uneven, column], holds, frames, uneven)
            if lost is not None:
                sheared[column] = lost

    return out_translate, out_rotate, out_scale, out_orient, changed, out_shear, out_axis


def _fbx_hand_on(sheared: dict, column: int, whole, sized, holds) -> None:
    """puts in ``sheared[column]`` what a kept joint under a sheared one hands
    on to the nodes under it, on every frame, where any frame hands on any:
    ``whole`` (F, 3, 3), the block it should hold under its kept parent,
    times the inverse of the one its channels hold, ``sized`` (F, 3) times
    the rotation ``holds`` (F, 3, 3) (:func:`_fbx_fold_shear`)"""
    frames = len(whole)
    lost   = _fbx_fold_shear(whole, sized, holds, frames, np.ones(frames, dtype=bool))
    if lost is not None:
        sheared[column] = lost


# the least size Maya's evaluation gives a scale: one under it, 0 among them,
# is held as this, positive, so a matrix always has an inverse and a joint
# compensating a node scaled to 0 keeps its axes (0, -0, 1e-13, -1e-13 and
# 5e-13 are held as 1e-12; 1e-12, -1e-12 and 2e-12 as they are)
_FBX_LEAST_SCALE = 1e-12


def _fbx_maya_scale(scale: np.ndarray) -> np.ndarray:
    """``scale`` as Maya's evaluation holds it: a value under
    :data:`_FBX_LEAST_SCALE` in size as that, positive"""
    return np.where(np.abs(scale) < _FBX_LEAST_SCALE, _FBX_LEAST_SCALE, scale)


def _fbx_fold_shear(whole, sized, turn, frames: int, uneven, shear=None) -> Optional[np.ndarray]:
    """(F, 4, 4) the shear a split dropped, ``whole @ inv(sized shear turn)``
    on the ``uneven`` frames, the identity on the others; None where every
    frame drops none, within :data:`_FBX_FOLD_BAND`

    ``whole`` (u, 3, 3) is the block the node should hold, its joint orient
    taken out, and ``sized``, ``turn`` and ``shear`` (u, 3, 3), None for none,
    the scale, the rotation and the shear its channels hold, a joint's none
    and a node's that is no joint on the frames a flat row leaves it short
    of its block; a frame where a scale is 0, or a value is not finite,
    has no inverse, what it would drop not finite, and keeps the
    identity. A scale however small has one, and keeps its shear: a
    joint under the node that compensates it divides that scale out
    again.
    """
    eye = np.eye(3)
    with np.errstate(divide="ignore", invalid="ignore"):
        lost = whole @ np.swapaxes(turn, -1, -2)
        if shear is not None:
            lost = lost @ np.linalg.inv(shear)
        lost = lost / sized[:, None, :]
    ok = np.isfinite(lost).all(axis=(-2, -1))
    ok &= np.abs(lost - eye).max(axis=(-2, -1)) > _FBX_FOLD_BAND
    if not ok.any():
        return None

    out               = np.repeat(np.eye(4)[None], frames, axis=0)
    rows              = np.flatnonzero(uneven)[ok]
    out[rows, :3, :3] = lost[ok]
    return out


def _fbx_converted_turn(scene) -> Optional[np.ndarray]:
    """the (3, 3) turn the sdk's ConvertScene gives the roots of a right
    handed file whose up axis is x or z, whatever axis_system the read asks
    for, and None on every other file. Maya's importer works out a bake in
    that converted scene, where the turn is a root's pre rotation
    (:func:`_fbx_folded_angles`)"""
    up_axis, _, _, _, right = _fbx_scene_axes(scene)
    if up_axis == 1 or not right:
        return None
    return _fbx_axis_turn(scene, "maya_y_up", "")


def _fbx_flips(tree: _FbxTree, scale: np.ndarray) -> Optional[np.ndarray]:
    """(F, n, 3) Sig, which takes a file's scale ``scale`` (F, n, 3) to the
    one Maya holds on a node that folds a pre rotation (``tree.folds``):
    sign(det S) sign(S), a zero counted positive, so a negative determinant
    reads all three axes negative and a positive one all three positive, and
    1 on every other node, ``tree.loose`` among them. None where no such
    node holds a negative axis, so a file with none reads to the bit as it
    did"""
    rows = np.flatnonzero(tree.folds)
    if tree.loose:
        rows = np.array([i for i in rows.tolist() if i not in tree.loose], dtype=np.intp)
    if not len(rows):
        return None
    values = scale[:, rows]
    if not (values < 0.0).any():
        return None
    sign          = np.where(values < 0.0, -1.0, 1.0)
    flip          = np.ones(scale.shape)
    flip[:, rows] = sign * sign.prod(axis=-1, keepdims=True)
    return flip


def _fbx_pre_turn(tree: _FbxTree, i: int) -> np.ndarray:
    """(3, 3) the pre rotation node i folds: its own, then the axis turn on
    a root of a file ConvertScene turns (:func:`_fbx_converted_turn`)"""
    pre = _eulers_to_matrices(tree.pre[i], 0)[:3, :3]
    if tree.axis_turn is not None and tree.parent[i] == 0:
        pre = pre @ tree.axis_turn
    return pre


def _fbx_get_r(block: np.ndarray, settled: bool = False) -> np.ndarray:
    """(..., 3, 3) the rotation the sdk's ``GetR`` reads off a block: its rows
    at length 1, all three negated where it mirrors, solved in xyz and built
    again, so a sheared block's rotation is the sdk's and no rotation of the
    block's own, near gimbal too; ``settled``, a block whose sign the caller
    took, negated where its determinant is below 0, none negated again: a
    singular one's rows may give another sign"""
    with np.errstate(divide="ignore", invalid="ignore"):
        rows = block / np.linalg.norm(block, axis=-1, keepdims=True)
        if not settled:
            rows = np.where((_det3(rows) < 0.0)[..., None, None], -rows, rows)
    return _eulers_to_matrices(_matrices_to_eulers(rows, 0), 0)[..., :3, :3]


def _fbx_gimbal_halves(angles: np.ndarray, order: int) -> np.ndarray:
    """(F, 3) euler ``angles`` in ``order`` with a frame at that order's
    gimbal, its middle axis within 5e-6 of 90, as the sdk solves it with no
    frame before it: the free angle shared between the outer axes, half of
    it on the first and -sign(middle) half on the last in xyz, yzx and zxy,
    +sign(middle) half in xzy, yxz and zyx. On a curve the sdk shares what
    that angle moved from the frame before (:func:`_fbx_folded_angles`)"""
    from cgmath.transforms._numba._euler import MAYA_EA

    first, middle, last = MAYA_EA[order]
    at = np.abs(np.abs(angles[:, middle]) - 90.0) < 5e-6
    if not at.any():
        return angles
    angles            = angles.copy()
    half              = 0.5 * (angles[at, first] + angles[at, last])
    angles[at, first] = half
    angles[at, last]  = np.sign(angles[at, middle]) * (-1.0 if order < 3 else 1.0) * half
    return angles


def _fbx_other_solve(angles: np.ndarray, order: int) -> np.ndarray:
    """(..., 3) the other euler solution of ``angles`` in ``order``, the outer
    axes a half turn on and the middle one 180 less it, none wrapped"""
    from cgmath.transforms._numba._euler import MAYA_EA

    first, middle, last = MAYA_EA[order]
    other = np.array(angles, dtype=float)
    other[..., first] += 180.0
    other[..., last]  += 180.0
    other[..., middle] = 180.0 - other[..., middle]
    return other


def _fbx_maya_solve(block: np.ndarray, order: int) -> np.ndarray:
    """(3,) Maya's own euler solve of a rotation ``block`` (3, 3) in
    ``order``, MEulerRotation's: of the principal solve, +180 read as -180,
    and the other solution (:func:`_fbx_other_solve`), the smaller sum of
    absolute angles. Maya's on 20,000 of 20,000 random rotations in each
    order, where the principal solve alone is on 19,071 to 19,141, and on
    720 of 720 with an outer axis at a half turn, where it is on 490; but
    at an exact tie of the two sums, where Maya's pick and this one each
    follow their own rounding (ClipData.load_fbx's list), and on an angle
    1e-9 to 5.7e-9 degrees under +180, which Maya reads as -180, within
    1e-10 radians of it, and this solve, within 1e-9 degrees, does not"""
    solved = _matrices_to_eulers(block, order)
    solved = np.where(solved >= 180.0 - 1e-9, solved - 360.0, solved)
    other  = _fbx_other_solve(solved, order)
    return other if np.abs(other).sum() < np.abs(solved).sum() else solved


def _fbx_mixed_angles(block: np.ndarray, order: int, axes, values, level) -> np.ndarray:
    """(F, 3) the euler angles Maya's import holds on a node whose rotate
    axes ``axes`` the sdk's conversion emptied (``tree.mixed``): on each frame
    the solution of ``block`` (F, 3, 3) whose ``axes`` sit on ``level``,
    those axes then set to ``values``. Each frame finds its solution on its
    own, so a read of some frames gives what the full read gives them"""

    def away(solve: np.ndarray) -> np.ndarray:
        return np.abs((solve - level + 180.0) % 360.0 - 180.0)[:, axes].max(axis=-1)

    one           = _fbx_gimbal_halves(_matrices_to_eulers(block, order), order)
    two           = _fbx_other_solve(one, order)
    held          = np.where((away(one) <= away(two))[:, None], one, two)
    held[:, axes] = values[axes]
    return held


def _fbx_folded_angles(tree: _FbxTree, i: int, rotate: np.ndarray, flip, held: Optional[tuple] = None) -> np.ndarray:
    """(F, 3) a(f) of a node of ``tree.folds``: the euler angles, in its own
    order, of Sig R Rpre, ``rotate`` (F, 3) its file's values and ``flip`` (F,
    3) its Sig or None, in double, where Maya rounds to float32. The scene
    Maya bakes in (:func:`_fbx_scene_worlds`) reads them in xyz, so the branch
    is a different rotation there and not the same one spelled differently: a
    node with a curve in the take (``tree.keyed``) takes the solution nearest
    the frame before, by the sum of squares of the steps, from 0
    (:func:`_filtered`, ``squares``), as the sdk re-keys it, a frame at the
    order's gimbal too, where the outer axes share what their free angle moved
    from the frame before; a node with none the principal solve. ``held``,
    (below, first, above, last), holds the rows ``below`` at the row ``first``
    and those ``above`` at ``last`` once filtered: a rotate a later layer
    keys, which Maya merges over the take's span on the branch the conversion
    gave it (:func:`_fbx_clip_bakes`)"""
    order = tree.orders[i]
    block = _eulers_to_matrices(rotate, order)[:, :3, :3] @ _fbx_pre_turn(tree, i)
    if flip is not None:
        block = flip[:, :, None] * block
    angles = _fbx_gimbal_halves(_matrices_to_eulers(block, order), order)
    if not tree.keyed[i]:
        return angles
    angles = _filtered(np.concatenate([np.zeros((1, 3)), angles])[:, None], [order], True)[1:, 0]
    if held is not None:
        below, first, above, last = held
        angles[below], angles[above] = angles[first], angles[last]
    return angles


def _fbx_scene_local(
    tree:      _FbxTree,
    T,
    R,
    i:         int,
    sizes,
    flip,
    converted: bool,
    static:    bool,
    held:      Optional[tuple] = None,
) -> tuple:
    """(Q, sizes, tf), node i's rotation (F, 3, 3), scale (F, 3) and
    translation (F, 3), the last with its pivots and offsets in it, from its
    file's ``T`` and ``R``, (F, n, 3), and scale ``sizes`` (F, 3)

    ``converted`` False reads the file's own scene. True reads the scene
    Maya bakes in (:func:`_fbx_scene_worlds`): a node of ``tree.folds`` holds
    no pre and no post rotation and reads its rotate in xyz, a(f) and S Sig
    on a frame, its file's r and S at the static pose (``static``); a joint
    root holds the axis turn on the right of Q, and every root's translate
    and rotate pivot turn with it, as they sit in the parent's frame.
    ``held`` goes to a(f) (:func:`_fbx_folded_angles`).
    """
    turn = tree.axis_turn if converted and tree.parent[i] == 0 else None
    if converted and i in tree.loose:
        Q = _eulers_to_matrices(R[:, i], 0)[:, :3, :3]
    elif converted and tree.folds[i]:
        angles = R[:, i]
        if not static:
            one    = None if flip is None else flip[:, i]
            angles = _fbx_folded_angles(tree, i, R[:, i], one, held)
            sizes  = sizes if one is None else sizes * one
        Q = _eulers_to_matrices(angles, 0)[:, :3, :3]
    else:
        RA, JO = _eulers_to_matrices(np.array([tree.axis[i], tree.pre[i]]), 0)[:, :3, :3]
        Q = RA @ _eulers_to_matrices(R[:, i], tree.orders[i])[:, :3, :3] @ (JO if turn is None else JO @ turn)
    rp, sp, ro, so = tree.pivots[i]
    held = T[:, i] + (ro + rp)
    if turn is not None:
        held = held @ turn
    return Q, sizes, held + np.einsum("fi,fij->fj", (so + sp - rp) - sp * sizes, Q)


def _fbx_scene_worlds(tree: _FbxTree, T, R, S, rows, converted: bool, static: bool, spans: Optional[dict] = None) -> dict:
    """{i: (F, 4, 4)} the worlds of ``rows``, parents first, every frame of
    the (F, n, 3) channels at once: numpy's model of the sdk's evaluation

    No sdk call: the scene Maya bakes in is in no file, and a call a frame
    and a node is a loop over frames in clip code. With P3 and Pt the parent's
    world, GR the rotation the sdk reads off P3 (:func:`_fbx_get_r`) and GS =
    P3 GR^T: S Q P3 for eInheritRSrs, S GS Q GR for eInheritRrSs, S Q S_p^-1
    P3 for eInheritRrs, S_p the parent's scale, all held as Maya holds a scale
    (:func:`_fbx_maya_scale`), and tf P3 + Pt for the translation, a node
    under the scene root reading P3 as the identity. ``converted`` says which
    scene (:func:`_fbx_scene_local`): the file's for the even test
    (:func:`_fbx_even`), which sees no turn on a root, the converted one for a
    bake. ``spans``, {i: held}, the holds of a(f)
    (:func:`_fbx_folded_angles`).
    """
    frames = len(T)
    eye    = np.broadcast_to(np.eye(4), (frames, 4, 4))
    flip   = _fbx_flips(tree, S) if converted and not static else None
    worlds = {}
    for i in rows:
        up   = tree.parent[i]
        P    = worlds.get(up, eye)
        P3   = P[:, :3, :3]
        held = None if spans is None else spans.get(i)
        Q, sizes, t = _fbx_scene_local(tree, T, R, i, _fbx_maya_scale(S[:, i]), flip, converted, static, held)

        world = np.zeros((frames, 4, 4))
        if tree.inherit[i] == 1 and up > 0:
            GR               = _fbx_get_r(P3)
            GS               = P3 @ np.swapaxes(GR, -1, -2)
            world[:, :3, :3] = sizes[:, :, None] * GS @ Q @ GR
        elif tree.inherit[i] == 2 and up > 0:
            held             = S[:, up] if flip is None else S[:, up] * flip[:, up]
            world[:, :3, :3] = (sizes[:, :, None] * Q) / _fbx_maya_scale(held)[:, None, :] @ P3
        else:
            world[:, :3, :3] = sizes[:, :, None] * Q @ P3
        world[:, 3, :3] = np.einsum("fi,fij->fj", t, P3) + P[:, 3, :3]
        world[:, 3, 3]  = 1.0
        worlds[i]       = world
    return worlds


def _fbx_chain(tree: _FbxTree, rows) -> list:
    """``rows`` and every node above them, the scene root out, parents first"""
    need = np.zeros(len(tree.parent), dtype=bool)
    for i in np.asarray(rows, dtype=np.intp).tolist():
        while i > 0 and not need[i]:
            need[i] = True
            i       = int(tree.parent[i])
    return np.flatnonzero(need).tolist()


def _fbx_even(block: np.ndarray) -> np.ndarray:
    """(F,) whether Maya reads a parent's world (F, 3, 3) as one scale and no
    shear: with GS = P3 GR^T (:func:`_fbx_get_r`), its diagonal within
    :data:`FBX_EVEN_BAND` of its first entry, relative to it, and every other
    entry within that band as it stands. No band on P3 P3^T fits Maya's
    verdicts: they hang on the Euler solve of GR"""
    GS   = block @ np.swapaxes(_fbx_get_r(block), -1, -2)
    size = np.einsum("...ii->...i", GS)
    with np.errstate(divide="ignore", invalid="ignore"):
        rows = np.abs(size[..., 1:] / size[..., :1] - 1.0).max(axis=-1)
    off = np.abs(GS - size[..., None] * np.eye(3)).max(axis=(-2, -1))
    return (rows <= FBX_EVEN_BAND) & (off <= FBX_EVEN_BAND)


def _fbx_typed_rows(tree: _FbxTree) -> np.ndarray:
    """the positions of the nodes Maya's import may bake: stored eInheritRrSs
    or eInheritRrs, no joint, roots of the file among them"""
    return np.flatnonzero((tree.inherit != 0) & ~tree.joint & (tree.parent >= 0))


def _fbx_inherited_block(tree: _FbxTree, S, i: int, Q, sizes, flip, worlds: dict) -> np.ndarray:
    """(F, 3, 3) node i's rotation ``Q`` (F, 3, 3) and scale ``sizes`` (F, 3)
    through what it inherits, in the converted scene (:func:`_fbx_scene_worlds`,
    ``worlds``, ``flip`` as there): S GS Q GS^-1 for eInheritRrSs, S Q S_p^-1
    for eInheritRrs, S_p the parent's scale, S Q under the scene root. A
    frame whose GS has no inverse keeps S Q, the others bake"""
    up    = tree.parent[i]
    block = sizes[:, :, None] * Q
    if tree.inherit[i] == 1:
        if up > 0:
            P3 = worlds[up][:, :3, :3]
            GS = P3 @ np.swapaxes(_fbx_get_r(P3), -1, -2)
            ok = _invertible(GS)
            if ok.any():
                held      = block @ np.swapaxes(Q, -1, -2)
                block[ok] = held[ok] @ GS[ok] @ Q[ok] @ np.linalg.inv(GS[ok])
    elif up > 0:
        held  = S[:, up] if flip is None else S[:, up] * flip[:, up]
        block = block / _fbx_maya_scale(held)[:, None, :]
    return block


def _fbx_skin_block(tree: _FbxTree, T, R, S, i: int, block: np.ndarray) -> tuple:
    """(block, t), (F, 3, 3) and (F, 3), what a skinned mesh holds where it
    bakes and holds its static bake, ``block`` that bake: Maya takes the
    shear of ``block`` and reads the rest again in the converted scene with
    no curve on any node, a folded mesh's rotate the principal solve of R
    Rpre and its file's scale. Of that block B', the rows' lengths, negated
    where B' mirrors, and the GetR of B', and the translation through the
    same rotation"""
    frames      = len(T)
    plain       = copy.copy(tree)
    plain.keyed = np.zeros(len(tree.parent), dtype=bool)
    up          = tree.parent[i]
    worlds      = _fbx_scene_worlds(plain, T, R, S, _fbx_chain(tree, [up]), True, False) if up > 0 else {}

    Q, sizes, t = _fbx_scene_local(plain, T, R, i, S[:, i], None, True, False)
    again = _fbx_inherited_block(plain, S, i, Q, sizes, _fbx_flips(tree, S), worlds)
    sign  = np.where(_det3(again) < 0.0, -1.0, 1.0)[:, None, None]
    again = sign * again

    eye   = np.broadcast_to(np.eye(3), (frames, 3, 3))
    shear = _scales_shears_and_rotations(block, eye, np.zeros((frames, 3)))[2]
    rows  = _scale_shears(np.linalg.norm(again, axis=-1), shear)[..., :3, :3]
    return sign * (rows @ _fbx_get_r(again)), t


def _fbx_bake_block(
    tree:   _FbxTree,
    T,
    R,
    S,
    i:      int,
    flip,
    worlds: dict,
    static: bool,
    spans:  Optional[dict] = None,
) -> np.ndarray:
    """(F, 4, 4) the local matrix Maya's import bakes on node i, in the
    converted scene (:func:`_fbx_scene_worlds`, ``worlds``, ``flip`` as
    there): the block of :func:`_fbx_inherited_block` and the node's own
    translation

    A block whose determinant is negative is negated, as Maya's split takes
    it. A skinned mesh that holds its static bake reads its block again
    (:func:`_fbx_skin_block`); on a curve it bakes as any node. A node with
    no attribute under a skeleton node is a joint in Maya's import
    (``tree.null_joint``): its static bake holds the split's scale and
    rotation and no shear, and stored eInheritRrs it divides its parent's
    scale out once more on every frame, as a joint that compensates it
    (:func:`_fbx_fold`). On a root of a file ConvertScene turns the block
    goes back into the file's axes, which :func:`_fbx_turn_roots` turns.
    ``spans`` as :func:`_fbx_scene_worlds`' own.
    """
    frames = len(T)
    up     = tree.parent[i]
    Q, sizes, t = _fbx_scene_local(tree, T, R, i, S[:, i], flip, True, static, None if spans is None else spans.get(i))
    block = _fbx_inherited_block(tree, S, i, Q, sizes, flip, worlds)

    block[_det3(block) < 0.0] *= -1.0
    if tree.skinned[i] and static:
        block, t = _fbx_skin_block(tree, T, R, S, i, block)
    if tree.null_joint[i] and static:
        eye = np.broadcast_to(np.eye(3), (frames, 3, 3))
        held, turn, _ = _scales_shears_and_rotations(block, eye, np.zeros((frames, 3)))
        block = held[:, :, None] * turn

    if up == 0 and tree.axis_turn is not None:
        back  = tree.axis_turn.T
        block = block @ back
        t     = t @ back

    out            = np.zeros((frames, 4, 4))
    out[:, :3, :3] = block
    out[:, 3, :3]  = t
    out[:, 3, 3]   = 1.0
    return out


def _fbx_static_bakes(tree: _FbxTree, skins: bool = True) -> dict:
    """{i: (1, 4, 4)} what Maya's import with animation off bakes: every node
    of :func:`_fbx_typed_rows` but one stored eInheritRrSs under a parent
    even at the static pose (:func:`_fbx_even`), a root's parent always so,
    and every mesh of ``tree.camera_skins`` (:func:`_fbx_camera_skins`).
    The rig reads no take: a clip's frames decide on their own and can part
    from it, as Maya's two imports do (:func:`_fbx_clip_bakes`)"""
    rows = _fbx_typed_rows(tree)
    T, R, S = tree.translate[None], tree.rotate[None], tree.scale[None]
    if not len(rows):
        return _fbx_camera_skins(tree, T, R, S, {}, True) if skins else {}

    open_  = rows[(tree.inherit[rows] == 1) & (tree.parent[rows] > 0)]
    worlds = _fbx_scene_worlds(tree, T, R, S, _fbx_chain(tree, tree.parent[open_]), False, True)
    even   = {up: bool(_fbx_even(worlds[up][:, :3, :3]).all()) for up in set(tree.parent[open_].tolist())}
    rows   = [i for i in rows.tolist() if not (tree.inherit[i] == 1 and even.get(tree.parent[i], True))]
    worlds = _fbx_scene_worlds(tree, T, R, S, _fbx_chain(tree, tree.parent[rows]), True, True)
    baked  = {i: _fbx_bake_block(tree, T, R, S, i, None, worlds, True) for i in rows}
    return _fbx_camera_skins(tree, T, R, S, baked, True) if skins else baked


def _fbx_camera_skins(
    tree:    _FbxTree,
    T,
    R,
    S,
    baked:   dict,
    static:  bool,
    channels          = None,
    zero              = None,
    first             = None,
    spans             = (),
) -> dict:
    """``baked`` with the local matrices Maya's import gives the skinned
    meshes of ``tree.camera_skins``, on the channels ``T``, ``R`` and ``S``
    (F, n, 3): the static pose's, or with ``static`` False a clip's frames,
    ``channels`` (n, 3, 3) saying which axes of each node's translate,
    rotate and scale a curve keys, every axis of a channel a later layer
    keys, and ``zero`` the clip's translate, rotate and scale (n, 3) on
    frame 0

    A skinned mesh under a camera root of a file ConvertScene turns sits
    where the sdk places it, which leaves out the rotate axis Maya reads off
    that camera (:class:`_FbxTree`), as far as its local matrix holds it
    against Maya's world of its parent: of B = L W'(p) W(p)^-1, L the
    mesh's own local matrix, its bake where it bakes, W' its parent's world
    in the file's scene with the camera's axis left out
    (:func:`_fbx_scene_worlds`), and W Maya's, where the camera is as Maya
    holds it, its scale S Sig and its rotate Sig R where it mirrors
    (:func:`_fbx_flips`), its bake where it bakes, the rows' lengths and the
    GetR, negated where B mirrors, and B's translation: no shear. A rig
    works that out at the static pose, as Maya's import with animation off
    does, and a clip at frame 0, whatever the take's span, of the take it
    loads, where Maya's import with animation on reads frame 0 of the
    file's active take, so the two agree where the clip loads the active
    take (ClipData.load_fbx's ``take``): on ``zero``, the channels of the
    mesh and of every node above it as the clip samples them there, the
    layers that are not muted blended in and a channel a later layer keys
    held outside the take's span. It holds that as the mesh's channels, the
    rotate Maya's own solve of that GetR in the mesh's rotate order
    (:func:`_fbx_maya_solve`), the translate B's translation less its
    pivots' term. On a clip's frames a mesh with no curve holds them; one
    with a curve holds them on each axis no curve keys and the mesh's own
    value on each axis a curve keys, and on all three axes of a channel a
    later layer keys, muted or not, as Maya merges it whole, and turns about
    its pivots by the rotate and scale it then holds; one that folds a pre
    rotation in another order than xyz, keyed on some rotate axes, holds its
    own rotate on all three."""
    cams = set(np.flatnonzero(tree.camera_skins).tolist()) | set(spans)
    rows = sorted(cams | set(tree.binds))
    if not rows:
        return baked
    out = dict(baked)

    if not static:
        # the rule on frame 0, each mesh's channels and those of every node
        # above it as the clip samples them there; but a camera root that
        # bakes with a curve keeps the axis turn one with none loses, in the
        # clip's bake as in Maya's
        rest       = copy.copy(tree)
        rest.loose = frozenset()
        rest.mixed = {}
        chain      = _fbx_chain(tree, rows)
        pose       = [values.copy() for values in (tree.translate, tree.rotate, tree.scale)]
        for values, at in zip(pose, zero):
            values[chain] = at[chain]
        rest.translate, rest.rotate, rest.scale = pose
        rest.bind_static = (tree.translate, tree.rotate, tree.scale)
        rest.bind_scales = {}
        rest.bind_axes   = set()
        raw              = _fbx_static_bakes(rest, False)

        # a camera root's skinned mesh holds its world on ``first``, frame 0
        # of the file's active take, against Maya's world of its parent on
        # ``zero``
        opening, held0 = rest, raw
        if first is not None:
            opening = copy.copy(rest)
            pose    = [values.copy() for values in (tree.translate, tree.rotate, tree.scale)]
            for values, at in zip(pose, first):
                values[chain] = at[chain]
            opening.translate, opening.rotate, opening.scale = pose
            held0 = _fbx_static_bakes(opening, False)
        pair   = (opening, held0)
        still  = _fbx_camera_skins(rest, rest.translate[None], rest.rotate[None], rest.scale[None], raw, True, None, None, pair, spans)
        frames = len(T)
        tops   = set()
        for i in rows:
            while tree.parent[i] > 0:
                i = int(tree.parent[i])
            tops.add(i)
        moved = [top for top in sorted(tops) if top in baked and tree.keyed[top]]
        if moved:
            sT, sR, sS = rest.translate[None], rest.rotate[None], rest.scale[None]
            flip  = _fbx_flips(rest, sS)
            again = {i: block for i, block in raw.items() if not tree.camera_skins[i]}
            for top in moved:
                again[top] = _fbx_bake_block(rest, sT, sR, sS, top, flip, {}, False)
            raw   = again
            held0 = again if first is None else {i: block for i, block in held0.items() if not tree.camera_skins[i]}
            still = _fbx_camera_skins(rest, sT, sR, sS, again, True, None, None, (opening, held0), spans)
        for i in rows:
            block = still.get(i)
            if i in tree.binds and i not in cams and (block is None or block is raw.get(i)):
                # the pose sits where the mesh's own channels put it
                continue
            if not tree.keyed[i]:
                out[i] = np.repeat(block, frames, axis=0)
                if i in rest.bind_scales:
                    tree.bind_scales[i] = np.repeat(rest.bind_scales[i], frames, axis=0)
                tree.bind_axes |= rest.bind_axes & {i}
                continue
            if i in baked:
                continue
            if i in tree.binds and i not in cams:
                # every axis a curve keys or the file locks keeps its own
                locked = tree.binds[i][3]
                own    = channels[i] | locked
                if tree.folds[i]:
                    own[1] = tree.rotate_keys.get(i, own[1]) | locked[1]
                if own.all():
                    continue
                out[i], tree.bind_scales[i] = _fbx_bind_keyed(tree, T, R, S, i, block[0], channels[i], locked)
                tree.bind_axes.add(i)
                continue

            # the static values Maya holds, each axis a curve keys the mesh's
            # own, composed again as Maya composes its channels; a mesh that
            # folds a pre rotation in another order than xyz, keyed on some
            # rotate axes, holds its own rotate on all three, Maya's rule
            # there left out (ClipData.load_fbx's list); no test pins the
            # whole-channel case, as no edge can sit within 2e-6 there while
            # Maya's rule is left out
            B     = block[0]
            sign  = -1.0 if _det3(B[:3, :3]) < 0.0 else 1.0
            keys  = channels[i]
            sizes = sign * np.linalg.norm(B[:3, :3], axis=-1)
            held  = _fbx_get_r(sign * B[:3, :3])
            Q, own, _ = _fbx_scene_local(tree, T, R, i, _fbx_maya_scale(S[:, i]), None, False, False)
            size  = np.where(keys[2], own, sizes)
            whole = keys[1].all() or (keys[1].any() and tree.folds[i] and tree.orders[i] != 0)
            turn  = Q if whole else np.broadcast_to(held, Q.shape)
            if keys[1].any() and not whole:
                RA     = _eulers_to_matrices(tree.axis[i], 0)[:3, :3]
                angles = R[:, i]
                if tree.folds[i]:
                    flip   = _fbx_flips(tree, S)
                    angles = _fbx_folded_angles(tree, i, angles, None if flip is None else flip[:, i])
                angles = np.where(keys[1], angles, _fbx_maya_solve(RA.T @ held, tree.orders[i]))
                turn   = RA @ _eulers_to_matrices(angles, tree.orders[i])[:, :3, :3]
            rp, sp, ro, so = tree.pivots[i]
            place = B[3, :3] - ((ro + rp) + ((so + sp - rp) - sp * sizes) @ held)

            local            = np.zeros((frames, 4, 4))
            local[:, :3, :3] = size[:, :, None] * turn
            local[:, 3, :3]  = np.where(keys[0], T[:, i], place) + (ro + rp) + np.einsum("fi,fij->fj", (so + sp - rp) - sp * size, turn)
            local[:, 3, 3]   = 1.0
            out[i]           = local
        return out

    # the camera roots, whose axis the sdk leaves out, and Maya's own of
    # those that mirror or bake, against the file's; the sdk's world of a
    # camera root's skinned mesh on ``first``, (tree, baked) as ``tree`` and
    # ``baked`` are
    earlier, sooner = (tree, baked) if first is None else first
    T0, R0, S0 = (T, R, S) if first is None else (earlier.translate[None], earlier.rotate[None], earlier.scale[None])
    plain      = copy.copy(earlier)
    plain.axis = earlier.axis.copy()
    roots      = {}
    for i in rows:
        top = i
        while tree.parent[top] > 0:
            top = int(tree.parent[top])
        roots[i] = top
        if tree.camera_skins[i]:
            plain.axis[top] = 0.0

    chain  = _fbx_chain(tree, tree.parent[rows])
    worlds = _fbx_scene_worlds(tree, T, R, S, chain, False, True)
    bare   = _fbx_scene_worlds(plain, T0, R0, S0, chain, False, True)
    flip   = _fbx_flips(tree, S)
    swaps  = {}
    for top in set(roots.values()):
        if top not in worlds:
            continue
        if top in baked:
            maya = baked[top]
        elif flip is not None and np.any(flip[:, top] != 1.0):
            sized = flip[:, top] * S[:, top]
            RA, JO = _eulers_to_matrices(np.array([tree.axis[top], tree.pre[top]]), 0)[:, :3, :3]
            turn = RA @ (flip[:, top, :, None] * _eulers_to_matrices(R[:, top], tree.orders[top])[:, :3, :3]) @ JO
            rp, sp, ro, so = tree.pivots[top]
            maya            = np.zeros((len(T), 4, 4))
            maya[:, :3, :3] = _fbx_maya_scale(sized)[:, :, None] * turn
            maya[:, 3, :3]  = T[:, top] + (ro + rp) + np.einsum("fi,fij->fj", (so + sp - rp) - sp * _fbx_maya_scale(sized), turn)
            maya[:, 3, 3]   = 1.0
        else:
            continue
        swaps[top] = np.linalg.inv(worlds[top]) @ maya

    def maya(j):
        """Maya's world of node j, the scene root's the identity"""
        if j <= 0:
            return np.broadcast_to(np.eye(4), (len(T), 4, 4))
        top = j
        while tree.parent[top] > 0:
            top = int(tree.parent[top])
        return worlds[j] if top not in swaps else worlds[j] @ swaps[top]

    placed = {}
    for i in rows:
        up = tree.parent[i]
        if i in tree.binds and i not in cams:
            # a mesh a bind pose lists: that pose against Maya's world of its
            # parent, the nearest node above that the pose lists at its pose,
            # a mesh placed above as it is placed; one no bind pose lists
            # keeps the world it holds without the poses
            matrix, anchor, posed, locked = tree.binds[i]
            if locked.all():
                continue
            world = maya(up)
            k     = up
            while k > 0:
                if k == anchor or k in placed:
                    world = world @ np.linalg.inv(maya(k)) @ (posed if k == anchor else placed[k])
                    break
                k = int(tree.parent[k])
            if i in baked:
                local = baked[i]
            else:
                values = (T, R, S) if tree.bind_static is None or matrix is None else [v[None] for v in tree.bind_static]
                Q, sizes, t = _fbx_scene_local(tree, values[0], values[1], i, _fbx_maya_scale(values[2][:, i]), None, False, True)
                local            = np.zeros((len(T), 4, 4))
                local[:, :3, :3] = sizes[:, :, None] * Q
                local[:, 3, :3]  = t
                local[:, 3, 3]   = 1.0
            if matrix is None:
                matrix = local @ maya(up)
            held  = matrix @ np.linalg.inv(world)
            block = held[:, :3, :3]
            sign  = np.where(_det3(block) < 0.0, -1.0, 1.0)[:, None, None]
            shear = np.zeros((len(T), 3))
            if i in baked:
                eye   = np.broadcast_to(np.eye(3), (len(T), 3, 3))
                own   = np.where(_det3(baked[i][:, :3, :3]) < 0.0, -1.0, 1.0)[:, None, None] * baked[i][:, :3, :3]
                shear = _scales_shears_and_rotations(own, eye, np.zeros((len(T), 3)))[2]
            lengths         = np.linalg.norm(block, axis=-1)
            sized           = _scale_shears(lengths, shear)[..., :3, :3]
            held[:, :3, :3] = sign * (sized @ _fbx_get_r(sign * block, True))
            if locked.any():
                held, sizes = _fbx_bind_keyed(tree, T, R, S, i, held[0], np.zeros((3, 3), dtype=bool), locked, True)
                lengths = sign[:, :, 0] * sizes
            # a pose that leaves the mesh where its own channels hold it
            # leaves them
            if _same_transforms(held, local).all():
                continue
            out[i]              = held
            placed[i]           = held @ world
            tree.bind_scales[i] = sign[:, :, 0] * lengths
            if i not in baked:
                tree.bind_axes.add(i)
            continue
        if i in sooner:
            local = sooner[i]
        else:
            Q, sizes, t = _fbx_scene_local(earlier, T0, R0, i, _fbx_maya_scale(S0[:, i]), None, False, True)
            local            = np.zeros((len(T), 4, 4))
            local[:, :3, :3] = sizes[:, :, None] * Q
            local[:, 3, :3]  = t
            local[:, 3, 3]   = 1.0
        world = worlds[up] if roots[i] not in swaps else worlds[up] @ swaps[roots[i]]
        k     = up
        while k > 0:
            if k in placed:
                world = world @ np.linalg.inv(maya(k)) @ placed[k]
                break
            k = int(tree.parent[k])
        held            = local @ bare[up] @ np.linalg.inv(world)
        block           = held[:, :3, :3]
        sign            = np.where(_det3(block) < 0.0, -1.0, 1.0)[:, None, None]
        held[:, :3, :3] = sign * (np.linalg.norm(block, axis=-1)[:, :, None] * _fbx_get_r(sign * block))
        out[i]          = held
        if tree.binds:
            placed[i] = held @ world
    return out


def _fbx_bind_keyed(tree: _FbxTree, T, R, S, i: int, B: np.ndarray, keys: np.ndarray, locked, static: bool = False) -> tuple:
    """``(local, scale)``, (F, 4, 4) and (F, 3), what a mesh a bind pose
    places holds on the frames of ``T``: B (4, 4) the place on frame 0, its
    translate, the principal solve of its GetR in the mesh's order and its
    rows' lengths on each axis no curve keys (``keys`` (3, 3)) and the file
    does not lock (``locked`` (3, 3)), Maya's own on the others; a folded
    node's rotate axes those its conversion leaves a curve on, at the static
    pose (``static``) its principal solve, in Maya's frame, which a root of
    a file ConvertScene turns turns"""
    frames = len(T)
    K      = tree.axis_turn if tree.axis_turn is not None and tree.parent[i] == 0 else None
    B      = B.copy()
    if K is not None:
        B[:3, :3] = B[:3, :3] @ K
        B[3, :3]  = B[3, :3] @ K
    sign  = -1.0 if _det3(B[:3, :3]) < 0.0 else 1.0
    sizes = sign * np.linalg.norm(B[:3, :3], axis=-1)
    held  = _fbx_get_r(sign * B[:3, :3], True)
    own   = _fbx_maya_scale(S[:, i])
    flip  = _fbx_flips(tree, S) if tree.folds[i] else None
    if flip is not None:
        own = own * flip[:, i]
    moves = keys[0]
    if K is not None:
        moves = (keys[0].astype(float) @ np.abs(K)) > 0.5
    moves = moves | locked[0]
    turns = (tree.rotate_keys.get(i, keys[1]) if tree.folds[i] and not static else keys[1]) | locked[1]
    size  = np.where(keys[2] | locked[2], own, sizes)
    if turns.any():
        RA     = _eulers_to_matrices(tree.axis[i], 0)[:3, :3]
        angles = R[:, i]
        if tree.folds[i] and static:
            block = _eulers_to_matrices(angles, tree.orders[i])[:, :3, :3] @ _fbx_pre_turn(tree, i)
            if flip is not None:
                block = flip[:, i, :, None] * block
            angles = _fbx_gimbal_halves(_matrices_to_eulers(block, tree.orders[i]), tree.orders[i])
        elif tree.folds[i]:
            angles = _fbx_folded_angles(tree, i, angles, None if flip is None else flip[:, i])
        if not turns.all():
            angles = np.where(turns, angles, _matrices_to_eulers(RA.T @ held, tree.orders[i]))
        turn = RA @ _eulers_to_matrices(angles, tree.orders[i])[:, :3, :3]
    else:
        turn = np.broadcast_to(held, (frames, 3, 3))
    rp, sp, ro, so = tree.pivots[i]
    pivot = ro + rp if K is None else (ro + rp) @ K
    place = B[3, :3] - (pivot + ((so + sp - rp) - sp * sizes) @ held)
    moved = T[:, i] if K is None else T[:, i] @ K

    local            = np.zeros((frames, 4, 4))
    local[:, :3, :3] = size[:, :, None] * turn
    local[:, 3, :3]  = np.where(moves, moved, place) + pivot + np.einsum("fi,fij->fj", (so + sp - rp) - sp * size, turn)
    local[:, 3, 3]   = 1.0
    if K is not None:
        local[:, :3, :3] = local[:, :3, :3] @ K.T
        local[:, 3, :3]  = local[:, 3, :3] @ K.T
    return local, size


def _fbx_sheared(sizes: np.ndarray, block: np.ndarray) -> np.ndarray:
    """(F,) whether a camera is scaled unevenly or sheared on each frame:
    its three scale magnitudes ``sizes`` (F, 3) apart, or its world ``block``
    (F, 3, 3) holding a shear, two of its rows off square, each by more than
    :data:`FBX_EVEN_BAND` relative to their size"""
    top   = sizes.max(axis=-1)
    apart = sizes.min(axis=-1) < top - FBX_EVEN_BAND * top
    gram  = block @ np.swapaxes(block, -1, -2)
    size  = np.sqrt(np.einsum("...ii->...i", gram))
    skew  = np.abs(gram) > FBX_EVEN_BAND * size[..., :, None] * size[..., None, :]
    return apart | (skew & ~np.eye(3, dtype=bool)).any(axis=(-2, -1))


def _fbx_sheared_cameras(tree: _FbxTree, stack=None, ticks=None) -> list:
    """the names of the cameras of a read (``tree.cameras``) scaled unevenly
    or sheared (:func:`_fbx_sheared`): its own three scale magnitudes apart,
    or its world in the file's scene (:func:`_fbx_scene_worlds`) holding a
    shear, at the static pose or, with a take's ``stack``, on any of the
    frames ``ticks``, every frame at once. A mirrored camera, its three
    scale magnitudes equal, is none. The read's own values take nothing from
    here"""
    if tree.cameras is None:
        return []
    views, rows = tree.cameras
    chain  = _fbx_chain(views, rows)
    static = [values[None] for values in (views.translate, views.rotate, views.scale)]
    takes  = [(static, _fbx_scene_worlds(views, *static, chain, False, True))]
    if stack is not None:
        blocks = [np.repeat(values, len(ticks), axis=0) for values in static]
        _fbx_sample_take(stack, list(zip(views.nodes, range(len(views.nodes)))), ticks, views, blocks)
        takes.append((blocks, _fbx_scene_worlds(views, *blocks, chain, False, False)))
    return [
        views.nodes[i].GetName()
        for i in rows
        if any(_fbx_sheared(np.abs(channels[2][:, i]), worlds[i][:, :3, :3]).any() for channels, worlds in takes)
    ]


def _fbx_warn_cameras(names: list) -> None:
    """one warning naming the cameras of a read scaled unevenly or sheared
    (:func:`_fbx_sheared_cameras`), logged as save_fbx's warnings are;
    nothing where there is none"""
    if names:
        _FBX_LOGGER.warning(
            f"fbx cameras scaled unevenly or sheared, read as they are; a later release will refuse a file holding one: {', '.join(names)}"
        )


def _fbx_left_keys(values: np.ndarray) -> tuple:
    """what the sdk's ``FbxAnimCurveFilterConstantKeyReducer``, at its
    defaults, leaves of curves (K, C), which hangs on the keys' values and
    order alone: ``(left, first, last)``, each (C,), whether any key stays
    and the positions of the first and the last that do. A curve none of
    whose keys sits past :data:`_FBX_KEY_TOLERANCE` of its last key leaves
    nothing, whatever its range; the last key left is two past the last key
    that does, the first two before the first key past the tolerance of the
    first key's value (exact on a level head, a few frames off on one that
    drifts under the tolerance a key)"""
    count = len(values)
    off   = np.abs(values - values[-1]) > _FBX_KEY_TOLERANCE
    left  = off.any(axis=0)
    last  = np.minimum(count - 1 - np.argmax(off[::-1], axis=0) + 2, count - 1)
    first = np.maximum(np.argmax(np.abs(values - values[0]) > _FBX_KEY_TOLERANCE, axis=0) - 2, 0)
    return left, first, last


def _fbx_node_curves(tree: _FbxTree, stack, rows) -> tuple:
    """what the take's layers key on the nodes ``rows``, by channel
    (translate, rotate, scale): ``(keyed, axes, bounds, merged, keys,
    repeats)``. ``keyed`` (n,), whether a node has a curve with a key
    in a layer that is not muted or in any layer past the take's first, a
    flat one and a translate curve alone among them; ``axes`` (n, 3, 3),
    which axes of each channel hold a curve with a key in the take's first
    layer, where that layer is not muted, and ``bounds`` (n, 3, 2) the first
    and the last of those keys in ticks, meaningless where there is none;
    ``merged`` (n, 3), whether a channel has a key in a layer past the
    take's first, muted or not, which Maya's import merges over the take's
    span (:func:`_fbx_clip_bakes`); ``keys`` {i: [(axis, ticks, values),
    ...]} of the translate curves in that first layer of a node of
    ``tree.folds``, whose conversion reads the file's own keys, whatever
    the later layers; and ``repeats``, whether a curve repeats before its
    keys, which the frames before them then have to sample"""
    criteria = FBX.FbxCriteria.ObjectType(FBX.FbxAnimLayer.ClassId)
    every    = [stack.GetSrcObject(criteria, i) for i in range(stack.GetSrcObjectCount(criteria))]
    every    = [typed(layer, FBX.FbxAnimLayer, FBX) for layer in every]
    layers   = [layer for layer in every if not layer.Mute.Get()]
    alive    = {layer.GetUniqueID() for layer in layers}

    size     = len(tree.nodes)
    keyed    = np.zeros(size,         dtype=bool)
    axes     = np.zeros((size, 3, 3), dtype=bool)
    bounds   = np.zeros((size, 3, 2), dtype=np.int64)
    merged   = np.zeros((size, 3),    dtype=bool)
    keys     = {}
    repeats  = False
    constant = _fbx_enum(FBX.FbxAnimCurve, "EExtrapolationType", "eConstant")
    tick_of  = FBX.FbxTime.Get

    for i in rows:
        node = tree.nodes[i]
        for channel, prop in enumerate((node.LclTranslation, node.LclRotation, node.LclScaling)):
            for index, layer in enumerate(every):
                curve_node = typed(prop.GetCurveNode(layer), FBX.FbxAnimCurveNode, FBX)
                if curve_node is None:
                    continue
                for axis in range(3):
                    curve = typed(curve_node.GetCurve(axis), FBX.FbxAnimCurve, FBX)
                    count = curve.KeyGetCount() if curve is not None else 0
                    if not count:
                        continue
                    on                 = layer.GetUniqueID() in alive
                    merged[i, channel] = merged[i, channel] or index > 0
                    if not on:
                        continue
                    keyed[i] = True
                    repeats  = repeats or curve.GetPreExtrapolation() != constant
                    if index:
                        continue
                    lo = curve.KeyGetTime(0).Get()
                    hi = curve.KeyGetTime(count - 1).Get()
                    if axes[i, channel].any():
                        lo, hi = min(bounds[i, channel, 0], lo), max(bounds[i, channel, 1], hi)
                    bounds[i, channel]     = lo, hi
                    axes[i, channel, axis] = True
                    if tree.folds[i] and channel == 0:
                        keys.setdefault(i, []).append(
                            (
                                axis,
                                np.fromiter(map(tick_of, map(curve.KeyGetTime, range(count))), np.int64, count),
                                np.fromiter(map(curve.KeyGetValue, range(count)), np.float64, count),
                            )
                        )
    return keyed | merged.any(axis=1), axes, bounds, merged, keys, repeats


def _fbx_reduced(tree: _FbxTree, i: int, R, S, flip, grid, span: tuple, keys, merged) -> tuple:
    """what the sdk's conversion leaves of the curves of a keyed node i of
    ``tree.folds``, which it runs on the take's first layer alone:
    ``(first, last, emptied, level, gone)``, the frames of the first and the
    last key left on the channels no later layer keys, None where no curve
    is left there, the rotate axes (3,) it empties of those, a(f)
    (:func:`_fbx_folded_angles`) on the node's first key, and ``gone`` (3,
    3), whether it empties each axis of the translate, rotate and scale
    curves

    The conversion re-keys the rotate, as a(f), and the scale, as S Sig, on
    the whole frames from the one the node's first key of any curve
    truncates to, towards 0, to the last one before its last key, and on a
    last key off a whole frame, ``span`` in frames, where the curves hold
    what they hold on the whole frame after it; keeps the translate's own
    keys, ``keys``, [(axis, frames, values)] a curve, whatever the later
    layers; and hands each curve to the sdk's key reducer
    (:func:`_fbx_left_keys`). A channel of ``merged`` (3,), which a later
    layer keys, keeps the take's span after it (:func:`_fbx_clip_bakes`):
    its frames do not count here. ``R`` and ``S`` hold that first layer's
    values alone on the ``grid``'s frames, and ``flip`` its Sig.
    """
    window = (grid >= np.trunc(span[0]) - _FBX_FRAME_SNAP) & (grid <= np.ceil(span[1] - _FBX_FRAME_SNAP))
    angles = _fbx_folded_angles(tree, i, R[:, i], None if flip is None else flip[:, i])[window]
    sizes  = S[window, i] if flip is None else S[window, i] * flip[window, i]
    frames = grid[window]
    gone   = np.zeros((3, 3), dtype=bool)

    curves = [(1, [0, 1, 2], frames, angles), (2, [0, 1, 2], frames, sizes)]
    curves += [(0, [axis], at, values[:, None]) for axis, at, values in keys]

    starts, stops = [], []
    for channel, axes, at, values in curves:
        left, first, last = _fbx_left_keys(values)
        gone[channel, axes] = ~left
        if merged[channel]:
            continue
        starts.extend(at[first[left]].tolist())
        stops.extend(at[last[left]].tolist())
    emptied = gone[1] & ~merged[1]
    if not starts:
        return None, None, emptied, angles[0], gone
    return min(starts), max(stops), emptied, angles[0], gone


def _fbx_emptied_solve(tree: _FbxTree, i: int, R, flip, grid) -> np.ndarray:
    """(3,) Maya's own solve of a node with an emptied rotate axis, which is
    the sdk's where the order is xyz and on no other: of Sig R Rpre on the
    frame nearest 0 (:func:`_fbx_maya_solve`)"""
    order = tree.orders[i]
    at    = int(np.argmin(np.abs(grid)))
    block = _eulers_to_matrices(R[at, i], order)[:3, :3] @ _fbx_pre_turn(tree, i)
    if flip is not None:
        block = flip[at, i, :, None] * block
    return _fbx_maya_solve(block, order)


def _fbx_clip_bakes(tree: _FbxTree, stack, sampled: list, file_fps: float, frames: np.ndarray, held: list) -> dict:
    """{i: (F, 4, 4)} the local matrices Maya's import bakes on the clip's
    ``frames``, (F,) in the file's frames, whole or not, for the nodes
    :func:`_fbx_typed_rows` gives, from the take's curves; sets ``tree.keyed``,
    ``tree.mixed`` and ``tree.loose``, and holds in ``held``, the clip's
    translate, rotate and scale (F, n, 3), what the conversion holds below a
    folded node's keys

    Maya's fold is the sdk's ``ConvertPivotAnimationRecursive`` and its key
    reduction, run on the take's first layer alone, which the read samples
    on its own as well (:func:`_fbx_sample_take`'s ``base``). The read keeps
    :func:`_fbx_scene_worlds`' model and takes four things from the call:
    which frames a folded node's curves leave (:func:`_fbx_reduced`), the
    emptied axes of ``tree.mixed``, the folded nodes it leaves as the file
    keys them, ``tree.loose``, whose keys all sit before the whole frame the
    first one truncates to, towards 0, and the frame it re-keys any other
    from: that whole frame, below which a node keyed first before 0 off a
    whole frame holds that frame's rotate and scale, on the grid and on the
    clip's frames, so its angles take their branch from there.

    Maya then merges the take's layers channel by channel, translate, rotate
    and scale: a channel with a key in a layer past the first, muted or not,
    keys the take's span, stepping from its start where that sits off a whole
    frame, with what the layers that are not muted give over what the
    conversion left of the first, a curve the conversion emptied holding its
    first key's value under them and, below a head, the first layer's rotate
    and scale held at the head's whole frame, and holds that before and after
    the span; every other channel keeps what the conversion leaves it. The
    nodes a bake needs are sampled once, one :func:`_fbx_sample_take` call on
    a grid of whole frames of the file, never per frame, from the earlier of
    0 and the chain's first key to the later of 0 and the chain's last, the
    frames before that first key one row, every curve holding its first key
    there, unless a curve repeats before its keys; once more where a later
    layer keys any of them, the merge in.

    A node stored eInheritRrSs stays unbaked where its parent's world is even
    at the static pose and no node from the parent up holds a scale curve
    leaving its first key by more than :data:`FBX_FLAT_CURVE`
    (:func:`_fbx_even`), whatever that world does on the frames; a root's
    parent always is. The others bake. Their first and last key are the
    earliest and the latest of their channels', the conversion's or the
    span's. On a frame the bake reads the row of tau, the node's whole frame
    below, clipped to the earlier of 0 and its first key and the later of 0
    and its last, so it holds after its last key and a read at another fps
    steps as Maya's keys do; a first key before 0 off a whole frame steps
    from that key, on one more sampled grid per distinct fraction. A node
    left no curve holds its static bake on every frame. A node that does
    not bake reads, on a channel a later layer keys, the layers that are not
    muted as the file holds them, on every frame.
    """
    rows   = _fbx_typed_rows(tree)
    folded = np.flatnonzero(tree.folds)

    # the file's active take, the one ActiveAnimStackName names, else the
    # first, and the start of its span, in the file's frames
    per_second = _fbx_ticks_per_second()
    to_frame   = file_fps / per_second
    at, other = 0.0, False
    late = []
    if tree.binds or tree.camera_skins.any() or tree.camera_spans.any():
        scene  = stack.GetScene()
        stacks = _fbx_stacks(scene) if scene is not None else []
        named  = str(scene.ActiveAnimStackName.Get()) if scene is not None else ""
        active = next((x for x in stacks if x.GetName() == named), stacks[0] if stacks else stack)
        at     = float(active.GetLocalTimeSpan().GetStart().Get() * to_frame)
        at     = float(np.round(at)) if abs(at - np.round(at)) <= _FBX_FRAME_SNAP else at
        other  = active.GetUniqueID() != stack.GetUniqueID()
        if at != 0.0 and not other:
            late = np.flatnonzero(tree.camera_spans).tolist()
    if not len(rows) and not len(folded) and not tree.binds and not late:
        return {}

    count            = len(frames)
    need             = set(_fbx_chain(tree, rows)).union(folded.tolist(), _fbx_chain(tree, np.flatnonzero(tree.camera_skins)))
    need             = need.union(_fbx_chain(tree, sorted(tree.binds)), _fbx_chain(tree, late))
    tree.rotate_keys = {}
    tree.bind_scales = {}
    tree.bind_axes   = set()
    keyed, axes, bounds, merged, keys, repeats = _fbx_node_curves(tree, stack, sorted(need))
    tree.keyed = keyed
    tree.mixed = {}
    if not keyed.any():
        return {i: np.repeat(block, count, axis=0) for i, block in _fbx_static_bakes(tree).items()}

    # each node's first and last key, in frames: on a channel no later layer
    # keys, its keys in the take's first layer; on one a later layer keys,
    # the take's span. The conversion's: every key of that first layer
    own   = axes.any(axis=2)
    later = merged.any(axis=1)
    ends  = np.zeros(0)
    if later.any():
        span = stack.GetLocalTimeSpan()
        ends = np.array([span.GetStart().Get(), span.GetStop().Get()]) * to_frame
    edges = bounds * to_frame
    kept  = own & ~merged
    start = np.where(kept, edges[..., 0], np.inf).min(axis=1)
    stop  = np.where(kept, edges[..., 1], -np.inf).max(axis=1)
    if later.any():
        start[later] = np.minimum(start[later], ends[0])
        stop[later]  = np.maximum(stop[later], ends[1])
    first    = np.where(own, edges[..., 0], np.inf).min(axis=1)
    last     = np.where(own, edges[..., 1], -np.inf).max(axis=1)
    converts = folded[own[folded].any(axis=1)]

    # the grid of whole frames, from the earlier of 0 and the first key
    lowest = int(np.floor(min(start[keyed].min(), first[converts].min(initial=np.inf)) + _FBX_FRAME_SNAP))
    begin  = min(0, lowest)
    end    = max(0, int(np.ceil(max(stop[keyed].max(), last[converts].max(initial=-np.inf)) - _FBX_FRAME_SNAP)))
    grid   = np.arange(begin, end + 1)
    if lowest > begin + 1 and not repeats:
        grid = np.concatenate([[begin], np.arange(lowest, end + 1)])

    # the conversion re-keys a folded node from the whole frame its first key
    # truncates to, towards 0: a node whose keys all sit before that frame, a
    # lone key before 0 off a whole frame among them, it leaves as the file
    # keys it, with no pre or post rotation; one keyed first before 0 off a
    # whole frame holds that frame's rotate and scale below it, so its angles
    # take their branch from there
    heads = {}
    loose = []
    for i in converts.tolist():
        head = np.trunc(first[i])
        if head > last[i] + _FBX_FRAME_SNAP:
            loose.append(i)
        elif head > first[i] + _FBX_FRAME_SNAP:
            heads[i] = head
    tree.loose = frozenset(loose)

    wanted = [pair for pair in sampled if pair[1] in need]
    sT, sR, sS = tree.translate[None], tree.rotate[None], tree.scale[None]
    holds = {}
    fixed = {}
    turns = [i for i in folded[merged[folded, 1]].tolist() if i not in tree.loose]

    def hold(blocks: list, at: np.ndarray, every: bool = True) -> None:
        """the rows of ``blocks`` (T, R, S) on the frames ``at`` below a
        head, at the rotate and scale of the head's whole frame; ``every``
        False leaves out a channel a later layer keys"""
        for i, (rotate, scale) in holds.items():
            below = at < heads[i] - _FBX_FRAME_SNAP
            if every or not merged[i, 1]:
                blocks[1][below, i] = rotate
            if every or not merged[i, 2]:
                blocks[2][below, i] = scale

    def sample(at: np.ndarray, merge: bool = True, alone: Optional[list] = None) -> list:
        """T, R and S, (len(at), n, 3), the nodes a bake needs on the frames
        ``at``, held below a head, on a channel a later layer keys the first
        layer alone, the later layers over it, and, with ``merge``, on such a
        channel before and after the take's span; ``alone`` takes the first
        layer's own R and S, and T as the rest pose holds it"""
        both, back = np.unique(np.concatenate([at, ends if merge else ends[:0]]), return_inverse=True)
        blocks = [np.repeat(values[None], len(both), axis=0) for values in (tree.translate, tree.rotate, tree.scale)]
        firsts = None if alone is None else [block.copy() for block in blocks]
        under  = dict(fixed)
        for i, values in holds.items():
            below = (both < heads[i] - _FBX_FRAME_SNAP)[:, None]
            for channel in (1, 2):
                if merged[i, channel]:
                    mask, value = under.get((i, channel), (np.zeros(3, dtype=bool), values[channel - 1]))
                    under[(i, channel)] = (below | mask, np.where(mask, value, values[channel - 1]))
        _fbx_sample_take(stack, wanted, _fbx_ticks(both / file_fps, per_second), tree, blocks, under, firsts)
        hold(blocks, both, False)
        if alone is not None:
            alone.extend(block[back[: len(at)]] for block in firsts)
        if merge and len(ends):
            lo, hi = back[len(at):]
            for channel in range(3):
                for i in np.flatnonzero(merged[:, channel]).tolist():
                    if channel == 1 and i in turns:
                        continue
                    blocks[channel][both < ends[0] - _FBX_FRAME_SNAP, i] = blocks[channel][lo, i]
                    blocks[channel][both > ends[1] + _FBX_FRAME_SNAP, i] = blocks[channel][hi, i]
        return [block[back[: len(at)]] for block in blocks]

    def spanned(at: np.ndarray) -> Optional[dict]:
        """{i: held} the holds of a(f) on the frames ``at`` of a folded node
        whose rotate a later layer keys (:func:`_fbx_folded_angles`), None
        where there is none"""
        if not turns:
            return None
        below = at < ends[0] - _FBX_FRAME_SNAP
        above = at > ends[1] + _FBX_FRAME_SNAP
        held  = (below, min(int(below.sum()), len(at) - 1), above, max(len(at) - 1 - int(above.sum()), 0))
        return dict.fromkeys(turns, held)

    # the heads' whole frames sit on the grid, so it holds their values: the
    # first layer's, which the conversion reads alone
    base = []
    T, R, S = sample(grid, False, base)
    for i, head in heads.items():
        row      = int(np.searchsorted(grid, head))
        holds[i] = (base[1][row, i].copy(), base[2][row, i].copy())
    hold([T, R, S], grid)
    hold(base, grid)
    hold(held, frames, False)

    # what the conversion leaves of a folded node's curves, and an axis it
    # empties that Maya's own solve then takes; a channel a later layer keys
    # goes past it, but for a curve of the first layer it empties, which
    # holds its first key's value under the later layers
    alive = keyed.copy()
    R0, S0 = base[1:]
    flip = _fbx_flips(tree, S0)
    for i in converts.tolist():
        if i in tree.loose:
            continue
        own_keys = [(axis, at * to_frame, values) for axis, at, values in keys.get(i, ())]
        lo, hi, emptied, level, gone = _fbx_reduced(tree, i, R0, S0, flip, grid, (first[i], last[i]), own_keys, merged[i])
        tree.rotate_keys[i] = ~emptied
        row                 = int(np.searchsorted(grid, np.trunc(first[i]) - _FBX_FRAME_SNAP))
        if merged[i, 0]:
            # a unit root's first layer reads its translate in cm, the file's
            # unit times its length (_fbx_sample_take). No test pins this
            # factor: it changes the read only where the unit root bakes, and
            # on every such file measured Maya's import sits 0.8 off the read
            # in position with it (99.8 without), as it does 0.5 off the same
            # root unbaked
            factor = tree.lengths[i] if tree.unit_roots[i] else 1.0
            for axis, _, values in own_keys:
                if gone[0, axis]:
                    mask, value = fixed.setdefault((i, 0), (np.zeros(3, dtype=bool), np.zeros(3)))
                    mask[axis], value[axis] = True, values[0] * factor
        if merged[i, 1] and axes[i, 1].any() and gone[1].all():
            fixed[(i, 1)] = (axes[i, 1].copy(), R0[row, i].copy())
        if merged[i, 2] and (axes[i, 2] & gone[2]).any():
            fixed[(i, 2)] = (axes[i, 2] & gone[2], S0[row, i].copy())
        if lo is None and not later[i]:
            alive[i] = False
            continue
        if lo is not None:
            start[i], stop[i] = (min(lo, ends[0]), max(hi, ends[1])) if later[i] else (lo, hi)
        else:
            start[i], stop[i] = ends
        if tree.orders[i] and emptied.any() and not emptied.all() and not tree.up_down and not (S0[:, i] == 0.0).any():
            solve = _fbx_emptied_solve(tree, i, R0, flip, grid)
            apart = (level - solve + 180.0) % 360.0 - 180.0
            if (np.abs(apart[emptied]) > _FBX_KEY_TOLERANCE).any():
                tree.mixed[i] = (emptied, solve, level)

    # the merge: the grid again, the later layers over what the conversion
    # left of the first, each merged channel held outside the take's span
    if later.any():
        T, R, S = sample(grid)
    flip = _fbx_flips(tree, S)

    # the even test: the static pose, and the scale curves over the whole
    # take, so it never hangs on a clip's window; what a parent's world does
    # on the frames does not count, as in Maya
    moves  = (np.abs(S - S[:1]) > FBX_FLAT_CURVE).any(axis=(0, 2))
    climbs = {0: False}
    for i in sorted(need):
        climbs[i] = bool(moves[i]) or climbs.get(int(tree.parent[i]), False)

    bake  = [i for i in rows.tolist() if tree.inherit[i] != 1 or (tree.parent[i] > 0 and climbs[int(tree.parent[i])])]
    open_ = [i for i in rows.tolist() if tree.inherit[i] == 1 and tree.parent[i] > 0 and not climbs[int(tree.parent[i])]]
    if open_:
        rest = _fbx_scene_worlds(tree, sT, sR, sS, _fbx_chain(tree, tree.parent[open_]), False, True)
        even = {up: bool(_fbx_even(rest[up][:, :3, :3]).all()) for up in set(tree.parent[open_].tolist())}
        bake = sorted(bake + [i for i in open_ if not even[tree.parent[i]]])

    # the bakes
    chain     = _fbx_chain(tree, tree.parent[bake])
    moving    = [i for i in bake if alive[i]]
    spans     = spanned(grid)
    worlds    = _fbx_scene_worlds(tree, T, R, S, chain, True, False, spans) if moving else {}
    rest      = _fbx_scene_worlds(tree, sT, sR, sS, chain, True, True) if len(moving) < len(bake) else {}
    wholes    = np.floor(frames + _FBX_FRAME_SNAP)
    fractions = {}
    out       = {}
    for i in bake:
        if not alive[i]:
            out[i] = np.repeat(_fbx_bake_block(tree, sT, sR, sS, i, None, rest, True), count, axis=0)
            continue
        t0   = min(0.0, start[i])
        part = t0 - np.floor(t0 + _FBX_FRAME_SNAP)
        if part <= _FBX_FRAME_SNAP:
            block  = _fbx_bake_block(tree, T, R, S, i, flip, worlds, False, spans)
            high   = np.ceil(max(0.0, stop[i]) - _FBX_FRAME_SNAP)
            tau    = np.clip(wholes, min(0.0, np.floor(start[i] + _FBX_FRAME_SNAP)), high)
            out[i] = block[np.searchsorted(grid, tau, side="right") - 1]
            continue

        # a first key before 0 off a whole frame: whole frames from that key
        part = float(part)
        if part not in fractions:
            steps           = np.arange(begin, end + 2) + part
            blocks          = sample(steps)
            fractions[part] = blocks + [spanned(steps)]
            fractions[part].append(_fbx_scene_worlds(tree, *blocks, chain, True, False, fractions[part][3]))
        T2, R2, S2, spans2, worlds2 = fractions[part]
        block  = _fbx_bake_block(tree, T2, R2, S2, i, _fbx_flips(tree, S2), worlds2, False, spans2)
        steps  = np.clip(np.floor(frames - t0 + _FBX_FRAME_SNAP), 0, np.ceil(max(0.0, stop[i]) - t0 - _FBX_FRAME_SNAP))
        out[i] = block[(steps + np.floor(t0 + _FBX_FRAME_SNAP) - begin).astype(np.intp)]
    # the camera rule reads frame 0 of the grid, which always holds it; the
    # nodes above a mesh a bind pose places or a camera root's skinned mesh,
    # the start of the span of the file's active take, on this take's
    # curves, as Maya's import of this take does. Such a mesh holds its
    # world on frame 0 of the active take, which the sdk reads as the file
    # holds it where this take is another
    zero  = [values[int(np.searchsorted(grid, 0))] for values in (T, R, S)]
    first = None
    cams  = np.flatnonzero(tree.camera_skins).tolist()
    keys  = axes | merged[:, :, None]
    if other and cams:
        # a take other than the active one: a camera root's skinned mesh
        # reads frame 0 of this take alone, never a mesh a bind pose places
        alone       = copy.copy(tree)
        alone.binds = {}
        out         = _fbx_camera_skins(alone, *held, out, False, keys, zero)
        if not tree.binds:
            return out
        tree              = copy.copy(tree)
        tree.camera_skins = np.zeros(len(tree.parent), dtype=bool)
        cams              = []
    if (tree.binds or cams or late) and (at != 0.0 or other):
        start = zero
        if at != 0.0:
            row = np.flatnonzero(grid == at)
            if len(row):
                opening = [values[row[0]] for values in (T, R, S)]
            else:
                when   = np.array([at])
                blocks = sample(when, bool(later.any()))
                if not later.any():
                    hold(blocks, when)
                opening = [block[0] for block in blocks]
            above = _fbx_chain(tree, tree.parent[sorted(set(tree.binds).union(cams, late))])
            zero  = [values.copy() for values in zero]
            for values, there in zip(zero, opening):
                values[above] = there[above]

        # a mesh none of whose parents moves from one to the other keeps
        # its own channels
        moving = []
        for i in late:
            up = _fbx_chain(tree, [tree.parent[i]])
            if any(np.any(a[up] != b[up]) for a, b in zip(start, zero)):
                moving.append(i)
        late  = moving
        first = start if cams or late else None
    return _fbx_camera_skins(tree, *held, out, False, keys, zero, first, late)


def _fbx_has_curves(stack) -> bool:
    """whether an animation stack holds any curve node, with or without a curve

    The criteria have to be built here rather than at import: they match
    nothing unless an FbxManager already exists.
    """
    layers = FBX.FbxCriteria.ObjectType(FBX.FbxAnimLayer.ClassId)
    curves = FBX.FbxCriteria.ObjectType(FBX.FbxAnimCurveNode.ClassId)

    for index in range(stack.GetSrcObjectCount(layers)):
        layer = typed(stack.GetSrcObject(layers, index), FBX.FbxAnimLayer, FBX)
        if layer.GetSrcObjectCount(curves):
            return True

    return False


def _fbx_scale_factor(scene, scale_factor: Optional[float]) -> float:
    """what a loader multiplies a scene's lengths by: ``scale_factor`` when
    the caller gives one, otherwise the file's unit in centimeters, 1.0 for
    a file in cm and 100.0 for one in meters"""
    if scale_factor is not None:
        return float(scale_factor)
    return float(scene.GetGlobalSettings().GetSystemUnit().GetScaleFactor())


# a child of the scene root scaled evenly within this fraction of 1/s, s the
# file's unit in cm, holds that unit (_fbx_units)
_FBX_UNIT_BAND = 1e-9


class _FbxUnits:
    """what a read multiplies a scene's lengths by (:func:`_fbx_units`):
    ``factor``, the file's unit in cm or the caller's number; ``inner``,
    the unique ids of the nodes whose own space holds cm already, each unit
    root and every node under one; ``roots``, the unit roots'; and
    ``reset``, ``{unique id: (3,) scale}``, the nodes whose scale holds the
    unit, each unit root and every node under one that does not inherit its
    parent's scale, with what that scale is divided by, the root's own
    scale"""

    __slots__ = ("factor", "inner", "roots", "reset")

    def __init__(self, factor: float, inner=frozenset(), roots=frozenset(), reset=None):
        self.factor = float(factor)
        self.inner  = inner
        self.roots  = roots
        self.reset  = {} if reset is None else reset

    def space(self, node) -> float:
        """what the lengths ``node``'s own space holds, its children's
        translates and a mesh's points, are multiplied by: 1 inside a unit
        root, the factor elsewhere"""
        return 1.0 if self.inner and node.GetUniqueID() in self.inner else self.factor


def _fbx_units(scene, scale_factor: Optional[float], sdk=None) -> _FbxUnits:
    """the :class:`_FbxUnits` a loader reads ``scene`` with, for the
    ``scale_factor`` it was given (:func:`_fbx_scale_factor`)

    The sdk's ``FbxSystemUnit.ConvertScene`` and Maya's unit converting
    export (``FBXExportConvertUnitString``) write a scene in another unit
    without converting its values: they multiply by 1/s, s the cm one unit
    of the new file holds, the scale of each child of the scene root and of
    every node that does not inherit its parent's scale (``eInheritRrs``, a
    joint's segment scale compensate), the curves of each take's first
    layer with it. They convert each child of the scene root's translate
    and pivots, its translate curves on that first layer, and every matrix
    of the bind poses and the skin clusters as a world matrix, and leave
    every other value as it was, in cm for a Maya scene: the meshes'
    points, the translates under the roots, the curves of every later
    layer. (Under the sdk and Maya 2025.)

    So with ``scale_factor`` None a child of the scene root whose scale is
    1/s on all three axes, within :data:`_FBX_UNIT_BAND` of it, holds the
    file's unit, a unit root: its own translate is in the file's unit, every
    length under it already in cm, and its scale, and that of each node
    under it that does not inherit its parent's scale, is divided by the
    root's own, so the root's is 1. A file only labelled in a unit, its
    values in that unit, holds no unit root and has every length multiplied
    by s; so does a root the export found scaled other than 1, and a number
    given for ``scale_factor`` reads none at all. The one risk: a root whose
    own scale is exactly 1/s is read as the unit, and every node under it
    that does not inherit its parent's scale as holding it too. ``sdk`` is
    the fbx module the scene was read with, this module's by default.
    """
    factor = _fbx_scale_factor(scene, scale_factor)
    if scale_factor is not None or factor == 1.0:
        return _FbxUnits(factor)

    sdk   = FBX if sdk is None else sdk
    rrs   = _fbx_enum(sdk.FbxTransform, "EInheritType", "eInheritRrs")
    inner = set()
    roots = set()
    reset = {}
    top   = scene.GetRootNode()
    for index in range(top.GetChildCount()):
        root  = top.GetChild(index)
        scale = np.array(tuple(root.LclScaling.Get())[:3], dtype=float)
        if not np.all(np.abs(scale * factor - 1.0) <= _FBX_UNIT_BAND):
            continue

        # fbx lets two nodes share a name, and the binding's == holds for
        # any two: a node is known by its unique id
        stack = [root]
        while stack:
            node = stack.pop()
            uid  = node.GetUniqueID()
            inner.add(uid)
            if node.GetTransformationInheritType() == rrs:
                reset[uid] = scale
            stack.extend(node.GetChild(i) for i in range(node.GetChildCount()))
        roots.add(root.GetUniqueID())
        reset[root.GetUniqueID()] = scale

    return _FbxUnits(factor, frozenset(inner), frozenset(roots), reset)


def _fbx_check_axis_system(axis_system) -> None:
    """refuses an ``axis_system`` the fbx loaders don't know"""
    if not (axis_system is None or (isinstance(axis_system, str) and axis_system == "maya_y_up")):
        raise ValueError(f"axis_system must be 'maya_y_up' or None, got {axis_system!r}")


def _fbx_axis_turn(scene, axis_system, filename, sdk=None) -> Optional[np.ndarray]:
    """the (3, 3) rotation from a scene's axes to ``axis_system``'s, its rows
    the file's x, y and z in Maya's Y-up; None when there is nothing to turn:
    ``axis_system`` None, or a file already in Maya's Y-up

    Derived from the file's ``FbxAxisSystem``: its up vector goes to Maya's
    y, its front vector to z, and the third axis, up x front in a right
    handed system, to x. That is the turn ``FbxAxisSystem.MayaYUp
    .ConvertScene`` gives a scene, measured on all 24 right handed axis
    systems a file can hold. Maya's FBX importer gives the same turn to the
    16 whose up axis is x or z, and none to the 8 whose up axis is y, either
    way up: it leaves those in their own axes. A left handed one raises
    ValueError: no rotation takes it to Maya's axes, only a mirror would.
    ``sdk`` is the fbx module the scene was read with, this module's by
    default.
    """
    if axis_system is None:
        return None

    up_axis, up_sign, front_axis, front_sign, right = _fbx_scene_axes(scene, sdk)
    if not right:
        # the remedy names load_fbx; load(), which passes axis_system on to
        # it, reads the file that way too
        raise ValueError(
            f"{filename!r} is in a left handed axis system, which no rotation turns "
            "into Maya's Y-up (it takes a mirror); load it with "
            "load_fbx(filename, axis_system=None) to keep the file's own axes"
        )

    upward              = np.zeros(3)
    forward             = np.zeros(3)
    upward[up_axis]     = float(up_sign)
    forward[front_axis] = float(front_sign)

    turn = np.array([np.cross(upward, forward), upward, forward]).T
    return None if np.array_equal(turn, np.eye(3)) else turn


def _fbx_scene_axes(scene, sdk=None) -> tuple:
    """a scene's axis system, ``(up axis, up sign, front axis, front sign,
    right handed)``, the axes 0, 1 and 2 for x, y and z and the signs 1 or
    -1, as its ``FbxAxisSystem`` holds them. ``sdk`` is the fbx module the
    scene was read with, this module's by default."""
    sdk  = FBX if sdk is None else sdk
    axes = scene.GetGlobalSettings().GetAxisSystem()

    # the up vector is x, y or z (1, 2, 3), the front vector the first or the
    # second of the other two (parity even 1, odd 2), each with its sign
    up, up_sign = axes.GetUpVector()
    front, front_sign = axes.GetFrontVector()
    up_axis    = int(getattr(up, "value", up)) - 1
    others     = [axis for axis in range(3) if axis != up_axis]
    front_axis = others[int(getattr(front, "value", front)) - 1]
    left       = _fbx_enum(sdk.FbxAxisSystem, "ECoordSystem", "eLeftHanded")
    return (
        up_axis,
        1 if up_sign > 0 else -1,
        front_axis,
        1 if front_sign > 0 else -1,
        axes.GetCoorSystem() != left,
    )


def _fbx_turn_roots(turn, joints, orders, translate, rotate, joint_orient) -> tuple:
    """(F, r, 3) channels of a scene's roots with ``turn`` put on them, every
    frame at once: each root's world matrix becomes its world times ``turn``

    ``joints`` (r,) says which roots are joints and ``orders`` (r,) gives each
    one's rotate order. A joint takes the turn in its joint orient, JO turn,
    and keeps its rotate, so its curves are not solved again; any other root,
    which the walk reads without a joint orient, has its rotate solved again
    for R turn in its own rotate order, through euler_filter along the
    frames, frame 0 as solved. Every root's translate turns with it. Hands
    back new (translate, rotate, joint_orient).
    """
    joints       = np.asarray(joints, dtype=bool)
    orders       = np.asarray(orders, dtype=np.intp)
    frames       = len(translate)
    translate    = np.asarray(translate, dtype=float) @ turn + 0.0
    rotate       = np.array(rotate, dtype=float)
    joint_orient = np.array(joint_orient, dtype=float)

    # joint orient is xyz, a rotate in the node's own order
    for chosen, block, axes in (
        (joints, joint_orient, np.zeros(len(orders), dtype=np.intp)),
        (~joints, rotate, orders),
    ):
        if not chosen.any():
            continue

        order               = np.tile(axes[chosen], frames)
        matrices            = euler_to_matrix(np.radians(block[:, chosen].reshape(-1, 3)), order)
        matrices[:, :3, :3] = matrices[:, :3, :3] @ turn
        solved              = np.degrees(matrix_to_euler(matrices, order)).reshape(frames, -1, 3)
        block[:, chosen]    = _filtered(solved, axes[chosen]) + 0.0

    return translate, rotate, joint_orient


def _fbx_turn_walk(hierarchy_data: dict, turn) -> None:
    """puts ``turn`` on the roots of the dicts :func:`_walk_fbx` read, in
    place: :func:`_fbx_turn_roots` on their static values"""
    roots = [data for data in hierarchy_data.values() if "parent_uuid" not in data]
    if not roots:
        return

    joints = [data["node_type"] == "joint" for data in roots]
    orders = [data["rotate_order"] for data in roots]
    channels = [
        np.array([[data.get(channel, np.zeros(3)) for data in roots]], dtype=float)
        for channel in ("translate", "rotate", "joint_orient")
    ]
    translate, rotate, joint_orient = _fbx_turn_roots(turn, joints, orders, *channels)

    for i, data in enumerate(roots):
        data["translate"] = translate[0, i]
        data["rotate"]    = rotate[0, i]
        if joints[i]:
            data["joint_orient"] = joint_orient[0, i]


def _fbx_check_pose(pose) -> None:
    """refuses a ``pose`` HierarchyData.load_fbx doesn't know"""
    if not (isinstance(pose, str) and pose in ("node", "bind")):
        raise ValueError(f"pose must be 'node' or 'bind', got {pose!r}")


# two bind poses that list one node agree on it when their matrices are this
# close: one export writes both from one scene state
_FBX_BIND_AGREE = 1e-6


def _fbx_mesh_binds(scene, tree: _FbxTree, units: _FbxUnits) -> tuple:
    """``({position: (matrix, anchor, posed, locked)}, held, listed)``: each
    mesh of ``tree`` the first bind pose that lists it lists, that pose's
    (4, 4) matrix, in cm as :func:`_fbx_bind_matrices` reads one, a local
    one read as a world (Maya's import does), a singular one left out;
    ``anchor`` the nearest node above the mesh that pose lists, root or
    not, -1 for none, and ``posed`` its matrix there; ``locked`` (3, 3) the
    members of its translate, rotate and scale the file locks. A skinned
    mesh no bind pose lists under one a bind pose lists holds None for its
    matrix. ``held`` whether the file holds any bind pose, ``listed`` whether
    one lists a mesh"""
    mesh      = _fbx_enum(FBX.FbxNodeAttribute, "EType", "eMesh")
    skin_kind = _fbx_enum(FBX.FbxDeformer, "EDeformerType", "eSkin")
    members   = [_fbx_enum(FBX.FbxPropertyFlags, "EFlags", "eLockedMember%d" % k) for k in range(3)]

    def locks(i: int) -> np.ndarray:
        """(3, 3) which members of the node's translate, rotate and scale
        the file locks, which Maya's import leaves at their own values"""
        node = tree.nodes[i]
        return np.array(
            [[bool(prop.GetFlag(member)) for member in members] for prop in (node.LclTranslation, node.LclRotation, node.LclScaling)]
        )

    positions = {node.GetUniqueID(): position for position, node in enumerate(tree.nodes)}
    inner     = np.array([uid in units.inner for uid in positions], dtype=bool)
    poses     = []
    held      = False
    listed    = False
    for index in range(scene.GetPoseCount()):
        pose = typed(scene.GetPose(index), FBX.FbxPose, FBX)
        if not pose.IsBindPose():
            continue
        held    = True
        entries = {}
        for k in range(pose.GetCount()):
            node      = typed(pose.GetNode(k), FBX.FbxNode, FBX)
            attribute = None if node is None else node.GetNodeAttribute()
            if attribute is not None and attribute.GetAttributeType() == mesh:
                listed = True
            position = None if node is None else positions.get(node.GetUniqueID())
            if position is None or position in entries:
                continue
            source = pose.GetMatrix(k)
            matrix = np.array([[source.Get(r, c) for c in range(4)] for r in range(4)])
            if inner[position]:
                matrix[:, :3] *= units.factor
            else:
                matrix[3, :3] *= units.factor
            # an entry with a row of zeros places nothing, as Maya's import
            # reads NaN there: the node keeps its own channels; a singular
            # one with no such row Maya places, the rows' lengths and the
            # solve of the rows at length 1, its sign the determinant's
            if not np.isfinite(matrix).all() or (np.linalg.norm(matrix[:3, :3], axis=-1) == 0.0).any():
                continue
            entries[position] = matrix
        if entries:
            poses.append(entries)
    if not poses:
        return {}, held, listed

    meshes, skinned = set(), set()
    for position, node in enumerate(tree.nodes):
        attribute = node.GetNodeAttribute() if position > 0 else None
        if attribute is not None and attribute.GetAttributeType() == mesh:
            meshes.add(position)
            attribute = typed(attribute, FBX.FbxMesh, FBX)
            if any(
                typed(attribute.GetDeformer(k, skin_kind), FBX.FbxSkin, FBX).GetClusterCount() > 0
                for k in range(attribute.GetDeformerCount(skin_kind))
            ):
                skinned.add(position)

    binds = {}
    for i in sorted(meshes):
        entries = next((entries for entries in poses if i in entries), None)
        if entries is None:
            continue
        anchor, posed = -1, None
        j = int(tree.parent[i])
        while j > 0:
            if j in entries:
                anchor, posed = j, entries[j]
                break
            j = int(tree.parent[j])
        binds[i] = (entries[i], anchor, posed, locks(i))

    # a skinned mesh no bind pose lists under one a bind pose lists keeps
    # the world it holds without the poses, wherever that mesh goes
    for i in sorted(skinned - set(binds)):
        j = int(tree.parent[i])
        while j > 0 and j not in binds:
            j = int(tree.parent[j])
        if j > 0:
            binds[i] = (None, -1, None, locks(i))
    return binds, held, listed


def _fbx_bind_matrices(scene, tree: _FbxTree, units: _FbxUnits, filename) -> dict:
    """``{position: (matrix, local)}`` of each node of ``tree`` (the nodes
    :func:`_walk_fbx` kept and every node above one) that a bind pose
    lists: the pose's (4, 4) matrix, row vectors, in cm (``units``,
    :func:`_fbx_units`), and whether the pose holds it local to the parent
    rather than as the world

    A matrix's translation is multiplied by the unit, and on a node inside
    a unit root its 3x3 too: the export scales every matrix of a pose by
    1/s, the world of a node it scaled by 1/s with it.

    A bind pose is an ``FbxPose`` whose ``IsBindPose()`` is true. When two
    list one node the first wins, and a later one more than
    :data:`_FBX_BIND_AGREE` off it, in the loaded unit, warns, naming the
    node. Raises ValueError when no bind pose lists a node of ``tree``: a
    pose that lists a node above the kept ones, and none of them, puts them
    at its bind (:func:`_fbx_kept_binds`).
    """
    positions = {node.GetUniqueID(): position for position, node in enumerate(tree.nodes)}
    inner     = np.array([uid in units.inner for uid in positions], dtype=bool)
    found     = {}  # position: (matrix, local, the pose's name)
    for index in range(scene.GetPoseCount()):
        pose = typed(scene.GetPose(index), FBX.FbxPose, FBX)
        if not pose.IsBindPose():
            continue

        for k in range(pose.GetCount()):
            node     = typed(pose.GetNode(k), FBX.FbxNode, FBX)
            position = None if node is None else positions.get(node.GetUniqueID())
            if position is None:
                continue

            source = pose.GetMatrix(k)
            matrix = np.array([[source.Get(r, c) for c in range(4)] for r in range(4)])
            local  = bool(pose.IsLocalMatrix(k))
            if inner[position]:
                matrix[:, :3] *= units.factor
            else:
                matrix[3, :3] *= units.factor
            if position not in found:
                found[position] = (matrix, local, pose.GetName())
                continue

            # a local matrix and a world one can't be held side by side
            first, held, name = found[position]
            gap = float(np.abs(matrix - first).max())
            if local == held and gap > _FBX_BIND_AGREE:
                warnings.warn(
                    f"{filename!r}: bind poses {name!r} and {pose.GetName()!r} disagree on "
                    f"{node.GetName()!r} by {gap:.3g}; the first, {name!r}, is read"
                )

    if not found:
        raise ValueError(
            f"{filename!r} holds no bind pose that lists a node the read keeps or one above it; "
            "pose='node' reads the nodes' own values"
        )
    return {position: (matrix, local) for position, (matrix, local, _) in found.items()}


def _fbx_kept_binds(tree: _FbxTree, listed: dict, uuids: list) -> dict:
    """``{uuid: (matrix, local)}`` of the kept nodes for
    :func:`_fbx_pose_binds`, from ``listed``, what :func:`_fbx_bind_matrices`
    read, ``uuids`` the kept nodes' uuids by column

    A kept node a bind pose lists takes its bind, as before. A dropped node
    one lists is folded in at its bind, the way it would be read if it were
    kept: a kept node no pose lists that sits under it, with no kept node a
    pose lists between them, takes the world the whole tree gives it, every
    node of it kept, each node a pose lists at its bind and every other at
    its own values under its parent (a joint compensating its parent's
    scale as the bind leaves that scale). The other kept nodes are left to
    that same rule as :func:`_fbx_pose_binds` applies it. The matrices are
    in the file's axes.
    """
    kept = tree.kept
    out  = {uuids[kept[p]]: entry for p, entry in listed.items() if kept[p] >= 0}

    # the kept nodes a listed dropped node moves: under one, with no kept
    # node a pose lists between them
    over = np.zeros(len(kept), dtype=bool)
    for p, up in enumerate(tree.parent.tolist()):
        if up >= 0:
            over[p] = (up in listed and kept[up] < 0) or (bool(over[up]) and up not in listed)
    moved = [p for p in np.flatnonzero(over & (kept >= 0)).tolist() if p not in listed]
    if not moved:
        return out

    # the whole tree, every node of it kept, so the fold folds into each one
    # only what its own channels can't hold
    whole = _FbxTree()
    for name in _FbxTree.__slots__:
        setattr(whole, name, getattr(tree, name))
    whole.kept    = np.arange(len(kept), dtype=np.intp)
    whole.columns = whole.kept
    whole.above   = tree.parent
    translate, rotate, scale, joint_orient, _, shear, axes = _fbx_fold(
        whole,
        tree.translate[None],
        tree.rotate[None],
        tree.scale[None],
        _fbx_static_bakes(tree),
    )

    ids  = [generate_uuid() for _ in range(len(kept))]
    data = {}
    for p, up in enumerate(tree.parent.tolist()):
        node = {
            "name":         f"node{p}",
            "uuid":         ids[p],
            "rotate_order": int(tree.orders[p]),
            "translate":    translate[0, p],
            "rotate":       rotate[0, p],
            "scale":        scale[0, p],
            "shear":        shear[0, p],
            "node_type":    "joint" if tree.joint[p] else "transform",
        }
        if up >= 0:
            node["parent_uuid"] = ids[up]
        node["joint_orient"] = joint_orient[0, p]
        node["rotate_axis"]  = axes[p]
        if tree.joint[p]:
            node["segment_scale_compensate"] = bool(tree.compensate[p])
        data[ids[p]] = node

    # only the binds above a moved node say where it goes
    needed = set()
    for p in moved:
        while p >= 0 and p not in needed:
            needed.add(p)
            p = int(tree.parent[p])
    rig = HierarchyData.from_dict(data)
    _fbx_pose_binds(rig, {ids[p]: entry for p, entry in listed.items() if p in needed}, None)

    for p in moved:
        out[uuids[kept[p]]] = (np.asarray(rig[f"node{p}"].world_matrix), False)
    return out


# the channels a bind pose's matrix can rewrite
_FBX_BIND_CHANNELS = ("translate", "rotate", "scale", "shear")


def _fbx_pose_binds(rig, binds: dict, turn) -> None:
    """puts each node of ``rig`` that ``binds`` lists (:func:`_fbx_bind_matrices`)
    at its bind matrix, in place

    The matrix is the node's world in the file, times ``turn``, as the read
    turns every world; one the pose holds local to the parent is composed
    with the parent's world, as the read gives it, or with ``turn`` on a
    root. The world matrices are written parents first, so a node no bind
    pose lists keeps its own values under its parent's bind. Each write
    solves scale, rotate (in the node's rotate order), translate and, on a
    node that is no joint, shear, the rotate axis and joint orient kept; a
    node the matrix leaves where it is keeps its own values.
    """
    K = np.eye(4)
    if turn is not None:
        K[:3, :3] = turn

    for index in rig._parent_first():
        node  = rig.list[index]
        entry = binds.get(node.uuid)
        if entry is None:
            continue

        matrix, local = entry
        parent            = node.get_parent() if local else None
        before            = [np.array(getattr(node, name)) for name in _FBX_BIND_CHANNELS]
        node.world_matrix = matrix @ (K if parent is None else parent.world_matrix)

        # what the bind works out holds no -0.0: a file holds the value
        for name, was in zip(_FBX_BIND_CHANNELS, before):
            now = np.asarray(getattr(node, name))
            if now.tobytes() != was.tobytes():
                setattr(node, name, now + 0.0)


def _fbx_frame_rate(mode) -> float:
    """frames per second for a time mode, an ``FbxTime.EMode`` or its number,
    or 0.0 if the sdk cannot say: for a number past its modes, and for
    eCustom, whose rate is the file's own ``CustomFrameRate``
    (``GetFrameRate(eCustom)`` hands back 12.5 whatever the file holds)"""
    number = mode if isinstance(mode, int) else int(getattr(mode, "value", mode))
    custom = _fbx_enum(FBX.FbxTime, "EMode", "eCustom")
    count  = _fbx_enum(FBX.FbxTime, "EMode", "eModesCount")
    if number == int(getattr(custom, "value", custom)) or not 0 <= number < int(getattr(count, "value", count)):
        return 0.0
    if isinstance(mode, int):
        mode = FBX.FbxTime.EMode(number)
    rate = float(FBX.FbxTime.GetFrameRate(mode))
    if rate > 0.0:
        return rate

    # the sdk reports eFrames30Drop as 0.0 even though it names the same rate
    # as eNTSCDropFrame, which it reports correctly
    if mode == _fbx_enum(FBX.FbxTime, "EMode", "eFrames30Drop"):
        return float(
            FBX.FbxTime.GetFrameRate(_fbx_enum(FBX.FbxTime, "EMode", "eNTSCDropFrame"))
        )

    return 0.0


# curves x frames entries one batch of fbx curves is evaluated over: a few
# arrays that size are alive at once, so a long take goes a batch at a time
_FBX_SAMPLE_BUDGET = 2**22


def _fbx_ticks_per_second() -> int:
    """the sdk's time unit: ``FbxTime`` counts in ticks, and how many make a
    second depends on the sdk version"""
    second = FBX.FbxTime()
    second.SetSecondDouble(1.0)
    return int(second.Get())


# a time this close to a whole frame, in frames, is that frame: the float
# noise in a take's span or in a key's time adds no frame to a clip
_FBX_FRAME_SNAP = 1e-6


def _fbx_whole_frames(ticks, fps: float, per_second: int) -> np.ndarray:
    """fbx times, in ticks, as frames at ``fps``, each within
    :data:`_FBX_FRAME_SNAP` of a whole frame put on it"""
    frames  = np.asarray(ticks, dtype=np.float64) * float(fps) / float(per_second)
    nearest = np.round(frames)
    return np.where(np.abs(frames - nearest) <= _FBX_FRAME_SNAP, nearest, frames)


def _fbx_key_ticks(stack) -> Optional[tuple]:
    """the first and the last key time, in ticks, over every curve on every
    layer of a take, None for a take that holds no key

    A curve keeps its keys in time order, so its first and last keys are its
    ends.
    """
    layers      = FBX.FbxCriteria.ObjectType(FBX.FbxAnimLayer.ClassId)
    curve_nodes = FBX.FbxCriteria.ObjectType(FBX.FbxAnimCurveNode.ClassId)

    first, last = None, None
    for i in range(stack.GetSrcObjectCount(layers)):
        layer = typed(stack.GetSrcObject(layers, i), FBX.FbxAnimLayer, FBX)
        for j in range(layer.GetSrcObjectCount(curve_nodes)):
            curve_node = typed(layer.GetSrcObject(curve_nodes, j), FBX.FbxAnimCurveNode, FBX)
            for channel in range(curve_node.GetChannelsCount()):
                for k in range(curve_node.GetCurveCount(channel)):
                    curve = typed(curve_node.GetCurve(channel, k), FBX.FbxAnimCurve, FBX)
                    count = curve.KeyGetCount() if curve is not None else 0
                    if not count:
                        continue
                    lo    = int(curve.KeyGetTime(0).Get())
                    hi    = int(curve.KeyGetTime(count - 1).Get())
                    first = lo if first is None else min(first, lo)
                    last  = hi if last is None else max(last, hi)

    return None if first is None else (first, last)


def _fbx_ticks(seconds, per_second: int) -> np.ndarray:
    """times in seconds as fbx ticks, rounded the way ``FbxTime.SetSecondDouble``
    rounds them

    That is toward zero once the product is pushed 0.005 of a tick away from
    zero, which no plain rounding reproduces. It is what lands a frame time a
    hair short of a whole tick on that tick, so keys baked on frames are hit
    exactly. Checked against the sdk on 75,000 times, negative ones included.
    """
    scaled = np.asarray(seconds, dtype=np.float64) * float(per_second)
    return np.trunc(scaled + np.copysign(0.005, scaled)).astype(np.int64)


# the extrapolation count at which keep slope carries the end key's slope
# on rather than holding the key, as any other count does: the one Maya
# writes for every infinity it exports
_FBX_KEEP_SLOPE_ON = 2**32 - 1


def _fbx_agrees_past(curve, tick: int, expected: float) -> bool:
    """whether the sdk's own evaluation of ``curve`` at ``tick``, past its
    keys, is ``expected``: the check on the keep slope model, which another
    sdk need not follow"""
    time = FBX.FbxTime()
    time.Set(int(tick))
    got = curve.Evaluate(time)
    got = got[0] if isinstance(got, tuple) else got
    return float(got) == float(expected)


def _fbx_extrapolated(ticks, first: int, last: int, before, after) -> tuple:
    """the tick inside a curve's keys, ``first`` to ``last``, that the sdk
    reads for each of ``ticks``, the tick itself between them, the number of
    periods each one's value is shifted by, and whether the sdk reads it as 0

    ``before`` and ``after`` are ``(kind, count)``, the curve's pre and post
    extrapolation, each ``"repeat"``, ``"mirror"``, ``"offset"``, ``"zero"``
    or None for the end key's value. A repetition reads the keys again,
    period after period, a mirror reads them forward and backward in turn;
    past ``count`` periods the end key's value holds. Worked out in whole
    ticks, as the sdk reads them: a tick exactly a whole number of periods
    past the last key starts the next period, one as far before the first
    key ends the previous one.

    ``"offset"`` is a repetition that climbs (the sdk's relative repetition,
    Maya's cycle with offset): a tick ``n`` periods away reads the keys as a
    repetition does, its value shifted by ``n`` times the last key's value
    less the first's, ``-n`` before the keys; past ``count`` periods the end
    key holds, shifted ``count`` times. The shifts come back as the second
    array, 0 for every tick no offset moves.

    ``"zero"`` is how the sdk reads an extrapolation number it does not
    know: 0 for ``count`` periods, then the end key. The third array flags
    the ticks it reads as 0.
    """
    ticks   = np.asarray(ticks, dtype=np.int64)
    out     = np.clip(ticks, first, last)
    periods = np.zeros(len(ticks), dtype=np.int64)
    zeroed  = np.zeros(len(ticks), dtype=bool)
    span    = last - first
    if span <= 0:
        return out, periods, zeroed

    for side, (kind, count) in (("before", before), ("after", after)):
        if kind is None or count < 1:
            continue
        rows = np.flatnonzero(ticks < first if side == "before" else ticks > last)
        if not len(rows):
            continue

        reach  = first - ticks[rows] if side == "before" else ticks[rows] - last
        period = reach // span + 1            # 1 for the period next to the keys
        offset = reach - (period - 1) * span  # 0 <= offset < span
        if side == "before":
            # read back from the last key, or, mirrored, forward from the first
            ahead = first + offset
            back  = last - offset
            held  = first
        else:
            ahead = last - offset
            back  = first + offset
            held  = last
        if kind == "mirror":
            u = np.where(period % 2 == 1, ahead, back)
        else:
            u = back
        out[rows] = np.where(period <= count, u, held)
        if kind == "offset":
            periods[rows] = np.minimum(period, count) * (-1 if side == "before" else 1)
        if kind == "zero":
            out[rows]    = held
            zeroed[rows] = period <= count
    return out, periods, zeroed


def _fbx_sample_curves(curves, ticks, per_second: int) -> np.ndarray:
    """fbx animation curves evaluated on a grid of ticks, every frame at once,
    as (curves, frames) values

    :func:`_fbx_sample_span` evaluates the grid; a curve that repeats or
    mirrors past its keys is evaluated again where the extrapolation sends
    each tick (:func:`_fbx_extrapolated`), every curve sent the same way in
    one more batch. A side of it that does not repeat keeps what the first
    pass gave it: the end key, or a keep slope carried on.
    """
    ticks = np.asarray(ticks, dtype=np.int64)
    values, extrapolated = _fbx_sample_span(curves, ticks, per_second)

    groups = {}
    for row, (spec, ends) in extrapolated.items():
        groups.setdefault(spec, []).append((row, ends))

    for (first, last, before, after), members in groups.items():
        rows = [row for row, _ in members]
        read, periods, zeroed = _fbx_extrapolated(ticks, first, last, before, after)
        grid, back = np.unique(read, return_inverse=True)
        again   = _fbx_sample_curves([curves[r] for r in rows], grid, per_second)[:, back]
        shifted = np.flatnonzero(periods)
        if len(shifted):
            # an offset repetition climbs by the last key less the first a
            # period, added in single precision as the sdk adds it
            ends              = np.array([pair for _, pair in members], dtype=np.float32)
            rise              = (ends[:, 1] - ends[:, 0])[:, None]
            climbed           = again[:, shifted].astype(np.float32) + periods[shifted].astype(np.float32) * rise
            again[:, shifted] = climbed
        again[:, zeroed] = 0.0
        kept             = ((ticks < first) & (before[0] is None)) | ((ticks > last) & (after[0] is None))
        values[rows]     = np.where(kept, values[rows], again)
    return values


def _fbx_sample_span(curves, ticks, per_second: int):
    """fbx animation curves evaluated on a grid of ticks, every frame at once

    Each curve's key times and values are read once; derivatives, weights and
    interpolation only for the keys that start a span some grid tick falls
    strictly inside, which is none at all for a take baked on its frames.
    The sdk has no batch evaluator, and reading a key costs a fraction of
    the few microseconds one ``EvaluateLocal*`` call costs.

    Hands back ``values`` (curves, frames) and ``extrapolated``: for each
    curve that repeats, mirrors or climbs past its keys where some tick
    falls, its row, ``(first key, last key, (kind, count) before, (kind,
    count) after)`` and its first and last key values, for
    :func:`_fbx_sample_curves` to evaluate again.

    The sdk's own evaluation, as measured against ``EvaluateLocalTranslation``:

    - on a key's tick, that key's value, whatever its interpolation;
    - before the first key and after the last, the end key's value, unless
      the curve repeats, mirrors or repeats with an offset there, for as
      many periods as its count says (:func:`_fbx_extrapolated`). An
      extrapolation number the sdk does not know reads as 0 for as many
      periods. Keep slope holds the end key's value too, unless its count is
      2**32 - 1 (:data:`_FBX_KEEP_SLOPE_ON`, the count Maya writes): then
      the end key's value carries on along its slope, the first key's left
      derivative before the keys and the last key's right one after them,
      the product rounded to single precision and added in it, as the sdk
      adds it. The curve's own ``Evaluate`` at the frame farthest past its
      keys checks that, once a curve and side, and an sdk that evaluates it
      otherwise is refused with a ValueError rather than sampled frame by
      frame;
    - between two keys, by the first key's interpolation. Constant holds its
      value, or the next key's under ``eConstantNext``. Linear blends the
      two. Cubic is a bezier whose handles sit ``weight * span`` along the
      key's right derivative and the next key's left one. ``KeyGet*Derivative``
      already resolves auto, tcb, clamped and broken tangents; tangent
      velocity changes nothing. An unweighted handle sits at a third, which
      makes the bezier a hermite; a weighted one needs its time solved, done
      here by bisection. An interpolation the sdk does not know (a file can
      carry one, read back as 0) gives 0, as the sdk gives it.

    The sdk works in single precision between keys, so values there agree to
    its rounding rather than to the bit, a few times 1e-6 of the curve's
    range at most, but on a weighted span whose two handles crowd one end:
    one weight at most about 0.01 and the other about 0.88 or more, the
    smaller the one, the lower the other can be (the sdk holds a weight to
    0.0001 at least and 0.99 at most). There the sdk's own solve for the
    bezier's time stops short of the exact time solved here, by up to 2e-5
    of the curve's range at weights 0.01 and 0.99, 3e-5 at 0.0001 and 0.88,
    4e-4 at 0.0001 and 0.89, 3e-3 at 0.0001 and 0.9 and 0.55 at 0.0001 and
    0.99. Maya's own import of such a span gives the values solved here, to
    a few times 1e-15 of the range, and they are kept: on a crowded span the
    loader follows Maya, not the sdk. On keys they are the same values.
    """
    constant, linear, cubic = 0, 1, 2
    interpolation = [
        (_fbx_enum(FBX.FbxAnimCurveDef, "EInterpolationType", name), code)
        for name, code in (
            ("eInterpolationConstant", constant),
            ("eInterpolationLinear", linear),
            ("eInterpolationCubic", cubic),
        )
    ]
    # how a curve goes on past its keys, by the sdk's number for it, which a
    # file carries: these bindings leave relative repetition (5) unnamed, and
    # a file can carry a number the sdk does not know
    def number(member) -> int:
        return int(getattr(member, "value", member))

    extrapolation = "EExtrapolationType"
    flat_past     = number(_fbx_enum(FBX.FbxAnimCurve, extrapolation, "eConstant"))
    slope_past    = number(_fbx_enum(FBX.FbxAnimCurve, extrapolation, "eKeepSlope"))
    repetition    = number(_fbx_enum(FBX.FbxAnimCurve, extrapolation, "eRepetition"))
    mirror        = number(_fbx_enum(FBX.FbxAnimCurve, extrapolation, "eMirrorRepetition"))
    repeats       = {repetition: "repeat", mirror: "mirror", 5: "offset"}
    next_key      = _fbx_enum(FBX.FbxAnimCurveDef, "EConstantMode", "eConstantNext")

    ticks  = np.asarray(ticks, dtype=np.int64)
    counts = np.array([curve.KeyGetCount() for curve in curves], dtype=np.int64)
    starts = np.cumsum(counts) - counts
    owner  = np.repeat(np.arange(len(curves)), counts)

    # one sdk call per key and field, looped in C by map() and np.fromiter
    tick_of = FBX.FbxTime.Get
    pairs   = list(zip(curves, counts.tolist()))
    when = np.concatenate(
        [
            np.fromiter(map(tick_of, map(curve.KeyGetTime, range(count))), np.int64, count)
            for curve, count in pairs
        ]
    )
    value = np.concatenate(
        [np.fromiter(map(curve.KeyGetValue, range(count)), np.float64, count) for curve, count in pairs]
    )

    # the last key at or before each grid tick, for every curve at once. Each
    # key goes in the cell of the first grid tick at or after it, the last
    # key of a cell wins, and a running maximum along each curve's row hands
    # every later tick the latest key behind it; -1 is before the first key
    width             = len(ticks) + 1
    cell              = owner * width + np.searchsorted(ticks, when, side="left")
    wins              = np.append(cell[1:] != cell[:-1], True)
    index             = np.full(len(curves) * width, -1, dtype=np.int64)
    index[cell[wins]] = np.flatnonzero(wins)
    index             = np.maximum.accumulate(index.reshape(len(curves), width), axis=1)[:, :-1]

    first   = starts[:, None]
    last    = (starts + counts - 1)[:, None]
    before  = index < 0
    index   = np.maximum(index, first)
    on_key  = when[index] == ticks
    after   = (index == last) & ~on_key & ~before
    between = ~(before | on_key | after)

    # on a key it is that key, and either side of the keys the end key holds
    values = value[index]

    # past the keys: a curve that repeats, mirrors or climbs there is read
    # again where that sends each tick, and one extrapolated by a number the
    # sdk does not know reads 0 there; constant holds the end key's value,
    # and so does keep slope, or carries its slope on, once the curve's own
    # evaluation agrees
    extrapolated = {}
    edges        = np.flatnonzero(before.any(axis=1) | after.any(axis=1))
    for row in edges.tolist():
        curve = curves[row]
        ends  = (starts[row], starts[row] + counts[row] - 1)
        sides = []
        for past, kind, count, end, far in (
            (before[row], curve.GetPreExtrapolation(), curve.GetPreExtrapolationCount(), ends[0], 0),
            (after[row], curve.GetPostExtrapolation(), curve.GetPostExtrapolationCount(), ends[1], -1),
        ):
            sides.append((None, 0))
            kind = number(kind)
            if not past.any() or kind == flat_past:
                continue
            if kind == slope_past:
                beyond = np.flatnonzero(past)
                if count == _FBX_KEEP_SLOPE_ON:
                    # the end key's slope, in single precision as the sdk
                    # carries it on
                    if far == 0:
                        slope = curve.KeyGetLeftDerivative(0)
                    else:
                        slope = curve.KeyGetRightDerivative(int(counts[row]) - 1)
                    seconds             = (ticks[beyond] - when[end]) / per_second
                    values[row, beyond] = np.float32(value[end]) + (slope * seconds).astype(np.float32)

                # the frame farthest from the keys, where a slope would show most
                farthest = beyond[far]
                if not _fbx_agrees_past(curve, ticks[farthest], values[row, farthest]):
                    raise ValueError(
                        "this fbx sdk evaluates a keep slope curve past its keys "
                        "otherwise than load_fbx does: the sdk it was measured "
                        "against holds the end key, or carries its slope on "
                        "when the count is 2**32 - 1"
                    )
                continue
            sides[-1] = (repeats.get(kind, "zero"), count) if count > 0 else (None, 0)

        bounds = (int(when[ends[0]]), int(when[ends[1]]))
        if bounds[1] > bounds[0] and (sides[0][0] or sides[1][0]):
            extrapolated[row] = (bounds + tuple(sides), (value[ends[0]], value[ends[1]]))

    # the grid ticks strictly inside a span, as flat indexes into values
    inside = np.flatnonzero(between)
    if not len(inside):
        return values, extrapolated

    # each span's first key, read once however many grid ticks fall inside it
    at          = index.ravel()[inside]
    needed      = np.zeros(len(when), dtype=bool)
    needed[at]  = True
    key         = np.flatnonzero(needed)
    lookup      = np.zeros(len(when), dtype=np.intp)
    lookup[key] = np.arange(len(key))
    slot        = lookup[at]
    curve_of    = owner[key]
    local       = key - starts[curve_of]

    def read(getter, spans, step=0):
        """one sdk getter over the first key of ``spans`` (or the key ``step``
        after it), a C loop per curve: the spans are sorted, so each curve's
        are one run"""
        got   = []
        whose = curve_of[spans]
        keys  = (local[spans] + step).tolist()
        cuts  = (np.flatnonzero(np.diff(whose)) + 1).tolist()
        for lo, hi in zip([0, *cuts], [*cuts, len(keys)]):
            got.extend(map(getattr(curves[whose[lo]], getter), keys[lo:hi]))
        return got

    # enum members, compared by identity rather than hashed one by one
    kinds = np.array(read("KeyGetInterpolation", np.arange(len(key))), dtype=object)
    # an interpolation the sdk does not know stays -1, and gives 0 as there
    kind = np.full(len(key), -1, dtype=np.int8)
    for member, code in interpolation:
        kind[kinds == member] = code

    # each span as a cubic in its own parameter u, 0 to 1 across the span:
    # value = ((c3 u + c2) u + c1) u + c0, which holds constant and linear too
    v0           = value[key]
    v1           = value[key + 1]
    coefficients = np.zeros((len(key), 4))

    held = np.flatnonzero(kind == constant)
    if len(held):
        to_next               = np.array([mode == next_key for mode in read("KeyGetConstantMode", held)])
        coefficients[held, 0] = np.where(to_next, v1[held], v0[held])

    blend                  = np.flatnonzero(kind == linear)
    coefficients[blend, 0] = v0[blend]
    coefficients[blend, 1] = v1[blend] - v0[blend]

    # a cubic span is a bezier, its handles weight * span along the key's
    # right derivative and the next key's left one. Unweighted, the weights
    # are a third and the bezier is this hermite
    bent    = np.flatnonzero(kind == cubic)
    seconds = (when[key + 1] - when[key]) / per_second
    out_arm = np.zeros(len(key))
    in_arm  = np.zeros(len(key))
    w_right = np.full(len(key), 1.0 / 3.0)
    w_left  = np.full(len(key), 1.0 / 3.0)
    if len(bent):
        out_arm[bent] = np.array(read("KeyGetRightDerivative", bent)) * seconds[bent]
        in_arm[bent]  = np.array(read("KeyGetLeftDerivative", bent, 1)) * seconds[bent]
        w_right[bent] = read("KeyGetRightTangentWeight", bent)
        w_left[bent]  = read("KeyGetLeftTangentWeight", bent, 1)

        a, b = v0[bent], v1[bent]
        coefficients[bent, 0] = a
        coefficients[bent, 1] = out_arm[bent]
        coefficients[bent, 2] = 3.0 * (b - a) - 2.0 * out_arm[bent] - in_arm[bent]
        coefficients[bent, 3] = 2.0 * (a - b) + out_arm[bent] + in_arm[bent]

    first_tick = when[key][slot]
    span_ticks = (when[key + 1] - when[key])[slot]
    u          = (ticks[inside % len(ticks)] - first_tick) / span_ticks
    c          = coefficients[slot]
    result     = ((c[:, 3] * u + c[:, 2]) * u + c[:, 1]) * u + c[:, 0]

    weighted = (kind == cubic) & (
        (np.abs(w_right - 1.0 / 3.0) > 1e-6) | (np.abs(w_left - 1.0 / 3.0) > 1e-6)
    )
    points = np.flatnonzero(weighted[slot])
    if len(points):
        # the bezier's time runs 0, wr, 1 - wl, 1: solve it for each u. Both
        # weights lie in 0..1, which keeps it rising
        spans = slot[points]
        wr, wl = w_right[spans], w_left[spans]
        x  = u[points]
        lo = np.zeros(len(points))
        hi = np.ones(len(points))
        for _ in range(60):
            mid   = 0.5 * (lo + hi)
            rest  = 1.0 - mid
            below = 3.0 * rest * mid * (rest * wr + mid * (1.0 - wl)) + mid**3 < x
            lo    = np.where(below, mid, lo)
            hi    = np.where(below, hi, mid)

        t    = 0.5 * (lo + hi)
        rest = 1.0 - t
        a, b = v0[spans], v1[spans]
        p1 = a + wr * out_arm[spans]
        p2 = b - wl * in_arm[spans]

        result[points] = rest**3 * a + 3.0 * rest * t * (rest * p1 + t * p2) + t**3 * b

    values.ravel()[inside] = result
    return values, extrapolated


def _fbx_euler_axes(order: int) -> tuple:
    """the axes ``(i, j, k)`` and the parity the sdk's euler code (Shoemake's,
    from Graphics Gems IV) gives an fbx rotate order. The sdk hands it the x,
    y and z angles as they are, whatever the order, so a rotation blended by
    layer comes out as an xyz node's blend for an even order and as a zyx
    node's for an odd one, whose additive layer turns on the other side of
    what is below (M(below) @ M(layer), both matrices of zyx angles, where
    Maya gives M(layer) @ M(below) in the node's own order); only the
    rounding, and so which way a tie breaks, follows the order"""
    first = (0, 0, 1, 1, 2, 2)[order]
    odd   = order % 2
    after = (1, 2, 0, 1)
    return first, after[first + odd], after[first + 1 - odd], odd


def _fbx_turns(euler: np.ndarray, order: int) -> np.ndarray:
    """(..., 4) quaternions, x y z w, of (..., 3) euler angles in degrees, as
    the sdk builds them to blend rotations a layer at a time: the matrix of
    the angles in the order's axes (:func:`_fbx_euler_axes`), then its
    quaternion, solved for w when the trace is positive and otherwise for
    the axis of the largest diagonal entry, the first of a tie; the
    component solved for comes out positive. That sign is what sends an
    additive layer's turn the long way round or not, so it is worked out
    on the same terms the sdk works it out on"""
    i, j, k, odd = _fbx_euler_axes(order)
    angles = np.radians(np.asarray(euler, dtype=np.float64))
    if odd:
        angles = -angles
    cos, sin = np.cos(angles), np.sin(angles)
    ci, cj, ch = cos[..., 0], cos[..., 1], cos[..., 2]
    si, sj, sh = sin[..., 0], sin[..., 1], sin[..., 2]
    cc, cs = ci * ch, ci * sh
    sc, ss = si * ch, si * sh

    m            = np.empty(angles.shape[:-1] + (3, 3))
    m[..., i, i] = cj * ch
    m[..., i, j] = sj * sc - cs
    m[..., i, k] = sj * cc + ss
    m[..., j, i] = cj * sh
    m[..., j, j] = sj * ss + cc
    m[..., j, k] = sj * cs - sc
    m[..., k, i] = -sj
    m[..., k, j] = cj * si
    m[..., k, k] = cj * ci

    diagonal = np.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], axis=-1)
    trace    = diagonal[..., 0] + diagonal[..., 1] + diagonal[..., 2]
    largest  = np.where(diagonal[..., 1] > diagonal[..., 0], 1, 0)
    reached  = np.take_along_axis(diagonal, largest[..., None], axis=-1)[..., 0]
    largest  = np.where(diagonal[..., 2] > reached, 2, largest)

    # every branch is worked out everywhere, and each frame keeps its own:
    # a branch another frame takes can take a root of a negative number
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(trace + 1.0)
        half = 0.5 / root
        q = np.stack(
            [
                (m[..., 2, 1] - m[..., 1, 2]) * half,
                (m[..., 0, 2] - m[..., 2, 0]) * half,
                (m[..., 1, 0] - m[..., 0, 1]) * half,
                root * 0.5,
            ],
            axis=-1,
        )
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            root = np.sqrt((m[..., a, a] - (m[..., b, b] + m[..., c, c])) + 1.0)
            half = 0.5 / root
            turn = np.empty_like(q)

            turn[..., a] = root * 0.5
            turn[..., b] = (m[..., a, b] + m[..., b, a]) * half
            turn[..., c] = (m[..., c, a] + m[..., a, c]) * half
            turn[..., 3] = (m[..., c, b] - m[..., b, c]) * half
            q            = np.where(((trace <= 0.0) & (largest == a))[..., None], turn, q)
    return q


def _fbx_turn_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """the quaternion product a b, x y z w: b turns first, then a"""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def _fbx_slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray, shortest: bool) -> np.ndarray:
    """the sdk's spherical blend from ``a`` to ``b`` (x y z w) by ``t``, which
    need not lie in 0..1; ``shortest`` turns ``b`` round when it is the long
    way. The dot is summed as the sdk sums it, w first: when the two lie a
    half turn apart its rounding is what picks the way round"""
    dot = ((a[..., 3] * b[..., 3] + a[..., 0] * b[..., 0]) + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]
    if shortest:
        b   = np.where((dot < 0.0)[..., None], -b, b)
        dot = np.abs(dot)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    sine  = np.sin(angle)
    t     = np.broadcast_to(t, dot.shape)
    flat  = sine < 1e-12
    safe  = np.where(flat, 1.0,     sine)
    out   = np.where(flat, 1.0 - t, np.sin((1.0 - t) * angle) / safe)
    into  = np.where(flat, t,       np.sin(t * angle) / safe)
    return out[..., None] * a + into[..., None] * b


# how far from 0 the cosine of the middle angle has to be for the sdk to
# split the turn between the first and the last angle: 16 double epsilons
_FBX_GIMBAL = 16.0 * np.finfo(np.float64).eps


def _fbx_turns_to_euler(q: np.ndarray, order: int) -> np.ndarray:
    """(..., 3) euler angles in degrees of quaternions, x y z w, as the sdk
    reads a blended rotation back: from its matrix, in the order's axes
    (:func:`_fbx_euler_axes`), the middle angle within -90..90. At gimbal,
    where that angle's cosine is within :data:`_FBX_GIMBAL` of 0, the last
    angle is 0 and the first takes the whole turn, as the sdk splits it:
    measured on the sdk, a cosine of 3.3e-15 splits and one of 4.0e-15
    does not. Short of it the first and last angles lose a few times 1e-16
    / cos(middle angle) radians to the rounding (6.4 times at most,
    measured), in the sdk as here, so a hair off gimbal the two agree only
    to that. Within about 1e-15 of the split each side's rounding of the
    cosine decides the branch -- the sdk's 4.1e-15 where this one is 3.2e-15
    -- and there the two can be whole rotations apart"""
    i, j, k, odd = _fbx_euler_axes(order)
    x, y, z, w = np.moveaxis(np.asarray(q, dtype=np.float64), -1, 0)
    norm = x * x + y * y + z * z + w * w
    s    = np.where(norm > 0.0, 2.0 / np.where(norm > 0.0, norm, 1.0), 0.0)
    xs, ys, zs = x * s, y * s, z * s
    wx, wy, wz = w * xs, w * ys, w * zs
    xx, xy, xz = x * xs, x * ys, x * zs
    yy, yz, zz = y * ys, y * zs, z * zs

    m            = np.empty(x.shape + (3, 3))
    m[..., 0, 0] = 1.0 - (yy + zz)
    m[..., 0, 1] = xy - wz
    m[..., 0, 2] = xz + wy
    m[..., 1, 0] = xy + wz
    m[..., 1, 1] = 1.0 - (xx + zz)
    m[..., 1, 2] = yz - wx
    m[..., 2, 0] = xz - wy
    m[..., 2, 1] = yz + wx
    m[..., 2, 2] = 1.0 - (xx + yy)

    cy     = np.sqrt(m[..., i, i] * m[..., i, i] + m[..., j, i] * m[..., j, i])
    locked = cy <= _FBX_GIMBAL
    first  = np.where(locked, np.arctan2(-m[..., j, k], m[..., j, j]), np.arctan2(m[..., k, j], m[..., k, k]))
    middle = np.arctan2(-m[..., k, i], cy)
    last   = np.where(locked, 0.0, np.arctan2(m[..., j, i], m[..., i, i]))
    euler  = np.degrees(np.stack([first, middle, last], axis=-1))
    return -euler if odd else euler


def _fbx_held(curve_node, curve, axis: int) -> float:
    """the value read for a channel with a curve node but no keys: a curve's
    own default where the channel has a curve with no key, as the sdk's
    evaluator reads it, and Maya where the curve is in the file's active take
    and the last take does not key its channel (under a curve node holding
    55, a curve with no key whose default is 99 reads 99); the curve node's
    own value where it has no curve, as the sdk takes it"""
    if curve is None:
        return curve_node.GetChannelValue(axis, 0.0)
    # newer bindings hand back the value alone, Maya 2025's (value, index)
    held = curve.Evaluate(FBX.FbxTime())
    return float(np.float32(held[0] if isinstance(held, tuple) else held))


def _fbx_layer_channel(layer, props, ticks, per_second: int) -> tuple:
    """one layer's values of one channel (translation, rotation or scaling)
    of every node, every frame at once: ``present`` (nodes,), whether the
    layer holds a curve node for the node's channel, ``owned`` (nodes, 3),
    the axes that curve node holds a channel for (an exporter can write a
    curve node with fewer than three), and ``values`` (frames, nodes, 3), 0
    where there is no curve node or no channel"""
    present = np.zeros(len(props), dtype=bool)
    owned   = np.zeros((len(props), 3), dtype=bool)
    values  = np.zeros((len(ticks), len(props), 3))
    curves  = []
    targets = []
    for column, prop in enumerate(props):
        curve_node = typed(prop.GetCurveNode(layer), FBX.FbxAnimCurveNode, FBX)
        if curve_node is None:
            continue

        present[column]                                = True
        owned[column, : curve_node.GetChannelsCount()] = True
        for axis in range(3):
            curve = typed(curve_node.GetCurve(axis), FBX.FbxAnimCurve, FBX)
            if curve is not None and curve.KeyGetCount():
                curves.append(curve)
                targets.append((column, axis))
            else:
                values[:, column, axis] = _fbx_held(curve_node, curve, axis)

    # as many curves at a time as keep the working arrays, curves x frames,
    # inside the budget however long the take
    targets = np.array(targets, dtype=np.intp).reshape(-1, 2)
    step    = max(1, _FBX_SAMPLE_BUDGET // len(ticks))
    for begin in range(0, len(curves), step):
        batch   = targets[begin : begin + step]
        sampled = _fbx_sample_curves(curves[begin : begin + step], ticks, per_second)
        # each curve's frames to its node and axis
        values[:, batch[:, 0], batch[:, 1]] = sampled.T
    return present, owned, values


def _fbx_layer_weight(layer, ticks, per_second: int) -> np.ndarray:
    """(frames,) a layer's weight, in percent: its own curve, the one its
    Weight property holds in the layer itself, or its value"""
    curve_node = typed(layer.Weight.GetCurveNode(layer), FBX.FbxAnimCurveNode, FBX)
    if curve_node is None:
        return np.full(len(ticks), float(layer.Weight.Get()))

    curve = typed(curve_node.GetCurve(0), FBX.FbxAnimCurve, FBX)
    if curve is not None and curve.KeyGetCount():
        return _fbx_sample_curves([curve], ticks, per_second)[0]
    return np.full(len(ticks), _fbx_held(curve_node, curve, 0))


def _fbx_blend(
    layer,
    channel: int,
    below:   np.ndarray,
    values:  np.ndarray,
    weight:  np.ndarray,
    orders:  np.ndarray,
    owned:   np.ndarray,
) -> np.ndarray:
    """a layer's ``values`` (frames, nodes, 3) of one channel over what the
    layers ``below`` it hold, as the sdk blends them

    ``weight`` is the layer's (frames,) in percent and need not lie in
    0..100. Additive adds weight x values, override takes weight x values,
    passthrough mixes the two by the weight. Scaling multiplies by default:
    additive by values ** weight, override takes values ** weight,
    passthrough below ** (1 - weight) x values ** weight, every term
    unsigned, as the sdk takes them. Rotation by layer (the default) blends
    quaternions built as the sdk builds them for each node's fbx rotate
    order (``orders``, see :func:`_fbx_turns`), its stored one, rotation
    active or not, but xyz at a root whose rotation ConvertScene turns on
    in xyz (:class:`_FbxTree`'s ``blend``), which blend as an xyz node's
    for an even order and as a zyx node's for an odd one, an additive layer
    then turning on the other side of what is below
    (:func:`_fbx_euler_axes`): additive turns by the layer's rotation scaled
    by the weight, the long way round when that is how its quaternion comes
    out, after what is below; passthrough is the shortest spherical blend;
    override takes the layer's rotation, whatever the weight. The blend is
    read back as the sdk reads it, gimbal included
    (:func:`_fbx_turns_to_euler`). By channel, rotation blends angle by
    angle. A layer whose blend mode is bypassed for double3 values
    overrides.

    An axis the layer's curve node holds no channel for (``owned`` (nodes,
    3) False) keeps what is below, as the sdk keeps it, except in a
    rotation blended by layer, which reads it as 0 as the sdk does.
    """
    mode = int(layer.BlendMode.Get())
    if layer.GetBlendModeBypass(_fbx_enum(FBX, "EFbxType", "eFbxDouble3")):
        mode = 1
    additive, override = mode == 0, mode == 1
    w = (weight / 100.0)[:, None, None]

    if channel == 1 and int(layer.RotationAccumulationMode.Get()) == 0:
        # one pass per rotate order the nodes hold, every frame at once
        blended = np.empty_like(values)
        for order in np.unique(orders).tolist():
            nodes = orders == order
            under = _fbx_turns(below[:, nodes], order)
            turns = _fbx_turns(values[:, nodes], order)
            if override:
                turned = turns
            elif additive:
                identity         = np.zeros_like(turns)
                identity[..., 3] = 1.0
                scaled           = _fbx_slerp(identity, turns, w[..., 0], shortest=False)
                turned           = _fbx_turn_product(under, scaled)
            else:
                turned = _fbx_slerp(under, turns, w[..., 0], shortest=True)
            blended[:, nodes] = _fbx_turns_to_euler(turned, order)
        return blended

    if channel == 2 and int(layer.ScaleAccumulationMode.Get()) == 0:
        # a zero scaling to a negative power is infinite, in the sdk too
        with np.errstate(divide="ignore", invalid="ignore"):
            if additive:
                out = np.abs(below) * np.abs(values) ** w
            elif override:
                out = np.abs(values) ** w
            else:
                out = np.abs(below) ** (1.0 - w) * np.abs(values) ** w
    elif additive:
        out = below + w * values
    elif override:
        out = w * values
    else:
        out = (1.0 - w) * below + w * values
    return np.where(owned[None], out, below)


def _fbx_sample_take(stack, sampled, ticks, tree: _FbxTree, blocks, fixed: Optional[dict] = None, base: Optional[list] = None) -> None:
    """the current take's local channels of ``sampled`` ((node, column) pairs,
    a column a position of ``tree``) on the ``ticks`` grid, written into
    ``blocks`` (translate, rotate, scale, each frames x nodes x 3), the
    translate times the column's ``lengths`` and the scale divided by its
    ``unit_scale``, as the walk reads the static values; ``tree.orders``
    holds each column's rotate order as the read turns it (rotate_order) and
    ``tree.blend`` the fbx rotate order the sdk blends its rotation by layer
    in (:class:`_FbxTree`)

    A unit conversion (:func:`_fbx_units`) converts the curves of each
    take's first layer alone, muted or not, and leaves every later layer's
    as they were: on a unit root, the translate and the scale of that layer
    alone are converted, before the layers are blended, and on a node under
    one that does not inherit its parent's scale, the scale of that layer.

    The curves of every node are evaluated together, every frame at once,
    and the take's animation layers blended over them as the sdk blends
    them: from the first layer that is not muted and holds anything (a
    muted or empty one below it does not count), each later layer that is
    not muted over it, by its weight, blend mode and accumulation modes
    (:func:`_fbx_blend`); solo changes nothing. A node's channel the first
    layer holds no curve node for starts from 0 under the later ones. A
    channel no layer holds a curve node for keeps the rest pose ``blocks``
    already hold, the same value the sdk hands back.

    A rotation blended by layer is rebuilt from quaternions, each frame on
    its own, as the sdk rebuilds it, in the node's stored rotate order
    whether its rotation is active or not, but in xyz at a root whose
    rotation is inactive in a file the read turns into Maya's axes, whose
    rotation ConvertScene turns on in xyz (``blend``), so its curve goes
    through euler_filter in the order the read turns the node in
    (``orders``: xyz where the rotation is inactive, as the sdk turns it),
    frame 0 as the sdk gives it, where the sdk's curve can step by a whole
    turn or flip near gimbal. A curve no such layer touches keeps the
    branches the file holds.

    ``fixed``, {(column, channel): (axes, values)}, holds those axes of a
    column's channel in the take's first layer at those values, (3,),
    under the later layers, ``axes`` (3,) on every frame or (frames, 3)
    frame by frame: a curve Maya's conversion empties, and the frames below
    the whole frame it re-keys a node from, before it merges the layers
    (:func:`_fbx_clip_bakes`), in the units the first layer reads in once
    converted. ``base``, blocks as ``blocks``, takes that first layer's
    rotate and scale alone, as the file holds them, before any other layer
    blends over them: what the conversion reads; its translate block is left
    as it is, the conversion reading the translate's own keys
    (:func:`_fbx_node_curves`).
    """
    criteria = FBX.FbxCriteria.ObjectType(FBX.FbxAnimLayer.ClassId)
    layers   = [stack.GetSrcObject(criteria, i) for i in range(stack.GetSrcObjectCount(criteria))]
    layers   = [typed(layer, FBX.FbxAnimLayer, FBX) for layer in layers]
    first    = layers[0].GetUniqueID() if layers else None
    layers   = [layer for layer in layers if not layer.Mute.Get()]
    while layers and not layers[0].GetMemberCount():
        layers.pop(0)
    if not layers or not sampled:
        return

    per_second = _fbx_ticks_per_second()
    columns    = np.array([index for _, index in sampled], dtype=np.intp)
    weights    = [_fbx_layer_weight(layer, ticks, per_second) for layer in layers[1:]]
    blend      = tree.blend[columns]
    orders     = tree.orders

    # the lengths: a unit root's translate is multiplied on the take's first
    # layer before the blend, every other node's on the blend after it; the
    # scale that holds the unit is divided on that first layer
    roots     = tree.unit_roots[columns]
    converted = layers[0].GetUniqueID() == first
    after     = np.where(roots, 1.0, tree.lengths[columns])
    lengths   = np.where(roots, tree.lengths[columns], 1.0)[None, :, None]
    sizes     = tree.unit_scale[columns][None]

    for channel, name in enumerate(("LclTranslation", "LclRotation", "LclScaling")):
        props = [getattr(node, name) for node, _ in sampled]
        keyed, _, blended = _fbx_layer_channel(layers[0], props, ticks, per_second)
        if converted and channel == 0 and roots.any():
            blended = blended * lengths
        elif converted and channel == 2 and np.any(sizes != 1.0):
            blended = blended / sizes
        if base is not None and converted and channel and keyed.any():
            base[channel][:, columns[keyed]] = blended[:, keyed]
        for at, column in enumerate(columns.tolist() if fixed and converted else ()):
            if (column, channel) in fixed:
                axes, values = fixed[(column, channel)]
                blended[:, at] = np.where(axes, values, blended[:, at])
        rebuilt = np.zeros(len(sampled), dtype=bool)
        for layer, weight in zip(layers[1:], weights):
            present, owned, values = _fbx_layer_channel(layer, props, ticks, per_second)
            if present.any():
                blended[:, present] = _fbx_blend(
                    layer,
                    channel,
                    blended[:, present],
                    values[:, present],
                    weight,
                    blend[present],
                    owned[present],
                )
                keyed |= present
                if channel == 1 and int(layer.RotationAccumulationMode.Get()) == 0:
                    rebuilt |= present

        if rebuilt.any():
            blended[:, rebuilt] = _filtered(blended[:, rebuilt], orders[columns[rebuilt]])
        if not keyed.any():
            continue

        rows = columns[keyed]
        if channel == 0:
            blocks[0][:, rows] = blended[:, keyed] * after[keyed][None, :, None]
        else:
            blocks[channel][:, rows] = blended[:, keyed]


# a uuid, name or parent_uuid the rig index can key on
_INDEX_KEYS = (str, type(None))


# the rows of a key this many or more become a deque the first time one is
# put in or taken out ahead of the end: a loop reparenting the children of
# one parent takes each from the front, which in a list moves every later
# row, the square of the children over the loop. A build keeps lists, the
# most compact for the one row most keys hold
_DEQUE_ROWS = 32

# the renames a name table takes past a quarter of the rig's nodes, with no
# lookup by name between, before it lapses for the next lookup to build
# (_RigIndex.named). A rename patching it costs some 0.12 us more than one
# with none to patch, and a build 0.05 us a node (2000 nodes, one thread):
# a loop renaming every node pays a quarter of the patches, a loop looking
# a name up after each rename builds nothing, and the costliest, a lookup
# after each quarter of the nodes renamed, pays under three times the
# patches it would have made
_RENAMES_SPARED = 16


def _take_name(value) -> str:
    """a take's name, a str; TypeError for anything else"""
    if not isinstance(value, str):
        raise TypeError(f"a take's name is a str, not {type(value).__name__}: {value!r}")
    return value


def _blank_take(index: int) -> str:
    """the name of a take whose own name is blank, by its position from 0:
    Take 001, Take 002 ..."""
    return f"Take {index + 1:03d}"


def _blank_animation(index: int) -> str:
    """the name of a glTF animation whose own name is blank or missing, by
    its position from 0: animation0, animation1 ..."""
    return f"animation{index}"


def _take_names(raw, read=None, blank=_blank_take) -> list:
    """the name of each of a file's takes, from the ``raw`` names it gives them
    in file order: a blank one (empty or whitespace only, as ``str.strip()``
    counts it: spaces, tabs, line breaks, a no-break space) is first named by
    its position, ``blank(index)`` (:func:`_blank_take`, a glb's
    :func:`_blank_animation`), then a name an earlier take holds gets the first
    ``_k`` (k = 1, 2, ...) no take holds, raw or given, so stacks idle, idle,
    idle_1 are idle, idle_2, idle_1, and stacks "", "" Take 001, Take 002. One
    warning names the takes renamed among those ``read`` (indices; None, every
    take), each under the name the file gives it."""
    given   = [name if name.strip() else blank(index) for index, name in enumerate(raw)]
    held    = set(given)
    used    = set()
    names   = []
    renamed = []
    for index, (name, own) in enumerate(zip(given, raw)):
        if name in used:
            k = 1
            while f"{name}_{k}" in held or f"{name}_{k}" in used:
                k += 1
            renamed.append((index, own, f"{name}_{k}"))
            name = f"{name}_{k}"
        used.add(name)
        names.append(name)
    wanted = set(range(len(raw)) if read is None else read)
    shown  = [f"take {index} {old!r} as {new!r}" for index, old, new in renamed if index in wanted]
    if shown:
        warnings.warn(
            "takes that would read under one name are told apart: " + ", ".join(shown),
            stacklevel=3,
        )
    return names


def _fbx_stacks(scene) -> list:
    """the scene's takes, its animation stacks in file order, typed: the
    binding can hand back a live wrapper of an earlier scene's object for one
    that sits where it did"""
    criteria = FBX.FbxCriteria.ObjectType(FBX.FbxAnimStack.ClassId)
    return [typed(scene.GetSrcObject(criteria, index), FBX.FbxAnimStack, FBX) for index in range(scene.GetSrcObjectCount(criteria))]


# a Visibility above this reads visible, as Maya's FBXImport reads one,
# static or keyed: 1e-5 hidden, 1.0000001e-5 visible, any negative hidden
_FBX_VISIBLE = 1e-5


def _fbx_take_visibility(stack, node, ticks) -> Optional[np.ndarray]:
    """(F,) bool, ``node``'s visibility on each of ``ticks`` from the
    Visibility curve the take keys it with, as Maya's FBXImport reads one,
    None where no layer that is not muted keys it: the first such layer's
    curve, every key stepped, whatever its interpolation, holding its own
    value up to the next key, or the next key's where its constant mode is
    eConstantNext; the first key's before the keys, the last key's after;
    visible above :data:`_FBX_VISIBLE`"""
    criteria = FBX.FbxCriteria.ObjectType(FBX.FbxAnimLayer.ClassId)
    for index in range(stack.GetSrcObjectCount(criteria)):
        layer = typed(stack.GetSrcObject(criteria, index), FBX.FbxAnimLayer, FBX)
        if layer.Mute.Get():
            continue
        curve = typed(node.Visibility.GetCurve(layer, False), FBX.FbxAnimCurve, FBX)
        count = curve.KeyGetCount() if curve is not None else 0
        if not count:
            continue
        upward  = FBX.FbxAnimCurveDef.EConstantMode.eConstantNext
        times   = np.array([curve.KeyGetTime(k).Get() for k in range(count)], dtype=np.int64)
        values  = np.array([curve.KeyGetValue(k) for k in range(count)], dtype=np.float64)
        ahead   = np.array([curve.KeyGetConstantMode(k) == upward for k in range(count)], dtype=bool)
        ticks   = np.asarray(ticks, dtype=np.int64)
        at      = np.searchsorted(times, ticks, side="right") - 1
        held    = np.clip(at, 0, count - 1)
        between = (at >= 0) & (at < count - 1) & (times[held] != ticks)
        held    = np.where(between & ahead[held], held + 1, held)
        return values[held] > _FBX_VISIBLE
    return None


def _insort_row(table: dict, key, row: int) -> None:
    """puts ``row`` in order among the rows ``table`` holds for ``key``"""
    rows = table.get(key)
    if rows is None:
        table[key] = [row]
    elif rows[-1] < row:
        rows.append(row)
    else:
        if len(rows) >= _DEQUE_ROWS and type(rows) is list:
            rows = table[key] = deque(rows)
        bisect.insort(rows, row)


def _remove_row(table: dict, key, row: int) -> bool:
    """takes ``row`` out of the rows ``table`` holds for ``key``; False, and
    nothing changed, when it does not hold it there"""
    rows = table.get(key)
    if rows is None:
        return False

    # the first or the last, as a loop over the children takes them, or the
    # second: a loop over the roots in list order, chaining them, keeps the
    # first root and takes each one after it
    if rows[0] == row:
        at = 0
    elif rows[-1] == row:
        at = len(rows) - 1
    elif len(rows) > 2 and rows[1] == row:
        at = 1
    else:
        at = bisect.bisect_left(rows, row)
        if at == len(rows) or rows[at] != row:
            return False
    if at < len(rows) - 1 and len(rows) >= _DEQUE_ROWS and type(rows) is list:
        rows = table[key] = deque(rows)
    del rows[at]
    if not rows:
        del table[key]
    return True


class _RigIndex:
    """One pass over a hierarchy's nodes, so that get_parent, get_children,
    index, unique_name and a node looked up by name read dicts rather than
    scanning the nodes

    ``uuids`` holds the position of the first node carrying each uuid and
    ``refs`` the positions of the nodes holding each ``parent_uuid``, in
    order. Every answer follows the node method's rule:

    * a ``parent_uuid`` names the first node carrying that uuid; one no node
      carries comes back as the string, as get_parent returns it;
    * a node's children hold its uuid, and come in hierarchy order;
    * a node's index is the position of the first node with its uuid;
    * a name finds the first node carrying it, as ``index`` does.

    ``names``, the position of the first node carrying each name, is built
    on the first lookup by name (:meth:`named`), with ``repeated``, every
    name two or more nodes may carry, and kept with the rest. A rename of
    the one node carrying its name patches it, the new name's first node
    being known; a rename of a node whose name other nodes may carry can
    not tell which node is first of it after, and drops the name table for
    the next lookup by name to build again. So do renames past ``spare``,
    a quarter of the nodes and _RENAMES_SPARED, with no lookup by name
    between: a loop renaming the rig stops patching a table no lookup
    reads. The rows of ``refs`` are lists, a long one made a deque when a
    patch puts a row in or takes one out ahead of its end
    (:func:`_remove_row`).

    :meth:`build` gives None for a hierarchy it cannot stand for: a class
    that answers these lookups its own way, or a node whose uuid, name or
    parent_uuid is not a string or None. Its callers ask the nodes instead.

    The hierarchy patches its index in place for the edits that change a
    few entries (:meth:`add`, :func:`_parent_written`, :func:`_renamed`):
    a node appended, given another parent_uuid or renamed costs a few dict
    writes, not the pass over every node a build costs. A node inserted
    ahead of the end moves every position after it up one (:meth:`_shift`),
    a pass over every entry that costs a tenth to two fifths of a build,
    the more the nearer the front: the hierarchy makes it only for an index
    a lookup has fetched since the last one (``fetched``), and otherwise
    retires the index, which the next lookup builds again.
    """

    __slots__ = ("nodes", "uuids", "refs", "names", "repeated", "spare", "fetched", "_holders")

    def __init__(self, nodes: list, uuids: dict, refs: dict):
        self.nodes    = nodes
        self.uuids    = uuids
        self.refs     = refs
        self.names    = None   # name -> its first position, on the first lookup by name
        self.repeated = None   # the names two or more nodes may carry, with names
        self.spare    = 0      # the renames names takes before it lapses, set by named
        self.fetched  = False  # a lookup read it since an insert last shifted it
        self._holders = None   # name -> the uuids carrying it, on first use

    @classmethod
    def build(cls, hierarchy) -> Optional["_RigIndex"]:
        kind = type(hierarchy)
        if not (
            kind.__contains__ is TransformList.__contains__
            and kind.index is TransformList.index
            and kind.__getitem__ is TransformList.__getitem__
        ):
            return None

        nodes = hierarchy.list
        uuids, refs = {}, {}
        for position, node in enumerate(nodes):
            uuid, ref = node.uuid, node.parent_uuid
            if not (
                isinstance(uuid, _INDEX_KEYS)
                and isinstance(node.name, _INDEX_KEYS)
                and isinstance(ref, _INDEX_KEYS)
            ):
                return None
            uuids.setdefault(uuid, position)
            refs.setdefault(ref, []).append(position)

        return cls(nodes, uuids, refs)

    def resolve(self, ref: str):
        """the node a ``parent_uuid`` names, the uuid when no node carries
        it, as get_parent answers"""
        position = self.uuids.get(ref)
        return ref if position is None else self.nodes[position]

    def parent(self, node):
        """``node.get_parent()`` for a ``parent_uuid`` that is a string"""
        return self.resolve(node.parent_uuid)

    def position(self, node) -> Optional[int]:
        """``node``'s position, None when the index does not hold it there: a
        node no longer listed, or one whose uuid an earlier node carries"""
        uuid = node.uuid
        if isinstance(uuid, _INDEX_KEYS):
            position = self.uuids.get(uuid)
            if position is not None and self.nodes[position] is node:
                return position
        return None

    def named(self, name: str) -> Optional[int]:
        """the position of the first node carrying ``name``, None for none;
        the name table is built on the first call, and each call spares it
        for a quarter of the nodes renamed (``spare``)"""
        names = self.names
        if names is None:
            names, repeated = {}, set()
            for position, node in enumerate(self.nodes):
                if names.setdefault(node.name, position) != position:
                    repeated.add(node.name)
            self.names, self.repeated = names, repeated
        self.spare = (len(self.nodes) >> 2) + _RENAMES_SPARED
        return names.get(name)

    # --- patches, each for an edit just made to the list or to one node --- #
    def add(self, at: int, node) -> bool:
        """``node`` was just put at ``at`` in the list. False, and nothing
        patched, when a uuid, name or parent_uuid is not a key it can hold"""
        uuid, name, ref = node.uuid, node.name, node.parent_uuid
        if not (
            isinstance(uuid, _INDEX_KEYS)
            and isinstance(name, _INDEX_KEYS)
            and isinstance(ref, _INDEX_KEYS)
        ):
            return False

        if at < len(self.nodes) - 1:
            self._shift(at)
        first = self.uuids.get(uuid)
        if first is None or at < first:
            self.uuids[uuid] = at
        if self.names is not None:
            self._take_name(name, at)
        _insort_row(self.refs, ref, at)
        if self._holders is not None:
            self._holders.setdefault(name, set()).add(uuid)
        return True

    def _take_name(self, name, at: int) -> None:
        """the node at ``at`` carries ``name``, which the name table has"""
        first = self.names.get(name)
        if first is None:
            self.names[name] = at
        else:
            self.repeated.add(name)
            if at < first:
                self.names[name] = at

    def _shift(self, at: int) -> None:
        """every position from ``at`` on moves up one, for a node inserted"""
        for table in (self.uuids, self.names or {}):
            for key, position in table.items():
                if position >= at:
                    table[key] = position + 1

        # rows are in order: only their tail moves. Most hold one row, a
        # node's single child, written without a loop
        for rows in self.refs.values():
            last = rows[-1]
            if last >= at:
                if len(rows) == 1:
                    rows[0] = last + 1
                else:
                    for k in range(bisect.bisect_left(rows, at), len(rows)):
                        rows[k] += 1

    def children(self, node) -> list:
        """``node.get_children()``, as a list"""
        uuid = node.uuid
        if uuid is None:
            return []
        return [self.nodes[position] for position in self.refs.get(uuid, ())]

    def unique_name(self, node) -> bool:
        """``node.unique_name`` for a node of this hierarchy"""
        if self._holders is None:
            self._holders = {}
            for member in self.nodes:
                self._holders.setdefault(member.name, set()).add(member.uuid)

        # shared when a node of another uuid carries the name too
        return all(uuid == node.uuid for uuid in self._holders.get(node.name, ()))


class _Lookups:
    """get_parent, get_children, index and unique_name for many nodes at once

    A node's get_parent, index and unique_name scan its hierarchy, so asking
    them of every node of a rig costs the rig's size squared. Here each
    owning hierarchy's index (:class:`_RigIndex`) is fetched the first time
    one of its nodes is asked about, and held for the length of the call: a
    pass that edits as it goes reads the rig as it was when it started. A
    HierarchyData keeps its index between calls, until its structure
    changes (:meth:`HierarchyData._rig_index`). A node whose hierarchy can
    not be indexed is asked itself.
    """

    __slots__ = ("_indexes",)

    def __init__(self):
        self._indexes = {}

    def index_of(self, hierarchy) -> Optional[_RigIndex]:
        """the index of ``hierarchy``, fetched on first use"""
        entry = self._indexes.get(id(hierarchy))
        if entry is None:
            # a HierarchyData keeps its index until its structure changes
            kept  = getattr(hierarchy, "_rig_index", None)
            index = kept() if kept is not None else _RigIndex.build(hierarchy)
            entry = (hierarchy, index)
            self._indexes[id(hierarchy)] = entry
        return entry[1]

    def parent(self, node):
        """``node.get_parent()``"""
        hierarchy, ref = node._hierarchy, node.parent_uuid
        if hierarchy is None or ref is None:
            return None

        index = self.index_of(hierarchy)
        if index is None or not isinstance(ref, str):
            return node.get_parent()
        return index.resolve(ref)

    def children(self, node) -> list:
        """``node.get_children()``, as a list"""
        hierarchy = node._hierarchy
        if hierarchy is None:
            return []

        index = self.index_of(hierarchy)
        if index is None or not isinstance(node.uuid, _INDEX_KEYS):
            return node._scan_children()
        return index.children(node)

    def index(self, node) -> int:
        """``node.index``"""
        hierarchy = node._hierarchy
        index     = None if hierarchy is None else self.index_of(hierarchy)
        if index is not None and isinstance(node.uuid, str):
            position = index.uuids.get(node.uuid)
            if position is not None:
                return position

        # not listed, or no hierarchy: raises as it always has
        return node.index

    def unique_name(self, node) -> bool:
        """``node.unique_name``"""
        hierarchy = node._hierarchy
        index     = None if hierarchy is None else self.index_of(hierarchy)
        if index is None or not isinstance(node.name, str):
            return node.unique_name
        return index.unique_name(node)


def _walk(roots, lookups: _Lookups) -> list:
    """each of ``roots`` not met yet, followed by its branch: every node
    before its children, the children in hierarchy order, each node once

    Walked with a stack rather than by recursion, so a chain deeper than
    Python's recursion limit is walked too, and a cyclic parent_uuid ends
    where the walk meets a node again.
    """
    walked, seen = [], set()
    for root in roots:
        if id(root) in seen:
            continue
        seen.add(id(root))
        walked.append(root)

        stack = [iter(lookups.children(root))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
            elif id(child) not in seen:
                seen.add(id(child))
                walked.append(child)
                stack.append(iter(lookups.children(child)))

    return walked


def _world_down(node) -> np.ndarray:
    """``node``'s world matrix, worked out from the nearest ancestor whose
    world matrix is cached, or from a root, every node on the way cached

    A loop rather than each node asking its parent: a chain deeper than the
    recursion limit reads too. The parents come from the index the rig
    keeps, one build after a structural edit, then a dict read a level,
    where each node's get_parent scanned the rig twice. A cyclic
    parent_uuid has no world matrix: RecursionError, as the recursion gave.

    A node whose parent its rig lists but does not own -- another rig's
    node, or no rig's, put in by an item assignment -- is moved by what
    moves that parent there: a channel written on it or above it, an edit
    of the rig owning it, which walk that rig's branches and count on that
    rig alone. Its cache, and that of every node of its rig below it, holds
    the link it rests on as well (_linked_world): that parent, weakly, and
    the world matrix the parent had cached, which any such edit drops or
    retires.
    """
    lookups, chain, seen = _Lookups(), [], set()
    parent_world = None
    while parent_world is None:
        chain.append(node)
        seen.add(id(node))
        parent = lookups.parent(node)
        if not isinstance(parent, TransformData):
            # a root, or a parent the hierarchy does not hold
            parent       = None
            parent_world = np.eye(4)
        elif id(parent) in seen:
            raise RecursionError(f"the parent_uuid of {parent.name!r} leads back to it")
        else:
            parent_world = parent._cached_world()
            node         = parent

    # the link each node rests on, None for none: a cached parent of its own
    # rig hands its own down, a parent of another rig or of none makes one
    world, above, link = parent_world, parent, None
    if above is not None and above._world_version.__class__ is tuple:
        link = above._world_version[1:]
    for node in reversed(chain):
        if above is not None and above._hierarchy is not node._hierarchy:
            link = (weakref.ref(above), world)
        world               = np.dot(node.matrix, world)
        stamp               = _structure_stamp(node)
        node._world_matrix  = world
        node._world_version = stamp if link is None else (stamp,) + link
        above               = node
    return world


def _linked_world(node) -> Optional[np.ndarray]:
    """``node``'s cached world matrix when it rests on links (_world_down)
    that all hold, else None

    Each link names the nearest parent above of another rig, or of none,
    and the world matrix that parent had cached: the parent must have it
    cached still, at its own rig's structure count, and so on up each link
    in turn. A loop, a link a step, so a chain of links deeper than the
    recursion limit reads too.
    """
    world, version = node._world_matrix, node._world_version
    if world is None:
        return None
    while version.__class__ is tuple:
        stamp, held, seen = version
        if stamp != _structure_stamp(node):
            return None
        node = held()
        if node is None or node._world_matrix is not seen:
            return None
        version = node._world_version
    return world if version == _structure_stamp(node) else None


def _chain_depths(parents) -> np.ndarray:
    """the number of ancestors above each entry of a parent array

    ``parents[i]`` is the position of i's parent, negative for none. The
    count is the one a walk up the array makes, every distinct entry met on
    the way up, stopping at a root or at an entry met already. It is found
    once per entry rather than once per entry per level, so a chain N deep
    costs N steps instead of N squared. A cycle counts its own members, as
    the walk does, so a cyclic parent_uuid still orders the same.
    """
    parents = [int(p) for p in parents]
    depth   = [-1] * len(parents)
    cyclic  = [False] * len(parents)

    for start in range(len(parents)):
        path, on_path, i = [], {}, start
        while i > -1 and depth[i] < 0 and i not in on_path:
            on_path[i] = len(path)
            path.append(i)
            i = parents[i]

        # the walk came back on itself: every member of the loop meets the
        # whole loop, itself included, on its way up
        if i > -1 and i in on_path:
            loop = path[on_path[i] :]
            for j in loop:
                depth[j], cyclic[j] = len(loop), True
            path = path[: on_path[i]]

        for j in reversed(path):
            p        = parents[j]
            depth[j] = 0 if p < 0 else depth[p] + (not cyclic[p])

    return np.array(depth, dtype=int)


def _reset_branches(nodes) -> None:
    """drops the cached world matrices of ``nodes`` and of every node below
    them, as _reset_branch_world_matrices does for one

    The branches are walked together, each node once, through one index
    of each hierarchy: a branch shared by several of ``nodes`` is not
    walked again for each.
    """
    for node in _walk(nodes, _Lookups()):
        node._transform_changed()


class TransformList(DataList[TransformData]):
    """A plain, non-owning list of ``TransformData`` nodes.

    A ``TransformList`` is the list you build by hand, of any nodes: the
    nodes of one hierarchy, of several, or of none. It never takes
    ownership of the nodes it contains: it does NOT set their ``_hierarchy``
    back-pointer. That back-pointer keeps referencing the owning
    :class:`HierarchyData`, so queries that depend on it (``get_parent``,
    ``world_matrix``, ``index``, ``unique_name``, name-based ``__eq__`` ...)
    keep returning data relative to the real hierarchy even when a node is
    reached through a list. Use :class:`HierarchyData` when you need an
    owning container that mutates the hierarchy graph.

    A selection of a hierarchy or of a clip (:meth:`match`,
    :meth:`get_children`, slicing, fancy indexing) is no ``TransformList``
    but an object of the class it is taken from, a ``HierarchyData`` or a
    ``ClipData``, that is a view: :attr:`is_view` True, :attr:`owner` the
    hierarchy or clip. It holds its owner's nodes the way a list built by
    hand does, so everything said here of a view is true of it, and of a
    ``TransformList``; a view of a clip keeps the clip's frames besides.
    The same queries on a ``TransformList`` give a ``TransformList``.

    Every channel settable on a node is settable here, applying to the whole
    selection at once, and the pose algebra (:meth:`get_delta` /
    :meth:`add_delta`) is defined here so a delta can be taken over a
    selection. Because a delta has to own its nodes, ``get_delta`` returns a
    :class:`HierarchyData` even when called on a view. So does a saved or
    pickled view: it saves as its :meth:`copy`, a :class:`HierarchyData`,
    which ``pickle.loads``, ``HierarchyData.load()`` or
    ``cgmath.hierarchy.load()`` gives back; ``TransformList.load()`` refuses
    its file.
    """

    # the private state a view holds beside its list: the uuids extend()
    # keeps while it adds (_holds)
    _STATE = ("_held",)

    def _view(self, nodes) -> "TransformList":
        """a view over ``nodes``, taken from this one"""
        return TransformList(nodes)

    @property
    def owner(self):
        """the hierarchy or clip this is a view of: None for one that owns
        its nodes, and for a list built by hand, which is a view of none"""
        return None

    @property
    def is_view(self) -> bool:
        """whether this is a selection of a hierarchy's or a clip's nodes: a
        write to it reaches its :attr:`owner`, and :meth:`copy` gives an
        object of its class that owns its nodes"""
        return False

    # TODO scale_factor is prolly not the best name, think of a better way to handle unit conversions
    @classmethod
    def load_glb(
        cls, filename: str, scale_factor: float = 100.0, pose_frame: None | int = None
    ):
        """primitive glb joint loader that supports style2 and momentum glbs

        A node holding a mesh is not read as a joint, whatever its name, and
        ``pose_frame`` leaves its channels out: a joint named like it keeps
        its own pose. A node's quaternion goes on joint_orient, in xyz. A
        node that gives its transform as a matrix, not as translation,
        rotation and scale, is split as ``TransformData.matrix`` splits one,
        its translation times ``scale_factor`` and a mirror on scale z, and
        its turn then goes on joint_orient in xyz, rotate 0, so the same node
        read from either form holds the same channels and world matrix, but
        for a mirror: the matrix's goes on scale z, so a TRS node mirrored on
        x or y holds other channels than its matrix twin, the same world
        matrix (a scale of (-1, 1, 1) reads (1, 1, -1) from the matrix, with
        another joint_orient). glTF requires such a matrix to split into
        translation, rotation and scale; one holding a shear keeps it as shear
        on a node that is no joint, a locator, within 1.5e-15 of the file's
        matrix on the matrices measured, and a joint, which holds none, reads
        it without: given an xy shear of 0.5 on a scale of (1, 2, 1), a joint
        sits 0.123 to 1.0 off the file's matrix on the six matrices measured,
        moved, turned and neither.
        """

        # make sure pygltflib is available
        if GLTF2 is None:
            raise ImportError("pygltflib not found")

        # convert the glb to dict
        filename = os.path.expanduser(filename)

        # parse the nodes and look for style2 or momentum joints
        data = load_model(filename)

        hierarchy_data, node_list = _glb_rig(cls, data, scale_factor)

        if pose_frame is not None and data.animations:
            animation = data.animations[0]
            for channel in animation.channels:
                # a node skipped has no row, and its name would pose a joint
                # that shares it: a mesh named like a joint, say
                if node_list[channel.node] is None:
                    continue

                node_name = data.nodes[channel.node].name
                if node_name in hierarchy_data:
                    attribute = channel.path
                    sampler   = animation.samplers[channel.sampler]
                    values    = sampler.keyframe_values
                    values    = values[pose_frame]

                    if attribute in ["scale", "translation", "rotation"]:
                        if attribute == "translation":
                            hierarchy_data[node_name].translate = values * scale_factor
                        elif attribute == "rotation":
                            q0    = hierarchy_data[node_name].quaternion
                            q1    = values
                            delta = q_multiply(q_conjugate(q0), q1)
                            hierarchy_data[node_name].rotate = np.degrees(
                                quaternion_to_euler(
                                    delta, hierarchy_data[node_name].rotate_order
                                )[0]
                            )
                        else:
                            hierarchy_data[node_name].scale = values

        return hierarchy_data

    @classmethod
    def load_fbx(cls, filename, verbose: bool = True):
        """the nodes of an fbx file at their own values, whether it holds a
        take or not, a mesh's node among them (its shape left out): a
        HierarchyData, or a view of its nodes' copies; ``verbose`` False
        silences the read's warnings"""
        from cgmath.formats._load import load_nodes

        skeleton = load_nodes(filename, verbose)
        if issubclass(cls, HierarchyData):
            if cls is not HierarchyData:
                raise NotImplementedError(f"{cls.__name__}.load_fbx: {_FORK} reads a HierarchyData skeleton")
            return skeleton
        return cls(node.copy() for node in skeleton)

    def save_fbx(self, filename, as_ascii=False):
        """the nodes written as a skeleton, as ``cgmath.formats.save_fbx``
        writes one: a view's nodes copied into a HierarchyData first"""
        skeleton = self
        if type(self) is not HierarchyData:
            skeleton = HierarchyData(node.copy() for node in self)  # a view, or a list built by hand
        _save_fbx(filename, skeleton, as_ascii=as_ascii)

    # --------- vectorized properties and methods --------- #
    def set_rotate_to_joint_orient(self) -> None:
        """sets rotate to 0 and applies all rotation to joint_orient

        On a clip every node and frame is solved at once.
        """
        self._orient(into_rotate=False)

    def set_joint_orient_to_rotate(self) -> None:
        """sets joint_orient to 0 and applies all rotation to rotate

        On a clip every node and frame is solved at once.
        """
        self._orient(into_rotate=True)

    def _orient(self, into_rotate: bool) -> None:
        for owner, nodes in _by_owner(self[:]):
            frames = _clip_frames(owner)
            if frames is not None:
                _orient_rows(frames, frames.rows_of(nodes), into_rotate)
            elif into_rotate:
                for node in nodes:
                    node.set_joint_orient_to_rotate()
            else:
                for node in nodes:
                    node.set_rotate_to_joint_orient()

    def swapaxes(self, axis0: int, axis1: int, negate: bool = False, swap_rotate_order: bool = False) -> None:
        """swaps two local axes on every node in the view

        every node is solved at once, over every frame of a clip: each swapped
        node's world becomes the permutation times what it was and each of its
        children keeps its world, so the result does not depend on the order
        the view happens to be in. The result is the per node method's run
        parent first, channels and worlds, a swapped node's mirror on the axes
        the swap puts it on, where a matrix setter puts it on scale z, the
        exceptions it makes included: a restored child's mirror on x or y goes
        to z, and its segment scale compensated children move with it; a joint
        child holding shear with a mirror of its own on x or y can move, and a
        segment scale compensated joint child of a node holding shear and a
        segment scale compensated child of a compensated transform child of
        one move too. The two part by round-off: about 1e-13 on a rig of
        moderate scales, up to 2.1e-8 of scale and rotate under a scale 1e-4
        of its neighbours, and near gimbal lock, where the euler split gains
        on it, up to 2.2e-3 under such a scale, about 1e-6 without.

        ``swap_rotate_order`` lets each swapped node's rotate order
        follow the swap, so that its rotate keeps its three angles, in
        another place, one with another sign, and is not solved again;
        the default leaves the rotate orders alone and solves it
        (:meth:`TransformData.swapaxes`).
        """
        _axis_permutation(axis0, axis1, negate)  # bad axes raise before anything moves
        for owner, nodes in _by_owner(self[:]):
            if owner is None:
                for node in nodes:
                    node.swapaxes(axis0, axis1, negate=negate, swap_rotate_order=swap_rotate_order)
                continue

            frames = _RigFrames(owner)
            _swap_rows(frames, frames.rows_of(nodes), axis0, axis1, negate, swap_rotate_order)

    def set_rotate_order(self, order) -> None:
        """
        Changes every node's rotate order and keeps the pose.

        ``order`` is one order for every node or one per node, each 0..5 or
        the axes as a string, eg: ``"zyx"``. Every node is solved at once,
        over every frame of a clip; see :meth:`TransformData.set_rotate_order`.
        """
        if _is_sequence(order):
            orders = [_rotate_order_index(o) for o in order]
            if len(orders) != len(self):
                raise ValueError(f"got {len(orders)} rotate orders for {len(self)} nodes")
        else:
            orders = [_rotate_order_index(order)] * len(self)

        wanted = {id(node): o for node, o in zip(self, orders)}
        for owner, nodes in _by_owner(self[:]):
            if owner is None:
                for node in nodes:
                    node.set_rotate_order(wanted[id(node)])
                continue

            frames = _RigFrames(owner)
            rows   = frames.rows_of(nodes)
            _reorder_rows(frames, rows, [wanted[id(n)] for n in nodes])

    def get_roots(self) -> "TransformList":
        """returns all contained nodes parented to the world"""
        lookups = _Lookups()
        return self._view([obj for obj in self if lookups.parent(obj) is None])

    def get_parents(self) -> np.ndarray:
        """returns each node's parent index in its owning hierarchy, -1 for none

        A parent_uuid no node of the hierarchy carries gives -1 too, as
        get_parent_matrix reads such a node as a root.
        """
        lookups = _Lookups()
        parents = []
        for node in self:
            parent = lookups.parent(node)
            if isinstance(parent, TransformData):
                parents.append(lookups.index(parent))
            else:
                parents.append(-1)
        return np.array(parents, dtype=int)

    def set_parent(
        self,
        parent:      Union["TransformData", str, None],
        world_space: bool                              = True,
    ) -> None:
        """sets all the nodes under a given parent

        ``parent`` is a node, its uuid or a name, as TransformData.set_parent
        takes it, and each node keeps the parent's uuid. The result is the
        one a node at a time gives: every node to the world, then each under
        ``parent``, resolved once the first pass has moved the nodes, the
        parent itself left at the world when it is one of them. Each node's
        branch moves to the end of the list, where its last move puts it. A
        parent that hangs below one of the nodes raises ValueError before
        anything moves.

        Nodes of one hierarchy are done together, in one pass over it. In
        world space every node that is no joint keeps the world matrix it
        holds at its turn, a joint as TransformData.set_parent says, solved
        for every node at once, over every frame of a clip, and each rotate
        curve the solve rebuilds goes through euler_filter, frame 0 kept; a
        node that already held its world on every frame keeps its keys as
        they are. Where solving one node would move a later one before its
        turn -- a shear a joint's channels can not hold, the matrix setter's
        keep test holding a node's channels, or a new scale reaching a
        segment scale compensated child -- the nodes are solved one at a
        time instead, each over every frame at once, the list still
        reordered once, and a node a move reached before its turn keeps the
        world that left it: a segment scale compensated node under a node
        moved before it, and what hangs below that node, can leave the
        world it started from.
        """
        nodes  = self[:]
        owners = _by_owner(nodes)
        if len(owners) == 1 and isinstance(owners[0][0], HierarchyData):
            _reparent(owners[0][0], list(nodes), parent, world_space)
            return

        # nodes of several hierarchies, or of none: one at a time
        for node in nodes:
            node.set_parent(None, world_space=world_space)

        # parent to new node if parent is not None
        if parent is not None:
            for node in nodes:
                # ignore self
                if node != parent:
                    node.set_parent(parent, world_space=world_space)

    def add_prefix(self, prefix: str) -> None:
        """adds a prefix to the node's name"""
        for node in self.list:
            node.add_prefix(prefix)

    def add_suffix(self, suffix: str) -> None:
        """adds a suffix to the node's name"""
        for node in self.list:
            node.add_suffix(suffix)

    # --- user defined attributes, as properties --- #

    def __getattr__(self, name: str):
        """a user defined attribute read on every node of the view, as
        ``h.heroHeight``: one value per node, None where a node has none"""
        nodes = None if name.startswith("_") else self.__dict__.get("list")
        if nodes and any(_has_user_attr(node, name) for node in nodes):
            return [
                _user_value(node.user_defined_attributes, name)
                if _has_user_attr(node, name)
                else None
                for node in nodes
            ]
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __setattr__(self, name: str, value) -> None:
        """sets a user defined attribute on every node of the view that has it,
        as ``h.heroHeight = 1.8``: every value is converted before any is
        written. A name the class declares is set on the list, as
        DataList.__setattr__ sets it; any other the class has -- a method, a
        class setting, a read-only property -- or a private one raises, and
        so does a name no node has, instead of landing on the list."""
        cls      = type(self)
        writable = cls.__dict__.get("_WRITABLE_CACHE")
        if writable is None:
            writable = cls._writable()
        if name in writable:
            object.__setattr__(self, name, value)
            return

        # a user attribute is public, and never a name the class has; such a
        # name is looked for once more on the class as it is now
        if name.startswith("_") or _class_attribute(cls, name) is not _NO_DEFAULT:
            if name not in cls._writable(fresh=True):
                raise _refusal(cls, name)
            object.__setattr__(self, name, value)
            return

        nodes = [n for n in self.__dict__.get("list", []) if _has_user_attr(n, name)]
        if not nodes:
            raise AttributeError(
                f"{type(self).__name__!r} has no attribute {name!r} and no node has "
                f"a user attribute of that name; add_user_attribute() creates one"
            )
        writes = [_user_writes(node.user_defined_attributes, name, value, node.name) for node in nodes]
        for node, done in zip(nodes, writes):
            owner = node._hierarchy
            if isinstance(owner, _FramePose) or (isinstance(owner, _Clip) and owner._blocks):
                owner._user_played(node, name, done)
                continue
            for spec, converted in done:
                spec["value"] = converted

    def __dir__(self):
        names = set(super().__dir__())
        for node in self.__dict__.get("list", []):
            names.update(node.user_defined_attributes)
        return sorted(names)

    def add_user_attribute(
        self,
        name:           str,
        value:          Any,
        attribute_type: Optional[str] = None,
        keyable:        bool          = True,
        enum_names:     Optional[str] = None,
    ) -> None:
        """add_user_attribute() on every node of the view, all or nothing"""
        specs = []
        for node in self:
            node._check_new_user_attr(name)
            label = f"{node.name}.{name}"
            spec  = _new_user_attr(value, attribute_type, keyable, enum_names, label)
            specs.append((node, spec))
        for node, spec in specs:
            node.user_defined_attributes[name] = spec

    def _parent_first(self) -> List[int]:
        """view indices ordered so an ancestor is always written before a child

        setters that solve against the parent's world matrix -- world_matrix,
        matrix and the match_* methods -- give a different answer depending on
        write order: a child written before its parent solves against the old
        parent and is then dragged when the parent moves. depth is measured in
        the owning hierarchy, so a view that skips levels still orders right.
        """
        return TransformList._owning_parent_first(self)

    @staticmethod
    def _owning_parent_first(nodes, within: bool = False) -> List[int]:
        """:meth:`_parent_first` for any sequence of nodes, eg: a pairing

        Depth counts every ancestor in the owning hierarchy, the ones left
        out of ``nodes`` too. Each node met on the way up is resolved once,
        through one index of the rig, into one parent array over all of
        them, so the cost is a pass over the rig rather than a walk to the
        root from every node. ``within``: only the ancestors ``nodes`` holds
        count, a node whose parent it leaves out being a root, as in a file
        written from them: their roots keep the order ``nodes`` lists them in.
        """
        lookups = _Lookups()
        met, place = [], {}

        def slot(node) -> int:
            if id(node) not in place:
                place[id(node)] = len(met)
                met.append(node)
            return place[id(node)]

        rows    = [slot(node) for node in nodes]
        parents = []
        while len(parents) < len(met):
            # a parent outside the hierarchy resolves to a string, which
            # ends the chain; _chain_depths guards a cyclic parent_uuid
            parent = lookups.parent(met[len(parents)])
            if not isinstance(parent, TransformData):
                parents.append(-1)
            elif within:
                parents.append(place.get(id(parent), -1))
            else:
                parents.append(slot(parent))

        depth = _chain_depths(parents)[rows]
        return list(np.argsort(depth, kind="stable"))

    def _match_operands(self, other, ndim: int) -> list:
        """resolves a match_* operand into one value per node in the view

        ``ndim`` is the dimension a per-node sequence would have, so a value
        one dimension shallower broadcasts to every node instead.
        """
        if isinstance(other, (_Part, _Frames)):
            raise TypeError("a clip holds every frame: match a pose to one of them, eg: clip.frames[i]")
        if isinstance(other, TransformData):
            return [other] * len(self)

        if isinstance(other, (TransformList, list, tuple)) and all(
            isinstance(x, TransformData) for x in other
        ):
            if len(other) != len(self):
                raise ValueError(
                    f"expected {len(self)} nodes to match against, got {len(other)}"
                )
            return list(other)

        if _is_sequence(other, ndim=ndim):
            if len(other) != len(self):
                raise ValueError(
                    f"expected {len(self)} values to match against, got {len(other)}"
                )
            return list(np.asarray(other))

        return [other] * len(self)

    def get_children(self) -> "TransformList":
        """returns the children of every node in the view, without duplicates"""
        lookups = _Lookups()
        children, seen = [], set()
        for node in self:
            for child in lookups.children(node):
                if child.uuid not in seen:
                    seen.add(child.uuid)
                    children.append(child)

        return self._view(children)

    def get_branch(self) -> "TransformList":
        """returns every node in the view and all of their decendents

        Each node's branch in the order its own get_branch() lists it, parent
        before children. A node already walked is not walked again, which
        also ends a cyclic parent_uuid.
        """
        branch, seen = [], set()
        for member in _walk(self, _Lookups()):
            if member.uuid not in seen:
                seen.add(member.uuid)
                branch.append(member)

        return self._view(branch)

    def get_parent_matrix(self) -> np.ndarray:
        """returns every node's parent worldspace matrix"""
        return np.array([node.get_parent_matrix() for node in self])

    def to_attributes(self, mapping: dict = MAYA_ATTRIBUTE_MAP) -> List[dict]:
        """returns every node's attributes as a list of dicts

        ``mapping`` is read as TransformData.to_attributes reads it: a field
        named ``"translate"`` or ``"_translate"``. Where SDF primitives sit
        among other nodes, on which ``"radius"`` is the joint radius too,
        ``"_sdf_radius"`` names the primitives' radius.
        """
        return [node.to_attributes(mapping) for node in self]

    def match_translate(
        self, other, x: bool = True, y: bool = True, z: bool = True
    ) -> None:
        """matches the world position of a node, a list of nodes or a translation
        """
        # the head of a multi-frame clip writes its frame through the clip solve
        if _clip_setter(self, "translate", other, axes=(x, y, z)):
            return

        others = self._match_operands(other, ndim=2)
        for i in self._parent_first():
            self[i].match_translate(others[i], x=x, y=y, z=z)

    def match_rotate(self, other) -> None:
        """matches the world rotation of a node, a list of nodes or a rotation
        """
        # the head of a multi-frame clip writes its frame through the clip solve
        if _clip_setter(self, "rotate", other):
            return

        others = self._match_operands(other, ndim=2)
        for i in self._parent_first():
            self[i].match_rotate(others[i])

    def match_matrix(self, other) -> None:
        """matches the world matrix of a node or a list of nodes
        """
        # the head of a multi-frame clip writes its frame through the clip solve
        if _clip_setter(self, "match", other):
            return

        others = self._match_operands(other, ndim=3)
        for i in self._parent_first():
            self[i].match_matrix(others[i])

    def aim_at(
        self,
        target,
        aim_axis = 0,
        up_axis  = 1,
        up       = (0.0, 1.0, 0.0),
    ) -> "TransformList":
        """turns every node so its ``aim_axis`` points at its target and its
        ``up_axis`` leans toward its up, as :meth:`TransformData.aim_at`
        turns one; returns the list

        ``target`` is one world position, node, name or uuid for every
        node, or one each: (n, 3) positions or a list of nodes, names, uuids
        and positions. ``up`` likewise: one world vector, node, name, uuid or
        None for every node, or one each.

        A node turns after every node of the list whose turn moves it, its
        target or its up node, so it aims from where it ends up at where its
        target ends up: the nodes that wait on none turn together, then the
        nodes that waited on them, and so on. On the playback head of a
        multi-frame clip each of those turns is a clip solve, as
        :meth:`match_rotate` makes it.

        Raises ValueError when a node's target or up node is below it, and
        when the targets close a loop, a node's target turning with a node
        that aims at it; nothing turns before it raises.
        """
        aim, side = _aim_axes(aim_axis, up_axis)
        nodes   = list(self)
        targets = _aim_per_node(nodes, target, "target", allow_none=False)
        ups     = _aim_per_node(nodes, up, "up", allow_none=True)
        place   = {id(node): i for i, node in enumerate(nodes)}
        lookups = _Lookups()

        def listed_above(node) -> set:
            found, seen = set(), set()
            current = lookups.parent(node)
            while isinstance(current, TransformData) and id(current) not in seen:
                seen.add(id(current))
                if id(current) in place:
                    found.add(place[id(current)])
                current = lookups.parent(current)
            return found

        needs = []
        for node, (aimed, _), (lean, _) in zip(nodes, targets, ups):
            need = listed_above(node)
            for other, what in ((aimed, "target"), (lean, "up")):
                if other is None:
                    continue
                if _is_above(node, other):
                    raise ValueError(f"{what} {other.name!r} is below {node.name!r} and would move as it turns")
                need |= listed_above(other)
            needs.append(need)
        wave = _waves(needs, "the targets")

        for w in range(max(wave, default=-1) + 1):
            members = [i for i in range(len(nodes)) if wave[i] == w]
            worlds  = np.array([nodes[i].world_matrix for i in members])
            here    = worlds[:, 3, :3]
            points = np.array([
                targets[i][0].world_matrix[3, :3] if targets[i][0] is not None else targets[i][1]
                for i in members
            ])
            starts = np.array([_parent_axes(nodes[i]) for i in members])
            nows   = _no_mirror(_unit_rows(worlds[:, :3, :3]))
            axes   = nows.copy()
            moved  = np.zeros(len(members), dtype=bool)

            # nodes with no up turn the shortest way; the others lean
            free = [k for k, i in enumerate(members) if ups[i][0] is None and ups[i][1] is None]
            lean = [k for k, i in enumerate(members) if not (ups[i][0] is None and ups[i][1] is None)]
            if free:
                axes[free], moved[free] = _aim_turns(
                    aim, side, points[free] - here[free], None, starts[free], nows[free]
                )
            if lean:
                toward = np.array([
                    ups[members[k]][0].world_matrix[3, :3] - here[k]
                    if ups[members[k]][0] is not None
                    else ups[members[k]][1]
                    for k in lean
                ])
                axes[lean], moved[lean] = _aim_turns(
                    aim, side, points[lean] - here[lean], toward, starts[lean], nows[lean]
                )

            turned = [k for k in range(len(members)) if moved[k]]
            if turned:
                view = self._view([nodes[members[k]] for k in turned])
                view.match_rotate(_as_quaternion(axes[turned]))
        return self

    def orient_chain(
        self,
        aim_axis:    Union[int, str, np.ndarray]                          = "x",
        up_axis:     Union[int, str, np.ndarray]                          = "y",
        aim_method:  str                                                  = "first",
        up_method:   str                                                  = "fit",
        up_vector:   Union[np.ndarray, tuple, "TransformData", str, None] = None,
        end_method:  str                                                  = "parent",
        world_space: bool                                                 = True,
    ) -> None:
        """orients every node down its chain, as Maya's orient joint does:
        its ``aim_axis`` at the next node of the list below it, its
        ``up_axis`` by the ``up_method`` rule, a joint's orientation in
        joint_orient, a transform's in rotate

        Each node aims at its nearest descendants in the list that do not
        sit on it, as ``aim_method`` picks among them:

        - ``"first"``: the first in hierarchy order where several are as
          near, as Maya aims a joint at its first child;
        - ``"mean"``: where two branches below it or more hold one, the
          mean of each branch's nearest, as a hand aims between its
          fingers; its chain ends there and each branch starts its own. A
          mean sitting on the node, as a pelvis's spine and legs can give,
          falls back to ``"first"``.

        A node with none is the end of its chain, and ``end_method`` places
        it:

        - ``"parent"``: the axes of its nearest ancestor in the list;
        - ``"child"``: aimed at its children, listed or not, that do not
          sit on it, as ``aim_method`` picks, as Maya's orient joint aims a
          joint; with none, its world kept, as Maya keeps a joint with no
          child;
        - ``"world"``: the world's axes;
        - ``"keep"``: its world kept, the turn of the node it hangs from
          taken in a joint's joint_orient, a transform's rotate.

        ``up_method`` is the rule the up axis follows, and ``up_vector``
        what the last two read:

        - ``"fit"``: one plane for each chain, the best fit through its
          nodes, signed as its bends;
        - ``"plane"``: the bend at each node, the bone to its target crossed
          with the bone from the node above, flips undone down the chain; a
          straight run takes its neighbour's;
        - ``"vector"``: ``up_vector``, a (3,) world vector, which the up
          axis leans toward at each node, as Maya's secondaryAxisOrient;
        - ``"pole"``: the plane through the chain's first node, its last
          and the pole, ``up_vector``: a node, its name or its uuid.

        The planes lay the up axis along their normal. A node bending less
        than 0.1 degree, about 1 mm over a 50 cm bone, counts as straight:
        the noise of nodes placed in a line by hand, where a pre-bend is a
        degree or more. Where the rule gives no direction across a bone, a
        straight chain, a pole on its line, a vector along the bone or a
        mean-aimed node with nothing listed above it, the node turns the
        shortest way from its parent's axes, as Maya's does.

        A joint's orientation lands in joint_orient, its rotate and
        rotate_axis zeroed, its pose folded in, as Maya's orient joint
        leaves it; another node's lands in rotate. Positions never move. A
        child left out of the list keeps its world with ``world_space``, as
        Maya keeps it: a joint's translate and joint_orient rewritten and its
        rotate kept, another node's translate and rotate. Without it the
        child keeps its channels and moves with the node it hangs from. A
        child in the list always keeps its place.

        Raises ValueError for an ``aim_method``, ``up_method`` or
        ``end_method`` it does not know; for an ``up_vector`` given to a
        rule that does not read it, missing from one that does, or of the
        wrong kind for it, never guessing the rule from it; for aim and up
        axes along one line; and for a node it turns holding a scale that
        is not even, whose children would need shear. TypeError for the
        nodes of a clip, whose rest pose this edits. Nothing moves before it
        raises.
        """
        aim, side = _aim_axes(aim_axis, up_axis)
        if aim_method not in ("first", "mean"):
            raise ValueError(f"aim_method takes 'first' or 'mean', not {aim_method!r}")
        if up_method not in ("fit", "plane", "vector", "pole"):
            raise ValueError(f"up_method takes 'fit', 'plane', 'vector' or 'pole', not {up_method!r}")
        if end_method not in ("parent", "child", "world", "keep"):
            raise ValueError(f"end_method takes 'parent', 'child', 'world' or 'keep', not {end_method!r}")

        # up_vector: read by "vector" and "pole" only, and never guessed from
        reads = {"vector": "a (3,) world vector", "pole": "a node, its name or uuid"}
        if up_method not in reads:
            if up_vector is not None:
                raise ValueError(f"up_vector is read by up_method 'vector' or 'pole', and up_method is {up_method!r}")
        elif up_vector is None:
            raise ValueError(f"up_method {up_method!r} needs up_vector: {reads[up_method]}")
        vector = None
        if up_method == "vector":
            if isinstance(up_vector, (TransformData, str)):
                named = up_vector.name if isinstance(up_vector, TransformData) else up_vector
                raise ValueError(f"up_vector {named!r} is a node, which makes a pole: pass up_method='pole'")
            vector = _point3(up_vector, "up_vector")
            if not vector.any():
                raise ValueError("up_vector is a zero vector, which gives the up axis no direction")

        nodes, seen = [], set()
        for node in self:
            if id(node) not in seen:
                seen.add(id(node))
                nodes.append(node)
        if not nodes:
            return
        _refuse_clip(nodes, "orient_chain")

        count   = len(nodes)
        lookups = _Lookups()
        place   = {id(node): i for i, node in enumerate(nodes)}
        points  = np.array([node.world_matrix[3, :3] for node in nodes])
        span    = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        near    = _ALONG * (span if span > 0.0 else 1.0)

        def unit(v):
            return v / np.linalg.norm(v)

        # the pole: a node, or the name or uuid of one of the list's hierarchy
        pole = None
        if up_method == "pole":
            try:
                node = _aim_node(nodes[0], up_vector, "up_vector")
            except ValueError:
                raise ValueError(f"up_vector {up_vector!r} names no node of the hierarchy") from None
            if node is None:
                raise ValueError(f"up_method 'pole' takes {reads['pole']} as up_vector, not a vector")
            pole = node.world_matrix[3, :3]

        def first_of(level, wanted, met):
            """the first node, level by level from ``level`` down, ``wanted`` takes"""
            while level:
                for child in level:
                    if wanted(child):
                        return child
                following = []
                for child in level:
                    if id(child) not in met:
                        met.add(id(child))
                        following.extend(lookups.children(child))
                level = following
            return None

        def position(node):
            return points[place[id(node)]] if id(node) in place else node.world_matrix[3, :3]

        def aim_of(i, wanted):
            """what nodes[i] aims at among the nodes below it ``wanted``
            takes, as aim_method picks: (the node, its position), (None, the
            mean) for a mean of branches, or (None, None)"""
            below = list(lookups.children(nodes[i]))
            if aim_method == "mean":
                heads = [first_of([child], wanted, {id(nodes[i])}) for child in below]
                heads = [head for head in heads if head is not None]
                if len(heads) > 1:
                    mean = np.mean([position(head) for head in heads], axis=0)
                    if np.linalg.norm(mean - points[i]) > near:
                        return None, mean
            found = first_of(below, wanted, {id(nodes[i])})
            return found, (None if found is None else position(found))

        # what each node aims at: its nearest listed descendants off it, or
        # for an end its children off it, with end_method="child"; a mean
        # names no node, so the chain ends there
        targets = [None] * count
        aims    = [None] * count
        for i in range(count):
            found, point = aim_of(
                i, lambda c, i=i: id(c) in place and np.linalg.norm(points[place[id(c)]] - points[i]) > near
            )
            if point is not None:
                targets[i] = None if found is None else place[id(found)]
                aims[i]    = point
            elif end_method == "child":
                aims[i] = aim_of(i, lambda c, i=i: np.linalg.norm(position(c) - points[i]) > near)[1]

        # each node's nearest listed ancestor, the bone it comes in by
        above = [None] * count
        for i, node in enumerate(nodes):
            current, met = lookups.parent(node), set()
            while isinstance(current, TransformData) and id(current) not in met:
                if id(current) in place:
                    above[i] = place[id(current)]
                    break
                met.add(id(current))
                current = lookups.parent(current)

        aimed  = [point is not None for point in aims]
        toward = [aims[i] - points[i] if aimed[i] else None for i in range(count)]
        turns = [
            aimed[i] or end_method == "world" or (end_method == "parent" and above[i] is not None)
            for i in range(count)
        ]
        for i, node in enumerate(nodes):
            scale = np.asarray(node.scale, dtype=float)
            if turns[i] and np.ptp(scale) > 1e-9 * np.abs(scale).max():
                raise ValueError(
                    f"{node.name!r} holds an uneven scale {scale.tolist()}: turning it would shear its children"
                )

        order = TransformList._owning_parent_first(nodes)

        # the bend at each node, flips undone down the chain, a straight
        # run taking the bend above it, a chain's head the first below it
        normal = [None] * count
        if up_method != "vector":
            for i in order:
                if not aimed[i]:
                    continue
                bend, p = None, above[i]
                if p is not None and np.linalg.norm(points[i] - points[p]) > near:
                    crossed = np.cross(unit(toward[i]), unit(points[i] - points[p]))
                    if np.linalg.norm(crossed) > _STRAIGHT:
                        bend = unit(crossed)
                ahead = normal[p] if p is not None else None
                if bend is None:
                    normal[i] = ahead
                elif ahead is not None and np.dot(bend, ahead) < 0.0:
                    normal[i] = -bend
                else:
                    normal[i] = bend
            for i in order:
                if aimed[i] and normal[i] is None:
                    j, met = targets[i], set()
                    while j is not None and normal[j] is None and j not in met:
                        met.add(j)
                        j = targets[j]
                    if j is not None:
                        normal[i] = normal[j]

        # a chain: a node no other aims at, then each target in turn
        if up_method in ("fit", "pole"):
            aimed_at = {targets[i] for i in range(count) if targets[i] is not None}
            chains   = []
            for i in order:
                if i in aimed_at:
                    continue
                chain, j, met = [], i, set()
                while j is not None and j not in met:
                    met.add(j)
                    chain.append(j)
                    j = targets[j]
                chains.append(chain)

            bends = list(normal)
            for chain in chains:
                tip   = chain[-1]
                spots = [points[j] for j in chain]
                if aimed[tip] and targets[tip] is None:
                    spots.append(aims[tip])  # an end aimed at a child left out, or a mean

                plane = None
                if up_method == "fit" and len(spots) >= 3:
                    # a straight chain, no node of it bending _STRAIGHT or
                    # more, fits no plane
                    bones = np.diff(spots, axis=0)
                    bones = bones / np.linalg.norm(bones, axis=1, keepdims=True)
                    if (np.linalg.norm(np.cross(bones[:-1], bones[1:]), axis=1) > _STRAIGHT).any():
                        _, _, rows = np.linalg.svd(np.array(spots) - np.mean(spots, axis=0))
                        plane = rows[-1]
                        signs = [bends[j] for j in chain if bends[j] is not None]
                        if signs and np.dot(plane, np.sum(signs, axis=0)) < 0.0:
                            plane = -plane
                elif up_method == "pole":
                    along   = spots[-1] - spots[0]
                    to_pole = pole - spots[0]
                    crossed = np.cross(along, to_pole)
                    if np.linalg.norm(crossed) > _ALONG * np.linalg.norm(along) * np.linalg.norm(to_pole):
                        plane = unit(crossed)
                for j in chain:
                    normal[j] = plane

        axes = [None] * count
        for i in order:
            node = nodes[i]
            if aimed[i]:
                lean = vector if up_method == "vector" else normal[i]
                lean = np.zeros(3) if lean is None else lean
                now  = _no_mirror(_unit_rows(node.world_matrix[:3, :3]))
                turned, _  = _aim_turns(aim, side, toward[i][None], lean[None], _parent_axes(node)[None], now[None])
                axes[i] = turned[0]
            elif end_method == "parent" and above[i] is not None:
                axes[i] = axes[above[i]]
            elif end_method == "world":
                axes[i] = np.eye(3)
            if axes[i] is None:
                continue

            # the children keep their world while the node turns: every
            # listed one, and the others with world_space
            children = [child for child in lookups.children(node) if world_space or id(child) in place]
            worlds   = [child.world_matrix for child in children]
            node.match_rotate(_as_quaternion(axes[i]))
            if node.node_type == "joint":
                node.set_rotate_to_joint_orient()
            for child, world in zip(children, worlds):
                _keep_world(child, world)

    @property
    def uuid(self) -> List[str]:
        """returns a list of all node uuids"""
        return [x.uuid for x in self]

    @property
    def indices(self) -> np.ndarray:
        """returns each node's index in its owning hierarchy

        named ``indices`` rather than ``index`` because ``DataList.index`` is
        already the name-lookup method.
        """
        lookups = _Lookups()
        return np.array([lookups.index(node) for node in self])

    @property
    def unique_name(self) -> np.ndarray:
        """whether each node's name is its own in its owning hierarchy"""
        lookups = _Lookups()
        return np.array([lookups.unique_name(node) for node in self])

    @property
    def matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.matrix)
        return np.array(values)

    @matrix.setter
    def matrix(self, M: np.ndarray) -> None:
        # the head of a multi-frame clip writes its frame through the clip solve
        if _clip_setter(self, "local", M):
            return

        M = np.asarray(M)

        # decomposing a local matrix reads the parent's scale through
        # parent_scale_inverse, so parents have to be written first
        order = self._parent_first()
        if _is_sequence(M, ndim=3):
            for i in order:
                self[i].matrix = M[i]
        else:
            for i in order:
                self[i].matrix = M

    @property
    def world_matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.world_matrix)
        return np.array(values)

    @world_matrix.setter
    def world_matrix(self, M: np.ndarray) -> None:
        # the head of a multi-frame clip writes its frame through the clip solve
        if _clip_setter(self, "world", M):
            return

        M = np.asarray(M)

        # solving a local matrix reads the parent's world matrix, so a child
        # written before its parent lands on the wrong spot
        order = self._parent_first()
        if _is_sequence(M, ndim=3):
            for i in order:
                self[i].world_matrix = M[i]
        else:
            for i in order:
                self[i].world_matrix = M

    @property
    def scale(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.scale)
        return np.array(values)

    @scale.setter
    def scale(self, value: np.ndarray) -> None:
        value = np.asarray(value)

        if _is_sequence(value, ndim=2):
            for i, node in enumerate(self):
                node.scale = value[i]
        else:
            for node in self:
                node.scale = value

    @property
    def shear(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.shear)
        return np.array(values)

    @shear.setter
    def shear(self, value: np.ndarray) -> None:
        value = np.asarray(value)

        if _is_sequence(value, ndim=2):
            for i, node in enumerate(self):
                node.shear = value[i]
        else:
            for node in self:
                node.shear = value

    @property
    def rotate(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.rotate)
        return np.array(values)

    @rotate.setter
    def rotate(self, value: np.ndarray) -> None:
        value = np.asarray(value)

        if _is_sequence(value, ndim=2):
            for i, node in enumerate(self):
                node.rotate = value[i]
        else:
            for node in self:
                node.rotate = value

    @property
    def translate(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.translate)
        return np.array(values)

    @translate.setter
    def translate(self, value: np.ndarray) -> None:
        value = np.asarray(value)

        if _is_sequence(value, ndim=2):
            for i, node in enumerate(self):
                node.translate = value[i]
        else:
            for node in self:
                node.translate = value

    @property
    def rotate_order(self) -> np.ndarray:
        """every node's rotate order, 0..5

        Setting it, one order for all or one per node, changes the orders
        alone, as Maya's setAttr does, so the nodes turn.
        :meth:`set_rotate_order` keeps the pose instead.
        """
        values = []
        for node in self:
            values.append(node.rotate_order)
        return np.array(values)

    @rotate_order.setter
    def rotate_order(self, value) -> None:
        if _is_sequence(value):
            for i, node in enumerate(self):
                node.rotate_order = value[i]
        else:
            for node in self:
                node.rotate_order = value

    @property
    def rotate_axes(self) -> List[str]:
        """returns each node's rotate order as a string"""
        return [node.rotate_axes for node in self]

    @property
    def rotate_axis(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.rotate_axis)
        return np.array(values)

    @rotate_axis.setter
    def rotate_axis(self, value: np.ndarray) -> None:
        value = np.asarray(value)

        if _is_sequence(value, ndim=2):
            for i, node in enumerate(self):
                node.rotate_axis = value[i]
        else:
            for node in self:
                node.rotate_axis = value

    @property
    def parent_scale_inverse(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.parent_scale_inverse)
        return np.array(values)

    @property
    def joint_orient(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.joint_orient)
        return np.array(values)

    @joint_orient.setter
    def joint_orient(self, value: np.ndarray) -> None:
        value = np.asarray(value)

        if _is_sequence(value, ndim=2):
            for i, node in enumerate(self):
                node.joint_orient = value[i]
        else:
            for node in self:
                node.joint_orient = value

    @property
    def segment_scale_compensate(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.segment_scale_compensate)
        return np.array(values)

    @segment_scale_compensate.setter
    def segment_scale_compensate(self, value) -> None:
        if _is_sequence(value):
            for i, node in enumerate(self):
                node.segment_scale_compensate = value[i]
        else:
            for node in self:
                node.segment_scale_compensate = value

    @property
    def visibility(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.visibility)
        return np.array(values)

    @visibility.setter
    def visibility(self, value: bool) -> None:
        if _is_sequence(value):
            for i, node in enumerate(self):
                node.visibility = value[i]
        else:
            for node in self:
                node.visibility = value

    @property
    def radius(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.radius)
        return np.array(values)

    @radius.setter
    def radius(self, value: float) -> None:
        if _is_sequence(value):
            for i, node in enumerate(self):
                node.radius = value[i]
        else:
            for node in self:
                node.radius = value

    @property
    def draw_style(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.draw_style)
        return np.array(values)

    @draw_style.setter
    def draw_style(self, value: int) -> None:
        if _is_sequence(value):
            for i, node in enumerate(self):
                node.draw_style = value[i]
        else:
            for node in self:
                node.draw_style = value

    @property
    def node_type(self) -> List[str]:
        values = []
        for node in self:
            values.append(node.node_type)
        return values

    @node_type.setter
    def node_type(self, value) -> None:
        """
        Sets the type of every node, one value for all or one per node.
        Joints that become another type shed their joint-only attributes,
        see ``TransformData.set_node_type``; on a clip their joint_orient
        curves are folded into rotate for every node and frame at once.
        """
        if _is_sequence(value):
            values = [str(v) for v in value]
            if len(values) != len(self):
                raise ValueError(
                    f"got {len(values)} node types for {len(self)} nodes"
                )
        else:
            values = [str(value)] * len(self)

        wanted = {id(node): v for node, v in zip(self, values)}
        folded = set()
        for owner, nodes in _by_owner(self[:]):
            frames = _clip_frames(owner)
            if frames is not None:
                shed = [
                    n for n in nodes if n.node_type == "joint" and wanted[id(n)] != "joint"
                ]
                _fold_orient_rows(frames, frames.rows_of(shed))
                folded.update(id(n) for n in shed)

        for node, node_type in zip(self, values):
            node._set_node_type(node_type, fold=id(node) not in folded)

    @property
    def scale_matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.scale_matrix)
        return np.array(values)

    @property
    def shear_matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.shear_matrix)
        return np.array(values)

    @property
    def rotate_axis_matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.rotate_axis_matrix)
        return np.array(values)

    @property
    def rotate_matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.rotate_matrix)
        return np.array(values)

    @property
    def quaternion(self) -> np.ndarray:
        # the head of a multi-frame clip reads its frame, every node at once
        found = _framed_clip(self)
        if found is not None:
            clip, frame, sources = found
            clip._realign()
            span = slice(frame, frame + 1)
            return _span_quaternions(clip, _clip_columns(clip, sources), span)[0]

        values = []
        for node in self:
            values.append(node.quaternion)
        return np.array(values)

    @quaternion.setter
    def quaternion(self, Q: np.ndarray) -> None:
        # the head of a multi-frame clip writes its frame through the clip solve
        if _clip_setter(self, "quaternion", Q):
            return

        Q = np.asarray(Q)

        if _is_sequence(Q, ndim=2):
            for i, node in enumerate(self):
                node.quaternion = Q[i]
        else:
            for node in self:
                node.quaternion = Q

    @property
    def joint_orient_matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.joint_orient_matrix)
        return np.array(values)

    @property
    def parent_scale_inverse_matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.parent_scale_inverse_matrix)
        return np.array(values)

    @property
    def translate_matrix(self) -> np.ndarray:
        values = []
        for node in self:
            values.append(node.translate_matrix)
        return np.array(values)

    # --- Maya's parent and inverse matrices, read only --- #
    # each owning rig evaluated once, every node of it a read needs together,
    # as a clip's frames are (_pose_matrices), and every inverse in one call;
    # on a clip, of the frame it is bound to. A node whose parents loop
    # raises the RecursionError its world_matrix raises
    @property
    def parent_matrix(self) -> np.ndarray:
        """every node's parent world matrix, Maya's parentMatrix; read only

        (N, 4, 4), identity for a root.
        """
        return _pose_matrices(self, strict=True)[2]

    @property
    def inverse_matrix(self) -> np.ndarray:
        """every node's inverse local matrix, Maya's inverseMatrix; read only

        (N, 4, 4), a true inverse, as TransformData.inverse_matrix.
        """
        return _inverse(_pose_matrices(self, worlds=False)[0], "matrix", lambda: self.name)

    @property
    def world_inverse_matrix(self) -> np.ndarray:
        """every node's inverse world matrix, Maya's worldInverseMatrix; read only

        (N, 4, 4), a true inverse.
        """
        return _inverse(_pose_matrices(self, strict=True)[1], "world_matrix", lambda: self.name)

    @property
    def parent_inverse_matrix(self) -> np.ndarray:
        """every node's inverse parent matrix, Maya's parentInverseMatrix; read only

        (N, 4, 4), identity for a root, a true inverse.
        """
        return _inverse(_pose_matrices(self, strict=True)[2], "parent_matrix", lambda: self.name)

    # --- per axis channel components --- #
    scale_x  = _component_property("scale",        "x")
    scale_y  = _component_property("scale",        "y")
    scale_z  = _component_property("scale",        "z")

    shear_xy = _component_property("shear",        "xy")
    shear_xz = _component_property("shear",        "xz")
    shear_yz = _component_property("shear",        "yz")

    rotate_x = _component_property("rotate",       "x")
    rotate_y = _component_property("rotate",       "y")
    rotate_z = _component_property("rotate",       "z")

    translate_x = _component_property("translate",    "x")
    translate_y = _component_property("translate",    "y")
    translate_z = _component_property("translate",    "z")

    joint_orient_x = _component_property("joint_orient", "x")
    joint_orient_y = _component_property("joint_orient", "y")
    joint_orient_z = _component_property("joint_orient", "z")

    rotate_axis_x  = _component_property("rotate_axis",  "x")
    rotate_axis_y  = _component_property("rotate_axis",  "y")
    rotate_axis_z  = _component_property("rotate_axis",  "z")

    # --- pose algebra ----------------------------------------------------- #
    # `a - b` captures how `a`'s joint frames differ from `b`'s, such that
    # `(a - b) + b == a`. The delta holds a per-joint frame offset rather than
    # a local rotation difference, so `+` can re-apply it to ANY pose of the
    # source rig: a local difference is only valid at the pose it was measured
    # in, which makes it useless for converting a posed rig onto a skeleton
    # whose joint axes differ. Segment-scale-compensated scale is handled so
    # that addition is the exact inverse of subtraction.
    #
    # `by="index"` is the default: joints pair on position, names are ignored,
    # and both sides must hold the same count, order and parenting. That is
    # the usual case -- the same skeleton twice -- and it composes with
    # slicing. `by="name"` opts in to pairing on the intersection of the two
    # name sets, which is what lets a delta cover only PART of a skeleton (eg:
    # an upper body against a full rig).
    #
    # Neither pairing is safe in every case. Index pairing accepts symmetric
    # limbs exported in the opposite sibling order -- both arms share a parent
    # index, so the structure check passes and left pairs to right. Name
    # pairing only raises when NOTHING matches: a partial overlap is accepted
    # silently, converting the joints it recognises and passing the rest
    # through untouched.
    #
    # Mind the receiver: `get_delta` is called on the DESTINATION rig, and
    # `delta + rig` is spelled `rig.add_delta(delta)` -- the operator only
    # ever reads the delta from its LEFT operand, so `rig + delta` silently
    # computes something else.
    #
    # This lives on TransformList, not HierarchyData, so a delta can be taken
    # over any selection -- `rig.match("L_*")`, `rig[1:]`, `node.get_branch()`.
    # A delta must own its nodes, so `get_delta` always returns a HierarchyData
    # whatever the receiver was -- a ClipData of every frame when the other
    # side is a clip of several frames, as `add_delta` returns for a clip of
    # deltas.
    #
    # `translate=False` transfers orientation only: the delta keeps its own
    # bone offsets rather than a position difference, so the result holds the
    # source rig's proportions at any pose. The SAME value must go to both
    # calls -- the two modes store different things in the one translate
    # channel, and mixing them silently produces nonsense. It cannot be
    # inferred at apply time, which is why it is not a property of the delta.
    #
    # Two limits are inherent to carrying a delta in a hierarchy: scale is an
    # additive delta and is NOT permuted by the frame offset (`F * S * inv(F)`
    # is diagonal only when `F` is an axis permutation), so a non-unit scale
    # under a rotated frame is approximate; and a matched node whose parent is
    # absent from the subset is assumed to already be in the target frame.

    def copy(self) -> "TransformList":
        """returns a deep copy, owning the nodes it holds.

        A view owns nothing: it points every node's ``_hierarchy`` back at the
        real hierarchy, which is what lets ``get_parent``, ``world_matrix``,
        ``index`` and ``unique_name`` keep answering relative to the whole rig
        when a node is reached through a selection.

        A copy has no rig to point at. Its nodes are new objects that no
        hierarchy holds, so leaving them unowned does not preserve the link --
        there is no link -- it drops every one of those queries on the floor,
        silently: ``get_parent`` returns None for the whole copy and a caller
        rebuilding from it gets a flat list. A copy therefore has to own what
        it holds, the same reason ``get_delta`` hands back a
        :class:`HierarchyData` when it is called on a view. An object two
        nodes hold, a mesh two Objects instance, is two objects in the copy,
        as in a file: a copy is the save and load, in memory.

        Subclasses already own their nodes and keep their own class. A copy
        warns of nothing its load would: the original's load did.
        """
        if not _owns(self):
            return self._owned_copy()

        with _Copying():
            return super().copy()

    def __copy__(self):
        """
        A view: a new view over the same nodes. A hierarchy owns its nodes,
        and a node belongs to one hierarchy, so a copy that shared them would
        break the other on its first edit: it gets copy()'s own nodes.
        """
        if not _owns(self):
            return super().__copy__()
        return self.copy()

    def __deepcopy__(self, memo):
        # a view copies into a hierarchy of its own, as copy() explains
        if not _owns(self):
            new            = self._owned_copy()
            memo[id(self)] = new
            return new
        return super().__deepcopy__(memo)

    def _owned_copy(self) -> "HierarchyData":
        """Copy these nodes into an owning hierarchy of their own.

        A copied node keeps its ``parent_uuid``. When that parent is not part
        of the copy -- a selection, a slice, a partial rig -- the reference
        would dangle: the copy joins its hierarchy as any node does, a root
        of the result (:meth:`HierarchyData._join`). Each node is copied as
        its save and load gives it: an object two of them hold, a mesh two
        Objects instance, is two objects in the copy, as in a file.
        """
        return self._owned([node.copy() for node in self])

    def _owned(self, nodes: list) -> "HierarchyData":
        """
        ``nodes``, copies of these, in an owning hierarchy of their own, a
        node whose parent is not among them made a root, as any node joining
        a hierarchy is. A shallow copy is over the values its node holds: the
        nodes themselves keep their owner and parent, and an object they
        share is still one object.
        """
        return HierarchyData(nodes)

    def _matched_subset(self, other, by: str = "index"):
        """Return ``(nodes_self, nodes_other, parents)`` for paired nodes.

        ``parents`` holds, for each paired node, the index of its parent
        *within the pairing* (-1 when the parent is a root or is absent from
        it), so the scale math indexes the subset arrays correctly.
        """
        if by == "name":
            return self._pair_by_name(other)
        if by == "index":
            return self._pair_by_index(other)
        raise ValueError(f"unknown pairing {by!r}, expected 'name' or 'index'")

    def _pair_by_name(self, other):
        """Pair nodes on the intersection of their names.

        Only nodes present in both hierarchies take part, which is what lets
        a delta cover part of a skeleton -- eg: an upper body against a full
        rig. Raises on duplicate names or an empty intersection rather than
        silently producing garbage.
        """
        self_index = {}
        for i, node in enumerate(self):
            if node.name in self_index:
                raise ValueError(f"duplicate node name in self: {node.name!r}")
            self_index[node.name] = i

        other_index = {}
        for j, node in enumerate(other):
            if node.name in other_index:
                raise ValueError(f"duplicate node name in other: {node.name!r}")
            other_index[node.name] = j

        matched = [node.name for node in self if node.name in other_index]
        if not matched:
            raise ValueError("hierarchies share no matching node names")

        nodes_self  = [self[self_index[name]] for name in matched]
        nodes_other = [other[other_index[name]] for name in matched]

        subset_pos  = {name: k for k, name in enumerate(matched)}
        parents     = np.full(len(matched), -1, dtype=int)
        lookups     = _Lookups()
        for k, node in enumerate(nodes_self):
            parent = lookups.parent(node)
            if parent is not None and not isinstance(parent, str):
                parents[k] = subset_pos.get(parent.name, -1)

        return nodes_self, nodes_other, parents

    @staticmethod
    def _parent_indices(nodes) -> np.ndarray:
        """Parent of each node as a position within ``nodes``, -1 for a root."""

        # positions within THIS pairing, never `node.index`: that is the
        # position in the OWNING hierarchy, which for a selection or a
        # partial rig points at the wrong node -- or at the node itself
        position = {node.uuid: i for i, node in enumerate(nodes)}
        indices  = np.full(len(nodes), -1, dtype=int)
        lookups  = _Lookups()
        for i, node in enumerate(nodes):
            parent = lookups.parent(node)

            # a parent left out of the pairing resolves to a uuid string
            # or is simply absent; either way the node is a subset root
            if isinstance(parent, TransformData):
                indices[i] = position.get(parent.uuid, -1)
        return indices

    def _pair_by_index(self, other):
        """Pair nodes positionally, ignoring their names.

        The two hierarchies must hold the same number of nodes, in the same
        order, with the same parenting -- but NOT the same names, which is
        what lets a delta be taken between rigs that name their joints
        differently. The topology is checked rather than assumed: pairing
        unrelated joints would produce a plausible-looking wrong result
        instead of an error.
        """

        if not len(self) or len(self) != len(other):
            raise ValueError(
                f"index pairing needs equal non-zero lengths, "
                f"got {len(self)} and {len(other)}"
            )

        parents       = self._parent_indices(list(self))
        other_parents = self._parent_indices(list(other))

        mismatched = np.flatnonzero(parents != other_parents)
        if len(mismatched):
            i = int(mismatched[0])
            raise ValueError(
                f"hierarchies differ in structure at index {i}: "
                f"{self[i].name!r} has parent index {parents[i]}, "
                f"{other[i].name!r} has parent index {other_parents[i]}"
            )

        return list(self), list(other), parents

    @staticmethod
    def _parent_first_order(parents: np.ndarray) -> list:
        """Subset indices ordered so every parent precedes its children.

        Takes the parent map built by the pairing, so the order is relative to
        the pairing. :meth:`_parent_first` is the equivalent for a plain view
        and measures depth in the owning hierarchy instead.
        """
        return list(np.argsort(_chain_depths(parents), kind="stable"))

    def __isub__(self, other, by: str = "index", translate: bool = True):
        """In-place subtraction: ``self`` becomes the delta ``self - other``."""
        if not isinstance(other, TransformList):
            return NotImplemented
        nodes_self, nodes_other, parents = self._matched_subset(other, by=by)

        # snapshot every read up front: writing to a node invalidates the
        # cached world matrices of its whole branch
        s_self     = np.array([n.scale for n in nodes_self])
        s_other    = np.array([n.scale for n in nodes_other])
        h_self     = np.array([n.shear for n in nodes_self])
        h_other    = np.array([n.shear for n in nodes_other])
        w_self     = np.array([n.world_matrix for n in nodes_self])
        w_other    = np.array([n.world_matrix for n in nodes_other])
        compensate = np.array([n.segment_scale_compensate for n in nodes_self])

        # scale: additive delta around 1, divided by the parent's delta for
        # segment-scale-compensated joints (the inverse of __iadd__)
        base_delta = 1 + (s_self - s_other)
        scale      = base_delta.copy()
        for i in range(len(nodes_self)):
            if compensate[i] and parents[i] > -1:
                scale[i] = base_delta[i] / base_delta[parents[i]]

        # rotate: the frame offset F where `W_self == F * W_other`. F is fixed
        # to the bone, so it stays valid for every pose of the source
        rotate = matrix_to_quaternion(
            local_matrix(_rotation(w_self), _rotation(w_other))
        )

        # translate: a world-space offset, so __iadd__ restores a position
        # difference without re-reading it in a rotated parent frame. with
        # `translate` off it is left alone, and the delta keeps this rig's own
        # bone offsets for __iadd__ to reuse
        offset = w_self[:, 3, :3] - w_other[:, 3, :3]

        # shear: an additive delta, on every node, joints included. No solve:
        # it is arithmetic on the channel, as the delta of a scale is
        for i, node in enumerate(nodes_self):
            node.scale      = scale[i]
            node.shear      = h_self[i] - h_other[i]
            node.quaternion = rotate[i]
            if translate:
                node.translate = offset[i]

        return self

    def __sub__(self, other):
        return self.get_delta(other)

    def get_delta(
        self, other, by: str = "index", translate: bool = True
    ) -> "HierarchyData":
        """Return the delta ``self - other``, ie: what ``other`` must gain to
        become ``self``.

        The receiver is the DESTINATION: pass the rig you have and call it on
        the rig you want. The inverse is :meth:`add_delta`, so for any pair
        ``b.add_delta(a.get_delta(b)) == a``. Shear is additive, as scale is:
        a delta holds ``self - other``, and a world that shears has the
        orientation Maya's split reads off it, so the round trip lands on
        ``self`` on a rig whose worlds shear. With a mirror on a node or above
        it, or a compensated node under an uneven parent, it stays off as
        those worlds' orientations are.

        Either side may be a selection rather than a whole rig -- a
        ``match``, a slice, a branch. The result always owns its nodes, so it
        is a :class:`HierarchyData` whatever the receiver was.

        Args:
            other: the hierarchy or selection to subtract.
            by: ``"index"`` pairs positionally and ignores names, requiring
                the same joint count, order and parenting on both sides.
                ``"name"`` pairs on the intersection of the two name sets
                instead, so the delta may cover only part of a skeleton.
            translate: when False the delta carries this rig's own bone
                offsets instead of a position difference, so applying it
                keeps this rig's proportions. :meth:`add_delta` MUST be
                passed the same value -- the two store different things in
                the same channel.

        A :class:`ClipData` stands for every frame of it: the delta is
        taken against each, all solved at once, and comes back as a
        :class:`ClipData` on that clip's timebase. One frame of it,
        ``clip.frames[i]``, is one pose, like any other; so is a clip of
        one frame, or none.
        """
        # clip.frames stands for every frame of its clip: this pose, repeated
        # down the clip, is taken against each
        other, every = _framed_operand(other)
        if every:
            new = _Clip._adopt(
                self._owned_copy(), other.frame_count, other.start_frame, other.fps
            )
            new._subtract_all_frames(other, by=by, translate=translate)
            new._bind(0)
            return _public(new)

        new = self._owned_copy()
        return new.__isub__(other, by=by, translate=translate)

    def __iadd__(self, other, by: str = "index", translate: bool = True):
        """In-place addition: ``self`` (a delta) becomes ``self + other``."""
        if not isinstance(other, TransformList):
            return NotImplemented
        nodes_self, nodes_other, parents = self._matched_subset(other, by=by)

        # snapshot every read up front: the loop below writes as it goes, and
        # each write invalidates the cached world matrices of a whole branch
        s_self     = np.array([n.scale for n in nodes_self])
        s_other    = np.array([n.scale for n in nodes_other])
        h_self     = np.array([n.shear for n in nodes_self])
        h_other    = np.array([n.shear for n in nodes_other])
        f_self     = quaternion_to_matrix(np.array([n.quaternion for n in nodes_self]))
        t_self     = np.array([n.translate for n in nodes_self])
        w_other    = np.array([n.world_matrix for n in nodes_other])
        compensate = np.array([n.segment_scale_compensate for n in nodes_self])

        # scale: reconstruct the uncompensated base delta parent-first, then
        # undo the additive-around-1 offset (the inverse of __isub__)
        base_delta = s_self.copy()
        for i in self._parent_first_order(parents):
            if compensate[i] and parents[i] > -1:
                base_delta[i] = s_self[i] * base_delta[parents[i]]
        scale = s_other - 1 + base_delta

        # target world transform: the source's orientation carried into this
        # hierarchy's frame by F, at the source position plus the stored
        # offset. with `translate` off only the orientation is targeted and
        # each node keeps its own bone offset, so proportions are preserved
        target = matrix_multiply(f_self, _rotation(w_other))
        if translate:
            target[:, 3, :3] = w_other[:, 3, :3] + t_self

        # parent first, so every node solves against a parent already
        # converted into the target frame. the order comes from the OWNING
        # hierarchy, not the pairing: under a name pairing a node whose
        # parent is unpaired is a subset root there, and could be solved
        # before a paired grandparent that later moves and drags it
        for i in self._owning_parent_first(nodes_self):
            node = nodes_self[i]

            # a true inverse is required: a scaled parent's world matrix has
            # non-orthogonal rows, and matrix_local's fast affine inverse
            # (which assumes scale*rotation) would compute the wrong local
            local = np.dot(target[i], np.linalg.inv(node.get_parent_matrix()))

            node.scale      = scale[i]
            node.shear      = h_other[i] + h_self[i]
            node.quaternion = matrix_to_quaternion(_rotation(local))[0]
            if translate:
                node.translate = local[3, :3]

        return self

    def __add__(self, other):
        # the operator takes the delta on the LEFT while add_delta takes it as
        # the argument, so `delta + rig` is spelled `rig.add_delta(delta)`
        if not isinstance(other, TransformList):
            return NotImplemented
        return other.add_delta(self)

    def add_delta(
        self, delta: "HierarchyData", by: str = "index", translate: bool = True
    ) -> "HierarchyData":
        """Return ``self`` with ``delta`` applied, as a new hierarchy.

        The result is built from ``delta``, so it carries the names, joint
        orients and rotate orders of the hierarchy the delta was taken from
        -- posing a flipped rig through a delta hands back the original rig,
        not the flipped one. The inverse is :meth:`get_delta`, so for any pair
        ``b.add_delta(a.get_delta(b)) == a``; see :meth:`get_delta` for what
        stays off.

        Args:
            delta: a hierarchy produced by :meth:`get_delta`.
            by: the pairing used to build ``delta``; see :meth:`get_delta`.
            translate: pass the same value used to build ``delta``. False
                transfers orientation only, so every joint keeps the bone
                offset it already has and the rig holds its proportions at
                any pose of ``self``; a joint that moves rather than rotates
                (a root, an IK offset) will not follow.

        A :class:`ClipData` of deltas is the delta of the frame it is bound
        to. Its frame axis, ``deltas.frames``, is a delta per frame: each
        poses ``self``, all solved at once, and the result is a
        :class:`ClipData` on the delta clip's timebase, bound to its first
        frame. The axis of a clip of one frame, or none, is one delta.
        """
        # deltas.frames stands for every frame: a copy of the clip takes this
        # pose on every frame at once
        delta, every = _framed_operand(delta)
        if every:
            new = delta._rooted_copy()
            new._add_all_frames(self, by=by, translate=translate)
            new._bind(0)
            return _public(new)

        new = delta._owned_copy()
        return new.__iadd__(self, by=by, translate=translate)

    # --- overloaded methods --- #
    @overload
    def __getitem__(self, query: Union[int, str]) -> TransformData: ...

    @overload
    def __getitem__(self, query: Union[slice, List[int], np.ndarray]) -> TransformList: ...

    def __getitem__(self, query):
        """Index access that never transfers node ownership.

        Single-item access (by name or int) returns the node itself.
        Slice / sequence (fancy-index) access returns a NON-owning
        ``TransformList`` view over the same node objects -- it must NOT
        build ``self.__class__``, because a ``HierarchyData`` subclass
        would re-claim every node's ``_hierarchy`` back-pointer onto the
        throwaway result, silently corrupting the source hierarchy.
        """
        # lookup by name
        if isinstance(query, str):
            return self.list[self.index(query)]

        # fancy index (indices, names or boolean mask) -> non-owning view
        if _is_sequence(query):
            if any(isinstance(item, str) for item in query):
                query = [self.index(item) if isinstance(item, str) else item for item in query]
            query = _mask_to_indices(query, len(self.list))
            return self._view([self.list[i] for i in query])

        # slice -> non-owning view; plain int -> the node itself
        result = self.list[query]
        if isinstance(query, slice):
            return self._view(result)
        return result

    def __contains__(self, obj):
        if isinstance(obj, self.DATA_LIST_CLASS):
            obj = obj.uuid

        elif isinstance(obj, str) and not validate_uuid(obj):
            return super().__contains__(obj)

        for shape in self.list:
            if shape.uuid == obj:
                return True

        return False

    def index(self, obj, start=0, stop=None) -> int:
        """
        The position of a node, given as the node, its uuid or its name,
        searched from ``start`` up to ``stop`` the way ``list.index``
        searches: a negative bound counts from the end. ValueError when no
        node matches.
        """
        if isinstance(obj, self.DATA_LIST_CLASS):
            obj = obj.uuid

        elif isinstance(obj, str) and not validate_uuid(obj):
            return super().index(obj, start=start, stop=stop)

        start, stop, _ = slice(start, stop).indices(len(self))
        for i, shape in enumerate(self.list[start:stop], start):
            if shape.uuid == obj:
                return i

        raise ValueError("Object is not in NodeList")

    def append(self, node: "TransformData") -> None:
        # reject wrong-typed input up front (matches DataList's contract)
        if self.DATA_LIST_CLASS is not None and not isinstance(
            node, self.DATA_LIST_CLASS
        ):
            if isinstance(node, (_Part, _Frames)):
                raise TypeError(
                    f"{node} is part of a clip, on every frame: pick nodes of a clip on the clip, clip[[...]] or "
                    f"clip.match(...), or take one frame's, clip.frames[i]"
                )
            raise TypeError(f"{node} is not a valid object.")

        # if the TransformData doesn't have a unique id, assign one and
        # append it to self
        if node.uuid is None:
            while True:
                new = generate_uuid()
                if not self._holds(new):
                    node.uuid = new
                    break
            self.list.append(node)

        # otherwise make sure TransformData not already in self
        elif self._holds(node.uuid):
            raise RuntimeError("TransformData is already in NodeList")

        # append the node to the list
        else:
            self.list.append(node)

        self._listed(node)

    def extend(self, iterable) -> None:
        """appends every node in turn, exactly as append() would

        append() looks for the node's uuid through the whole list, so
        building an N node hierarchy one append at a time is quadratic. For
        the length of this call that check reads a set of the uuids the list
        holds instead, kept up to date as the nodes go in, and dropped when
        the call returns: nothing outlives it to go stale.
        """
        # snapshot first, as DataList.extend does; a few nodes are checked
        # quicker by append's own scan than by building the set
        values = list(iterable)
        if len(values) < 4 or "_held" in self.__dict__:
            return super().extend(values)

        held = set()
        for node in self.list:
            uuid = getattr(node, "uuid", None)
            if not isinstance(uuid, str):
                return super().extend(values)
            held.add(uuid)

        self._held = held
        try:
            super().extend(values)
        finally:
            self.__dict__.pop("_held", None)

    def _holds(self, uuid) -> bool:
        """whether a node of this list carries ``uuid``, compared as uuids"""
        held = self.__dict__.get("_held")
        if held is not None and isinstance(uuid, str):
            return uuid in held

        for shape in self.list:
            if shape.uuid == uuid:
                return True
        return False

    def _listed(self, node: "TransformData") -> None:
        """records a node just added in the set extend() keeps, if any"""
        held = self.__dict__.get("_held")
        if held is not None:
            if isinstance(node.uuid, str):
                held.add(node.uuid)
            else:
                # a uuid the set cannot stand for: back to scanning the list
                del self.__dict__["_held"]

    def insert(self, index: int, node: "TransformData") -> None:
        # reject wrong-typed input up front (matches DataList's contract)
        if self.DATA_LIST_CLASS is not None and not isinstance(
            node, self.DATA_LIST_CLASS
        ):
            if isinstance(node, (_Part, _Frames)):
                raise TypeError(
                    f"{node} is part of a clip, on every frame: pick nodes of a clip on the clip, clip[[...]] or "
                    f"clip.match(...), or take one frame's, clip.frames[i]"
                )
            raise TypeError(f"{node} is not a valid object.")

        # NOTE: a TransformList is a non-owning view, so it never claims
        # _hierarchy -- only HierarchyData (the owning container) does.

        # if the TransformData doesn't have a unique id, assign
        # one and append to the self
        if node.uuid is None:
            while True:
                new = generate_uuid()
                if not self._holds(new):
                    node.uuid = new
                    break

            self.list.insert(index, node)

        # otherwise make sure TransformData not already in self
        elif self._holds(node.uuid):
            raise RuntimeError("TransformData is already in NodeList")

        # insert the node to the list
        else:
            self.list.insert(index, node)

        self._listed(node)

    def to_dict(self) -> dict:
        """
        The list as a tree. A view saves as the hierarchy :meth:`copy`
        gives: its own nodes, owned, a node whose parent the view left out
        made a root. A view on its own has no hierarchy to point its nodes
        at, so loading one back as a view would read every node as a root.
        """
        if not _owns(self):
            return self._owned_copy().to_dict()
        return super().to_dict()

    @classmethod
    def from_dict(cls, data: dict) -> "TransformList":
        """
        The list a tree describes. A view is not a file: a saved tree, one
        holding ``__items__``, read as ``TransformList`` itself gives the
        :class:`HierarchyData` it holds, as a view saves, so a pickle of a
        view reads back one too. A dict of node dicts, as the asset readers
        build one, gives a list of the class called.
        """
        if cls is TransformList and ITEMS_KEY in data:
            return HierarchyData.from_dict(data)
        if issubclass(cls, _View):
            return cls._OWNER.from_dict(data)
        return super().from_dict(data)

    @classmethod
    def _from_state(cls, data: dict) -> "TransformList":
        # one load of nodes: a user attribute a built-in name hides warns
        # once a name, not once a node
        with _NodesLoad():
            return super()._from_state(data)

    def match(
        self, *args, exclude: bool = False, exact: bool = True
    ) -> "TransformList":
        """returns a TransformList object with matching names"""
        new = self._view(())

        for shape in self.list:
            if exclude:
                if not shape.match(*args, exact=exact):
                    new.append(shape)
            elif shape.match(*args, exact=exact):
                new.append(shape)

        return new


# Maya's short names, vectorised as their long names are
_add_short_names(TransformList)


# the nodes a rig holds from which an append with no current index builds
# one (HierarchyData.append), and a parent looked up after a few scans
# (HierarchyData._index_for_lookup): a scan of fewer costs less than the build
_BUILT_FOR_APPEND = 64

# the lookups of one node's parent that scan a rig at one structure count
# before the next builds the index: a build of 2000 nodes costs about as
# much as 14 such scans of a chain, each finding the parent halfway down
# the list on average, or 7 scans of the whole list
_SCANS_BEFORE_BUILD = 8


class HierarchyData(TransformList):
    """Owning container for a hierarchy of ``TransformData`` nodes.

    Unlike its :class:`TransformList` base (a non-owning view), a
    ``HierarchyData`` *owns* the nodes it holds: every node added through
    :meth:`append`/:meth:`insert` (and :meth:`extend`, the constructor and a
    load, which append) has its ``_hierarchy`` back-pointer claimed via
    :meth:`_claim` (detaching it from any prior owner first), and
    :meth:`pop` clears it. A node belongs to exactly one ``HierarchyData`` at
    a time, which is what lets the ``_hierarchy`` back-pointer always resolve
    to a single, correct source of truth. The pose algebra (``a - b`` / ``a
    + b``, :meth:`get_delta` / :meth:`add_delta`) is inherited from
    :class:`TransformList` so it works over selections too.

    A node joining a hierarchy keeps its parent only when the hierarchy
    holds it: one whose ``parent_uuid`` no node of the hierarchy carries
    becomes a root (``parent_uuid = None``), and a parent added after does
    not take it back. Nodes that join together -- the constructor,
    :meth:`extend`, a load -- are checked once every one of them is in, so
    a child may come before its parent. An item assignment, which claims
    nothing, holds a node no hierarchy owns to the same rule.
    """

    # the private state a rig holds beside its list: its structure counts,
    # the index and parent rows kept with them, and the bookkeeping append,
    # get_parent, extend and an item assignment keep between calls
    _STATE = (
        "_index_version",
        "_structure_version",
        "_rig_index_cache",
        "_parent_rows_cache",
        "_append_builds",
        "_lookup_scans",
        "_joining",
        "_uuid_counts",
    )

    # a file saved before 2026-11-08 labels the values with the axis system
    # and the unit they were in; Maya's Y-up and cm, the only ones since,
    # load in silence, another with one warning: the values load as they are
    RETIRED_FIELDS = {"axis_system": "maya_y_up", "unit": 1.0}

    def _claim(self, node: "TransformData") -> None:
        """Take ownership of ``node`` for this hierarchy.

        A node belongs to exactly one HierarchyData at a time. If it was
        owned by another hierarchy, detach it from that one first so the
        same object never lives in two lists with a single back-pointer.
        """
        prior = node._hierarchy
        if prior is not None and prior is not self:
            for i, existing in enumerate(prior.list):
                if existing is node:
                    prior.list.pop(i)
                    _structure_changed(prior)
                    break
            # a node an item assignment listed there twice stays listed in
            # the other place, which no longer owns it
            _listed_by(node, prior)
        node._hierarchy = self

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        # a list replaced can give any node other children: cached world
        # matrices are not trusted past it
        if name == "list":
            _structure_changed(self)

    # the structure counts of this rig (_structure_changed): the last edit
    # of any kind, which retires the index, and the last that can give a
    # node another parent, which retires the cached world matrices too. -1
    # until the list is first set, never a count a node with no rig holds
    _index_version     = -1
    _structure_version = -1

    # (index version, list, length) the index was built at, and the index
    _rig_index_cache = None

    def _rig_index(self) -> Optional[_RigIndex]:
        """the index :class:`_Lookups` reads this hierarchy's parents,
        children, positions and unique names from, kept between calls

        A branch walk, which every channel write makes to clear the cached
        world matrices below the node, asks each node of the branch for its
        children: an index built for each walk would cost the hierarchy's
        size every write. It is kept until this rig's structure count moves:
        a uuid written on one of its nodes, or on a node it lists without
        owning it (_listed_by), or an edit to its list through
        its methods that takes nodes out or reorders them. While it is
        current, a node appended, renamed or given another parent_uuid
        patches it in place instead; with none current, such an edit has
        none to patch, and a rename has nothing to retire. A node inserted
        ahead of the end shifts it in place when it was fetched here since
        the last such insert, and retires it otherwise (:meth:`_added`). A
        rig built node by node, a world read or written on the way, builds
        it at the first read: from there on each node costs the same. A
        ``list`` replaced, or grown or shrunk in place, is caught as well; an
        assignment, sort or reverse made on the raw ``list`` is not, and
        nothing in cgmath makes one.
        """
        if self._rig_index_is_current():
            index = self._rig_index_cache[3]
        else:
            nodes                 = self.list
            index                 = _RigIndex.build(self)
            self._rig_index_cache = (self._index_version, nodes, len(nodes), index)
        if index is not None:
            index.fetched = True
        return index

    # (the index they were read from, each node's parent position)
    _parent_rows_cache = None

    def _parent_rows(self) -> np.ndarray:
        """each node's parent as a position in the list, -1 for a root or a
        parent the hierarchy does not hold (:meth:`TransformList._parent_indices`),
        kept with the index: read only, a rig edit copies it to write"""
        index = self._rig_index()
        cache = self._parent_rows_cache
        if index is not None and cache is not None and cache[0] is index:
            return cache[1]

        rows = TransformList._parent_indices(self.list)
        rows.setflags(write=False)
        self._parent_rows_cache = (index, rows)
        return rows

    def _rig_index_is_current(self) -> bool:
        """whether the index kept is the one the structure would build now"""
        cache = self._rig_index_cache
        return (
            cache is not None
            and cache[0] == self._index_version
            and cache[1] is self.list
            and cache[2] == len(self.list)
        )

    def _kept_index(self) -> Optional[_RigIndex]:
        """the index kept, while it is current, for an edit to patch in place
        or a lookup to read; None when there is none"""
        cache = self._rig_index_cache
        if (
            cache is not None
            and cache[0] == self._index_version
            and cache[1] is self.list
            and cache[2] == len(self.list)
        ):
            return cache[3]
        return None

    def _index_patched(self) -> None:
        """the index kept was just patched for an edit: it stands for the list
        as it now is, and the parent rows read from it go"""
        cache = self._rig_index_cache
        # straight to the instance: these are written on every node added
        self.__dict__["_rig_index_cache"]   = (cache[0], cache[1], len(self.list), cache[3])
        self.__dict__["_parent_rows_cache"] = None

    def _holds(self, uuid) -> bool:
        # the index kept answers without a scan of the list
        if isinstance(uuid, str) and "_held" not in self.__dict__:
            index = self._kept_index()
            if index is not None:
                return uuid in index.uuids
        return super()._holds(uuid)

    def _added(self, index: Optional[_RigIndex], at: int, node: "TransformData") -> None:
        """``node`` was just put at ``at``; ``index`` is the one kept before

        The index is patched to hold the node, and the nodes it now parents
        -- those whose parent_uuid named its uuid, which no node carried
        before -- are the only ones it can move: when there are none, every
        cached world matrix of the rig stands. An index that went out of
        date on the way, or a node it cannot hold, retires both, as any edit
        does.

        A node inserted ahead of the end moves every later position up one,
        a pass over the whole index (:meth:`_RigIndex._shift`). It is made
        only when a lookup fetched the index since the last such insert:
        inserts with nothing read between retire it instead, as every insert
        did before the index was patched. The cached world matrices stand
        then, as for a patch, unless a node names the one put in.
        """
        cache = self._rig_index_cache
        if (
            index is None
            or cache[0] != self._index_version
            or cache[1] is not self.list
            or cache[2] + 1 != len(self.list)
            or self.list[at] is not node
        ):
            _structure_changed(self)
            return

        # the nodes naming the new one's uuid are the ones it moves
        uuid = node.uuid
        if not isinstance(uuid, _INDEX_KEYS):
            _structure_changed(self)
            return
        named = uuid is not None and uuid in index.refs
        ahead = at < len(self.list) - 1
        if ahead and not index.fetched:
            _structure_changed(self, index_only=not named)
            return
        if not index.add(at, node):
            _structure_changed(self)
            return
        if ahead:
            index.fetched = False

        # the node's own cached world matrix holds the count of another rig,
        # or 0 for none, never this rig's: it is not trusted here
        self._index_patched()
        if named:
            _worlds_moved(self)

    def _join_one(self, node: "TransformData", index: Optional[_RigIndex]) -> None:
        """``node``, just listed and claimed, joins alone: a root unless a
        node of this hierarchy carries its parent_uuid. ``index`` is the
        one kept before it was listed, which does not hold it yet"""
        ref = node.parent_uuid
        if ref is None or ref == node.uuid:
            return
        if index is not None:
            held = ref in index.uuids
        else:
            held = any(member.uuid == ref for member in self.list)
        if not held:
            # past __setattr__: the node is in no index yet, which _added
            # patches or retires next
            object.__setattr__(node, "parent_uuid", None)

    def _join(self, nodes) -> None:
        """``nodes``, every one of them listed, joined together: each whose
        parent_uuid no node of this hierarchy carries becomes a root"""
        linked = [node for node in nodes if node.parent_uuid is not None]
        if not linked:
            return

        index = self._kept_index()
        if index is not None:
            held = index.uuids
        else:
            held = {node.uuid for node in self.list if isinstance(node.uuid, str)}
        for node in linked:
            if node._hierarchy is self and node.parent_uuid not in held:
                node.parent_uuid = None

    def _index_for_append(self) -> Optional[_RigIndex]:
        """the index an append to a rig of _BUILT_FOR_APPEND nodes or more
        with none current builds, for the check that the uuid is new and the
        join to read where they would scan the list; None, for the append to
        scan, while such builds go to waste

        A loop appending, naming and parenting nodes, nothing read, builds
        once and patches the index from there on. An edit that retires the
        index between appends -- a remove, a del, a pop, a sort, a uuid
        written -- would make every append build, which costs several scans:
        an append that finds the index it built last retired, no append
        having found it current, scans for twice as many appends as it did
        the last time (1, 2, 4, ...) before building again, so such a loop
        builds a number of times the log of its length. An append that finds
        the index current starts over (:meth:`append`). The build is known by
        the structure count it was made at, not held.
        """
        built, wait, left = self.__dict__.get("_append_builds", (None, 0, 0))
        cache = self._rig_index_cache
        if built is not None and cache is not None and cache[0] == built:
            wait = left = max(1, 2 * wait)
        if left:
            self.__dict__["_append_builds"] = (None, wait, left - 1)
            return None

        # a build no lookup has read yet: an insert ahead of the end retires
        # it rather than shifting it, and the next append finds it retired
        index                           = self._rig_index()
        self.__dict__["_append_builds"] = (self._rig_index_cache[0], wait, 0)
        if index is not None:
            index.fetched = False
        return index

    def _index_for_lookup(self) -> Optional[_RigIndex]:
        """the index a node's get_parent, and parent_name, reads when none is
        current; None, for it to scan the list

        A rig of _BUILT_FOR_APPEND nodes or more builds one once
        _SCANS_BEFORE_BUILD lookups have scanned it at one structure count:
        a loop reading every node's parent on a rig just made or loaded
        scans a few times and reads the index from there on, where it
        scanned at each node. A loop with an edit retiring the index at each
        step scans at each, as building at each would cost more.
        """
        version = self._index_version
        scans   = self.__dict__.get("_lookup_scans")
        count   = 1 if scans is None or scans[0] != version else scans[1] + 1
        if count > _SCANS_BEFORE_BUILD and len(self.list) >= _BUILT_FOR_APPEND:
            return self._rig_index()
        self.__dict__["_lookup_scans"] = (version, count)
        return None

    def append(self, node: "TransformData") -> None:
        # validate + add first (raises before we claim the node), then
        # take ownership (detaching from any prior hierarchy). Alone, it
        # joins now; in a batch, once every node is in (extend). A rig of
        # _BUILT_FOR_APPEND nodes or more with no current index builds one
        # for an append outside a batch, unless such builds go to waste
        # (_index_for_append)
        index = self._kept_index()
        if index is not None:
            if "_append_builds" in self.__dict__:
                del self.__dict__["_append_builds"]
        elif "_held" not in self.__dict__:
            if len(self.list) >= _BUILT_FOR_APPEND:
                index = self._index_for_append()
            if index is None and "_joining" not in self.__dict__ and self._appended_by_scan(node):
                self._added(None, len(self.list) - 1, node)
                return
        super().append(node)
        self._claim(node)
        if "_joining" not in self.__dict__:
            self._join_one(node, index)
        self._added(index, len(self.list) - 1, node)

    def _appended_by_scan(self, node: "TransformData") -> bool:
        """append() with no index to read, of a node naming a parent: one
        pass over the list checks that its uuid is new and looks for the
        parent, where each scanned the list. The pass runs from the end, the
        parent compared until it is found: a node appended under the node
        appended before it, as a rig is built or a branch moved to the end,
        costs one comparison a node, as a root does. False, nothing done, for
        any other node, which append() takes on
        """
        kind = self.DATA_LIST_CLASS
        if not isinstance(node, TransformData) or (kind is not None and not isinstance(node, kind)):
            return False
        ref, uuid = node.parent_uuid, node.uuid
        if ref is None or not (uuid is None or isinstance(uuid, str)) or ref == uuid:
            return False

        # a uuid made for a node that has none, made again in the unlikely
        # case a node holds it, as TransformList.append makes it
        fresh = uuid is None
        while True:
            if fresh:
                uuid = generate_uuid()
            taken   = held = False
            members = reversed(self.list)
            for member in members:
                other = member.uuid
                if other == uuid:
                    taken = True
                    break
                if other == ref:
                    held = True
                    break
            if held:
                for member in members:
                    if member.uuid == uuid:
                        taken = True
                        break
            if not taken:
                break
            if not fresh:
                raise RuntimeError("TransformData is already in NodeList")

        if fresh:
            node.uuid = uuid
        self.list.append(node)
        self._claim(node)
        if not held:
            # past __setattr__, as _join_one writes it
            object.__setattr__(node, "parent_uuid", None)
        return True

    def extend(self, iterable) -> None:
        """appends every node in turn, as append() would, joining them together

        A node is made a root only when no node of the hierarchy carries its
        parent_uuid once every node is in, so the nodes may come in any
        order.
        """
        values = list(iterable)
        if "_joining" in self.__dict__:
            return super().extend(values)

        self.__dict__["_joining"] = True
        try:
            super().extend(values)
        finally:
            del self.__dict__["_joining"]
            self._join([v for v in values if isinstance(v, TransformData)])

    def insert(self, index: int, node: "TransformData") -> None:
        kept  = self._kept_index()
        count = len(self.list)
        super().insert(index=index, node=node)
        self._claim(node)
        self._join_one(node, kept)

        # where list.insert puts it
        at = int(index)
        if at < 0:
            at = max(at + count, 0)
        self._added(kept, min(at, count), node)

    def __setitem__(self, index, value) -> None:
        # an item assignment lists a node without claiming it, as it always
        # has: a clip skins such a node from its own channels, which its
        # blocks know nothing of. A node no hierarchy owns joins the list as
        # an appended one joins, a root unless its parent is here; a node of
        # another hierarchy keeps the parent it has there, and one listed
        # here already, as an item swap moves them, is no new member. A node
        # this rig does not own is told the rig lists it (_listed_by), so a
        # uuid written on it retires the rig's index and uuid counts. The
        # list is read only for a node no hierarchy owns that names a
        # parent: a swap, reverse() or a loop putting nodes back makes no
        # pass over it
        if isinstance(index, slice):
            value  = list(value)
            counts = self._uuid_counts_kept()
            gone   = self.list[index] if counts is not None else ()
            super().__setitem__(index, value)
            _structure_changed(self)
            loose = []
            for node in value:
                if isinstance(node, TransformData) and node._hierarchy is not self:
                    _listed_by(node, self)
                    if node._hierarchy is None and node.parent_uuid is not None:
                        loose.append(node)
            if counts is not None:
                _uuids_counted(counts, gone, -1)
                _uuids_counted(counts, value, 1)
            elif loose:
                counts = _uuids_counted({}, self.list, 1)
            else:
                return
            for node in loose:
                if node.parent_uuid not in counts:
                    node.parent_uuid = None
            self.__dict__["_uuid_counts"] = (self._index_version, self.list, len(self.list), counts)
            return

        # one node: the count of each uuid the list holds, made for such a
        # node, is kept for the next assignment, which patches it for the
        # node taken out and the node put in, while nothing else edits the
        # list or writes a uuid on a node it holds between
        # (_uuid_counts_kept). A loop assigning such nodes -- each node's
        # copy put back in its place -- counts the list once, where a count
        # at each ran it in the square of its size
        if "_uuid_counts" not in self.__dict__:
            super().__setitem__(index, value)
            _structure_changed(self)
            if not isinstance(value, TransformData) or value._hierarchy is self:
                return
            _listed_by(value, self)
            if value._hierarchy is not None or value.parent_uuid is None:
                return
            counts, loose = None, True
        else:
            counts = self._uuid_counts_kept()
            if counts is not None:
                try:
                    old = self.list[index]
                except (IndexError, TypeError):
                    counts = None  # the assignment raises
            super().__setitem__(index, value)
            _structure_changed(self)
            loose = False
            if isinstance(value, TransformData) and value._hierarchy is not self:
                _listed_by(value, self)
                loose = value._hierarchy is None and value.parent_uuid is not None

        if counts is not None:
            gone, new = getattr(old, "uuid", None), getattr(value, "uuid", None)
            if not (isinstance(gone, str) and isinstance(new, str) and gone == new):
                if isinstance(gone, str):
                    left = counts.get(gone, 0) - 1
                    if left > 0:
                        counts[gone] = left
                    else:
                        counts.pop(gone, None)
                if isinstance(new, str):
                    counts[new] = counts.get(new, 0) + 1
        elif loose:
            counts = _uuids_counted({}, self.list, 1)
        else:
            return

        if loose and value.parent_uuid not in counts:
            value.parent_uuid = None
        self.__dict__["_uuid_counts"] = (self._index_version, self.list, len(self.list), counts)

    def _uuid_counts_kept(self) -> Optional[dict]:
        """the count of each uuid the list holds, which the last item
        assignment kept, taken from the rig while it stands for the list;
        None once another edit came between, a uuid written on a node the
        list holds included: its owner's count moves, or a rig's listing it
        without owning it (_listed_by)"""
        kept = self.__dict__.pop("_uuid_counts", None)
        if (
            kept is None
            or kept[0] != self._index_version
            or kept[1] is not self.list
            or kept[2] != len(self.list)
        ):
            return None
        return kept[3]

    def renew_uuids(self, mapping: Optional[dict] = None) -> dict:
        """
        Fresh uuids on every node, in place, the parent links rewired: the
        nodes stay the same objects, so a reference held outside still names
        its node. ``mapping`` ``{old: new}`` gives the uuid a node takes where
        it holds the node's old one; it is grown with a fresh uuid for every
        other node and returned, so two rigs sharing uuids, a bind pose and
        its takes, renew alike when handed the same mapping. A ClipData's
        frames and user keys follow their nodes.

        A rig built a second time in Maya beside an earlier build needs
        uuids of its own, where the nodes made there take the data's uuids.
        """
        mapping = {} if mapping is None else mapping
        _renew_uuids(self, mapping)
        return mapping

    def __delitem__(self, index) -> None:
        super().__delitem__(index)
        _structure_changed(self)

    def sort(self, key=None, reverse=False) -> None:
        """sorts the nodes in place, by name unless ``key`` says otherwise"""
        # a sort whose comparison raises can leave the list part sorted, so
        # the index is retired whatever happens
        try:
            super().sort(key=key, reverse=reverse)
        finally:
            _structure_changed(self)

    def pop(self, index=-1) -> TransformData:
        # retrieves a node and removes pointer
        if index < 0:
            index += len(self.list)
        if index < 0 or index >= len(self.list):
            raise IndexError("pop index out of range")

        # a node listed here, owned by another rig or by none, as an item
        # assignment lists one, leaves this list alone: its owner keeps it,
        # and its children there their parent. Listed twice, it stays listed
        # in the other place, as the edit that listed it told it (_listed_by)
        target = self.list[index]
        if target._hierarchy is not self:
            node = self.list.pop(index)
            _structure_changed(self)
            return node

        # its children are found while it is still listed. The previous pop
        # retired the index, so a loop of pops (clear(), say) would rebuild
        # it every time: a scan finds them as cheaply
        if self._rig_index_is_current():
            children = _Lookups().children(target)
        else:
            children = target._scan_children()

        # extract the node and remove pointer. A node an item assignment
        # listed twice stays listed in the other place, which no longer owns
        # it: told so, as an item assignment tells such a node
        node            = self.list.pop(index)
        node._hierarchy = None
        _listed_by(node, self)
        _structure_changed(self)

        # any node in the list which had this node as a parent is now at
        # root. all of them first, so the resets walk one index
        for obj in children:
            obj.parent_uuid = None
        _reset_branches(children)

        return node

    @classmethod
    def _from_state(cls, data: dict) -> "HierarchyData":
        # every node built first, then added as one batch, so that a node
        # saved ahead of its parent keeps it (the joining rule). A file older
        # than parent_uuid names a parent under "parent_node": a uuid is read
        # as parent_uuid (TransformData._from_state), and a name is the first
        # node of that name once every node is in, no node of it a root
        if ITEMS_KEY in data:
            items = data.pop(ITEMS_KEY)
        else:
            # a dict of item dicts, as the asset readers build them
            if not all(isinstance(x, dict) for x in data.values()):
                raise TypeError(
                    f"{cls.__name__}.from_dict takes a tree holding '__items__', or a dict of node "
                    f"dicts, not the fields of one node"
                )
            items, data = list(data.values()), {}

        # one load of nodes, a clip's rest pose with them, which warns of a
        # user attribute a built-in name hides once a name, once it is done
        with _NodesLoad():
            pending = _LEGACY_PARENTS.loads
            pending.append([])
            try:
                # a loop, not a comprehension, which would cost each nested
                # object one more frame
                nodes = []
                for item in items:
                    nodes.append(cls._item_class(item).from_dict(item))
            finally:
                named = pending.pop()

            obj = cls()
            obj.extend(nodes)
            if named:
                _parent_by_name(obj, named)

            # in the order the tree holds them, as DataList._from_state reads
            # them; a part the class no longer declares warns and is dropped,
            # a retired one in silence at the value that meant nothing
            hints = cls._list_hints()
            for name, value in data.items():
                if name in cls.LIST_FIELDS:
                    setattr(obj, name, _as_declared(value, hints.get(name)))
                elif name in cls.RETIRED_FIELDS:
                    _retired(cls, name, value)
                else:
                    _dropped(cls, name)

            obj._post_load()
        return obj


def _parent_by_name(owner, named) -> None:
    """each (node, name) of ``named``, a node of ``owner`` a file older than
    parent_uuid parented by name, given the uuid of the first node of
    ``owner`` carrying that name; a node when none does is a root"""
    first = {}
    for node in owner.list:
        if isinstance(node.name, str):
            first.setdefault(node.name, node)

    for node, name in named:
        parent = first.get(name) if isinstance(name, str) else None
        if parent is not None and parent is not node and _is_uuid(parent.uuid):
            node.parent_uuid = parent.uuid


def _diagonal(values: np.ndarray) -> np.ndarray:
    """(..., 3) factors as (..., 4, 4) diagonal matrices"""
    out                  = np.zeros(values.shape[:-1] + (4, 4), dtype=float)
    axes                 = np.arange(3)
    out[..., axes, axes] = values
    out[..., 3, 3]       = 1.0
    return out


def _scale_shears(scale: np.ndarray, shear: np.ndarray) -> np.ndarray:
    """(..., 3) scales and shears as the (..., 4, 4) lower triangular S * Sh

    A stack holding no shear is :func:`_diagonal`'s and pays one test, so a
    scale that is not finite stays out of any 0 * inf.
    """
    out = _diagonal(scale)
    if shear.any():
        out[..., 1, 0] = scale[..., 1] * shear[..., 0]
        out[..., 2, 0] = scale[..., 2] * shear[..., 1]
        out[..., 2, 1] = scale[..., 2] * shear[..., 2]
    return out


def _translation(values: np.ndarray) -> np.ndarray:
    """(..., 3) offsets as (..., 4, 4) row vector translation matrices"""
    out                  = np.zeros(values.shape[:-1] + (4, 4), dtype=float)
    axes                 = np.arange(4)
    out[..., axes, axes] = 1.0
    out[..., 3, :3]      = values
    return out


def _euler_matrices(degrees: np.ndarray, orders: Optional[np.ndarray]) -> np.ndarray:
    """(F, N, 3) euler angles as (F, N, 4, 4) rotation matrices

    ``orders`` is per node, so the batch is split by the orders actually
    present rather than solved one node at a time.
    """
    frames, count = degrees.shape[:2]
    flat = np.radians(degrees).reshape(-1, 3)

    if orders is None:
        return euler_to_matrix(flat, 0).reshape(frames, count, 4, 4)

    out   = np.empty((frames * count, 4, 4), dtype=float)
    tiled = np.tile(np.asarray(orders, dtype=int), frames)
    for order in np.unique(tiled):
        rows      = tiled == order
        out[rows] = euler_to_matrix(flat[rows], int(order))

    return out.reshape(frames, count, 4, 4)


def _matrices_to_euler(matrices: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """(F, N, 4, 4) rotations as (F, N, 3) euler degrees, ``orders`` per node

    The inverse of :func:`_euler_matrices`, batched the same way: one solve
    per rotate order actually present.
    """
    frames, count = matrices.shape[:2]
    out = np.empty((frames, count, 3), dtype=float)
    for order in np.unique(orders):
        cols = np.flatnonzero(orders == order)
        flat = np.ascontiguousarray(matrices[:, cols]).reshape(-1, 4, 4)
        out[:, cols] = np.degrees(matrix_to_euler(flat, int(order))).reshape(
            frames, len(cols), 3
        )
    return out


def _scales_and_rotations(block: np.ndarray, current) -> tuple:
    """:func:`_scale_and_rotation` over a stack of (..., 3, 3) blocks at once

    The same split, element for element: the row lengths are the signed
    scale, a mirror goes on scale z, and a zero scale takes what its row
    leaves out from ``current``, the orientation the node holds now.
    ``current`` may be a callable building that stack; it is only called
    when some scale is zero.
    """
    scale = np.einsum("...ij,...ij->...i", block, block) ** 0.5
    held  = scale > 1e-12 * scale.max(axis=-1, keepdims=True)
    kept  = held.sum(axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        rotation = block / np.where(held, scale, 1.0)[..., None]

    mirror              = (kept == 3) & (_det3(block) < 0)
    scale[mirror, 2]    = -scale[mirror, 2]
    rotation[mirror, 2] = -rotation[mirror, 2]
    if (kept == 3).all():
        return scale, rotation

    current  = np.asarray(current() if callable(current) else current, dtype=float)
    rotation = np.where(held[..., None], rotation, current)

    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3

        # one zero scale: its row closes the right handed frame
        one = (kept == 2) & ~held[..., i]
        if one.any():
            rotation[one, i] = np.cross(rotation[one, j], rotation[one, k])

        # two zero scales: the current row that leans least on the held one
        # is squared to it, and the last row closes the right handed frame
        two = (kept == 1) & held[..., i]
        if two.any():
            rows = rotation[two]
            u    = rows[:, i]
            dj   = np.einsum("mi,mi->m", rows[:, j], u)
            dk   = np.einsum("mi,mi->m", rows[:, k], u)
            lean = (np.abs(dj) <= np.abs(dk))[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                vj = rows[:, j] - dj[:, None] * u
                vj = vj / np.linalg.norm(vj, axis=-1, keepdims=True)
                vk = rows[:, k] - dk[:, None] * u
                vk = vk / np.linalg.norm(vk, axis=-1, keepdims=True)
            rows[:, j]    = np.where(lean, vj, np.cross(vk, u))
            rows[:, k]    = np.where(lean, np.cross(u, vj), vk)
            rotation[two] = rows

    # three zero scales leave the current orientation as it is
    return scale, rotation


def _scales_shears_and_rotations(block: np.ndarray, current, held) -> tuple:
    """:func:`_scale_shear_and_rotation` over a stack at once, and the one
    spelling of a sheared split

    ``current`` is a stack or a callable giving one, ``held`` the shear each
    element holds. An element whose row-length split is square stays
    :func:`_scales_and_rotations`', which a stack holding no shear in its
    worlds pays one test for. The others go through :func:`_gram_schmidt`,
    whose rests go back through :func:`_scales_and_rotations` for its fill,
    frame closing and mirror on z. A flat row's scale is the smaller of its
    length and ``least``: 0 only on a row of zeros, so a compensated child
    keeps an inverse, a tiny row its length.
    """
    scale, rotation = _scales_and_rotations(block, current)
    lengths = np.abs(scale)
    least   = 1e-12 * lengths.max(axis=-1, keepdims=True)
    on      = lengths > least
    held    = np.asarray(held, dtype=float)
    shear   = np.zeros_like(scale)
    if not on.all():
        y             = ~on[..., 1]
        z             = ~on[..., 2]
        shear[..., 0] = np.where(y, held[..., 0], 0.0)
        shear[..., 1] = np.where(z, held[..., 1], 0.0)
        shear[..., 2] = np.where(z, held[..., 2], 0.0)
    plain = _square_rows(rotation)
    if plain.all():
        return scale, rotation, shear

    off  = ~plain
    a    = block[off]
    rest = _gram_schmidt(a, least[off])[1]
    flat = ~rest.any(axis=-1)

    def now():
        return np.broadcast_to(
            np.asarray(current() if callable(current) else current, dtype=float), block.shape
        )[off]

    s, q = _scales_and_rotations(rest, now)
    s = np.where(flat, np.minimum(lengths[off], least[off]), s)
    h = np.array(held[off], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = np.einsum("...i,...i", a[:, 1], q[:, 0]) / s[:, 1]
        xz = np.einsum("...i,...i", a[:, 2], q[:, 0]) / s[:, 2]
        yz = np.einsum("...i,...i", a[:, 2], q[:, 1]) / s[:, 2]
    h[:, 0] = np.where(flat[:, 1], h[:, 0], xy)
    h[:, 1] = np.where(flat[:, 2], h[:, 1], xz)
    h[:, 2] = np.where(flat[:, 2], h[:, 2], yz)
    scale[off], rotation[off], shear[off] = s, q, h
    return scale, rotation, shear


def _same_transforms(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """:func:`_same_transform` per matrix of two (..., 4, 4) stacks"""
    return np.all(np.abs(A - B) <= 1e-8, axis=(-2, -1))


def _eulers_to_matrices(degrees: np.ndarray, orders) -> np.ndarray:
    """(..., 3) euler degrees as (..., 4, 4) rotations, ``orders`` broadcast
    over the leading axes

    One kernel call whatever orders are present: a call into the parallel
    kernels costs far more than the work in it once the machine is busy, so
    a solve makes as few of them as it can.
    """
    degrees = np.asarray(degrees, dtype=float)
    lead    = degrees.shape[:-1]
    if not int(np.prod(lead)):
        return np.zeros(lead + (4, 4), dtype=float)
    axes = np.broadcast_to(np.asarray(orders, dtype=np.int32), lead).reshape(-1)
    flat = np.radians(degrees).reshape(-1, 3)
    return euler_to_matrix(flat, axes).reshape(lead + (4, 4))


def _matrices_to_eulers(matrices: np.ndarray, orders) -> np.ndarray:
    """(..., 4, 4) or (..., 3, 3) rotations as (..., 3) euler degrees,
    ``orders`` broadcast over the leading axes, in one kernel call"""
    matrices = np.asarray(matrices, dtype=float)
    lead     = matrices.shape[:-2]
    if not int(np.prod(lead)):
        return np.zeros(lead + (3,), dtype=float)
    flat            = np.zeros((int(np.prod(lead)), 4, 4), dtype=float)
    flat[:, :3, :3] = matrices[..., :3, :3].reshape(-1, 3, 3)
    flat[:, 3, 3]   = 1.0
    axes            = np.broadcast_to(np.asarray(orders, dtype=np.int32), lead).reshape(-1)
    return np.degrees(matrix_to_euler(flat, axes)).reshape(lead + (3,))


def _chain_matrices(rotate_axis, rotate, joint_orient, orders) -> tuple:
    """RO, R and JO for (F, n, 3) channel blocks, ``orders`` per node of
    ``rotate``, from one kernel call"""
    first, count = rotate_axis.shape[1], rotate.shape[1]
    every = np.concatenate([rotate_axis, rotate, joint_orient], axis=1)
    axes = np.concatenate(
        [np.zeros(first, dtype=int), orders, np.zeros(joint_orient.shape[1], dtype=int)]
    )
    M = _eulers_to_matrices(every, axes[None])
    return M[:, :first], M[:, first:first + count], M[:, first + count:]


def _det3(block: np.ndarray) -> np.ndarray:
    """the determinants of a stack of (..., 3, 3) blocks"""
    return np.einsum(
        "...i,...i->...", block[..., 0, :], np.cross(block[..., 1, :], block[..., 2, :])
    )


def _rotation_local(M: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """the 3x3 block of ``matrix_local(M, parent)`` from their 3x3 blocks

    M times the inverse ``matrix_inverse`` computes, which takes the parent
    for scale times rotation: its transpose, each column divided by its
    source row's squared length. The block is all the euler and quaternion
    solves read of a local matrix.
    """
    lengths = np.einsum("...ij,...ij->...i", parent, parent)
    return M @ (np.swapaxes(parent, -1, -2) / lengths[..., None, :])


def _local_matrices(scale, RO, R, JO, inverse, translate, shear) -> np.ndarray:
    """(..., 4, 4) local matrices from their factors

    S * Sh * RO * R * JO * IS * T, as TransformData.matrix composes them,
    with the diagonal and translation factors applied as the row and column
    scales and the row they are; ``inverse`` is the parent scale a
    compensated node divides out, 1 for any other. A stack holding shear
    takes the rows of Sh, read from the unsheared rows: row z takes row y as
    it stood.
    """
    block = RO[..., :3, :3] @ R[..., :3, :3] @ JO[..., :3, :3]
    if shear.any():
        x, y = block[..., 0, :].copy(), block[..., 1, :].copy()
        block[..., 1, :] = y + shear[..., 0, None] * x
        block[..., 2, :] = block[..., 2, :] + shear[..., 1, None] * x + shear[..., 2, None] * y
    out              = np.zeros(block.shape[:-2] + (4, 4), dtype=float)
    out[..., :3, :3] = block * scale[..., :, None] * (1.0 / inverse)[..., None, :]
    out[..., 3, :3]  = translate
    out[..., 3, 3]   = 1.0
    return out


def _span_world(clip: "ClipData", span: slice) -> np.ndarray:
    """the world matrices of every node over the frames in ``span``

    :func:`_evaluate_local` and :func:`_evaluate_world` for a run of frames
    rather than all of them, so reading the frame a clip is bound to costs
    one frame, not the whole clip.
    """
    clip._realign()
    blocks     = clip._blocks
    nodes      = clip.list
    orders     = np.array([node.rotate_order for node in nodes], dtype=int)
    compensate = np.array([bool(n.segment_scale_compensate) for n in nodes], dtype=bool)
    parents    = clip._parent_indices(nodes)

    scale   = blocks["_scale"][span]
    inverse = np.where(compensate[:, None], _parent_scale(clip, parents, span), 1.0)

    RO, R, JO = _chain_matrices(
        blocks["_rotate_axis"][span],
        blocks["_rotate"][span],
        blocks["_joint_orient"][span],
        orders,
    )
    local = _local_matrices(
        scale, RO, R, JO, inverse, blocks["_translate"][span], blocks["_shear"][span]
    )
    return _evaluate_world(local, parents)


def _span_quaternions(clip: "ClipData", columns: np.ndarray, span: slice) -> np.ndarray:
    """(F, n, 4) orientations of ``columns`` over the frames in ``span``

    TransformData.quaternion for every frame at once: RO * R * JO.
    """
    blocks = clip._blocks
    orders = np.array([clip.list[c].rotate_order for c in columns], dtype=int)
    RO, R, JO = _chain_matrices(
        blocks["_rotate_axis"][span][:, columns],
        blocks["_rotate"][span][:, columns],
        blocks["_joint_orient"][span][:, columns],
        orders,
    )
    M = RO @ R @ JO
    return matrix_to_quaternion(M.reshape(-1, 4, 4)).reshape(M.shape[:2] + (4,))


def _filtered(degrees: np.ndarray, orders, squares: bool = False) -> np.ndarray:
    """(F, n, 3) euler degrees through euler_filter, column k in orders[k]

    Every later frame takes the solution nearest the one before it, the way
    Maya's Euler Filter keeps the first key. Only what the filter changes is
    added back, in degrees: a key it leaves alone, frame 0 always, comes
    back bit for bit as computed, where a round trip through radians would
    move some of them by an ulp. ``squares`` takes the sum of the squares of
    the angle steps for the cost in place of euler_filter's sum of absolute
    steps, as the sdk re-keys a rotation (:func:`_fbx_folded_angles`).
    """
    degrees = np.asarray(degrees, dtype=float)
    if degrees.shape[0] < 2 or degrees.shape[1] == 0:
        return degrees.copy()

    radians = np.radians(degrees)
    orders  = np.asarray(orders, dtype=int)
    turned  = (_euler_filter_by(radians, orders, True) if squares else euler_filter(radians, orders)) - radians
    out     = degrees + np.degrees(turned)
    out[0]  = degrees[0]
    return out


# a rotation whose middle euler angle is this close to +-90 degrees, its
# cosine below sin(0.01 degrees), is next to gimbal lock: matrix_to_euler
# snaps there, so the eulers hold a slightly different rotation
_GIMBAL_COSINE = np.sin(np.radians(1e-2))


def _solve_frames(clip, columns, span: slice, op: str, target, axes=None) -> None:
    """Writes a pose into nodes of a clip, every frame of ``span`` at once.

    The TransformData setters batched over frames, step for step, so each
    frame's channels come out as the single pose setter writes them:

    * ``"world"``: ``target`` holds (F, n, 4, 4) world matrices, as the
      world_matrix setter and match_matrix take them;
    * ``"local"``: (F, n, 4, 4) local matrices, the matrix setter;
    * ``"translate"``: (F, n, 3) world positions, match_translate, taking
      the components ``axes`` names;
    * ``"rotate"``: (F, n, 4, 4) world orientations, match_rotate;
    * ``"quaternion"``: (F, n, 4), the quaternion setter.

    ``columns`` are positions in the clip's node list, each once, one per
    target column. A node solves against its parent's final world, so nodes
    go parent first, one depth level at a time, the frames of a level
    together. An element whose local matrix already holds its target, to
    the setters' 1e-8, keeps its channels, as the matrix setter keeps them;
    a world target is tested on the local matrix it solves to, as a node
    with no world matrix cached tests it, so a node a fresh copy of the
    frame would solve is solved here too. Rotate rebuilt from a matrix picks
    its euler branch one frame at a time, so every node with a rebuilt
    rotate goes through euler_filter with its rotate order, the first frame
    kept as computed. The blocks are written, and the clip rebound, once.

    A rebuilt rotation is carried down the levels as a matrix and read off
    as eulers once at the end. Only one the eulers can not hold exactly --
    mirrored, or within 0.01 degrees of gimbal lock, where matrix_to_euler
    snaps -- makes the round trip on its own level, so its children solve
    under what the channels will hold, as they do frame by frame. The
    inverses of RO and of JO * IS are their transposes, scaled for IS; a
    parent's world takes a true inverse.

    A solved element of a node that is no joint writes the split's shear and
    a joint keeps its own, as the matrix setter does. ``"rotate"`` and
    ``"quaternion"`` write rotate alone, every node's shear kept, and a
    node's shear stays in the local matrix its children solve under.
    ``"rotate"`` is :meth:`TransformData.match_rotate` element for element: a
    ``JO * IS * P`` that shears takes a true inverse, one with none reads NaN
    on its frame and the others solve.
    """
    from cgmath.transforms._numba._euler import MAYA_EA

    clip._realign()
    if not clip._blocks:
        raise ValueError("the clip holds no frames to write")

    blocks  = clip._blocks
    nodes   = clip.list
    columns = np.asarray(columns, dtype=int)
    frames  = blocks["_scale"][span].shape[0]
    count   = len(columns)

    if op == "quaternion":
        # rotate alone, under the node's own rotate_axis and joint_orient:
        # no node solves against another, so this is one batched solve
        orders = np.array([nodes[c].rotate_order for c in columns], dtype=int)
        RO, _, JO = _chain_matrices(
            blocks["_rotate_axis"][span][:, columns],
            np.zeros((frames, 0, 3)),
            blocks["_joint_orient"][span][:, columns],
            orders[:0],
        )
        M = quaternion_to_matrix(np.reshape(target, (-1, 4))).reshape(frames, count, 4, 4)
        L = _rotation_local(
            np.swapaxes(RO[..., :3, :3], -1, -2) @ M[..., :3, :3], JO[..., :3, :3]
        )
        rotate                           = _matrices_to_eulers(L, orders)
        blocks["_rotate"][span, columns] = _filtered(rotate, orders)
        clip._bind(clip._frame)
        return

    # the nodes taking part: the targets and, for a world target, every
    # ancestor, whose world the targets solve under
    parents         = clip._parent_indices(nodes)
    depth           = _chain_depths(parents)
    taking          = np.zeros(len(nodes), dtype=bool)
    taking[columns] = True
    if op != "local":
        up = parents[columns]
        for _ in range(len(nodes)):
            up = np.unique(up[up >= 0])
            up = up[~taking[up]]
            if not len(up):
                break
            taking[up] = True
            up         = parents[up]

    rel         = np.flatnonzero(taking)
    slot        = np.full(len(nodes), -1, dtype=int)
    slot[rel]   = np.arange(len(rel))
    tpos        = slot[columns]
    which       = np.full(len(rel), -1, dtype=int)
    which[tpos] = np.arange(count)

    pcol   = parents[rel]
    prel   = np.where(pcol >= 0, slot[np.maximum(pcol, 0)], -1)
    orders = np.array([nodes[i].rotate_order for i in rel], dtype=int)
    compensate = np.array(
        [bool(nodes[i].segment_scale_compensate) for i in rel], dtype=bool
    )
    joints = np.array([nodes[i].node_type == "joint" for i in rel], dtype=bool)

    # working copies of the channels written; rotate_axis and joint_orient
    # are kept, as every setter keeps them
    scale  = blocks["_scale"][span][:, rel]
    rotate = blocks["_rotate"][span][:, rel]
    offset = blocks["_translate"][span][:, rel]
    shear  = blocks["_shear"][span][:, rel]
    RO, R, JO = _chain_matrices(
        blocks["_rotate_axis"][span][:, rel],
        rotate,
        blocks["_joint_orient"][span][:, rel],
        orders,
    )
    R = np.array(R)
    RO3, JO3 = RO[..., :3, :3], JO[..., :3, :3]

    # the parent scale a compensated node divides out: read as solved for a
    # parent taking part, as the block holds it for any other
    fixed = np.ones((frames, len(rel), 3), dtype=float)
    still = compensate & (pcol >= 0) & (prel < 0)
    if still.any():
        fixed[:, still] = blocks["_scale"][span][:, pcol[still]]
    live = compensate & (prel >= 0)

    eye     = np.eye(4)
    world   = None if op == "local" else np.empty((frames, len(rel), 4, 4))
    rebuilt = np.zeros(len(rel), dtype=bool)
    unread  = np.zeros((frames, len(rel)), dtype=bool)

    def rebuild(M, t, mask):
        # the rotations M (F, len(t), 3, 3) rotate of the nodes t is read off,
        # where mask says. a proper one is carried as M itself and read once
        # at the end; any other is whatever the eulers make of it, which its
        # children have to solve under, so it is read now
        block  = M / np.linalg.norm(M, axis=-1, keepdims=True)
        drift  = np.abs(block @ np.swapaxes(block, -1, -2) - np.eye(3)).max(axis=(-2, -1))
        proper = (drift <= 1e-12) & (_det3(block) > 0)

        # |sin| of the middle euler angle is element [a0, a2] of the block,
        # the first and last axes of the rotate order
        ea     = MAYA_EA[orders[t]]
        sine   = block[:, np.arange(len(t)), ea[:, 0], ea[:, 2]]
        proper = proper & (1.0 - sine * sine > _GIMBAL_COSINE**2)

        take              = proper & mask
        held              = R[:, t]
        held[..., :3, :3] = np.where(take[..., None, None], block, held[..., :3, :3])
        R[:, t]           = held
        unread[:, t]      = unread[:, t] | take

        bad = mask & ~proper
        if bad.any():
            f, j = np.nonzero(bad)
            n            = t[j]
            eulers       = _matrices_to_eulers(M[f, j], orders[n])
            rotate[f, n] = eulers
            R[f, n]      = _eulers_to_matrices(eulers, orders[n])
            unread[f, n] = False

        rebuilt[t[mask.any(axis=0)]] = True

    for level in np.unique(depth[rel]):
        lvl     = np.flatnonzero(depth[rel] == level)
        inverse = fixed[:, lvl]
        moved   = live[lvl]
        if moved.any():
            inverse[:, moved] = scale[:, prel[lvl[moved]]]

        local = _local_matrices(
            scale[:, lvl], RO[:, lvl], R[:, lvl], JO[:, lvl], inverse, offset[:, lvl], shear[:, lvl]
        )
        if world is not None:
            PW           = np.broadcast_to(eye, (frames, len(lvl), 4, 4)).copy()
            under        = prel[lvl] >= 0
            PW[:, under] = world[:, prel[lvl[under]]]

        hit = np.flatnonzero(which[lvl] >= 0)
        if len(hit):
            t    = lvl[hit]
            k    = which[t]
            RO3t = np.swapaxes(RO3[:, t], -1, -2)

            if op == "rotate":
                # match_rotate: R = inv(RO) * M * inv(JO * IS * P), rotate only
                JP  = (JO3[:, t] * (1.0 / inverse[:, hit])[..., None, :]) @ PW[:, hit, :3, :3]
                L   = _rotation_local(RO3t @ target[:, k, :3, :3], JP)
                off = ~_rigid_rows(JP) & _invertible(JP)
                if off.any():
                    aim    = target[:, k, :3, :3][off] @ np.linalg.inv(JP[off])
                    L[off] = RO3t[off] @ _no_mirror(_unit_rows(aim))
                rebuild(L, t, np.ones(L.shape[:2], dtype=bool))

            else:
                current = local[:, hit]
                if op == "local":
                    goal = np.asarray(target[:, k], dtype=float)
                    same = _same_transforms(goal, current)
                else:
                    parent = PW[:, hit]
                    now    = current @ parent
                    if op == "world":
                        aim = np.asarray(target[:, k], dtype=float)
                    else:
                        aim             = now.copy()
                        aim[..., 3, :3] = np.where(axes, target[:, k], now[..., 3, :3])

                    # a true inverse: a scaled parent's world is not orthogonal
                    goal = aim @ np.linalg.inv(parent)
                    same = _same_transforms(goal, current)

                todo = ~same
                if todo.any():
                    # the matrix setter, step for step: strip JO * IS from the
                    # right, split the [S][Sh][RO][R] block,
                    # rotate = inv(RO) * [RO][R]
                    B = goal[..., :3, :3] @ (
                        inverse[:, hit][..., :, None] * np.swapaxes(JO3[:, t], -1, -2)
                    )
                    s, rotation, h = _scales_shears_and_rotations(
                        B, lambda: RO3[:, t] @ R[:, t, :3, :3], shear[:, t]
                    )
                    h            = np.where(joints[t][:, None], shear[:, t], h)
                    scale[:, t]  = np.where(todo[..., None], s, scale[:, t])
                    shear[:, t]  = np.where(todo[..., None], h, shear[:, t])
                    offset[:, t] = np.where(todo[..., None], goal[..., 3, :3], offset[:, t])
                    rebuild(RO3t @ rotation, t, todo)

            # the solved nodes' local from what their channels now hold, for
            # the world their children solve under
            local[:, hit] = _local_matrices(
                scale[:, t], RO[:, t], R[:, t], JO[:, t], inverse[:, hit], offset[:, t], shear[:, t]
            )

        if world is not None:
            world[:, lvl] = local @ PW

    f, n = np.nonzero(unread)
    if len(f):
        rotate[f, n] = _matrices_to_eulers(R[f, n], orders[n])

    # every frame picked its euler branch on its own: filter the curves
    done = tpos[rebuilt[tpos]]
    if len(done):
        rotate[:, done] = _filtered(rotate[:, done], orders[done])

    solved = {"_scale": scale, "_rotate": rotate, "_translate": offset, "_shear": shear}
    for channel in ("_rotate",) if op == "rotate" else solved:
        blocks[channel][span, columns] = solved[channel][:, tpos]
    clip._bind(clip._frame)


def _framed_clip(nodes) -> Optional[tuple]:
    """``(clip, frame, the clip's own nodes)`` when every one of ``nodes`` is
    a node of one multi-frame clip on one frame: the storage's own nodes, on
    the frame they are bound to, or the nodes of the pose of one frame
    (:class:`_FramePose`). None for anything else.

    A node taken out of its clip with del or remove() still points at it,
    but has no column there: the single pose route takes it.
    """
    nodes = list(nodes)
    owner = None
    for node in nodes:
        held = getattr(node, "_hierarchy", None)
        if owner is None:
            owner = held
        elif held is not owner:
            return None

    if isinstance(owner, _FramePose):
        clip, frame = owner._clip, owner._frame
        nodes = [node.__dict__.get("_source") for node in nodes]
    elif isinstance(owner, _Clip):
        clip, frame = owner, owner._frame
    else:
        return None
    if clip.frame_count < 2:
        return None

    # listed by identity: list membership would compare uuids node by node
    listed = {id(node) for node in clip.list}
    if any(id(node) not in listed for node in nodes):
        return None
    return clip, frame, nodes


def _framed_operand(other) -> tuple:
    """an operand of the pose algebra as ``(operand, every frame)``

    A clip's frame axis, ``clip.frames``, stands for every frame of its
    clip: it comes back as the clip, and True when the clip holds more than
    one frame. Anything else -- a clip itself included, the pose of the
    frame it is bound to -- is one pose and comes back as it is, with False.
    """
    if isinstance(other, (_Part, _Frames)):
        other = _algebra_operand(other)
    if isinstance(other, _ViewAxis):
        other = other._view
    if isinstance(other, _ClipView):
        # a selection of a clip's nodes: every frame of them, under the
        # parents they have
        return other, other._owner.frame_count > 1
    if isinstance(other, _FrameAxis):
        if other._uuids is not None:
            raise TypeError(
                "the pose algebra takes a whole clip.frames, not one scoped to some nodes"
            )
        return other._clip, other._clip.frame_count > 1
    if isinstance(other, _View):
        # a selection is the pose its nodes hold, whatever it is a view of
        return TransformList(other.list), False
    return other, False


def _holds_nodes(other) -> bool:
    """whether a match_* operand is nodes, a clip or a frame axis, rather
    than values"""
    if isinstance(other, (TransformData, TransformList, _FrameAxis)):
        return True
    return (
        isinstance(other, (list, tuple))
        and len(other) > 0
        and all(isinstance(item, TransformData) for item in other)
    )


def _clip_columns(clip: "ClipData", nodes) -> np.ndarray:
    """each node's position in the clip's node list"""
    place = {id(node): i for i, node in enumerate(clip.list)}
    return np.array([place[id(node)] for node in nodes], dtype=int)


def _last_of_each(columns: np.ndarray) -> tuple:
    """the columns without repeats, and which entry each one keeps: the last,
    which is what writing them in turn would leave"""
    columns = np.asarray(columns, dtype=int)
    _, first = np.unique(columns[::-1], return_index=True)
    keep = np.sort(len(columns) - 1 - first)
    return columns[keep], keep


def _orientations(world: np.ndarray) -> np.ndarray:
    """world matrices with their blocks at unit rows, Maya's orientation of a
    block whose rows are not square (:func:`_unit_rows`): the orientation
    match_rotate takes from a node. The position stays"""
    world              = np.array(world, dtype=float)
    world[..., :3, :3] = _unit_rows(world[..., :3, :3])
    return world


def _rotation_targets(values: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """(F, n, 3) eulers in degrees in each node's rotate order, or (F, n, 4)
    quaternions, as (F, n, 4, 4) rotations: what match_rotate takes"""
    if values.shape[-1] == 3:
        return _eulers_to_matrices(values, np.asarray(orders)[None])
    frames, count = values.shape[:2]
    return quaternion_to_matrix(values.reshape(-1, 4)).reshape(frames, count, 4, 4)


def _clip_setter(nodes, op: str, value, axes=None) -> bool:
    """Runs a TransformList setter on the playback head of a multi-frame clip
    as a clip solve.

    The nodes of a clip are bound to its current frame, so a setter there
    writes that frame. Rather than solving node by node, the frame is solved
    the way ``clip.frames`` solves every frame, all the nodes in one solve
    and the clip rebound once, with the operand taken the way the
    TransformList setter takes it. Returns False, having done nothing, when
    the nodes are not all heads of one multi-frame clip, or when the operand
    is one only the single pose setter knows what to make of.

    A single node's own setters keep the single pose route: a write there
    clears the node's branch alone, where a solve rebinds the whole clip.
    """
    nodes = list(nodes)
    found = _framed_clip(nodes)
    if found is None:
        return False
    clip, frame, sources = found

    count = len(nodes)
    if op in ("world", "local", "quaternion"):
        shape  = (4,) if op == "quaternion" else (4, 4)
        values = np.asarray(value, dtype=float)
        if _is_sequence(values, ndim=len(shape) + 1):
            values = values.reshape((count,) + shape)
        else:
            values = np.broadcast_to(values.reshape(shape), (count,) + shape)

    else:
        ndim     = 3 if op == "match" else 2
        operands = TransformList(nodes)._match_operands(value, ndim=ndim)
        if all(isinstance(o, TransformData) for o in operands):
            if (
                isinstance(value, _Clip)
                and value._blocks
                and len(operands) == len(value)
                and all(a is b for a, b in zip(operands, value.list))
            ):
                # a clip read at its own frame, every node at once
                frame = value.frame
                world = _span_world(value, slice(frame, frame + 1))[0]
            else:
                world = np.array([o.world_matrix for o in operands]).reshape(-1, 4, 4)
            if op == "rotate":
                values = _orientations(world)
            elif op == "translate":
                values = world[:, 3, :3]
            else:
                values = world

        elif op == "translate" and all(_is_sequence(o, ndim=1) for o in operands):
            values = np.array([np.asarray(o, dtype=float) for o in operands]).reshape(count, 3)

        elif op == "rotate" and all(_is_sequence(o, ndim=1) for o in operands):
            for o in operands:
                if len(o) not in (3, 4):
                    raise ValueError(
                        "match_rotate expects a length-3 euler (degrees) or "
                        f"length-4 quaternion sequence, got length {len(o)}"
                    )
            if len({len(o) for o in operands}) > 1:
                return False
            orders = np.array([node.rotate_order for node in nodes], dtype=int)
            raw    = np.array([np.asarray(o, dtype=float) for o in operands])
            values = _rotation_targets(raw[None], orders)[0]

        else:
            return False

    clip._realign()
    columns, keep = _last_of_each(_clip_columns(clip, sources))
    _solve_frames(
        clip,
        columns,
        slice(frame, frame + 1),
        "world" if op == "match" else op,
        np.asarray(values)[keep][None],
        axes=None if axes is None else np.asarray(axes, dtype=bool),
    )
    return True


def _parent_scale(
    clip: "ClipData", parents: np.ndarray, span: slice = slice(None)
) -> np.ndarray:
    """every frame's parent scale as (F, N, 3), ones for a root

    What TransformData.parent_scale_inverse reads: the parent's scale,
    whether or not the node compensates for it. ``parents`` holds each
    node's parent as a position in the clip, -1 for a root; ``span`` picks
    the frames.
    """
    scale    = clip._blocks["_scale"][span]
    out      = np.ones(scale.shape, dtype=float)
    parented = parents >= 0
    if parented.any():
        out[:, parented] = scale[:, parents[parented]]
    return out


class _PoseFrame:
    """the pose some nodes hold, as the one frame clip the clip evaluators
    read: their ``list`` and ``(1, N, 3)`` blocks of the framed channels"""

    __slots__ = ("list", "_blocks")

    def __init__(self, nodes: list):
        self.list = nodes
        self._blocks = {
            channel: np.array(
                [getattr(node, channel) for node in nodes], dtype=float
            ).reshape(1, len(nodes), 3)
            for channel in _Clip.FRAMED_CHANNELS
        }


def _local_factors(
    clip: "ClipData", parents: Optional[np.ndarray] = None
) -> tuple:
    """every frame's local matrix factors, and each node's parent

    Returns S * Sh, RO, R, JO, IS and T, each (F, N, 4, 4) and built as the
    TransformData property of that factor builds it, then each node's
    parent as a position in the clip, -1 for a root. ``parents`` is the
    clip's parent map, when the caller already has it.
    """
    blocks = clip._blocks
    nodes  = clip.list

    orders = np.array([node.rotate_order for node in nodes], dtype=int)
    compensate = np.array(
        [bool(node.segment_scale_compensate) for node in nodes], dtype=bool
    )
    if parents is None:
        parents = clip._parent_indices(nodes)

    # the parent's scale is per frame, the flag that applies it is structural
    inverse = np.where(compensate[:, None], _parent_scale(clip, parents), 1.0)

    return _factors(blocks, orders, inverse) + (parents,)


def _factors(channels: dict, orders: np.ndarray, inverse: np.ndarray) -> tuple:
    """S * Sh, RO, R, JO, IS and T for (F, N, 3) channels, each (F, N, 4, 4)

    Each built as the TransformData property of that factor builds it, the
    shear inside the first (:func:`_scale_shears`), so a caller multiplies
    six factors whether a node holds shear or not. ``inverse`` is the parent
    scale each node's IS divides by, ones where segment scale compensation
    is off or there is no parent.
    """
    S  = _scale_shears(channels["_scale"], channels["_shear"])
    RO = _euler_matrices(channels["_rotate_axis"],  None)
    R  = _euler_matrices(channels["_rotate"],       orders)
    JO = _euler_matrices(channels["_joint_orient"], None)
    IS = _diagonal(1.0 / inverse)
    T  = _translation(channels["_translate"])
    return S, RO, R, JO, IS, T


def _compose_local(channels: dict, orders: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    """(F, N, 3) channels as (F, N, 4, 4) local matrices

    Mirrors TransformData.matrix factor for factor: S * Sh * RO * R * JO *
    IS * T, as :func:`_evaluate_local` does for a whole clip.
    """
    S, RO, R, JO, IS, T = _factors(channels, orders, inverse)
    return S @ RO @ R @ JO @ IS @ T


def _evaluate_local(
    clip: "ClipData", parents: Optional[np.ndarray] = None
) -> np.ndarray:
    """every frame's local matrices as (F, N, 4, 4)

    Mirrors TransformData.matrix factor for factor: S * Sh * RO * R * JO *
    IS * T. ``parents`` is the clip's parent map, when the caller already has
    it.
    """
    S, RO, R, JO, IS, T, _ = _local_factors(clip, parents)
    return S @ RO @ R @ JO @ IS @ T


def _evaluate_world(local: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """accumulates local matrices down the hierarchy, all frames at once"""
    world = np.empty_like(local)
    for i in TransformList._parent_first_order(parents):
        parent = parents[i]
        if parent < 0:
            world[:, i] = local[:, i]
        else:
            world[:, i] = local[:, i] @ world[:, parent]
    return world


def _looped(parents: np.ndarray) -> np.ndarray:
    """whether each entry of a parent array, ``parents[i]`` the position of
    i's parent, negative for none, reaches a loop going up: one on a loop,
    or below one

    Every entry at once, by pointer doubling: each pass links an entry to
    what its link linked to, twice as far up, so an entry k steps below a
    root links to none after k.bit_length() passes, and one on or below a
    loop never does. n entries take log2(n) passes at most, rounded up.
    """
    up = np.asarray(parents, dtype=int)
    up = np.where(up < 0, -1, up)
    for _ in range(max(len(up) - 1, 0).bit_length()):
        linked = up > -1
        if not linked.any():
            break
        up = np.where(linked, up[np.maximum(up, 0)], -1)
    return up > -1


def _pose_members(picked: list, owner, worlds: bool) -> Optional[tuple]:
    """``(members, parents)``: the nodes a pose read of ``picked``, nodes of
    ``owner``'s rig, evaluates, and each one's parent as a position among
    them, -1 for none. Each of ``picked`` and, with ``worlds``, every node
    above it, whose world matrices its own is made of, or without, its
    parent, whose scale it divides by when it compensates, a parent whose
    own parent is not read. A parent is the node get_parent gives, placed
    by the node itself, never by its uuid: of two nodes of one uuid, the
    first the rig lists; above another rig's node the rig lists, that rig's

    None, for the whole rig (:func:`_rig_members`), when ``picked`` hold
    half its nodes or more, where the walk up costs about what it saves,
    and when the rig has no index to walk up by.
    """
    lookups = _Lookups()
    index   = lookups.index_of(owner)
    if index is None or 2 * len(picked) >= len(index.nodes):
        return None

    # with worlds, a node met has every node above it met too: the walk up
    # stops at the first one met, a loop's included
    members, above, position = [], [], {}
    for node in picked:
        while isinstance(node, TransformData) and id(node) not in position:
            position[id(node)] = len(members)
            members.append(node)
            node = lookups.parent(node)
            above.append(node if isinstance(node, TransformData) else None)
            if not worlds:
                break
    if not worlds:
        for node in above[:]:
            if node is not None and id(node) not in position:
                position[id(node)] = len(members)
                members.append(node)
                above.append(None)

    parents = [-1 if node is None else position.get(id(node), -1) for node in above]
    return members, np.array(parents, dtype=int)


def _rig_members(picked: list, owner) -> tuple:
    """``(members, parents)`` for a pose read of ``picked``, nodes of
    ``owner``'s rig, evaluating the whole rig: every node it lists, each of
    ``picked`` it no longer lists, and every node above them it does not
    list, another rig's above that rig's node it lists; and each one's
    parent as a position among them, -1 for none

    A parent is the node get_parent gives, placed by the node itself, as
    :func:`_pose_members` places it; TransformList._parent_indices places
    one by its uuid, the last node carrying it.
    """
    lookups  = _Lookups()
    members  = [] if owner is None else list(owner.list)
    position = {id(node): i for i, node in enumerate(members)}
    for node in picked:
        if id(node) not in position:
            position[id(node)] = len(members)
            members.append(node)

    # members grows as it is read: a parent it does not hold joins it
    parents = []
    for node in members:
        parent = lookups.parent(node)
        if not isinstance(parent, TransformData):
            parents.append(-1)
            continue
        at = position.get(id(parent))
        if at is None:
            at = position[id(parent)] = len(members)
            members.append(parent)
        parents.append(at)
    return members, np.array(parents, dtype=int)


def _pose_matrices(nodes, worlds: bool = True, strict: bool = False) -> tuple:
    """``(local, world, parent)``: the ``(n, 4, 4)`` local, world and parent
    world matrices of ``nodes`` at the pose they hold, a clip's nodes at its
    frame; ``world`` and ``parent`` None without ``worlds``

    Each owning hierarchy is evaluated once, every node of it the read
    needs together, through the evaluators a clip's frames go through, so
    the matrices are the ones ``matrix``, ``world_matrix`` and
    ``get_parent_matrix()`` read node by node. Each node sits on the parent
    its ``get_parent`` gives, so a selection reads what it reads node by
    node: one under half its rig evaluates the part of the rig its matrices
    are made of (:func:`_pose_members`), a larger one the whole rig
    (:func:`_rig_members`). A node no hierarchy owns is a root, as
    ``get_parent`` has it, a parent the hierarchy does not hold is none,
    another rig's node a rig lists brings the nodes above it in that rig,
    and a node its owner no longer lists sits on the parent its
    ``get_parent`` gives, as any node does. With ``strict``, a node whose
    parents loop raises RecursionError, as its world_matrix does; without,
    as a clip's frames evaluate, its matrices are not worked out.
    """
    nodes  = list(nodes)
    count  = len(nodes)
    local  = np.empty((count, 4, 4), dtype=float)
    world  = np.empty((count, 4, 4), dtype=float) if worlds else None
    parent = np.empty((count, 4, 4), dtype=float) if worlds else None
    owners = {}
    for i, node in enumerate(nodes):
        owners.setdefault(id(node._hierarchy), []).append(i)

    for rows in owners.values():
        owner  = nodes[rows[0]]._hierarchy
        picked = [nodes[i] for i in rows]
        found  = None if owner is None else _pose_members(picked, owner, worlds)
        members, parents = _rig_members(picked, owner) if found is None else found

        position    = {id(node): j for j, node in enumerate(members)}
        at          = np.array([position[id(node)] for node in picked], dtype=int)
        evaluated   = _evaluate_local(_PoseFrame(members), parents)
        local[rows] = evaluated[0, at]
        if worlds and strict:
            # a node whose parents loop has no world matrix: its own read
            # raises the RecursionError naming the loop
            looped = _looped(parents)[at]
            if looped.any():
                picked[int(np.flatnonzero(looped)[0])].world_matrix
        if worlds:
            evaluated   = _evaluate_world(evaluated, parents)[0]
            above       = parents[at]
            world[rows] = evaluated[at]
            parent[rows] = np.where(
                (above > -1)[:, None, None], evaluated[np.maximum(above, 0)], np.eye(4)
            )

    return local, world, parent


# --- rig edits, every frame at once --------------------------------------- #
# A rig edit -- swapaxes, the orient helpers, set_parent in world space, a
# joint becoming another type, set_rotate_order -- rebuilds channels out of
# matrices. On a clip every frame is solved in one batch, through the same
# steps the single pose methods take, and each rebuilt euler curve then goes
# through euler_filter in its own rotate order, frame 0 kept as computed,
# the way Maya's Euler Filter keeps the first key. Solving frames one at a
# time instead lets each pick its euler branch on its own: the poses stay
# exact while the curves step by 180 and 360 degrees. The filter keeps the
# rotation of each curve to rounding, and within 0.000115 degree on a frame
# after one at gimbal lock.

_ROTATE_ORDERS = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")


def _rotate_order_index(order) -> int:
    """a rotate order as 0..5, given as that number or as its axes, eg: "zyx" """
    if isinstance(order, str):
        if order.lower() in _ROTATE_ORDERS:
            return _ROTATE_ORDERS.index(order.lower())

    elif not isinstance(order, (bool, np.bool_)):
        try:
            value = int(order)
        except (TypeError, ValueError):
            value = None
        if value is not None and value == order and 0 <= value < len(_ROTATE_ORDERS):
            return value

    raise ValueError(
        f"a rotate order is 0..5 or one of {', '.join(_ROTATE_ORDERS)}, got {order!r}"
    )


def _reorder_like_maya(rotate: np.ndarray, before, after) -> np.ndarray:
    """(..., 3) euler degrees in rotate order ``before``, re-expressed in ``after``

    A rotation has two euler solutions in any order, plus whole turns on any
    axis. This picks the one Maya's ``xform -rotateOrder <order> -preserve``
    picks: euler_reorder's solution with every angle in [-180, 180), or its
    alternate -- the first and last axes applied turned by 180, the middle
    one mirrored to 180 minus itself -- when that sums to fewer degrees, the
    first one on a tie. ``before`` and ``after`` broadcast against the
    leading axes of ``rotate``.
    """
    from cgmath.transforms._numba._euler import MAYA_EA

    rotate    = np.asarray(rotate, dtype=float)
    shape     = rotate.shape
    flat      = rotate.reshape(-1, 3)
    before    = np.broadcast_to(np.asarray(before, dtype=int), shape[:-1]).reshape(-1)
    after     = np.broadcast_to(np.asarray(after, dtype=int), shape[:-1]).reshape(-1)

    standard  = np.degrees(euler_reorder(np.radians(flat), before, after))
    standard  = (standard + 180.0) % 360.0 - 180.0

    axes      = MAYA_EA[after]
    rows      = np.arange(len(flat))
    alternate = standard.copy()
    alternate[rows, axes[:, 0]] += 180.0
    alternate[rows, axes[:, 2]] += 180.0
    alternate[rows, axes[:, 1]] = 180.0 - standard[rows, axes[:, 1]]

    shorter = np.abs(alternate).sum(axis=-1) < np.abs(standard).sum(axis=-1)
    return np.where(shorter[:, None], alternate, standard).reshape(shape)


def _solve_local(target: np.ndarray, channels: dict, orders, inverse: np.ndarray, joints, gap: bool = False) -> tuple:
    """TransformData.matrix's setter for (F, n) frames and nodes at once

    ``target`` holds the (F, n, 4, 4) local matrices to reach, ``channels``
    the (F, n, 3) channels the nodes hold now, ``inverse`` the parent scale
    each one's IS divides by, and ``joints`` (n,) which of them are joints.
    Scale, rotate, translate and, on a node that is no joint, shear are solved
    and rotate_axis, joint_orient and segment_scale_compensate kept, step for
    step as the setter does, so a frame whose channels already make the
    target, to round-off, keeps them as the setter would. A joint keeps its
    own shear.

    Returns the new (scale, rotate, translate, shear), each (F, n, 3), and
    with ``gap`` the largest entry the keep test found between the channels'
    matrix and the target, (F, n).
    """
    shape = target.shape[:-2]
    S, RO, R, JO, IS, T = _factors(channels, orders, inverse)
    composed = S @ RO @ R @ JO @ IS @ T
    same     = _same_transforms(composed, target)

    # strip JO * IS from the right, split [S][Sh][RO][R] into scale, shear and
    # [RO][R], then R = inv(RO) * [RO][R]: rotate_axis is kept
    B = target @ np.linalg.inv(JO @ IS)
    scale, rotation, shear = _scales_shears_and_rotations(
        B[..., :3, :3], lambda: (RO @ R)[..., :3, :3], channels["_shear"]
    )
    shear           = np.where(np.asarray(joints, dtype=bool)[:, None], channels["_shear"], shear)
    RR              = np.zeros(shape + (4, 4), dtype=float)
    RR[..., :3, :3] = rotation
    RR[..., 3, 3]   = 1.0
    rotate          = _matrices_to_euler(np.linalg.inv(RO) @ RR, np.asarray(orders))

    keep = same[..., None]
    solved = (
        np.where(keep, channels["_scale"], scale),
        np.where(keep, channels["_rotate"], rotate),
        np.where(keep, channels["_translate"], target[..., 3, :3]),
        np.where(keep, channels["_shear"], shear),
    )
    if gap:
        return solved + (np.abs(composed - target).max(axis=(-2, -1)),)
    return solved


def _store_channel(node: "TransformData", name: str, value: np.ndarray) -> None:
    """writes a (3,) channel the way _write_channel does, minus the cache reset

    A batched edit drops every cached world matrix once at the end, instead
    of once per write over each node's whole branch.
    """
    current = getattr(node, name)
    if current is getattr(type(node), name, None):
        setattr(node, name, np.array(value, dtype=float))
    else:
        current[...] = value


class _RowValues:
    """one value per row of a :class:`_RigFrames`, read off its node the
    first time it is asked for, so an edit of a few nodes reads a few"""

    __slots__ = ("_read", "_held", "_dtype")

    def __init__(self, read, dtype):
        self._read  = read
        self._held  = {}
        self._dtype = dtype

    def __getitem__(self, rows):
        if np.ndim(rows) == 0:
            row   = int(rows)
            value = self._held.get(row)
            if value is None:
                value = self._held[row] = self._read(row)
            return value
        return np.array([self[row] for row in np.asarray(rows, dtype=int).tolist()], dtype=self._dtype)

    def __setitem__(self, rows, values) -> None:
        rows   = np.atleast_1d(np.asarray(rows, dtype=int))
        values = np.broadcast_to(np.asarray(values, dtype=self._dtype), rows.shape)
        for row, value in zip(rows.tolist(), values.tolist()):
            self._held[row] = value


class _RigFrames:
    """every frame of one hierarchy's framed channels, for a batched rig edit

    A clip's (F, N, 3) blocks are read and written in place through their
    uuid columns, so nothing is realigned or copied wholesale; a hierarchy
    without frames is the same thing with one frame, read from and written
    to the nodes. Rows are positions in the owner's node list.

    An edit pays for the rows it touches, not for the rig: a node's row and
    its parent come from the index the hierarchy keeps, its rotate order and
    compensation are read when asked for, its column from the map the clip
    keeps, and :meth:`finish` clears the branches of the rows written, so a
    loop of one node edits costs the nodes it edits. ``snapshot`` keeps the
    rows of the list as it is now, for an edit that reorders it.
    """

    def __init__(self, owner: "HierarchyData", snapshot: bool = False):
        if isinstance(owner, _FramePose):
            raise TypeError(_SHARED.format(name="a rig edit"))
        self.owner   = owner
        self.nodes   = list(owner.list) if snapshot else owner.list
        self.frames  = owner.frame_count if getattr(owner, "_blocks", None) else 1
        self.lookups = _Lookups()
        self.orders  = _RowValues(lambda row: int(self.nodes[row].rotate_order), int)
        self.compensate = _RowValues(
            lambda row: bool(self.nodes[row].segment_scale_compensate), bool
        )
        self.joints     = _RowValues(lambda row: self.nodes[row].node_type == "joint", bool)
        self._index     = self.lookups.index_of(owner)
        self._place     = None   # id(node) -> row, built only when the index can not say
        self._parents   = None   # every row's parent, once the whole map is asked for
        self._shared    = False  # whether _parents is the owner's, to copy before a write
        self._parent_of = {}
        self._touched   = set()
        if snapshot:
            self.parents  # the rows of the list as it is now

    # --- rows --- #
    def row_of(self, node) -> Optional[int]:
        """the row of ``node``, None when the owner does not list it"""
        index = self._index
        if index is not None and isinstance(node.uuid, str):
            row = index.uuids.get(node.uuid)
            if row is not None and row < len(self.nodes) and self.nodes[row] is node:
                return row

        if self._place is None:
            self._place = {id(n): i for i, n in enumerate(self.nodes)}
        return self._place.get(id(node))

    def rows_of(self, nodes) -> list:
        """the rows of ``nodes``, every one of which the owner lists"""
        return [self.row_of(node) for node in nodes]

    @property
    def parents(self) -> np.ndarray:
        """every row's parent row, -1 for a root"""
        if self._parents is None:
            owner = self.owner
            if isinstance(owner, HierarchyData) and owner.list is self.nodes:
                self._parents, self._shared = owner._parent_rows(), True
            else:
                self._parents = TransformList._parent_indices(self.nodes)
        return self._parents

    def parent_row(self, row: int) -> int:
        """the parent row of one row, -1 for a root"""
        if self._parents is not None:
            return int(self._parents[row])

        up = self._parent_of.get(row)
        if up is None:
            parent = self.lookups.parent(self.nodes[row])
            found  = self.row_of(parent) if isinstance(parent, TransformData) else None
            up     = self._parent_of[row] = -1 if found is None else found
        return up

    def set_parents(self, rows, parent: int) -> None:
        """the rows now hang under row ``parent``, -1 for none"""
        parents = self.parents
        if self._shared:
            self._parents, self._shared = parents.copy(), False
        self._parents[np.asarray(rows, dtype=int)] = parent

    def children_rows(self, row: int) -> list:
        """the rows of a row's children"""
        found = (self.row_of(child) for child in self.lookups.children(self.nodes[row]))
        return [child for child in found if child is not None]

    # --- channels --- #
    def _columns_of(self, rows: np.ndarray) -> np.ndarray:
        owner = self.owner
        place = owner._column_place()
        nodes = self.nodes
        try:
            return np.array([place[nodes[r].uuid] for r in rows.tolist()], dtype=int)
        except KeyError:
            # a node added since the blocks were last lined up has no column
            owner._realign()
            place = owner._column_place()
            return np.array([place[nodes[r].uuid] for r in rows.tolist()], dtype=int)

    def read(self, channel: str, rows) -> np.ndarray:
        """(F, n, 3) copy of one channel"""
        rows = np.asarray(rows, dtype=int)
        if getattr(self.owner, "_blocks", None):
            # the columns first: lining them up for a node added since
            # replaces the blocks
            columns = self._columns_of(rows)
            return self.owner._blocks[channel][:, columns]

        values = [getattr(self.nodes[i], channel) for i in rows]
        return np.array(values, dtype=float).reshape(1, len(rows), 3)

    def channels(self, rows) -> dict:
        return {c: self.read(c, rows) for c in _Clip.FRAMED_CHANNELS}

    def write(self, channel: str, rows, values: np.ndarray) -> None:
        rows = np.asarray(rows, dtype=int)
        self._touched.update(rows.tolist())
        if getattr(self.owner, "_blocks", None):
            columns                                 = self._columns_of(rows)
            self.owner._blocks[channel][:, columns] = values
        else:
            for k, i in enumerate(rows):
                _store_channel(self.nodes[i], channel, values[0, k])

    def inverse(self, rows) -> np.ndarray:
        """(F, n, 3): the parent scale each row's IS divides by"""
        rows    = np.asarray(rows, dtype=int)
        parents = np.array([self.parent_row(r) for r in rows.tolist()], dtype=int)
        out     = np.ones((self.frames, len(rows), 3), dtype=float)
        on      = (parents > -1) & self.compensate[rows]
        if on.any():
            out[:, on] = self.read("_scale", parents[on])
        return out

    def world(self, rows) -> np.ndarray:
        """(F, n, 4, 4) world matrices, evaluated over the rows' chains alone"""
        rows  = [int(r) for r in rows]
        need  = []
        depth = {}
        for r in rows:
            chain = []
            while r > -1 and r not in depth and len(chain) <= len(self.nodes):
                chain.append(r)
                r = self.parent_row(r)
            base = depth.get(r, -1)
            for count, member in enumerate(reversed(chain), 1):
                depth[member] = base + count
            need.extend(chain)

        need  = sorted(need, key=depth.__getitem__)
        at    = {r: m for m, r in enumerate(need)}

        local = _compose_local(self.channels(need), self.orders[need], self.inverse(need))
        world = np.empty_like(local)
        for m, r in enumerate(need):
            parent = self.parent_row(r)
            if parent in at:
                world[:, m] = local[:, m] @ world[:, at[parent]]
            else:
                world[:, m] = local[:, m]

        return world[:, [at[r] for r in rows]]

    def finish(self) -> None:
        """drops the cached world matrices of every row written and of every
        node below them: the edit may have moved them"""
        _reset_branches([self.nodes[r] for r in sorted(self._touched)])
        self._touched.clear()
        # the poses a clip handed out read what its frames share again
        if getattr(self.owner, "_live", None):
            self.owner._refresh_live()


def _clip_frames(owner) -> Optional[_RigFrames]:
    """the frames of a clip, for an edit that has to cover all of them;
    None for anything that holds one pose"""
    if isinstance(owner, _FramePose):
        raise TypeError(_SHARED.format(name="a rig edit"))
    if owner is not None and getattr(owner, "_blocks", None):
        return _RigFrames(owner)
    return None


def _clip_row(node) -> tuple:
    """(frames, row) of a node of a clip, for an edit that covers every
    frame; (None, None) for a node of one pose, and for a node its clip no
    longer lists (taken out with del or remove()), which the single pose
    route takes"""
    frames = _clip_frames(node._hierarchy)
    if frames is not None:
        row = frames.row_of(node)
        if row is not None:
            return frames, row
    return None, None


def _held_node(owner, query) -> "TransformData":
    """``owner[owner.index(query)]``, the node given as a node, a uuid or a
    name (the first node carrying it), read from the index ``owner`` keeps
    while it is current, where the scan costs the hierarchy's size.
    ValueError when no node matches"""
    index = _kept(owner)
    if index is not None:
        position = None
        if isinstance(query, TransformData):
            if isinstance(query.uuid, str):
                position = index.uuids.get(query.uuid)
        elif isinstance(query, str):
            position = index.uuids.get(query) if _is_uuid(query) else index.named(query)
        if position is not None:
            return index.nodes[position]
    return owner[owner.index(query)]


def _refuse_a_cycle(nodes, above) -> None:
    """raises ValueError when ``above``, once ``nodes`` are taken to the
    world, would hang below one of them: parenting that node under it
    would close a loop. Nothing hangs below nodes without children, which
    a rig built node by node parents: no climb"""
    chosen = {id(node) for node in nodes}
    if id(above) in chosen:
        return

    lookups = _Lookups()
    if not any(lookups.children(node) for node in nodes):
        return

    seen = set()
    up   = lookups.parent(above)
    while isinstance(up, TransformData) and id(up) not in seen:
        if id(up) in chosen:
            raise ValueError(
                f"{up.name!r} can not go under {above.name!r}, which hangs below it"
            )
        seen.add(id(up))
        up = lookups.parent(up)


# _to_the_end's ref when the nodes keep the parent_uuid they hold
_KEEP_PARENT = object()


def _to_the_end(owner, nodes, ref=_KEEP_PARENT) -> list:
    """moves the branch of each of ``nodes`` to the end of ``owner``'s list,
    in one pass, where moving one node after another would put it

    ``ref``, when given, is first written as each node's parent_uuid. A
    node lands where its last move puts it and its branch follows it in
    walk order, every node before its children; the nodes the moves leave
    alone keep their order. Returns the nodes moved, in their new order.

    Branches already at the end, in that order -- a node added and then
    parented, as a rig is built node by node -- leave the list as it is,
    and the index the hierarchy keeps with it.
    """
    index = _kept(owner)
    if index is None or any(index.position(node) is None for node in nodes):
        listed = {id(node) for node in owner.list}
        nodes  = [node for node in nodes if id(node) in listed]
    if ref is not _KEEP_PARENT:
        for node in nodes:
            node.parent_uuid = ref

    # each node where its last move puts it: in the order of its last
    # occurrence, its branch walked as it stands once every link is written
    last  = {id(node): (i, node) for i, node in enumerate(nodes)}
    roots = [node for _, node in sorted(last.values(), key=lambda pair: pair[0])]
    moved = _walk(roots, _Lookups())

    # a node listed here but owned by another rig has its children looked
    # up in that rig: only the nodes this list holds move
    if any(node._hierarchy is not owner for node in moved):
        listed = {id(node) for node in owner.list}
        moved  = [node for node in moved if id(node) in listed]

    start = len(owner.list) - len(moved)
    if start >= 0 and all(a is b for a, b in zip(owner.list[start:], moved)):
        return moved

    gone          = {id(node) for node in moved}
    owner.list[:] = [node for node in owner.list if id(node) not in gone] + moved
    _structure_changed(owner)
    return moved


def _named_after_the_move(owner, nodes, parent):
    """the node ``parent`` names once ``nodes`` are taken to the world and
    their branches moved to the end of the list, as :func:`_to_the_end`
    moves them, worked out without moving anything

    A uuid, or a name only one node carries, names the same node whatever
    the order. A name several nodes carry names the first of them: the
    first one no branch moves, or when every one of them moves, the first
    to land.
    """
    position = owner.index(parent)  # an unknown parent raises here
    named    = owner[position]
    if not isinstance(parent, str) or validate_uuid(parent):
        return named
    carriers = [node for node in owner.list if node.name == parent]
    if len(carriers) < 2:
        return named

    # the branches as they will walk once every node is a root: a node's
    # chosen child is walked as a root of its own
    listed  = {id(node) for node in owner.list}
    chosen  = {id(node) for node in nodes}
    lookups = _Lookups()
    last    = {id(node): (i, node) for i, node in enumerate(nodes) if id(node) in listed}
    order, seen = [], set()
    for _, root in sorted(last.values(), key=lambda pair: pair[0]):
        if id(root) in seen:
            continue
        seen.add(id(root))
        order.append(root)
        stack = [iter(lookups.children(root))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
            elif id(child) not in seen and id(child) not in chosen:
                seen.add(id(child))
                order.append(child)
                stack.append(iter(lookups.children(child)))

    for node in carriers:
        if id(node) not in seen:
            return node
    return next(node for node in order if node.name == parent)


def _reparent(owner, nodes, parent, world_space: bool) -> None:
    """TransformList.set_parent for nodes of one hierarchy, all at once

    The result one node at a time gives, in one pass over the rig: every
    node to the world, the list reordered once; ``parent`` resolved then,
    as each later call resolves it; every other node under it, the list
    reordered once more. In world space a frame per pose of a hierarchy
    without frames, every frame of a clip, solved at once.
    """
    if isinstance(owner, _FramePose):
        raise TypeError(_SHARED.format(name="set_parent()"))
    named = None
    if parent is not None:
        named = _named_after_the_move(owner, nodes, parent)
        _refuse_a_cycle(nodes, named)
        _uuid_of(named)  # a parent with no uuid to take raises before anything moves

    frames = _RigFrames(owner, snapshot=True) if world_space else None
    if frames is not None:
        rows    = np.array(frames.rows_of(nodes), dtype=int)
        parents = frames.parents.copy()
        rotate  = frames.read("_rotate", rows)
        above   = -1 if named is None else frames.row_of(named)

        # every node to the world
        worlds = frames.world(rows)
        first  = _solve_under(frames, rows, worlds, -1, gap=True)
        first, gap = first[:4], first[4]
        if _cascades(frames, rows, parents, worlds, first, above, gap):
            # one at a time, each reading what the ones before it wrote
            frames.set_parents(rows, parents[rows])
            _to_the_world_in_turn(frames, rows, parents, worlds)
        else:
            _write_solved(frames, rows, first)

    moved = _to_the_end(owner, nodes, None)

    # then under the parent, as the list now resolves it, the parent itself
    # left at the world
    if parent is not None:
        above = owner[owner.index(parent)]
        _refuse_a_cycle(nodes, above)
        rest = [node for node in nodes if node is not above]
        if rest:
            if frames is not None:
                under  = np.array(frames.rows_of(rest), dtype=int)
                solved = _solve_under(frames, under, frames.world(under), frames.row_of(above))
                _write_solved(frames, under, solved)
            moved = moved + _to_the_end(owner, rest, above.uuid)

    if frames is not None:
        _filter_rotate(frames, rows, rotate)
        frames.finish()
    else:
        _reset_branches(moved)


def _by_owner(nodes) -> list:
    """``nodes`` grouped by the hierarchy that owns them, in first-seen order:
    [(owner, nodes)], owner None for nodes no hierarchy lists"""
    groups, members = {}, {}
    for node in nodes:
        owner = node._hierarchy
        if owner is not None:
            # by identity: list membership would compare uuids node by node
            if id(owner) not in members:
                members[id(owner)] = {id(n) for n in owner.list}
            if id(node) not in members[id(owner)]:
                owner = None

        key = None if owner is None else id(owner)
        groups.setdefault(key, (owner, []))[1].append(node)
    return list(groups.values())


def _swap_rows(
    frames: _RigFrames, targets, axis0: int, axis1: int, negate: bool, swap_rotate_order: bool = False
) -> None:
    """TransformData.swapaxes on every target row, every frame at once

    A swapped node's world becomes P * W and each direct child keeps its
    world, but for the exceptions TransformData.swapaxes names, whatever
    order the nodes would have been swapped in. A child that is swapped too
    is put back first and then swapped, as a parent-first pass does it: its
    channels are those of the single pose methods to round-off, as
    TransformList.swapaxes measures it.

    A target's mirror stays where the swap puts it on every frame, with or
    without shear (:func:`_permuted_signs`), where a matrix setter puts it on
    scale z, as Maya's split does, so the frames and the nodes a split
    reaches keep the mirror of those it does not. A target put back under a
    parent with scales far apart can take a noise shear, about 1e-12 at
    scales 1e-4 apart, 1e-9 at 1e-6: its split then moves its scale by that
    much and no more.

    A compensated child divides by its parent's scale after the swap: the
    permuted one, or the split's where the parent holds shear, known up front
    (:func:`swapped`) unless a target is also a child of a target. Then, with
    shear among the targets, the pass runs one generation of the selection
    at a time, as the single method does: each generation's children put
    back under their parents' worlds past their swaps, then that generation
    swapped.

    With ``swap_rotate_order`` a target's rotate order follows the swap and
    its rotate changes place and sign alone (:func:`_turned_axes`), and a
    joint child takes the swap in its joint_orient and translate, its
    rotate untouched: no such row is solved again or filtered. A target
    holding shear, a child that is no joint and a compensated joint child
    of a target holding shear are solved as without it, a target in the
    order it now has.

    The curves a clip's rows are baked from follow where the swap is no
    solve: a target's scale curves change place, with ``swap_rotate_order``
    its rotate curves change place and sign, and a child's translate
    curves do; the clip then holds each against its rows
    (:meth:`_Clip._follow`).
    """
    P                    = _axis_permutation(axis0, axis1, negate)
    Pi                   = P.T  # a signed permutation is orthogonal, so the inverse is the transpose
    swap                 = np.arange(3)
    swap[[axis0, axis1]] = [axis1, axis0]

    targets = np.unique(np.asarray(targets, dtype=int))
    under = np.array(
        sorted({child for t in targets.tolist() for child in frames.children_rows(t)}),
        dtype=int,
    )

    rows   = np.union1d(targets, under)
    at     = {r: m for m, r in enumerate(rows)}
    t      = np.array([at[r] for r in targets], dtype=int)
    k      = np.array([at[r] for r in under], dtype=int)
    orders = frames.orders[rows]
    ch     = frames.channels(rows)
    world  = frames.world(rows)

    moved       = world.copy()
    moved[:, t] = P @ world[:, t]

    exact = bool(swap_rotate_order)
    gather, flips = _turned_axes(axis0, axis1, negate)
    solved   = set()  # the rows whose rotate a solve rebuilt
    oriented = set()  # the children that took the swap in their joint orient

    def swapped(t):
        # the targets' new scale, shear and rotate matrix: scale permutes and
        # R conjugates; a held shear splits P (S Sh RO R) Pi again, its signs
        # put back, as the single method's swapaxes does
        RO     = _euler_matrices(ch["_rotate_axis"][:, t], None)
        R      = _euler_matrices(ch["_rotate"][:, t], orders[t])
        scale  = ch["_scale"][:, t][..., swap]
        shear  = ch["_shear"][:, t].copy()
        turned = P @ R @ Pi
        off    = shear.any(axis=-1)
        if off.any():
            axis = P @ RO @ Pi
            head = _scale_shears(ch["_scale"][:, t], shear)
            C    = (P @ head @ RO @ R @ Pi)[off]
            s, rotation, h = _permuted_signs(
                *_scales_shears_and_rotations(
                    C[..., :3, :3], (axis @ turned)[off][..., :3, :3], shear[off]
                ),
                scale[off],
            )
            Q              = np.zeros(C.shape)
            Q[..., :3, :3] = rotation
            Q[..., 3, 3]   = 1.0
            turned[off]    = np.linalg.inv(axis[off]) @ Q
            scale[off], shear[off] = s, h
        return scale, shear, turned

    def swap_channels(t):
        # the swap: scale permutes exactly, RO and R are conjugated and JO
        # left multiplied, which reproduces P * [RO][R][JO]
        scale, shear, turned = swapped(t)
        RO  = _euler_matrices(ch["_rotate_axis"][:, t], None)
        JO  = _euler_matrices(ch["_joint_orient"][:, t], None)
        xyz = np.zeros(len(t), dtype=int)

        if exact:
            # the order follows the swap: the angles change place and sign,
            # but under a shear, whose split turned the rotation
            split  = ch["_shear"][:, t].any(axis=(0, 2))
            now    = np.array([_turned_order(gather, order) for order in orders[t].tolist()], dtype=orders.dtype)
            rotate = ch["_rotate"][:, t][..., gather] * flips + 0.0
            if split.any():
                rotate[:, split] = _matrices_to_euler(turned[:, split], now[split])
                solved.update(t[split].tolist())
            orders[t] = now
        else:
            rotate = _matrices_to_euler(turned, orders[t])
            solved.update(t.tolist())

        ch["_scale"][:, t]        = scale
        ch["_shear"][:, t]        = shear
        ch["_rotate_axis"][:, t]  = _filtered(_matrices_to_euler(P @ RO @ Pi, xyz), xyz)
        ch["_joint_orient"][:, t] = _filtered(_matrices_to_euler(P @ JO, xyz), xyz)
        ch["_rotate"][:, t]       = rotate

    def put_back(m, goal, inverse):
        solved.update(np.atleast_1d(m).tolist())
        kids = {c: v[:, m] for c, v in ch.items()}
        S, R, T, H = _solve_local(goal, kids, orders[m], inverse, frames.joints[rows[m]])
        ch["_scale"][:, m], ch["_rotate"][:, m], ch["_translate"][:, m] = S, R, T
        ch["_shear"][:, m] = H

    def composed(m, inverse):
        kids = {c: v[:, m] for c, v in ch.items()}
        A, RO, R, JO, IS, T = _factors(kids, orders[m], inverse)
        return A @ RO @ R @ JO @ IS @ T

    def turn_children(m):
        # a joint child takes the swap in its joint orient and its
        # translate: [JO][IS][T] Pi is [JO Pi][P IS Pi][P T Pi], the
        # parent's scale permuted, which a split of it is not
        JO                        = _euler_matrices(ch["_joint_orient"][:, m], None)
        xyz                       = np.zeros(len(m), dtype=int)
        ch["_joint_orient"][:, m] = _filtered(_matrices_to_euler(JO @ Pi, xyz), xyz)
        ch["_translate"][:, m]    = ch["_translate"][:, m] @ Pi[:3, :3]
        oriented.update(m.tolist())

    up = np.array([at[frames.parent_row(rows[i])] for i in k], dtype=int)
    on = frames.compensate[rows[k]]

    chained     = len(k) > 0 and np.isin(t, k).any()
    generations = chained and ch["_shear"][:, t].any()

    if not generations:
        # children first: each keeps its world under the swapped parent,
        # solved as world_matrix's setter solves it, the parent's IS scale
        # swapped too
        if len(k):
            inverse = np.ones((frames.frames, len(k), 3), dtype=float)
            if on.any():
                place          = np.full(len(rows), -1, dtype=int)
                place[t]       = np.arange(len(t))
                inverse[:, on] = swapped(t)[0][:, place[up[on]]]
            turn = np.zeros(len(k), dtype=bool)
            if exact:
                split = ch["_shear"].any(axis=(0, 2))
                turn  = frames.joints[rows[k]] & ~(on & split[up])
            if turn.any():
                turn_children(k[turn])
            if not turn.all():
                put_back(k[~turn], (world[:, k] @ np.linalg.inv(moved[:, up]))[:, ~turn], inverse[:, ~turn])
        swap_channels(t)

    else:
        # a node and its parent both swapped, shear among them: what the
        # child divides by is the parent's scale once put back and swapped,
        # which a split makes differ from the permuted one, so the pass runs
        # parent first, a generation at a time, as the single method's does
        level = np.zeros(len(rows), dtype=int)
        while True:
            deeper = level[up] + 1
            if (level[k] == deeper).all():
                break
            level[k] = deeper

        before = world.copy()         # each row's world as its parent's turn finds it
        after  = world.copy()         # each row's world past its own turn
        held   = ch["_scale"].copy()  # each row's scale as its children's snapshots read it
        for g in range(level.max() + 1):
            there = np.flatnonzero(level[k] == g)
            if len(there):
                m, above = k[there], up[there]
                divides = on[there]
                inverse = np.ones((frames.frames, len(m), 3), dtype=float)

                inverse[:, divides] = held[:, above[divides]]
                snapshot            = composed(m, inverse) @ before[:, above]

                inverse[:, divides] = ch["_scale"][:, above[divides]]
                turn                = np.zeros(len(m), dtype=bool)
                if exact:
                    # the parent as it is past its own swap: one that holds
                    # no shear permuted its scale, and the rule stands
                    split = ch["_shear"].any(axis=(0, 2))
                    turn  = frames.joints[rows[m]] & ~(divides & split[above])
                if turn.any():
                    turn_children(m[turn])
                if not turn.all():
                    goal = snapshot @ np.linalg.inv(after[:, above])
                    put_back(m[~turn], goal[:, ~turn], inverse[:, ~turn])
                before[:, m] = after[:, m] = composed(m, inverse) @ after[:, above]

            now = t[level[t] == g]
            if len(now):
                held[:, now] = ch["_scale"][:, now]
                swap_channels(now)
                after[:, now] = P @ before[:, now]

    # a curve a solve rebuilt picked its euler branch frame by frame; one
    # that changed place and sign alone is the curve it was
    loose = np.array(sorted(solved), dtype=int)
    if len(loose):
        ch["_rotate"][:, loose] = _filtered(ch["_rotate"][:, loose], orders[loose])

    for channel in ("_scale", "_rotate", "_translate", "_shear"):
        frames.write(channel, rows, ch[channel])
    frames.write("_rotate_axis", targets, ch["_rotate_axis"][:, t])
    turned = np.union1d(t, np.array(sorted(oriented), dtype=int)).astype(int)
    frames.write("_joint_orient", rows[turned], ch["_joint_orient"][:, turned])
    if exact:
        for m in t.tolist():
            frames.nodes[rows[m]].rotate_order = int(orders[m])
    frames.finish()

    owner = frames.owner
    if getattr(owner, "_curves", None):
        # the curves follow where a channel changed place: a target's
        # scale, its rotate when the order followed, a child's translate,
        # each axis the one P Pi leaves it on, with its sign
        along = np.abs(Pi[:3, :3]).argmax(axis=0)
        signs = Pi[:3, :3][along, np.arange(3)]
        for m in t.tolist():
            node = frames.nodes[rows[m]]
            owner._sources_turned(node, "scale", swap, np.ones(3))
            if exact and m not in solved:
                owner._sources_turned(node, "rotate", gather, flips)
        for m in k.tolist():
            owner._sources_turned(frames.nodes[rows[m]], "translate", along, signs)


def _orient_rows(frames: _RigFrames, rows, into_rotate: bool) -> None:
    """set_joint_orient_to_rotate (``into_rotate``) or set_rotate_to_joint_orient
    on every joint row, every frame at once"""
    rows = np.array([r for r in rows if frames.nodes[r].node_type == "joint"], dtype=int)
    if not len(rows):
        return

    count = len(rows)
    ch    = frames.channels(rows)
    chain = (
        _euler_matrices(ch["_rotate_axis"], None)
        @ _euler_matrices(ch["_rotate"], frames.orders[rows])
        @ _euler_matrices(ch["_joint_orient"], None)
    )
    # through a quaternion, as TransformData.quaternion reads the chain
    Q     = matrix_to_quaternion(chain.reshape(-1, 4, 4))
    zeros = np.zeros_like(ch["_rotate"])

    if into_rotate:
        orders = frames.orders[rows]
        euler  = quaternion_to_euler(Q, np.tile(orders, frames.frames))
        rotate = _filtered(np.degrees(euler).reshape(-1, count, 3), orders)
        frames.write("_joint_orient", rows, zeros)
        frames.write("_rotate_axis",  rows, zeros)
        frames.write("_rotate",       rows, rotate)
    else:
        xyz    = np.zeros(count, dtype=int)
        euler  = quaternion_to_euler(Q, 0)
        orient = _filtered(np.degrees(euler).reshape(-1, count, 3), xyz)
        frames.write("_rotate",       rows, zeros)
        frames.write("_rotate_axis",  rows, zeros)
        frames.write("_joint_orient", rows, orient)

    frames.finish()


def _fold_orient_rows(frames: _RigFrames, rows) -> None:
    """a joint becoming another type: joint_orient folded into rotate on
    every frame that has one, every frame at once"""
    rows   = np.asarray(rows, dtype=int)
    orient = frames.read("_joint_orient", rows)
    folded = np.any(orient != 0.0, axis=-1)
    if not folded.any():
        return

    orders = frames.orders[rows]
    rotate = frames.read("_rotate", rows)
    RJ     = _euler_matrices(rotate, orders) @ _euler_matrices(orient, None)
    rotate = np.where(folded[..., None], _matrices_to_euler(RJ, orders), rotate)

    # only a curve with something folded into it was rebuilt
    hit            = folded.any(axis=0)
    rotate[:, hit] = _filtered(rotate[:, hit], orders[hit])

    frames.write("_rotate", rows, rotate)
    frames.write("_joint_orient", rows, np.zeros_like(orient))
    frames.finish()


def _solve_under(frames: _RigFrames, rows, worlds: np.ndarray, parent: int, gap: bool = False) -> tuple:
    """set_parent in world space, every frame at once: ``rows`` now hang under
    row ``parent`` (-1 for none), and the (scale, rotate, translate, shear)
    that keep their ``worlds`` (F, n, 4, 4) there are solved as world_matrix's
    setter solves them, and with ``gap`` the keep test's gap
    (:func:`_solve_local`). Nothing is written."""
    rows = np.asarray(rows, dtype=int)
    frames.set_parents(rows, parent)

    target = worlds
    if parent > -1:
        # a true inverse: a scaled parent's world is not orthogonal
        target = worlds @ np.linalg.inv(frames.world([parent]))

    channels = frames.channels(rows)
    return _solve_local(target, channels, frames.orders[rows], frames.inverse(rows), frames.joints[rows], gap)


def _to_the_world_in_turn(frames: _RigFrames, rows, parents: np.ndarray, worlds: np.ndarray) -> None:
    """set_parent(None) in world space on ``rows`` one at a time, as the
    single pose method does it, every frame at once: each row keeps the
    world it has when its turn comes, which the rows before it may have
    moved. ``parents`` is the parenting before the edit, ``worlds`` (F, n,
    4, 4) the rows' worlds then.

    A row's world at its turn is its chain up to w, the lowest ancestor
    solved before it, which is a root by then: the locals from the row up
    to c, w's child on the way, as they were (nothing between was solved
    yet), c's local under w's new scale (c may compensate it), and w's new
    local. Without such an ancestor it is the world it had. So nothing is
    climbed twice, however the selection runs: one walk down the rig finds
    every row's w, the solved ancestors on the way kept in the order they
    are solved, and the products of the locals as they were, from each row
    up to its c, come out of a union-find with path compression as the
    walk leaves each c. Then the rows are solved in turn, each over every
    frame at once.
    """
    rows  = [int(r) for r in rows]
    first = {}
    for turn, row in enumerate(rows):
        first.setdefault(row, turn)

    # the rig the rows hang in: their chains to the root, each walked once
    held = set()
    for row in first:
        node = row
        while node > -1 and node not in held:
            held.add(node)
            node = int(parents[node])
    below = {}
    for node in sorted(held):
        below.setdefault(int(parents[node]), []).append(node)

    # their locals as they are. A new parent scale changes only the IS a
    # compensated child divides by, so the factors around it are kept for
    # the children that need them once the walk below has named them
    order = sorted(held)
    place = {node: k for k, node in enumerate(order)}
    S, RO, R, JO, IS, T = _factors(frames.channels(order), frames.orders[order], frames.inverse(order))
    head  = S @ RO @ R @ JO
    local = head @ IS @ T
    del S, RO, R, JO, IS

    # every row's w and c, walking down: the solved ancestors on the way, in
    # the order they are solved, each one leaving out the ones above it that
    # are solved after it (a row below them meets it first). turns[:top] and
    # kept[:top] are that list; a node pushed on it is taken off as the walk
    # leaves the node
    anchor  = {}  # row -> (w, c)
    asked   = {}  # c -> the rows whose product up to c is wanted
    product = {}  # row -> the locals as they were from the row up to its c, c left out
    turns   = []
    kept    = []
    top     = 0
    depth   = {}
    path    = []
    link    = {}  # union-find: node -> the node its product runs up to
    reach   = {}  # node -> the product of locals from it up to link[node], that one left out

    stack   = [(root, None) for root in reversed(below.get(-1, []))]
    while stack:
        node, undo = stack.pop()
        if undo is not None:
            # the walk leaves the node: its children's chains now run up to
            # it, so every product wanted up to it is complete
            for child in below.get(node, []):
                link[child]  = node
                reach[child] = local[:, place[child]]
            for row in asked.get(node, []):
                if row != node:
                    _compress(link, reach, row)
                    product[row] = reach[row]
            path.pop()
            at, was, top = undo
            if was is not None:
                turns[at], kept[at] = was
            continue

        depth[node] = len(path)
        path.append(node)
        undo = (0, None, top)
        if node in first:
            turn = first[node]
            at   = bisect.bisect_left(turns, turn, 0, top)
            if at:
                w            = kept[at - 1]
                c            = path[depth[w] + 1]
                anchor[node] = (w, c)
                asked.setdefault(c, []).append(node)
            if at < len(turns):
                undo = (at, (turns[at], kept[at]), top)
                turns[at], kept[at] = turn, node
            else:
                undo = (at, None, top)
                turns.append(turn)
                kept.append(node)
            top = at + 1
        stack.append((node, undo))
        stack.extend((child, None) for child in reversed(below.get(node, [])))

    # the factors of each compensated child of a solved node, the full
    # arrays let go
    around = {
        c: (head[:, place[c]].copy(), T[:, place[c]].copy())
        for _, c in anchor.values()
        if frames.compensate[c]
    }
    del head, T

    # the rows in turn, each solved over every frame at once
    solved_local = {}
    solved_scale = {}
    for row in rows:
        if row in solved_local:
            # solved before: a root holding the local it was given
            world = solved_local[row]
        elif row in anchor:
            w, c = anchor[row]
            under = local[:, place[c]]
            if c in around:
                left, right = around[c]
                under = left @ _diagonal(1.0 / solved_scale[w]) @ right
            world = under if row == c else product[row] @ under
            world = world @ solved_local[w]
        else:
            world = worlds[:, first[row]]

        solved = _solve_under(frames, [row], world[:, None], -1)
        _write_solved(frames, [row], solved)

        # its local as a root: no IS, rotate_axis and joint_orient as they were
        scale             = _scale_shears(solved[0][:, 0], solved[3][:, 0])
        axis              = _euler_matrices(frames.read("_rotate_axis", [row]), None)[:, 0]
        rotate            = _euler_matrices(solved[1], frames.orders[[row]])[:, 0]
        orient            = _euler_matrices(frames.read("_joint_orient", [row]), None)[:, 0]
        solved_scale[row] = solved[0][:, 0]
        solved_local[row] = scale @ axis @ rotate @ orient @ _translation(solved[2][:, 0])


def _compress(link: dict, reach: dict, node) -> None:
    """the union-find step of :func:`_to_the_world_in_turn`: points ``node``
    and every node on its way at the top of its chain, the node no link
    leaves, each one's ``reach`` then the product of the locals from it up
    to there, that one left out. A later walk through any of them takes one
    step, so however many rows ask, each chain is walked once."""
    chain = []
    while link.get(node, node) != node:
        chain.append(node)
        node = link[node]
    for lower, upper in zip(reversed(chain[:-1]), reversed(chain[1:])):
        reach[lower] = reach[lower] @ reach[upper]
        link[lower]  = node


def _write_solved(frames: _RigFrames, rows, solved: tuple) -> None:
    for channel, values in zip(("_scale", "_rotate", "_translate", "_shear"), solved):
        frames.write(channel, rows, values)


def _filter_rotate(frames: _RigFrames, rows, before: np.ndarray) -> None:
    """puts the rotate curves of ``rows`` a solve rebuilt through euler_filter:
    those that differ from ``before`` (F, n, 3), the curves as they were, on
    some frame. A curve the solve kept on every frame keeps its keys"""
    rows    = np.asarray(rows, dtype=int)
    rotate  = frames.read("_rotate", rows)
    rebuilt = (rotate != before).any(axis=(0, 2))
    if rebuilt.any():
        rows = rows[rebuilt]
        frames.write("_rotate", rows, _filtered(rotate[:, rebuilt], frames.orders[rows]))


def _in_own_axes(axes: np.ndarray, *changes: np.ndarray, parts: bool = False) -> tuple:
    """for each of ``changes``, the largest entry of inv(axes) @ change, one
    per (..., 3, 3) pair: a change of a row's world 3x3 in the row's own
    axes, the factor it moves a point below the row by, per unit of the
    point's distance from it

    With ``parts`` the first change also gives the largest entry of its
    turn and of the rest, the skew and the symmetric part of that matrix,
    after the sizes: everything below the row takes the change on the right
    of its world, so the skew part turns it and the rest is what a euler
    split below can make more of (:func:`_split_gain`).

    0 where nothing changes; inf where ``axes`` has no inverse and something
    does. Worked entry by entry over the whole stack: a stack of 3x3
    inverses and products costs far more than the arithmetic in it.
    """
    (a, b, c), (d, e, f), (g, h, i) = [[axes[..., r, k] for k in range(3)] for r in range(3)]
    adjugate = (
        (e * i - f * h, c * h - b * i, b * f - c * e),
        (f * g - d * i, a * i - c * g, c * d - a * f),
        (d * h - e * g, b * g - a * h, a * e - b * d),
    )
    det = a * adjugate[0][0] + b * adjugate[1][0] + c * adjugate[2][0]

    def scaled(size, change):
        with np.errstate(divide="ignore", invalid="ignore"):
            size = size / np.abs(det)
        size = np.where(np.isfinite(size), size, np.inf)
        return np.where((change == 0.0).all(axis=(-2, -1)), 0.0, size)

    sizes, split = [], []
    for n, change in enumerate(changes):
        size    = np.zeros(det.shape)
        entries = [[None] * 3 for _ in range(3)]
        for r in range(3):
            for k in range(3):
                entry = adjugate[r][0] * change[..., 0, k] + adjugate[r][1] * change[..., 1, k]
                entry = entry + adjugate[r][2] * change[..., 2, k]
                size  = np.maximum(size, np.abs(entry))
                if parts and not n:
                    entries[r][k] = entry
        sizes.append(scaled(size, change))
        if parts and not n:
            turn = np.zeros(det.shape)
            rest = np.abs(entries[0][0])
            for r, k in ((0, 1), (0, 2), (1, 2)):
                turn = np.maximum(turn, 0.5 * np.abs(entries[r][k] - entries[k][r]))
                rest = np.maximum(rest, 0.5 * np.abs(entries[r][k] + entries[k][r]))
            rest  = np.maximum(rest, np.maximum(np.abs(entries[1][1]), np.abs(entries[2][2])))
            split = [scaled(turn, change), scaled(rest, change)]
    return tuple(sizes + split)


def _branches(parents, tops) -> tuple:
    """(inside, walk): which rows hang in the branches of ``tops``, those
    rows included, and every row in an order that puts parents first"""
    walk   = np.argsort(_chain_depths(parents), kind="stable").tolist()
    inside = np.zeros(len(parents), dtype=bool)

    inside[np.asarray(tops, dtype=int)] = True
    for row in walk:
        if not inside[row] and parents[row] > -1 and inside[parents[row]]:
            inside[row] = True
    return inside, walk


def _branch_worlds(frames: _RigFrames, rows, parents, worlds: np.ndarray, inside, walk) -> np.ndarray:
    """(F, m, 4, 4): the world of every row ``inside`` on each frame.
    ``rows`` and ``worlds`` are the picked rows and their worlds as they
    were, ``parents`` the parenting before the edit; the worlds of the rows
    between are put together from their locals, every row once"""
    known = {}
    for k, row in enumerate(np.asarray(rows, dtype=int).tolist()):
        if inside[row]:
            known.setdefault(row, worlds[:, k])
    order = [row for row in walk if inside[row] and row not in known]
    if order:
        local = _compose_local(frames.channels(order), frames.orders[order], frames.inverse(order))
        for m, row in enumerate(order):
            known[row] = local[:, m] @ known[int(parents[row])]
    return np.stack(list(known.values()), axis=1)


def _branch_bound(frames: _RigFrames, rows, parents, worlds: np.ndarray, inside, walk) -> np.ndarray:
    """(F, 1): an upper bound of what :func:`_weigh` gives on
    :func:`_branch_worlds`, from the translations and scales alone: a row
    that is not picked sits from its parent no farther than its translation
    times the stretch of its parent's world, and a world stretches no more
    than its parent's times the row's largest scale and 1 plus the length of
    its shear, divided by the parent's smallest one where the row compensates
    it; a rotation stretches nothing. Every row once, a few numbers a frame
    each"""
    rows  = np.asarray(rows, dtype=int)
    held  = inside[rows]
    known = set(rows[held].tolist())
    order = [row for row in walk if inside[row] and row not in known]
    norm  = {}  # row -> (F,) the stretch of its world
    reach = {}  # row -> (F,) how far it can sit from the picked row above it
    for k in np.flatnonzero(held).tolist():
        norm[int(rows[k])]  = np.sqrt((worlds[:, k, :3, :3] ** 2).sum(axis=(-2, -1)))
        reach[int(rows[k])] = np.zeros(worlds.shape[0])

    up      = np.array([int(parents[row]) for row in order], dtype=int)
    largest = np.abs(frames.read("_scale", order)).max(axis=-1)
    largest = largest * (1.0 + np.sqrt((frames.read("_shear", order) ** 2).sum(axis=-1)))
    length  = np.sqrt((frames.read("_translate", order) ** 2).sum(axis=-1))
    divide  = np.ones_like(largest)
    on      = np.asarray(frames.compensate[order], dtype=bool)
    if on.any():
        with np.errstate(divide="ignore"):
            divide[:, on] = 1.0 / np.abs(frames.read("_scale", up[on])).min(axis=-1)
    for m, row in enumerate(order):
        above      = int(up[m])
        reach[row] = reach[above] + length[:, m] * norm[above]
        norm[row]  = norm[above] * largest[:, m] * divide[:, m]

    places  = worlds[:, held, 3, :3]
    spread  = (places.max(axis=1) - places.min(axis=1)).max(axis=-1)
    far     = np.max(np.stack(list(reach.values()), axis=-1), axis=-1)
    stretch = np.max(np.stack(list(norm.values()), axis=-1), axis=-1)
    with np.errstate(invalid="ignore"):
        bound = np.maximum(spread + 2.0 * far, stretch)[:, None]
    return np.where(np.isfinite(bound), np.maximum(1.0, bound), np.inf)


def _weigh(worlds: np.ndarray) -> np.ndarray:
    """(F, 1): what a turn or a new scale above (F, m, 4, 4) worlds is
    weighed by, at least 1: how far apart they sit on the widest axis, as a
    point below moves by the change times its distance, or the largest
    stretch of their 3x3s (the Frobenius norm) where that is more, as the
    axes below turn by the change times their own scale"""
    places  = worlds[..., 3, :3]
    spread  = (places.max(axis=1) - places.min(axis=1)).max(axis=-1)
    stretch = np.sqrt((worlds[..., :3, :3] ** 2).sum(axis=(-2, -1))).max(axis=1)
    weight  = np.maximum(spread, stretch)[:, None]
    return np.where(np.isfinite(weight), np.maximum(1.0, weight), np.inf)


def _carried(frames: _RigFrames, rows, parents, moved, resized, gains=None) -> bool:
    """whether a picked row hangs below a ``moved`` row, or below a
    ``resized`` one through a compensated child of it, far enough for its
    answer to differ: each row's answer is its parent's, or the link to its
    parent, worked out once a row however many rows climb through it

    ``moved`` and ``resized`` are each row's (F, n) weighed change, a turn
    or a new scale. ``gains``, when given, is ((turn, rest), (on_turn,
    on_rest), floor, (by_turn, by_rest)), each (F, n): ``moved`` split into
    its turn and the rest, a new scale being all rest, what each picked row
    makes of a unit of each (:func:`_cascades`), and of its split's
    round-off, and how far its first pass split turns its world per unit of
    each short of a step, past the turn passing as it is; each is taken at
    its largest over the frames. What reaches a row is the largest change
    above it, of each kind, and a picked row counts once the change passes
    1e-11 alone, once its turn and its rest times their gains add up past
    that, or, where its floor passes it, once any change reaches it at all.
    A picked row on the way down passes on, as a turn, how far its split
    turns its world by what reaches it: one at a time every row below it is
    solved from a world turned by that much. A change that can carry the
    row across a step counts the row itself.
    """
    moved   = moved.max(axis=0).tolist()
    resized = resized.max(axis=0).tolist()
    if not (max(moved) > 0.0 or max(resized) > 0.0):
        return False
    turn = rest = on_turn = on_rest = floor = by_turn = by_rest = [0.0] * len(moved)
    if gains is not None:
        (turn, rest), (on_turn, on_rest), floor, (by_turn, by_rest) = gains
        turn, rest = turn.max(axis=0).tolist(), rest.max(axis=0).tolist()
        on_turn, on_rest = on_turn.max(axis=0).tolist(), on_rest.max(axis=0).tolist()
        by_turn, by_rest = by_turn.max(axis=0).tolist(), by_rest.max(axis=0).tolist()
        floor = floor.max(axis=0).tolist()

    def through(k, turned, other):
        # how far picked row k's split turns its world as a turn and a rest
        # reach it, past the turn itself
        return (turned * by_turn[k] if turned > 0.0 else 0.0) + (other * by_rest[k] if other > 0.0 else 0.0)

    at    = {int(r): k for k, r in enumerate(rows)}
    below = {}
    for row in rows.tolist():
        path, node = [], int(row)
        while node not in below:
            above = int(parents[node])
            if above < 0 or len(path) > len(parents):
                below[node] = (0.0, 0.0, 0.0)
                break
            path.append(node)
            node = above

        reach = below[node]
        for child in reversed(path):
            k = at.get(int(parents[child]))
            if k is not None:
                grown = resized[k] if frames.compensate[child] else 0.0
                reach = (
                    max(reach[0], moved[k], grown),
                    max(reach[1], turn[k], through(k, reach[1], reach[2])),
                    max(reach[2], rest[k], grown),
                )
            below[child] = reach

        k = at[int(row)]
        whole, turned, other = below[int(row)]
        gained = (turned * on_turn[k] if turned > 0.0 else 0.0) + (other * on_rest[k] if other > 0.0 else 0.0)
        if whole > 1e-11 or gained > 1e-11 or (whole > 0.0 and floor[k] > 1e-11):
            return True
    return False


def _split_input(target: np.ndarray, channels: dict, orders, inverse: np.ndarray) -> np.ndarray:
    """(F, n, 3, 3): the rotations :func:`_solve_local` hands matrix_to_euler
    to reach ``target`` (F, n, 4, 4), step for step to round-off: JO * IS
    stripped from the right, split as the setter splits, rotate_axis taken
    out"""
    RO = _euler_matrices(channels["_rotate_axis"], None)
    JO = _euler_matrices(channels["_joint_orient"], None)
    B  = target @ _diagonal(inverse) @ np.swapaxes(JO, -1, -2)
    _, rotation, _ = _scales_shears_and_rotations(
        B[..., :3, :3],
        lambda: (RO @ _euler_matrices(channels["_rotate"], orders))[..., :3, :3],
        channels["_shear"],
    )
    return np.swapaxes(RO[..., :3, :3], -1, -2) @ rotation


def _split_gain(matrices: np.ndarray, orders) -> tuple:
    """(g, snap), each (F, n): how far matrix_to_euler can move the rotation
    it reads off each of ``matrices`` (F, n, 3, 3) in ``orders``

    The split normalizes each row and reads each angle off two entries with
    atan2, which moves it by a change in them over their length. A turn of
    a rotation moves the result by the turn alone; any other change by up
    to ``g`` times itself, round-off included, 1 over the shortest row times
    the shortest such pair: on a rotation near gimbal, the cosine of the
    middle angle. Where the split snaps (that cosine at most float32's eps)
    it reads the first angle off another pair and loses nothing; a matrix
    within 1e-9 of the snap can land on either side of it, about the snap
    apart, so ``snap`` is 1e-9 over its distance from there
    (:func:`_gain`).
    """
    from cgmath.transforms._numba._euler import MAYA_EA

    eps     = float(np.finfo(np.float32).eps)
    lengths = np.sqrt((matrices ** 2).sum(axis=-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        N = matrices / lengths[..., None]

    i, j, k = MAYA_EA[np.asarray(orders, dtype=int)].T
    column = np.arange(len(i))

    def pair(a, b, c, d):
        return np.hypot(N[:, column, a, b], N[:, column, c, d])

    # the first and last angles' pairs, the first's another once the split
    # snaps; the middle one is read off a whole row, which is never short
    yy    = pair(i, i, i, j)
    least = np.where(yy > eps, np.minimum(pair(j, k, k, k), yy), pair(k, j, j, j))
    with np.errstate(divide="ignore", invalid="ignore"):
        g    = np.maximum(1.0, 1.0 / (lengths.min(axis=-1) * least))
        snap = 1e-9 / np.abs(yy - eps)
    return np.where(np.isnan(g), np.inf, g), snap


def _off_square(matrices: np.ndarray) -> np.ndarray:
    """(F, n): how far each of ``matrices`` (F, n, 3, 3), a euler split's
    input (:func:`_split_input`), is from square, at most 1: the largest
    entry of M @ M.T less the identity. A turn of a square input turns what
    the split reads off it by as much; one that is not square takes what
    is not square along, so up to this much of the turn reaches the split
    as a change that is not one (:func:`_gain`). The split squares what it
    hands on, joints included, so a finite input reads round-off here"""
    with np.errstate(invalid="ignore"):
        off = np.abs(matrices @ np.swapaxes(matrices, -1, -2) - np.eye(3)).max(axis=(-2, -1))
    return np.where(np.isnan(off), 1.0, np.minimum(off, 1.0))


def _gain(g: np.ndarray, snap: np.ndarray, turn, other) -> np.ndarray:
    """how far a split of gain ``g`` and ``snap`` (:func:`_split_gain`) can
    move a row per unit of a change made of up to ``turn`` times as much of
    a turn and ``other`` times as much of a change that is not one"""
    with np.errstate(invalid="ignore", over="ignore"):
        gain = np.maximum(turn + other * g, (turn + other) * snap)
    return np.where(np.isnan(gain), np.inf, gain)


def _keep_gain(gap: np.ndarray) -> np.ndarray:
    """how far the matrix setter's keep test can move a row per unit of a
    change in what it compares: ``gap``, the largest entry between the
    row's channels' matrix and the one it is solved to

    The setter keeps the channels while every entry of the two is within
    1e-8 (:func:`_same_transforms`), a step about 1e-8 tall. A row whose
    gap m sits within a change of 1e-8 can land either side of it, so it
    weighs as 1e-8 over |m - 1e-8|, much as the split's snap does
    (:func:`_split_gain`); a row far from the step weighs nothing.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = 1e-8 / np.abs(gap - 1e-8)
    return np.where(np.isnan(gain), np.inf, gain)


def _under_gain(frames: _RigFrames, rows, local: np.ndarray, solved: tuple, kept: dict, above: int, reached) -> tuple:
    """(gain, g, moved), how far the second pass of set_parent can move the
    rows put under row ``above``: ``gain`` (F, n), 1 but for the
    ``reached`` ones of ``rows``, per unit of a change in the world the
    first pass gave a row, and ``g`` (F, n), 0 but for them, per unit of
    the round-off of its split (:func:`_split_gain`); ``moved``, when the
    first pass moves the parent itself, the two per unit of the change in
    its world, (F,) each, the most any row put under it makes of that, else
    None

    The first pass leaves every row a root, ``local`` (F, n, 4, 4) its world
    and ``solved`` its channels, ``kept`` its rotate_axis and joint_orient.
    The new local is that world times the inverse of the parent's, so a
    change of the world reaches it conjugated by the parent's: up to the
    parent's condition number times as large, all but a turn's worth of it
    no turn at all. A change of the scale alone the split takes out whole.
    A parent the first pass moves reaches every row put under it, by the
    change in its world times its condition number, none of which need be
    a turn. The keep test weighs in too (:func:`_keep_gain`): a change of
    a row's world moves what it compares by up to three times the change
    times 1 or the largest entry of the row's IS, whichever is more, plus
    the largest entry of the parent's inverse; a change of the parent's
    world, by up to three times the change times the parent's condition
    number and the largest entry of the row's new local, or 1.
    """
    rows  = np.asarray(rows, dtype=int)
    count = frames.frames, len(rows)
    gain  = np.ones(count)
    g     = np.zeros(count)
    at    = np.flatnonzero(rows == above)
    moved = False
    if len(at):
        parent, scale = local[:, at[0]], solved[0][:, at[0]]
        moved = bool(np.isin(at[0], reached))
    else:
        parent, scale = frames.world([above])[:, 0], frames.read("_scale", [above])[:, 0]
    under = np.arange(len(rows)) if moved else np.asarray(reached, dtype=int)
    under = under[rows[under] != above]
    if not len(under):
        return gain, g, None

    sizes = np.linalg.svd(parent[:, :3, :3], compute_uv=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        uneven = sizes[:, 0] / sizes[:, -1] - 1.0
    usable   = np.isfinite(uneven)[:, None]
    parent   = np.where(usable[:, :, None], parent, np.eye(4))
    turn     = 1.0 + uneven[:, None]

    flip     = np.linalg.inv(parent)
    target   = local[:, under] @ flip[:, None]
    channels = {name: values[:, under] for name, values in kept.items()}
    channels.update(
        _scale=solved[0][:, under], _rotate=solved[1][:, under],
        _translate=solved[2][:, under], _shear=solved[3][:, under],
    )
    on             = np.asarray(frames.compensate[rows[under]], dtype=bool)
    inverse        = np.ones(target.shape[:2] + (3,))
    inverse[:, on] = scale[:, None]
    orders         = frames.orders[rows[under]]
    split, snap = _split_gain(_split_input(target, channels, orders, inverse), orders)

    # the keep test: the channels the first pass solved, with IS, make that
    # pass's world with its columns over the parent's scale, which moves
    # with the row's world through the parent's inverse and the row's IS,
    # and with the parent's world through the row's new local
    composed = local[:, under].copy()
    composed[..., :3, :3] /= inverse[..., None, :]
    keep = _keep_gain(np.abs(composed - target).max(axis=(-2, -1)))
    with np.errstate(divide="ignore", over="ignore"):
        through = np.maximum(1.0, (1.0 / np.abs(inverse)).max(axis=-1))
        keeps   = 3.0 * keep * (through + np.abs(flip[:, None, :3, :3]).max(axis=(-2, -1)))

    own = np.isin(under, reached)
    gain[:, under] = np.where(
        own, np.where(usable, np.maximum(_gain(split, snap, turn, turn - 1.0), keeps), np.inf), 1.0
    )
    g[:, under] = np.where(own, np.where(usable, split, np.inf), 0.0)
    if not moved:
        return gain, g, None
    with np.errstate(invalid="ignore", over="ignore"):
        carry = keep * 3.0 * turn * np.maximum(1.0, np.abs(target).max(axis=(-2, -1)))
    whole = np.where(usable, np.maximum(_gain(split, snap, turn, turn), carry), np.inf).max(axis=1)
    return gain, g, (whole, np.where(usable[:, 0], split.max(axis=1), np.inf))


def _cascades(
    frames: _RigFrames,
    rows,
    parents,
    worlds: np.ndarray,
    solved: tuple,
    above:  int                  = -1,
    gap:    Optional[np.ndarray] = None,
) -> bool:
    """whether solving ``rows`` to the world one at a time could move a row
    below one of them before its turn, so a batch would not give the same
    answer

    A row solved to the world keeps its world matrix unless that matrix
    holds a shear a joint's channels can not, or the solve keeps the
    channels the row has (within 1e-8 of its world, the matrix setter's keep
    test), and then everything below it moves. A row whose scale changes
    resizes a segment scale compensated child, and everything below that.
    ``parents`` is the parenting before the edit; a row below such a row
    counts whatever the order, so this errs towards one at a time.

    Only a row a later picked row carries comes out otherwise in a batch:
    one in the branch of a picked row that another picked row hangs below. A
    turn the channels leave out moves it by that turn, taken in the moving
    row's own axes, times its distance from that row; a new scale over a
    compensated child by the change in the same axes times its distance from
    the child. Its axes turn by the same change times their own world scale.
    Each is weighed by the spread of every row in the moving rows' branches,
    or by the largest stretch of their worlds where that is more, and by the
    gains below, and held to 1e-11, so the batch stays within 1e-9 of the
    largest entry of any world of one at a time on a rig whose worst world
    has a condition number up to 1e8 and whose new parent is not in the
    selection (at most 1.28e-10, 0 past 1e-9, on 233927 frames, near gimbal
    lock and compensated nodes included). A selection holding its own new
    parent can miss that, and no number is promised for it: the worst
    measured are 7.78e-7 near gimbal lock and, on a rare rig, 3.51e-7
    elsewhere. Past condition 1e8 no number is promised, only finite worlds
    and no scale exactly 0: a round-off change of a world reaches the split
    as the condition number times eps, and the split reads a world's shear,
    so that much round-off is one. No absolute number is promised either:
    it follows the size of the worlds. A translation the solve leaves out
    moves everything below by as much, and any counts: a solve that does
    not keep copies the world's translation to the bit.

    A picked row so reached is solved from a world the change has moved. The
    change is a turn, its skew part in the moving row's own axes, and the
    rest. The row's euler split passes the turn as it is, its world turning
    by that alone (near gimbal its first and last angles can trade by the
    turn over the middle angle's cosine), and can make far more of the rest,
    near gimbal (:func:`_split_gain`); either can carry the row across the
    matrix setter's keep test, which then keeps its channels one way and
    solves them the other (:func:`_keep_gain`). When the rows then go under
    row ``above`` (-1 for none), what the first pass left them reaches their
    new locals through the parent's world, and that pass's split and keep
    test gain on it too (:func:`_under_gain`). Each picked row's gains over
    both passes, at their largest over the frames, weigh the largest turn
    and the largest rest that reach it from above; up to 10 of a gain spends
    a tenth of the factor of 100 between 1e-11 and 1e-9, so the weight grows
    with a tenth of the gain past that. A split that gains that much gains
    on round-off as well, so two solves of a world a bit apart part by up to
    the gain times eps whatever the change: any change counts once a tenth
    of that does. What the row's first pass split makes of the rest, and of
    what the turn takes along, short of the snap and the keep test's step,
    turns its world one at a time, and so reaches the rows below it as a
    turn. The gains are only worked out when the change alone does not
    settle the call. ``gap`` is each row's keep test gap in the first pass's
    solve (:func:`_solve_local`), (F, n), worked out again when not given.
    """
    rows         = np.asarray(rows, dtype=int)
    count        = len(parents)
    picked       = np.zeros(count, dtype=bool)
    picked[rows] = True

    # the picked rows some other picked row hangs below, each chain climbed
    # once: whatever is above a row met before is marked already
    lower = np.zeros(count, dtype=bool)
    met   = np.zeros(count, dtype=bool)
    for row in rows.tolist():
        if met[row]:
            continue
        met[row] = True
        node     = int(parents[row])
        steps    = 0
        while node > -1 and steps <= count:
            lower[node] |= picked[node]
            if met[node]:
                break
            met[node] = True
            node      = int(parents[node])
            steps += 1
    if not lower[rows].any():
        return False

    before = frames.channels(rows)
    after  = dict(before, _scale=solved[0], _rotate=solved[1], _translate=solved[2], _shear=solved[3])
    local  = _compose_local(after, frames.orders[rows], np.ones_like(solved[0]))
    axes   = worlds[..., :3, :3]
    scale  = before["_scale"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(solved[0] == scale, 0.0, scale / solved[0] - 1.0)

    turned, grown, skew, rest = _in_own_axes(axes, local[..., :3, :3] - axes, ratio[..., None] * axes, parts=True)
    shifted = (local[..., 3, :3] != worlds[..., 3, :3]).any(axis=-1)
    tops    = lower[rows] & ((turned > 0.0) | (grown > 0.0) | shifted).any(axis=0)
    if not tops.any():
        return False

    def carried(weight, gains=None):
        with np.errstate(invalid="ignore", over="ignore"):
            moved   = np.where(shifted, np.inf, turned * weight)
            resized = grown * weight
            if gains is None:
                return _carried(frames, rows, parents, moved, resized)
            parts = np.where(shifted, np.inf, skew * weight), np.where(shifted, np.inf, rest * weight)
            gain, floor, by = gains
            return _carried(frames, rows, parents, moved, resized, (parts, gain, floor * weight, by))

    def gains():
        # each picked row the change can reach, below a moving row: solved
        # from a world the change shears, then put under ``above``. A turn
        # passes the split as it is and the rest by its gain; either can
        # carry a row across the snap or the keep test
        up      = np.asarray(parents[rows])
        reached = np.flatnonzero((up > -1) & inside[np.maximum(up, 0)])
        turn    = np.ones(turned.shape)
        other   = np.ones(turned.shape)
        g       = np.ones(turned.shape)
        by_turn = np.zeros(turned.shape)
        by_rest = np.zeros(turned.shape)
        first   = {name: values[:, reached] for name, values in before.items()}
        orders  = frames.orders[rows[reached]]
        ones    = np.ones_like(first["_scale"])
        split   = _split_input(worlds[:, reached], first, orders, ones)
        g1, snap = _split_gain(split, orders)
        gaps = gap
        if gaps is None:
            gaps = np.abs(_compose_local(first, orders, ones) - worlds[:, reached]).max(axis=(-2, -1))
        else:
            gaps = gaps[:, reached]
        keep              = _keep_gain(gaps)
        off               = _off_square(split)
        turn[:, reached]  = np.maximum(_gain(g1, snap, 1.0, off), keep)
        other[:, reached] = np.maximum(_gain(g1, snap, 0.0, 1.0), keep)
        g[:, reached]     = g1

        # short of the snap and the keep test's step, either of which counts
        # the row itself before a change can carry it across, the first pass
        # split turns the row's world by the turn that reaches it, which
        # reaches the rows below anyway, and by what it makes of the rest
        # and of what the turn takes along: one at a time the rows below it
        # are solved from worlds turned so
        none                = np.zeros_like(snap)
        by_turn[:, reached] = _gain(g1, none, 0.0, off)
        by_rest[:, reached] = _gain(g1, none, 0.0, 1.0)
        if above > -1:
            kept = {name: before[name] for name in ("_rotate_axis", "_joint_orient")}
            gain2, g2, moved = _under_gain(frames, rows, local, solved, kept, above, reached)
            g     = g * gain2 + g2
            turn  = turn * gain2
            other = other * gain2
            if moved is not None:
                # the parent's own change reaches every row put under it
                k           = int(np.flatnonzero(rows == above)[0])
                g[:, k]     = g[:, k] * moved[0] + moved[1]
                turn[:, k]  = turn[:, k] * moved[0]
                other[:, k] = other[:, k] * moved[0]
        # 1e-11 is a hundredth of the 1e-9 of the largest world entry the
        # batch is held to: a gain of up to 10 spends a tenth of that room,
        # past it the weight grows with the gain, round-off's included
        return (turn / 10.0, other / 10.0), np.finfo(float).eps * g / 10.0, (by_turn, by_rest)

    # weighed first by the picked rows in those branches, whose worlds are
    # known: they sit no farther apart and stretch no more than the whole
    # branches, so a row carried then is carried anyway, and most calls are
    # settled, the change alone first
    inside, walk = _branches(parents, rows[tops])
    held   = inside[rows]
    weight = _weigh(worlds[:, held])
    if carried(weight):
        return True
    gained = gains()
    if carried(weight, gained):
        return True
    if inside.sum() == len(set(rows[held].tolist())):
        return False
    # then by a bound of the whole branches, which settles the rest but for
    # a turn or a new scale near the limit; the branches' worlds last
    if not carried(_branch_bound(frames, rows, parents, worlds, inside, walk), gained):
        return False
    return carried(_weigh(_branch_worlds(frames, rows, parents, worlds, inside, walk)), gained)


def _reorder_rows(frames: _RigFrames, rows, orders) -> None:
    """set_rotate_order on every row, every frame at once: rotate is
    re-expressed in the new order, so no world matrix moves"""
    rows   = np.asarray(rows, dtype=int)
    orders = np.asarray(orders, dtype=int)
    change = orders != frames.orders[rows]
    rows, orders = rows[change], orders[change]
    if not len(rows):
        return

    # frame 0 the way Maya's xform -preserve picks it, then the filter
    rotate = _reorder_like_maya(frames.read("_rotate", rows), frames.orders[rows], orders)
    frames.write("_rotate", rows, _filtered(rotate, orders))

    for i, order in zip(rows, orders):
        frames.nodes[i]._rotate_order = int(order)
    frames.orders[rows] = orders
    frames._touched.update(rows.tolist())
    frames.finish()


def _frame_property(channel: str) -> property:
    """builds the read/write accessor for one framed channel

    On the axis of one node, ``clip.frames["name"]``, a read gives the rows
    the channel holds, (1, 3) constant or (F, 3) animated, and a write of one
    row makes it constant, of F rows animated. On the whole clip, or a
    selection, a read gives every frame, (F, n, 3), constant channels
    repeated; a write of one row, a value with no frame axis, makes the
    channels constant, and one of F rows writes every frame, a constant
    channel it leaves unequal animated.
    """

    def getter(self) -> np.ndarray:
        # read only: an in place edit would land in the block without
        # rebinding the nodes, so half the write would be visible
        columns = self._columns
        clip    = self._clip
        block   = clip._blocks[channel]
        if self._single:
            view = block[:, int(columns[0])]
        else:
            view = block.view() if columns is None else block[:, columns]
        view.setflags(write=False)
        return view

    def setter(self, value: np.ndarray) -> None:
        clip    = self._clip
        columns = self._columns
        value   = np.asarray(value, dtype=float)
        block   = clip._blocks[channel]
        frames  = len(block)
        if self._single:
            column = int(columns[0])
            if value.size == 1:
                value = np.full((1, 3), float(value.reshape(())))
            if value.ndim == 0 or value.shape[-1] != 3 or value.size not in (3, 3 * frames):
                raise ValueError(
                    f"clip[name].{clip._channel_name(channel)} takes one row, (3,) or (1, 3), or one "
                    f"a frame, ({frames}, 3); got {value.shape}"
                )
            rows             = value.reshape(-1, 3)
            block[:, column] = rows
            # one row makes the channel constant. A row a frame that differ
            # animate it; all equal, they leave it as it was, so a channel
            # read and written back is the channel it was
            if len(rows) != frames or frames < 2:
                clip._keyed(channel)[column] = False
            elif np.any(rows != rows[:1]):
                clip._keyed(channel)[column] = True
        else:
            framed = value.ndim == 3 and value.shape[0] == frames and frames > 1
            if columns is None:
                block[...] = value
            else:
                block[:, columns] = value
            if not framed:
                keyed = clip._keyed(channel)
                if columns is None:
                    keyed[:] = False
                else:
                    keyed[columns] = False
        clip._bind(clip._frame)

    return property(getter, setter)


def _frame_component(channel: str, axis: int) -> property:
    """builds the component accessor for one framed channel

    A read is a copy, a new array every time, so ``+=`` works on it and a
    write to it changes nothing until it is assigned back. On a selection of
    one node it reads back as (F, 1), and a flat list of F values writes it
    the same way; on the axis of one node, ``clip.frames["name"]``, as the
    rows it holds, (1,) or (F,): a value written to a constant channel's
    component keeps it constant, F values animate it.
    """

    def getter(self) -> np.ndarray:
        # always a copy: the channel read is read only (on the whole axis a
        # view of the clip, on a scoped axis a copy), and its slice is
        # contiguous already for one frame of one node or for no node, and
        # can be on a block not in C order (one node over every frame of a
        # Fortran-ordered block, say), so a copy made only when the slice is
        # not would hand it back read only
        return getattr(self, channel)[..., axis].copy()

    def setter(self, value) -> None:
        current = np.array(getattr(self, channel))
        value   = np.asarray(value, dtype=float)

        if self._single:
            frames = self._clip.frame_count
            if value.size == 1:
                current[:, axis] = float(value.reshape(()))
            elif value.size == frames:
                if len(current) == 1:
                    current = np.repeat(current, frames, axis=0)
                current[:, axis] = value.reshape(frames)
            else:
                raise ValueError(f"a component takes one value or {frames}, got {value.shape}")
            setattr(self, channel, current)
            return

        frames, count = current.shape[:2]
        if count == 1 and value.shape == (frames,):
            value = value[:, None]

        current[..., axis] = value
        # every frame written: a constant channel stays constant where the
        # value is one on every frame
        setattr(self, channel, current)

    return property(getter, setter)


class _FrameAxis:
    """the frame addressed face of a ClipData

    An integer scrubs the clip and hands it back, so ``clip.frames[12]`` and
    ``clip.frame = 12`` are the same operation and the nodes stay a single
    set. Holding two frames at once therefore is not possible; take a
    ``copy()`` for that.

    Everything else narrows instead of scrubbing. A name, a list of names or
    indices, or :meth:`match` gives back an axis scoped to those columns, and
    a channel read or write on it covers every frame. A slice cuts a new
    clip out of the frame range.

    The two do not combine: a scoped axis addresses channels, so slicing one
    or writing a pose into one raises rather than quietly widening back to
    the whole clip.

    A scoped axis narrows among its own nodes: on ``clip.frames[["a", "b"]]``
    the place 0 is ``a``, and a name it does not cover raises ValueError.

    Only what the axis defines can be written. Each ``clip.frames`` is a new
    axis, so a write to anything else, ``clip.frames.rotate_order = 0`` say,
    would land on a throwaway object and change nothing; it raises instead.

    A channel read, ``rotate`` say, is read only: on the whole axis it is a
    view of the clip, which an edit in place would change without rebinding
    the nodes, and on a scoped axis a copy, which would lose the edit. A
    component read, ``rotate_y``, is a copy of its own, so ``+=`` works on a
    component on any clip and any scope and writes back through it.

    The axis of one node, ``clip.frames["name"]``, has no node axis: a
    channel reads as the rows it holds, (1, 3) or (F, 3), and the evaluated
    values as one a frame, ``world_matrix``, ``matrix`` and
    ``parent_matrix`` (F, 4, 4), ``quaternion`` (F, 4), ``visibility``
    (F,); a write takes one value, one a frame, or one a frame with a node
    axis of one. A selection, ``clip.frames[["a", "b"]]``, keeps the node
    axis: (F, n, 4, 4) and so on.

    An axis can be held across an edit that reorders the clip's nodes: it
    keeps its nodes' uuids, not their positions, and lines the clip up with
    them on every read and write.
    """

    __slots__ = ("_clip", "_uuids", "_single")

    def __init__(self, clip: "ClipData", columns=None, single: bool = False):
        # ``columns`` are positions in the clip's node list as it is now;
        # ``single``, the axis of one node by its name, reads the rows a
        # channel holds rather than every frame
        self._clip   = clip
        self._uuids  = None
        self._single = bool(single)
        if columns is not None:
            nodes       = clip.list
            positions   = np.asarray(columns, dtype=int).reshape(-1)
            self._uuids = [nodes[i].uuid for i in positions]

    @property
    def _columns(self) -> Optional[np.ndarray]:
        """the positions in the clip of the nodes this axis covers, None for
        every node, worked out when asked

        The clip is realigned first, its block columns put back in the order
        of its nodes: an edit since the axis was taken -- set_parent moving a
        branch to the end of the list, a sort, a node added or taken out --
        would otherwise pair one node's columns with another's rotate order
        and parent. A scoped axis finds its nodes by uuid, and raises when the
        clip no longer holds one of them; a clip with no frames has nothing to
        read or write and raises too.
        """
        clip = self._clip
        clip._realign()
        if not clip._blocks:
            raise ValueError("the clip holds no frames")
        if self._uuids is None:
            return None

        place = {node.uuid: i for i, node in enumerate(clip.list)}
        for uuid in self._uuids:
            if uuid not in place:
                raise ValueError(f"the clip no longer holds the node {uuid!r} this axis covers")
        return np.array([place[uuid] for uuid in self._uuids], dtype=int)

    def __setattr__(self, name: str, value) -> None:
        if not hasattr(type(self), name):
            if not name.startswith("_") and self._user_scope(name) is not None:
                self._set_user(name, value)
                return
            raise AttributeError(
                f"clip.frames has no {name!r} to write; a value every frame "
                f"shares, such as rotate_order, is set on the clip itself"
            )
        object.__setattr__(self, name, value)

    # --- user channels: a numeric user defined attribute, keyable or not --- #
    def _scope_nodes(self) -> list:
        columns = self._columns
        nodes   = self._clip.list
        return list(nodes) if columns is None else [nodes[int(i)] for i in columns]

    def _user_scope(self, name: str) -> Optional[list]:
        """[(node, children)] of the axis's nodes for the user channel
        ``name``, None when no node has one of that name; ValueError naming
        the nodes that lack it when some do"""
        clip = self._clip
        if not clip._blocks:
            return None
        nodes = self._scope_nodes()
        found = [(node, _user_channels(node.user_defined_attributes)) for node in nodes]
        held  = [(node, channels[name]) for node, channels in found if name in channels]
        if not held:
            return None
        if len(held) != len(nodes):
            lacking = [node.name for node, channels in found if name not in channels]
            raise ValueError(f"clip.frames.{name}: the nodes {lacking} hold no animatable user attribute {name!r}")
        return held

    def _user_rows(self, node, name: str, children) -> np.ndarray:
        """(F, k) animated rows, or (1, k) constant ones"""
        rows = self._clip._user_keys.get(node.uuid, {}).get(name)
        if rows is not None:
            return rows
        return _user_row(node.user_defined_attributes, name, children)[None]

    def _get_user(self, name: str, held: list) -> np.ndarray:
        clip = self._clip
        if self._single:
            node, children = held[0]
            rows = self._user_rows(node, name, children)
            rows = np.array(np.broadcast_to(rows, (clip.frame_count, rows.shape[1])))
            rows.setflags(write=False)
            return rows
        frames = clip.frame_count
        out = np.stack(
            [np.broadcast_to(self._user_rows(node, name, children), (frames, 3 if children else 1)) for node, children in held],
            axis=1,
        )
        out.setflags(write=False)
        return out

    def _set_user(self, name: str, value) -> None:
        """one row makes a user channel constant, F rows animated; on a
        selection or the whole clip (F, n, k) or (1, n, k), or a value
        with no frame axis for every node"""
        clip   = self._clip
        held   = self._user_scope(name)
        frames = clip.frame_count
        width  = 3 if held[0][1] else 1
        value  = np.asarray(value, dtype=np.float64)
        if self._single:
            if width == 1 and value.ndim <= 1:
                value = value.reshape(-1, 1)
            if value.ndim == 0 or value.shape[-1] != width or value.size not in (width, width * frames):
                raise ValueError(
                    f"clip.frames[name].{name} takes one row, ({width},) or (1, {width}), or one a frame, "
                    f"({frames}, {width}); got {value.shape}"
                )
            blocks = [value.reshape(-1, width)]
        else:
            if value.ndim < 3:
                value = np.broadcast_to(value, (1, len(held), width))
            if value.ndim != 3 or value.shape[0] not in (1, frames):
                raise ValueError(f"clip.frames.{name} takes (F, n, {width}) or (1, n, {width}), got {value.shape}")
            value  = np.broadcast_to(value, (value.shape[0], len(held), width))
            blocks = [value[:, i] for i in range(len(held))]
        for (node, children), rows in zip(held, blocks):
            _user_rows_checked(node.user_defined_attributes, name, children, rows, f"{node.name}.{name}")
        for (node, children), rows in zip(held, blocks):
            keys = clip._user_keys.setdefault(node.uuid, {})
            # as a framed channel: a row a frame animates it when the rows
            # differ, and all equal leaves it as it was
            if len(rows) == frames and frames > 1 and (name in keys or np.any(rows != rows[:1])):
                keys[name] = np.array(rows, dtype=np.float64)
                _user_put(node.user_defined_attributes, name, children, rows[clip._frame])
            else:
                keys.pop(name, None)
                _user_put(node.user_defined_attributes, name, children, rows[0])
            if not keys:
                del clip._user_keys[node.uuid]

    # the rig edits change what every frame shares, so they belong to the
    # clip and cover every frame wherever they are called
    _RIG_EDITS = frozenset(
        (
            "swapaxes",
            "set_rotate_to_joint_orient",
            "set_joint_orient_to_rotate",
            "set_rotate_order",
            "set_parent",
            "set_node_type",
            "node_type",
        )
    )

    def __getattr__(self, name: str):
        if name in _FrameAxis._RIG_EDITS:
            raise AttributeError(
                f"clip.frames has no {name}: a rig edit changes what every frame "
                f"shares and covers every frame wherever it is called; use "
                f"clip.{name}, or clip['node'].{name} for one node"
            )
        if not name.startswith("_"):
            held = self._user_scope(name)
            if held is not None:
                return self._get_user(name, held)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __len__(self) -> int:
        return self._clip.frame_count

    def __iter__(self):
        for frame in range(len(self)):
            yield self[frame]

    def __getitem__(self, query):
        """str or sequence scopes to nodes, slice cuts frames, int scrubs"""
        clip = self._clip

        if isinstance(query, str):
            return _FrameAxis(clip, self._places([query]), single=True)

        if _is_sequence(query):
            return _FrameAxis(clip, self._places(query))

        if self._uuids is not None:
            raise TypeError("cut the frame range before scoping to nodes")

        if isinstance(query, slice):
            return clip._subclip(query)

        clip.frame = query
        return clip

    def match(self, *args, exclude: bool = False, exact: bool = True) -> "_FrameAxis":
        """the same name matching as TransformList, scoped over every frame"""
        clip  = self._clip
        among = clip if self._uuids is None else TransformList(self._scope_nodes())
        nodes = among.match(*args, exclude=exclude, exact=exact)
        return _FrameAxis(clip, [clip.index(node) for node in nodes])

    def _places(self, items) -> list:
        """the place in the clip of each node ``items`` name or count: among
        the clip's nodes, or the ones this axis is scoped to"""
        clip = self._clip
        if self._uuids is None:
            return [clip.index(item) if isinstance(item, str) else int(item) for item in items]

        columns = self._columns
        held    = TransformList(self._scope_nodes())
        found   = []
        for item in items:
            if isinstance(item, str):
                try:
                    at = held.index(item)
                except ValueError:
                    raise ValueError(f"{item!r} is no node this axis covers") from None
            else:
                at = int(item)
            found.append(int(columns[at]))
        return found

    def __setitem__(self, query, value) -> None:
        """int writes one pose, slice writes a run of them

        A run is written in one go. A clip's blocks are copied across whole,
        without scrubbing it, so its current frame stays where it was. A
        single pose is read once and repeated down the range. Either way the
        nodes pair by position, as they do for one pose.
        """
        clip = self._clip

        if self._uuids is not None:
            raise TypeError("a node scoped axis writes channels, not poses")

        # a pose given as an iterator of nodes is read once
        if isinstance(value, Iterable) and not isinstance(value, (DataList, _FrameAxis)):
            value = list(value)

        # this axis may have been taken before the nodes were reordered, and
        # pairing by position needs column i to be node i
        clip._realign()

        if isinstance(value, _View) and isinstance(value, _Clip):
            value = value.copy()  # a selection of a clip pastes its own frames
        paste = isinstance(query, slice) and isinstance(value, _Clip)
        if isinstance(query, slice):
            span     = query
            selected = len(range(*query.indices(clip.frame_count)))
        else:
            span     = clip._resolve_frame(query)
            selected = 1

        if paste and value.frame_count != selected:
            raise ValueError(f"{selected} frames selected, {value.frame_count} supplied")

        if selected and paste:
            rows = self._clip_rows(value)
        elif selected:
            rows = self._pose_rows(value, len(clip), clip._blocks)
        else:
            rows = {}

        # a slice takes a pose's (N, 3) rows down the whole range at once
        for channel, values in rows.items():
            clip._blocks[channel][span] = values

        clip._bind(clip._frame)

    def _clip_rows(self, source: "ClipData") -> dict:
        """every frame of ``source``, as ``(F, N, 3)`` blocks per channel

        ``source`` is realigned, so column ``i`` is its node ``i``. The
        blocks themselves are handed over: numpy copies a source that
        overlaps the rows it is written into, so a clip pasted into itself
        reads every frame before any is written over.
        """
        clip = self._clip
        source._realign()
        if len(source) != len(clip):
            raise ValueError(f"pose holds {len(source)} nodes, clip holds {len(clip)}")

        return {channel: source._blocks[channel] for channel in clip._blocks}

    @staticmethod
    def _pose_rows(pose, count: int, channels) -> dict:
        """one pose's ``channels`` as ``(count, 3)`` rows, each node read once

        A clip given as the pose gives the frame it is bound to.
        """
        nodes = pose.list if isinstance(pose, DataList) else list(pose)
        if len(nodes) != count:
            raise ValueError(f"pose holds {len(nodes)} nodes, clip holds {count}")

        return {
            channel: np.array(
                [getattr(node, channel) for node in nodes], dtype=float
            ).reshape(count, 3)
            for channel in channels
        }

    def __repr__(self) -> str:
        return f"<frames 0..{max(len(self) - 1, 0)} of {self._clip}>"

    @property
    def times(self) -> np.ndarray:
        """the time of each frame in seconds: its frame number over the rate"""
        clip = self._clip
        return clip._numbers() / clip.fps

    @property
    def visibility(self) -> np.ndarray:
        """every frame's visibility, (F, N) bool, a copy; (F,) on the axis of
        one node"""
        columns = self._columns
        return self._scoped(self._clip._shown(), columns)

    @visibility.setter
    def visibility(self, value) -> None:
        columns = self._columns
        clip    = self._clip
        shown   = clip._shown()
        value   = np.asarray(value, dtype=bool)
        if columns is None:
            shown[:] = np.broadcast_to(value, shown.shape)
        else:
            if self._single and value.ndim == 1:
                value = value[:, None]
            shown[:, columns] = np.broadcast_to(value, (len(shown), len(columns)))
        clip._show(shown)

    @property
    def matrix(self) -> np.ndarray:
        """every frame's local matrices, (F, N, 4, 4); (F, 4, 4) on the axis
        of one node"""
        columns = self._columns
        return self._scoped(_evaluate_local(self._clip), columns)

    def _scoped(self, values: np.ndarray, columns) -> np.ndarray:
        """``values`` over every node, (F, N, ...), cut to ``columns`` (None
        for all), the node axis dropped on the axis of one node"""
        if columns is None:
            return values
        return self._squeezed(values[:, columns])

    def _squeezed(self, values: np.ndarray) -> np.ndarray:
        """``values`` (F, n, ...) of this axis's nodes as read back: (F, ...)
        on the axis of one node"""
        return values[:, 0] if self._single else values

    def _widened(self, values: np.ndarray) -> np.ndarray:
        """the inverse of :meth:`_squeezed`: values read back, (F, ...) on the
        axis of one node, as (F, n, ...)"""
        return values[:, None] if self._single else values

    @property
    def world_matrix(self) -> np.ndarray:
        """every frame's world matrices, (F, N, 4, 4); (F, 4, 4) on the axis
        of one node"""
        columns = self._columns
        clip    = self._clip
        parents = clip._parent_indices(clip.list)
        world   = _evaluate_world(_evaluate_local(clip, parents), parents)
        return self._scoped(world, columns)

    # --- solved writes: every frame at once --- #
    @matrix.setter
    def matrix(self, value) -> None:
        """writes local matrices as TransformData.matrix does, every frame at
        once: (4, 4) for every node and frame, (n, 4, 4) per node, or
        (F, n, 4, 4) frame for frame; on the axis of one node (4, 4),
        (1, 4, 4) or (F, 4, 4)"""
        self._solve("local", self._values(value, (4, 4)))

    @world_matrix.setter
    def world_matrix(self, value) -> None:
        """writes world matrices as TransformData.world_matrix does, every
        frame at once: (4, 4), (n, 4, 4) or (F, n, 4, 4); on the axis of one
        node (4, 4), (1, 4, 4) or (F, 4, 4)"""
        self._solve("world", self._values(value, (4, 4)))

    @property
    def quaternion(self) -> np.ndarray:
        """every frame's orientation RO * R * JO as quaternions, (F, n, 4);
        (F, 4) on the axis of one node"""
        return self._squeezed(_span_quaternions(self._clip, self._positions(), slice(None)))

    @quaternion.setter
    def quaternion(self, value) -> None:
        """writes orientations as TransformData.quaternion does, every frame
        at once: (4,), (n, 4) or (F, n, 4); on the axis of one node (4,),
        (1, 4) or (F, 4)"""
        self._solve("quaternion", self._values(value, (4,)))

    def match_translate(self, other, x: bool = True, y: bool = True, z: bool = True) -> None:
        """matches world positions on every frame at once

        ``other`` is a clip or a frame axis, paired frame for frame; a node,
        a list of nodes or a pose, held on every frame; or positions: (3,),
        (n, 3) or (F, n, 3).
        """
        if _holds_nodes(other):
            target = self._worlds(other)[..., 3, :3]
        else:
            target = self._values(other, (3,))
        self._solve("translate", target, axes=np.array([x, y, z], dtype=bool))

    def match_rotate(self, other) -> None:
        """matches world orientations on every frame at once

        ``other`` is what :meth:`match_translate` takes, or rotations: eulers
        in degrees in each node's rotate order, (3,), (n, 3) or (F, n, 3), or
        quaternions, (4,), (n, 4) or (F, n, 4).
        """
        if _holds_nodes(other):
            target = _orientations(self._worlds(other))
        else:
            values = np.asarray(other, dtype=float)
            if values.ndim == 0 or values.shape[-1] not in (3, 4):
                raise ValueError(
                    "match_rotate expects a length-3 euler (degrees) or "
                    f"length-4 quaternion sequence, got shape {values.shape}"
                )
            values = self._values(values, values.shape[-1:])
            orders = np.array([node.rotate_order for node in self._nodes()], dtype=int)
            target = _rotation_targets(np.ascontiguousarray(values), orders)
        self._solve("rotate", target)

    def match_matrix(self, other) -> None:
        """matches world matrices on every frame at once

        ``other`` is a clip or a frame axis, paired frame for frame, or a
        node, a list of nodes or a pose, held on every frame.
        """
        if not _holds_nodes(other):
            raise TypeError(
                "match_matrix matches nodes, clips or frame axes; "
                "set world_matrix to write matrices"
            )
        self._solve("world", self._worlds(other))

    def aim_at(self, target, aim_axis=0, up_axis=1, up=(0.0, 1.0, 0.0)) -> None:
        """turns the nodes on every frame at once, as
        :meth:`TransformData.aim_at` turns one on one frame

        ``target`` is a node of the clip, its name or uuid, or a part of the
        clip, read frame by frame as it moves; a node of no clip, held on
        every frame; positions, (3,), (n, 3) or (F, n, 3); or a list, one of
        those a node. ``up`` likewise, its values world vectors, or None.

        A node waits on the nodes it covers whose turn moves it, its target
        or its up node; every frame of the nodes that wait on none turns at
        once, then those that waited on them. Each turn is a clip solve, as
        match_rotate's: a rotate curve it rebuilds goes through
        euler_filter, frame 0 kept. Raises ValueError when a target or up
        node is below the node that aims with it, and when the targets close
        a loop.
        """
        aim, side     = _aim_axes(aim_axis, up_axis)
        clip   = self._clip
        frames = clip.frame_count
        columns, keep = _last_of_each(self._positions())
        columns = [int(c) for c in columns]
        targets = [self._aim_operands(target, "target", False)[k] for k in keep]
        ups     = [self._aim_operands(up, "up", True)[k] for k in keep]
        nodes   = clip.list
        parents = clip._parent_indices(nodes)
        place   = {c: k for k, c in enumerate(columns)}

        def above(column) -> set:
            found, met = set(), set()
            parent = parents[column]
            while parent > -1 and parent not in met:
                met.add(parent)
                found.add(int(parent))
                parent = parents[parent]
            return found

        needs = []
        for column, aimed, lean in zip(columns, targets, ups):
            need = {place[c] for c in above(column) if c in place}
            for operand, what in ((aimed, "target"), (lean, "up")):
                if operand is None or operand[0] != "column":
                    continue
                if column in above(operand[1]):
                    raise ValueError(
                        f"{what} {nodes[operand[1]].name!r} is below {nodes[column].name!r} "
                        "and would move as it turns"
                    )
                need |= {place[c] for c in above(operand[1]) if c in place}
            needs.append(need)
        wave = _waves(needs, "the targets")

        def position(operand, world) -> np.ndarray:
            return world[:, operand[1], 3, :3] if operand[0] == "column" else operand[1]

        for w in range(max(wave, default=-1) + 1):
            members = [k for k in range(len(columns)) if wave[k] == w]
            cols    = [columns[k] for k in members]
            world   = _evaluate_world(_evaluate_local(clip, parents), parents)
            here    = world[:, cols, 3, :3]
            points  = np.stack([position(targets[k], world) for k in members], axis=1)
            starts = np.stack([
                _no_mirror(_unit_rows(world[:, parents[c], :3, :3])) if parents[c] > -1
                else np.broadcast_to(np.eye(3), (frames, 3, 3))
                for c in cols
            ], axis=1)
            nows = _no_mirror(_unit_rows(world[:, cols, :3, :3]))
            axes = nows.copy()

            free = [j for j, k in enumerate(members) if ups[k] is None]
            lean = [j for j, k in enumerate(members) if ups[k] is not None]
            if free:
                axes[:, free] = _aim_turns(
                    aim, side, points[:, free] - here[:, free], None, starts[:, free], nows[:, free]
                )[0]
            if lean:
                toward = np.stack([
                    position(ups[members[j]], world) - here[:, j] if ups[members[j]][0] == "column"
                    else ups[members[j]][1]
                    for j in lean
                ], axis=1)
                axes[:, lean] = _aim_turns(
                    aim, side, points[:, lean] - here[:, lean], toward, starts[:, lean], nows[:, lean]
                )[0]

            target4              = np.zeros(axes.shape[:2] + (4, 4))
            target4[..., :3, :3] = axes
            target4[..., 3, :3]  = here
            target4[..., 3, 3]   = 1.0
            _FrameAxis(clip, cols)._solve("rotate", target4)

    def _aim_operands(self, value, what: str, allow_none: bool) -> list:
        """``value`` as one operand a node this axis covers: ("column", c)
        for a node of the clip, read frame by frame; ("values", (F, 3)) for
        positions or vectors, a node of no clip held on every frame; None
        for no up"""
        clip   = self._clip
        frames = clip.frame_count
        count  = len(self._positions())
        place  = {id(node): i for i, node in enumerate(clip.list)}

        def one(item):
            item = _match_operand(item)
            if item is None:
                if allow_none:
                    return None
                raise ValueError(f"{what} is None")
            if isinstance(item, _FrameAxis):
                if item._clip is clip:
                    cols = item._positions()
                    if len(cols) != 1:
                        raise ValueError(f"{what} is {len(cols)} nodes of the clip, where one was given")
                    return "column", int(cols[0])
                return "values", self._worlds(item)[:, 0, 3, :3]
            if isinstance(item, TransformData):
                if id(item) in place:
                    return "column", place[id(item)]
                return "values", np.broadcast_to(item.world_matrix[3, :3], (frames, 3))
            if isinstance(item, str):
                return "column", place[id(_held_node(clip, item))]
            return "values", np.broadcast_to(_point3(item, what), (frames, 3))

        if value is None or isinstance(value, (TransformData, str, _Part, _Frames)):
            return [one(value)] * count
        if isinstance(value, _FrameAxis):
            if value._clip is clip:
                cols = value._positions()
                if len(cols) not in (1, count):
                    raise ValueError(f"expected 1 or {count} {what} nodes of the clip, got {len(cols)}")
                return [("column", int(c)) for c in np.broadcast_to(cols, (count,))]
            positions = self._worlds(value)[..., 3, :3]
            return [("values", positions[:, k]) for k in range(count)]
        if isinstance(value, (TransformList, list, tuple)) and any(
            item is None or isinstance(item, (TransformData, str, _Part, _Frames, _FrameAxis)) for item in value
        ):
            if len(value) != count:
                raise ValueError(f"expected one {what} for each of the {count} nodes, got {len(value)}")
            return [one(item) for item in value]

        values = self._values(value, (3,))
        if not np.isfinite(values).all():
            raise ValueError(f"{what} holds values that are not finite")
        return [("values", values[:, k]) for k in range(count)]

    def _positions(self) -> np.ndarray:
        """the positions in the clip of the nodes this axis covers, the clip
        lined up with its nodes first"""
        columns = self._columns
        if columns is None:
            return np.arange(len(self._clip))
        return columns

    def _values(self, value, shape: tuple) -> np.ndarray:
        """``value`` as (F, n) + ``shape``: one value for every node and frame,
        one per node held on every frame, or one per node and frame; on the
        axis of one node one value, one a frame, (F,) + ``shape``, or one a
        frame with a node axis of one"""
        frames, count = self._clip.frame_count, len(self._positions())
        value = np.asarray(value, dtype=float)
        given = value.shape
        lead  = value.ndim - len(shape)
        if self._single and lead == 1:
            value = value[:, None]
            lead  = 2
        one_node = (
            f"one node of a clip takes {tuple(shape)}, (1,) + {tuple(shape)} or (F,) + {tuple(shape)} values, "
            f"got shape {given}"
        )
        if not 0 <= lead <= 2 or value.shape[lead:] != tuple(shape):
            if self._single:
                raise ValueError(one_node)
            raise ValueError(
                f"expected {tuple(shape)}, (n,) + {tuple(shape)} or (F, n) + "
                f"{tuple(shape)} values, got shape {value.shape}"
            )
        value = value.reshape((1,) * (2 - lead) + value.shape)
        try:
            return np.broadcast_to(value, (frames, count) + tuple(shape))
        except ValueError:
            if self._single:
                raise ValueError(f"{one_node}, for {frames} frames") from None
            raise ValueError(
                f"values of shape {value.shape} do not fit {frames} frames "
                f"of {count} nodes"
            ) from None

    def _worlds(self, other) -> np.ndarray:
        """(F, n, 4, 4) world matrices to match: a clip or a frame axis pairs
        frame for frame, a node, a list of nodes or a pose holds on every
        frame, and so does a clip of one frame"""
        frames, count = self._clip.frame_count, len(self._positions())

        if isinstance(other, _FrameAxis) or (isinstance(other, _Clip) and other._blocks):
            source = other._clip if isinstance(other, _FrameAxis) else other
            if source.frame_count not in (frames, 1):
                raise ValueError(f"clips hold {frames} and {source.frame_count} frames")
            world = np.asarray(other._widened(other.world_matrix) if isinstance(other, _FrameAxis)
                               else other.frames.world_matrix)
        elif isinstance(other, TransformData):
            world = other.world_matrix[None, None]
        else:
            world = np.array([node.world_matrix for node in other]).reshape(1, -1, 4, 4)

        if world.shape[1] not in (1, count):
            raise ValueError(f"expected {count} nodes to match against, got {world.shape[1]}")
        return np.broadcast_to(world, (frames, count, 4, 4))

    # --- the pose algebra, every frame at once --- #
    # clip.frames stands for every frame where the clip itself stands for
    # the frame it is bound to: ``clip -= pose`` is that frame alone,
    # ``clip.frames -= pose`` every frame
    def _every(self, op: str) -> "ClipData":
        """the clip, for ``op`` over every frame of it"""
        if self._uuids is not None:
            raise TypeError(f"{op} covers every node of a clip: use clip.frames, not a scoped axis")
        if not self._clip._blocks:
            raise ValueError("the clip holds no frames")
        return self._clip

    def __isub__(self, other, by: str = "index", translate: bool = True):
        """``clip.frames -= other``: every frame becomes its delta against
        ``other``, all solved at once, in place, as :meth:`ClipData.get_delta`
        solves them; the clip stays on its frame. ``other`` is one pose, or a
        clip of the same length, or its frame axis, paired frame for frame."""
        clip = self._every("-=")
        other, _ = _framed_operand(other)
        if not isinstance(other, TransformList):
            return NotImplemented

        clip._subtract_all_frames(other, by=by, translate=translate)
        clip._bind(clip._frame)
        return self

    def __iadd__(self, other, by: str = "index", translate: bool = True):
        """``deltas.frames += other``: every frame's delta poses ``other``,
        all solved at once, in place, as :meth:`ClipData.add_delta` solves
        them; the clip stays on its frame. ``other`` is one pose, or a clip of
        the same length, or its frame axis, paired frame for frame."""
        clip = self._every("+=")
        other, _ = _framed_operand(other)
        if not isinstance(other, TransformList):
            return NotImplemented

        clip._add_all_frames(other, by=by, translate=translate)
        clip._bind(clip._frame)
        return self

    def __sub__(self, other):
        """``clip.frames - other``: :meth:`ClipData.get_delta`, every frame"""
        return self._every("-").get_delta(other)

    def __add__(self, other):
        """``deltas.frames + rig``: ``rig.add_delta(deltas.frames)``, every frame"""
        if not isinstance(other, TransformList):
            return NotImplemented
        return other.add_delta(self)

    def _solve(self, op: str, target: np.ndarray, axes=None) -> None:
        # a node listed twice takes its last value, as writing in turn would
        columns, keep = _last_of_each(self._positions())
        _solve_frames(self._clip, columns, slice(None), op, target[:, keep], axes=axes)

    scale          = _frame_property("_scale")
    rotate         = _frame_property("_rotate")
    translate      = _frame_property("_translate")
    rotate_axis    = _frame_property("_rotate_axis")
    joint_orient   = _frame_property("_joint_orient")
    shear          = _frame_property("_shear")

    shear_xy       = _frame_component("shear",        0)
    shear_xz       = _frame_component("shear",        1)
    shear_yz       = _frame_component("shear",        2)
    scale_x        = _frame_component("scale",        0)
    scale_y        = _frame_component("scale",        1)
    scale_z        = _frame_component("scale",        2)
    rotate_x       = _frame_component("rotate",       0)
    rotate_y       = _frame_component("rotate",       1)
    rotate_z       = _frame_component("rotate",       2)
    translate_x    = _frame_component("translate",    0)
    translate_y    = _frame_component("translate",    1)
    translate_z    = _frame_component("translate",    2)
    rotate_axis_x  = _frame_component("rotate_axis",  0)
    rotate_axis_y  = _frame_component("rotate_axis",  1)
    rotate_axis_z  = _frame_component("rotate_axis",  2)
    joint_orient_x = _frame_component("joint_orient", 0)
    joint_orient_y = _frame_component("joint_orient", 1)
    joint_orient_z = _frame_component("joint_orient", 2)

    # --- what the nodes build from their channels, every frame at once ---- #
    # each equals the TransformData read of the same name taken frame by
    # frame, scoped the way the channels are
    def _nodes(self) -> list:
        """the nodes this axis covers, in column order"""
        columns = self._columns
        nodes   = self._clip.list
        return nodes if columns is None else [nodes[i] for i in columns]

    @property
    def scale_matrix(self) -> np.ndarray:
        """every frame's scale matrices, (F, N, 4, 4); (F, 4, 4) on the axis
        of one node, as every factor below"""
        return self._squeezed(_diagonal(self._widened(self.scale)))

    @property
    def shear_matrix(self) -> np.ndarray:
        """every frame's shear matrices, (F, N, 4, 4)"""
        shear = self._widened(self.shear)
        return self._squeezed(_scale_shears(np.ones_like(shear), shear))

    @property
    def rotate_axis_matrix(self) -> np.ndarray:
        """every frame's rotate axis matrices, (F, N, 4, 4)"""
        return self._squeezed(_euler_matrices(self._widened(self.rotate_axis), None))

    @property
    def rotate_matrix(self) -> np.ndarray:
        """every frame's rotate matrices, (F, N, 4, 4), in each node's order"""
        orders = np.array([node.rotate_order for node in self._nodes()], dtype=int)
        return self._squeezed(_euler_matrices(self._widened(self.rotate), orders))

    @property
    def joint_orient_matrix(self) -> np.ndarray:
        """every frame's joint orient matrices, (F, N, 4, 4)"""
        return self._squeezed(_euler_matrices(self._widened(self.joint_orient), None))

    @property
    def parent_scale_inverse(self) -> np.ndarray:
        """every frame's parent scale, (F, N, 3), ones for a root

        As on a node, this is the parent's scale whether or not the node
        compensates for it; parent_scale_inverse_matrix applies the flag.
        """
        columns = self._columns
        clip    = self._clip
        return self._scoped(_parent_scale(clip, clip._parent_indices(clip.list)), columns)

    @property
    def parent_scale_inverse_matrix(self) -> np.ndarray:
        """every frame's parent scale inverse matrices, (F, N, 4, 4)

        Identity for a node that does not compensate segment scale.
        """
        compensate = np.array(
            [bool(node.segment_scale_compensate) for node in self._nodes()], dtype=bool
        )
        inverse = np.where(compensate[:, None], self._widened(self.parent_scale_inverse), 1.0)
        return self._squeezed(_diagonal(1.0 / inverse))

    @property
    def translate_matrix(self) -> np.ndarray:
        """every frame's translate matrices, (F, N, 4, 4)"""
        return self._squeezed(_translation(self._widened(self.translate)))

    @property
    def parent_matrix(self) -> np.ndarray:
        """every frame's parent world matrices, (F, N, 4, 4); (F, 4, 4) on
        the axis of one node

        What get_parent_matrix gives a node on each frame: identity for a
        root, and for a node whose parent is not in the clip.
        """
        columns = self._columns
        clip    = self._clip
        parents = clip._parent_indices(clip.list)
        world   = _evaluate_world(_evaluate_local(clip, parents), parents)
        if columns is not None:
            parents = parents[columns]

        out      = np.empty((len(world), len(parents), 4, 4), dtype=float)
        out[...] = np.eye(4)

        parented = parents >= 0
        if parented.any():
            out[:, parented] = world[:, parents[parented]]
        return self._squeezed(out)

    def get_parent_matrix(self) -> np.ndarray:
        """every frame's parent world matrices, the same as parent_matrix"""
        return self.parent_matrix

    @property
    def inverse_matrix(self) -> np.ndarray:
        """every frame's inverse local matrices, (F, N, 4, 4), in one call;
        (F, 4, 4) on the axis of one node"""
        return self._squeezed(_inverse(self._widened(self.matrix), "matrix", self._names))

    @property
    def world_inverse_matrix(self) -> np.ndarray:
        """every frame's inverse world matrices, (F, N, 4, 4), in one call;
        (F, 4, 4) on the axis of one node"""
        return self._squeezed(_inverse(self._widened(self.world_matrix), "world_matrix", self._names))

    @property
    def parent_inverse_matrix(self) -> np.ndarray:
        """every frame's inverse parent world matrices, (F, N, 4, 4):
        identity for a root; in one call; (F, 4, 4) on the axis of one node"""
        return self._squeezed(_inverse(self._widened(self.parent_matrix), "parent_matrix", self._names))

    def _names(self) -> list:
        """the names of the nodes this axis covers, in column order"""
        return [node.name for node in self._nodes()]

    def to_attributes(self, mapping: dict = MAYA_ATTRIBUTE_MAP) -> List[dict]:
        """every node's attributes as a list of dicts, covering every frame

        What TransformData.to_attributes gives on each frame, gathered: a
        framed channel maps to one [x, y, z] per frame, anything else to
        the single value every frame shares. ``mapping`` names a field as
        each node's own to_attributes takes it, ``"translate"`` or
        ``"_translate"``.
        """
        # one (n, F, 3) list per framed channel, rather than a tolist per node.
        # A channel only needs its field's name here: each node's class reads
        # the whole mapping below, and refuses one naming its field both ways
        columns  = self._columns
        field_of = self._clip.DATA_LIST_CLASS._saved_names()[1]
        channels = {field_of.get(key, key) for key in mapping}
        framed = {
            channel: np.swapaxes(block if columns is None else block[:, columns], 0, 1).tolist()
            for channel, block in self._clip._blocks.items()
            if channel in channels
        }

        # the mapping by field, as each node's class reads it
        by_class = {}
        out      = []
        for column, node in enumerate(self._nodes()):
            kind = type(node)
            if kind not in by_class:
                by_class[kind] = kind._as_fields(mapping, "the mapping")
            names      = by_class[kind]
            attributes = {}
            for key, value in node.__dict__.items():
                if key not in names:
                    continue
                if key in framed:
                    attributes[names[key]] = framed[key][column]
                elif isinstance(value, np.ndarray):
                    attributes[names[key]] = value.tolist()
                else:
                    attributes[names[key]] = value
            out.append(attributes)
        return out


# Maya's short names of what the axis has, every frame as their long names:
# no ro, ssc, v, radi or ds, which every frame shares
_add_short_names(_FrameAxis)


# the user defined attributes a clip animates: a number, a bool or an enum,
# or a double3 / float3 of three float children, keyable or not: in Maya a
# key or a connection drives either, and ``keyable`` says only what the
# channel box shows and Set Key picks up
_USER_CHANNEL_TYPES = _NUMBER_TYPES + ("bool", "enum")


def _user_channels(attrs: dict) -> dict:
    """{name: its three children, or None for a scalar} of the user defined
    attributes ``attrs`` a clip animates, whatever their ``keyable`` says;
    the rest (text, arrays, multis, compounds of other kinds) are static"""
    out = {}
    for name, spec in attrs.items():
        if spec.get("multi") or "parent" in spec:
            continue
        kind = _user_attr_type(spec)
        if kind in _USER_CHANNEL_TYPES and "numberOfChildren" not in spec:
            if spec.get("value") is not None:
                out[name] = None
        elif kind in ("double3", "float3"):
            children = _compound_children(attrs, name)
            if len(children) == 3 and all(
                _user_attr_type(attrs[child]) in _FLOAT_TYPES
                and not attrs[child].get("multi")
                and attrs[child].get("value") is not None
                for child in children
            ):
                out[name] = children
    return out


def _user_row(attrs: dict, name: str, children) -> np.ndarray:
    """(k,) float64, the value a user channel holds"""
    if children is None:
        return np.array([float(attrs[name]["value"])], dtype=np.float64)
    return np.array([float(attrs[child]["value"]) for child in children], dtype=np.float64)


def _user_typed(spec: dict, number: float):
    """``number`` as the user defined attribute ``spec`` holds it"""
    kind = _user_attr_type(spec)
    if kind == "bool":
        return bool(number != 0.0)
    if kind in _INT_TYPES or kind == "enum":
        return int(round(number))
    return float(number)


def _user_put(attrs: dict, name: str, children, row) -> None:
    """a user channel's specs set to ``row``, (k,) numbers"""
    for child, number in zip((name,) if children is None else children, np.asarray(row).tolist()):
        attrs[child]["value"] = _user_typed(attrs[child], number)


def _user_rows_checked(attrs: dict, name: str, children, rows: np.ndarray, label: str) -> None:
    """refuses rows a user channel can not hold: a whole number type's
    fraction, a bool other than 0 or 1, numbers that are not finite"""
    for k, child in enumerate((name,) if children is None else children):
        kind   = _user_attr_type(attrs[child])
        column = rows[:, k]
        if not np.all(np.isfinite(column)):
            raise ValueError(f"{label} takes finite numbers")
        if kind == "bool" and not np.all((column == 0.0) | (column == 1.0)):
            raise ValueError(f"{label} takes True, False, 0 or 1")
        if (kind in _INT_TYPES or kind == "enum") and not np.all(column == np.round(column)):
            raise ValueError(f"{label} takes whole numbers")


# --- the frame a clip's rows sit on, and what lies between two of them --- #

# how a clip reads between two rows. Visibility and a whole number user
# attribute hold their row whatever this says
_INTERPOLATIONS = ("linear", "step")

# how rotate reads between two rows: each axis on its own, as Maya plays an
# euler curve, or along the shorter arc between the two rotations
_ROTATE_INTERPOLATIONS = ("euler", "quaternion")

# what a clip reads before its first row and after its last, as Maya names a
# curve's infinity (its cycleRelative is cycle_relative here)
_INFINITIES = ("constant", "linear", "cycle", "cycle_relative", "oscillate")

# the user attribute types that hold a whole number: they step from row to row
_HELD_TYPES = _INT_TYPES + ("bool", "enum")

# the channels a curve drives, by the name of one axis's property, as
# {name: (framed channel, axis)}; Maya's short names read as the long ones.
# A visibility and a numeric user attribute take one by their own name
_CURVE_CHANNELS = {
    f"{channel}_{axis}": (f"_{channel}", place)
    for channel in ("translate", "rotate", "scale", "rotate_axis", "joint_orient")
    for place, axis in enumerate("xyz")
}
_CURVE_CHANNELS.update({f"shear_{axis}": ("_shear", place) for place, axis in enumerate(("xy", "xz", "yz"))})
_CURVE_ALIASES = {
    short: long for short, long in _SHORT_NAMES.items() if long in _CURVE_CHANNELS or long == "visibility"
}

# the framed channels that hold an angle, in degrees
_ANGLE_CHANNELS = ("_rotate", "_rotate_axis", "_joint_orient")

# how far a row may sit from what its source baked and still be the
# source's, of the largest row (1 at least): the rounding of a solve; and
# how far a key may sit from a row's frame and still be on it
_SOURCE_TOLERANCE = 1e-9
_KEY_TOLERANCE    = 1e-9


def _on_keys(times: np.ndarray, numbers: np.ndarray) -> tuple:
    """``(on, at)`` for each frame number of ``numbers``: whether a key of
    ``times``, rising, sits on it, and the place of the key nearest it"""
    if not len(times):
        return np.zeros(len(numbers), dtype=bool), np.zeros(len(numbers), dtype=np.intp)
    after  = np.minimum(np.searchsorted(times, numbers), len(times) - 1)
    before = np.maximum(after - 1, 0)
    at     = np.where(np.abs(times[before] - numbers) < np.abs(times[after] - numbers), before, after)
    return np.abs(times[at] - numbers) <= _KEY_TOLERANCE * np.maximum(1.0, np.abs(numbers)), at


def _fit_rows(baked, rows, reach: float = 1e-6, snaps=(1.0,)) -> Optional[tuple]:
    """
    ``(factor, lift)`` such that ``rows`` are ``baked * factor + lift``,
    each row to within ``reach`` of the largest (1 at least), or None: how a
    loader tells the rows a curve was read into, whatever change of unit or
    of sign and whatever offset its reader folded in. A factor within 1e-7
    of one of ``snaps``, or of its opposite, is that one exactly, and no
    lift is found where none is needed. A curve that holds one value fits
    nothing: its rows are no curve's.
    """
    baked = np.asarray(baked, dtype=np.float64)
    rows  = np.asarray(rows, dtype=np.float64)
    if baked.shape != rows.shape or not len(rows) or not np.all(np.isfinite(baked)):
        return None
    spread = baked - baked.mean()
    power  = float(spread @ spread)
    most   = max(1.0, float(np.abs(rows).max()))
    if power <= len(rows) * (reach * max(1.0, float(np.abs(baked).max()))) ** 2:
        return None
    factor = float(spread @ (rows - rows.mean())) / power
    for snap in snaps:
        for signed in (float(snap), -float(snap)):
            if abs(factor - signed) <= 1e-7 * abs(signed):
                factor = signed
    if factor == 0.0:
        return None
    for lift in (0.0, float(np.mean(rows - baked * factor))):
        if np.all(np.abs(baked * factor + lift - rows) <= reach * most):
            return factor, lift
    return None


def _whole_numbers(rows: np.ndarray) -> np.ndarray:
    """``rows`` as a whole number attribute holds a curve's values: each
    the nearest whole number, a half away from zero"""
    return np.copysign(np.floor(np.abs(rows) + 0.5), rows)


def _one_of(value, choices: tuple, name: str) -> str:
    """``value`` as one of ``choices``, for the setting of a clip ``name``"""
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} is one of {', '.join(map(repr, choices))}, not {value!r}")
    return value


def _row_numbers(frames, count: Optional[int] = None) -> np.ndarray:
    """``frames`` as the frame numbers of a clip's rows: (F,) float64, finite,
    each above the one before it; ``count`` of them when given"""
    try:
        numbers = np.array(frames, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"frame numbers are numbers, one a row, not {frames!r}") from None
    if numbers.ndim != 1:
        raise ValueError(f"frame numbers are one a row, (F,), got the shape {numbers.shape}")
    if count is not None and len(numbers) != count:
        raise ValueError(f"{count} rows take {count} frame numbers, got {len(numbers)}")
    if not np.all(np.isfinite(numbers)):
        raise ValueError("frame numbers are finite")
    if len(numbers) > 1 and not np.all(np.diff(numbers) > 0.0):
        raise ValueError("frame numbers rise from one row to the next")
    return numbers


def _whole_run(numbers: np.ndarray) -> bool:
    """whether ``numbers`` are whole frames, each the one after the one
    before: what a clip holds as its first frame alone"""
    if not len(numbers):
        return True
    return bool(numbers[0] == np.round(numbers[0]) and np.all(np.diff(numbers) == 1.0))


def _axis_keyed(clip):
    """``clip`` as its rows are keyed where each rotate axis runs on a curve
    of its own, an fbx file's: itself, or, where its rotate reads along an
    arc between rows that are not one a whole frame, its ``sample()``, the
    arc keyed on every whole frame"""
    if clip.rotate_interpolation != "quaternion" or clip.interpolation == "step" or clip.frame_count < 2:
        return clip
    if _whole_run(np.asarray(clip.frame_numbers, dtype=np.float64)):
        return clip
    return clip.sample()


def _frame_number(number):
    """a frame number as a clip gives it: an int where it is whole"""
    number = float(number)
    return int(number) if number.is_integer() else number


def _snapped(number: float) -> float:
    """a frame number that is whole but for the rounding of a change of
    rate, made whole: 30 where 24 * (30 / 24) comes out a hair off it"""
    near = float(np.round(number))
    return near if abs(number - near) <= 1e-9 * max(1.0, abs(near)) else float(number)


def _picked_numbers(numbers: np.ndarray, span: slice) -> np.ndarray:
    """the frame numbers of the rows ``span`` picks of the rows at
    ``numbers``: each row's own, forward. A pick that runs backward starts
    on its first row's number and runs on by the same steps, so it plays
    the rows backward from there"""
    picked = np.array(numbers[span], dtype=np.float64)
    if len(picked) > 1 and picked[1] < picked[0]:
        picked = 2.0 * picked[0] - picked
    return picked


def _rows_at(numbers: np.ndarray, asked: np.ndarray, pre: str, post: str) -> tuple:
    """
    Where each frame number of ``asked`` reads a clip whose rows sit at
    ``numbers``: ``(left, right, weight, periods)``, (Q,) each. A frame reads
    between the rows ``left`` and ``right``, ``weight`` of the way from the
    one to the other: 0 on ``left``, 1 on ``right``, and below 0 or above 1
    where a linear infinity carries the slope of the end rows on.
    ``periods`` is how many times the clip's whole run a relative cycle
    shifts a value by, 0 anywhere else.

    ``pre`` and ``post`` say what lies before the first row and after the
    last (:data:`_INFINITIES`): the end row (constant), the slope of the
    two end rows carried on (linear), the rows again (cycle), the rows
    again from where they ended (cycle_relative), or the rows forward and
    backward in turn (oscillate). A period runs from the first row to the
    last, so the last row of a clip that loops repeats its first. A frame a
    whole number of periods after the last row starts the next period, on
    the first row, and one as far before the first row ends the period
    before, on the last: as Maya plays a curve's infinity and the fbx sdk
    its extrapolation. A clip of one row holds it everywhere.
    """
    numbers = np.asarray(numbers, dtype=np.float64)
    asked   = np.asarray(asked, dtype=np.float64)
    count   = len(numbers)
    inside, periods, carried = _folded(numbers, asked, pre, post)
    if count < 2:
        zero = np.zeros(len(asked), dtype=np.intp)
        return zero, zero, np.zeros(len(asked), dtype=np.float64), periods
    right  = np.clip(np.searchsorted(numbers, inside, side="right"), 1, count - 1)
    left   = right - 1
    weight = (inside - numbers[left]) / (numbers[right] - numbers[left])
    return left, right, np.where(carried, weight, np.clip(weight, 0.0, 1.0)), periods


def _folded(numbers: np.ndarray, asked: np.ndarray, pre: str, post: str) -> tuple:
    """
    Where a clip whose rows sit at ``numbers`` reads each frame number of
    ``asked``, by what lies before its first row and after its last:
    ``(inside, periods, carried)``, (Q,) each. ``inside`` is the frame
    among the rows a frame past them reads, the end row for a constant
    infinity, the frame a cycle or an oscillation folds it back to;
    ``periods`` how many times the whole run a relative cycle shifts its
    value by; ``carried`` True where a linear infinity carries the frame
    on past the rows, its number kept.
    """
    inside  = asked.copy()
    periods = np.zeros(len(asked), dtype=np.float64)
    carried = np.zeros(len(asked), dtype=bool)
    first   = numbers[0]
    run     = numbers[-1] - first
    for after, kind, out in ((False, pre, asked < first), (True, post, asked > numbers[-1])):
        if not out.any():
            continue
        if kind == "linear":
            carried |= out
        elif kind == "constant" or run <= 0.0:
            inside[out] = numbers[-1] if after else first
        else:
            offset = asked[out] - first
            # after the rows a period is [0, run), before them (0, run]
            turns = np.floor(offset / run) if after else np.ceil(offset / run) - 1.0
            phase = offset - turns * run
            if kind == "oscillate":
                phase = np.where(turns % 2 == 0, phase, run - phase)
            elif kind == "cycle_relative":
                periods[out] = turns
            inside[out] = first + phase
    return inside, periods, carried


def _row_of(numbers: np.ndarray, frame: float, pre: str, post: str) -> Optional[int]:
    """the place among ``numbers`` of the row a frame number reads as it is:
    the row on that very frame, or the end row for a frame outside the rows
    that a constant infinity holds; None for a frame that reads between two
    rows, or past them by any other infinity"""
    count = len(numbers)
    if frame <= numbers[0]:
        return 0 if frame == numbers[0] or pre == "constant" or count == 1 else None
    if frame >= numbers[-1]:
        return count - 1 if frame == numbers[-1] or post == "constant" or count == 1 else None
    at = int(np.searchsorted(numbers, frame))
    return at if numbers[at] == frame else None


def _whole_row_of(first: int, count: int, frame: float, pre: str, post: str) -> Optional[int]:
    """:func:`_row_of` for ``count`` rows on whole frames one after the
    other from ``first``, with no array of them made"""
    place = frame - first
    last  = count - 1
    if place <= 0.0:
        return 0 if place == 0.0 or pre == "constant" or last == 0 else None
    if place >= last:
        return last if place == last or post == "constant" or last == 0 else None
    return int(place) if place.is_integer() else None


def _between(rows: np.ndarray, left, right, weight, held: bool = False) -> np.ndarray:
    """``rows`` (F, ...) read where :func:`_rows_at` says, (Q, ...): a
    straight line from one row to the next, or with ``held`` the row at or
    before each frame. A frame on a row reads that row bit for bit"""
    if held:
        return np.array(rows[np.where(weight >= 1.0, right, left)])
    low  = rows[left]
    high = rows[right]
    out  = low + (high - low) * weight.reshape((-1,) + (1,) * (rows.ndim - 1))
    on   = weight == 0.0
    onto = weight == 1.0
    if on.any():
        out[on] = low[on]
    if onto.any():
        out[onto] = high[onto]
    return out


def _shifted(out: np.ndarray, rows: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """``out`` (Q, ...) carried on by a relative cycle: each frame shifted by
    its ``periods`` times what ``rows`` (F, ...) gain from first to last"""
    if periods.any():
        out = out + periods.reshape((-1,) + (1,) * (rows.ndim - 1)) * (rows[-1] - rows[0])
    return out


def _turned_between(rotate: np.ndarray, orders, left, right, weight) -> np.ndarray:
    """``rotate`` (F, N, 3) degrees read where :func:`_rows_at` says, along
    the shorter arc from one row's rotation to the next's
    (:func:`euler_slerp`), column k in the rotate order ``orders[k]``.

    Of the angles that give a rotation, a frame between two rows takes the
    ones nearest the row before it. A frame on a row reads the row's own
    angles, and one a linear infinity carries past the end rows goes on
    axis by axis: an arc has no slope to carry.
    """
    out    = _between(rotate, left, right, weight)
    inside = np.flatnonzero((weight > 0.0) & (weight < 1.0))
    count  = rotate.shape[1]
    if len(inside) and count:
        before      = rotate[left[inside]].reshape(-1, 3)
        after       = rotate[right[inside]].reshape(-1, 3)
        axes        = np.tile(np.asarray(orders, dtype=np.int32), len(inside))
        turned      = euler_slerp(np.radians(before), np.radians(after), np.repeat(weight[inside], count), axes, axes, axes)
        pair        = np.stack([before, np.degrees(turned)])
        out[inside] = _filtered(pair, axes)[1].reshape(len(inside), count, 3)
    return out


class _Clip(HierarchyData):
    """
    The storage of a :class:`ClipData`: its nodes, and one dense
    ``(F, N, 3)`` block per framed channel.

    Nothing outside this module holds one: a caller holds the ClipData over
    it, a part of it, or the pose of one of its frames. It is a
    HierarchyData so that everything a hierarchy does with its nodes --
    parenting, naming, the rig index, files -- is the hierarchy's own code.

    Its nodes are bound to one row of the blocks, ``_frame``: reading a
    channel of one reads that frame, and writing one writes it. That frame
    is the storage's own business: no file keeps it, no comparison reads
    it, and no ClipData shows it. The batched solvers and the frame axis
    (:class:`_FrameAxis`) read and write the blocks whole; :meth:`_bind`
    points the nodes at a row again after any of them wrote.

    Only the channels a pose setting path writes are framed. Everything
    else -- names, uuids, parenting, rotate_order, segment_scale_compensate,
    radius, draw_style -- is structural and shared by every frame.

    The rig level edits -- ``swapaxes``, ``set_rotate_to_joint_orient``,
    ``set_joint_orient_to_rotate``, ``set_parent`` in world space, a joint
    becoming another type and ``set_rotate_order`` -- change what every
    frame shares, so they cover every frame, all solved at once, with the
    result the single pose methods give frame by frame. They rebuild
    channels out of matrices. Solved a frame at a time, each frame would
    pick its euler branch on its own, and the curves would step by 180 and
    360 degrees while every pose stayed exact. So each rebuilt euler curve
    -- rotate in the node's own rotate order, rotate_axis and joint_orient
    in xyz -- goes through euler_filter, frame 0 kept as computed, the way
    Maya's Euler Filter keeps the first key. The filter keeps the rotation
    of each curve to rounding, and within 0.000115 degree on a frame after
    one at gimbal lock.
    """

    FRAMED_CHANNELS = (
        "_scale",
        "_rotate",
        "_translate",
        "_rotate_axis",
        "_joint_orient",
        "_shear",
    )

    # saved beside the nodes: the timebase, the loaded frame, one (F, N, 3)
    # block per framed channel, keyed by channel, the rest pose and the
    # take's name. A file names them as their properties, start_frame, fps,
    # frame, rest_pose and take, and the blocks, which have none, "blocks",
    # each keyed by its channel's property, "translate". A clip with no
    # rest pose saves no
    # "rest_pose", one with no take name no "take", and a shear block all
    # zero is left out, so a clip holding no shear saves as one did before it
    # had any; a load fills it back with zeros
    # a channel holds one row, constant on every frame number, or F rows,
    # animated: "animated" keeps, per framed channel, an (N,) bool by block
    # column, and "user_keys" the F rows of each animated user channel,
    # {uuid: {name: (F, k)}}; a constant user channel is its spec's value
    # the frame each row sits on, "frame_numbers", (F,), is saved only where
    # the rows are not whole frames one after the other from start_frame;
    # "interpolation", "rotate_interpolation", "pre_infinity" and
    # "post_infinity" only where they are not linear, euler and constant: a
    # clip with a row on every frame saves as one did before it had any
    LIST_FIELDS = (
        "_start_frame",
        "_fps",
        "_blocks",
        "_animated",
        "_user_keys",
        "_take",
        "_frame_numbers",
        "_interpolation",
        "_rotate_interpolation",
        "_pre_infinity",
        "_post_infinity",
    )
    SAVED_NAMES = {"_blocks": "blocks", "_animated": "animated", "_user_keys": "user_keys"}

    # what the time fields hold when nothing sets them, by field
    _TIME_DEFAULTS = {
        "_frame_numbers":        None,
        "_interpolation":        "linear",
        "_rotate_interpolation": "euler",
        "_pre_infinity":         "constant",
        "_post_infinity":        "constant",
    }

    # the private state a clip holds beside its list, its LIST_FIELDS and a
    # rig's: the uuid each block column stands for, and each uuid's column
    _STATE = (
        "_columns",
        "_column_place_cache",
        "_visible",
        "_live",
        "_frame",
        "_public",
        "_curves",
        "_lender",
        "_fast",
        "_pack",
        "_following",
    )

    # the frame the storage's own nodes are bound to: its own business, which
    # no file keeps and no ClipData shows
    _frame = 0

    # the frame number of each row, (F,) float64 rising, or None: whole
    # frames one after the other from _start_frame, a row a frame
    _frame_numbers = None

    # what lies between two rows, and before the first and after the last
    _interpolation        = "linear"
    _rotate_interpolation = "euler"
    _pre_infinity         = "constant"
    _post_infinity        = "constant"

    def __init__(
        self,
        iterable           = None,
        frames             = None,
        start_frame: int   = 0,
        fps:         float = 24.0,
        take:        str   = "",
    ):
        self._blocks      = {}
        self._animated    = {}
        self._user_keys   = {}
        self._columns     = []
        self._frame       = 0
        self._start_frame = int(start_frame)
        self._fps         = float(fps)
        self._take        = _take_name(take)
        for name, value in self._TIME_DEFAULTS.items():
            setattr(self, name, value)

        # ``frames`` is how many rows, a whole frame each from start_frame,
        # or the frame number of each row
        numbers = None
        if frames is not None and _is_sequence(frames):
            numbers = _row_numbers(frames)
            if not len(numbers):
                raise ValueError("frames=[...] gives each row its frame number: give at least one")
            if int(start_frame) not in (0, numbers[0]):
                raise ValueError(
                    f"frames=[...] gives each row its frame number, the first row {_frame_number(numbers[0])}: "
                    f"leave start_frame out"
                )
            frames = len(numbers)

        # a clip owns its nodes: adopting the caller's rig would empty it
        nodes = [] if iterable is None else [node.copy() for node in iterable]
        super().__init__(nodes)

        if frames is not None:
            self._allocate(int(frames))
        if numbers is not None:
            self._hold_numbers(numbers)

    # --- storage --- #
    def _resolve_frame(self, frame: int) -> int:
        count = self.frame_count
        frame = int(frame)
        if frame < 0:
            frame += count
        if not count or frame < 0 or frame >= count:
            raise IndexError(f"frame {frame} out of range for {count} frames")
        return frame

    def _pose(self, channel: str) -> np.ndarray:
        values = [np.asarray(getattr(node, channel), dtype=float) for node in self.list]
        return np.array(values, dtype=float).reshape(len(self.list), 3)

    def _allocate(self, frames: int) -> None:
        """seeds every block with the pose the nodes currently hold, every
        channel constant"""
        for channel in self.FRAMED_CHANNELS:
            self._blocks[channel] = np.repeat(
                self._pose(channel)[None, ...], frames, axis=0
            )
            self._animated[channel] = np.zeros(len(self.list), dtype=bool)
        self._user_keys = {}
        self._columns   = [node.uuid for node in self.list]
        self._bind(0)

    # --- layout: one row, constant, or F rows, animated --- #
    def _keyed(self, channel: str) -> np.ndarray:
        """(N,) bool by block column, the channel's animated columns: a
        constant column whose frames an edit left unequal is animated now"""
        block = self._blocks[channel]
        keyed = self._animated.get(channel)
        if keyed is None or len(keyed) != block.shape[1]:
            keyed = self._animated[channel] = np.zeros(block.shape[1], dtype=bool)
        if len(block) > 1 and not keyed.all():
            keyed |= np.any(block != block[:1], axis=(0, 2))
        return keyed

    def _settle(self) -> None:
        """every channel's layout brought up to date (:meth:`_keyed`)"""
        self._realign()
        for channel in self._blocks:
            self._keyed(channel)

    def _played(self, node, channel: str) -> None:
        """a write at the playhead to a constant channel animates it"""
        keyed = self._animated.get(channel)
        if keyed is not None:
            column = self._column_place().get(node.uuid)
            if column is not None and column < len(keyed):
                keyed[column] = True
        # the pose handed out for this frame reads the same row
        if self._live:
            pose = self._live.get(self._frame)
            twin = None if pose is None else pose._twins.get(id(node))
            if twin is not None:
                twin._reset_branch_world_matrices()
        if self._curves and node.uuid in self._curves:
            self._follow((node.uuid,), realign=False)

    def _user_played(self, node, name: str, writes: list, frame: Optional[int] = None) -> None:
        """a user attribute written at the playhead, or on ``frame`` through
        the pose of that frame: a constant channel becomes animated, its
        other frames keeping the value it held"""
        attrs    = node.user_defined_attributes
        channels = _user_channels(attrs)
        channel  = name if name in channels else attrs[name].get("parent")
        if channel not in channels or not self.frame_count:
            for spec, converted in writes:
                spec["value"] = converted
            return
        children = channels[channel]
        before   = _user_row(attrs, channel, children)
        for spec, converted in writes:
            spec["value"] = converted
        keys = self._user_keys.setdefault(node.uuid, {})
        rows = keys.get(channel)
        if rows is None:
            rows = keys[channel] = np.repeat(before[None], self.frame_count, axis=0)
        rows[self._frame if frame is None else frame] = _user_row(attrs, channel, children)
        if frame is None and self._live:
            self._refresh_live()
        if self._curves and node.uuid in self._curves:
            self._follow((node.uuid,), realign=False)

    def at(self, frame) -> HierarchyData:
        """
        The pose at frame number ``frame``, live: a HierarchyData that is a
        view of that frame (``is_view`` True, ``owner`` the clip). Its nodes
        read the clip's values for the frame, and a write to one lands in
        the clip, on that frame alone; ``copy()`` gives a HierarchyData of
        its own. What every frame shares, a parent, a rotate order, a name,
        is set on the clip, and raises here. Two frames can be held at once,
        and asking twice for one frame gives one object while it is held.

        That is the pose of a frame a row sits on. A frame number between
        two rows gives the pose read there (:meth:`_sampled`), a
        HierarchyData of its own that is no view: a write to it stays out
        of the clip. A frame number before the first row or after the last
        reads what the clip's infinity says: the end row, live, when it is
        constant, a pose of its own otherwise.
        """
        self._realign()
        if not self._blocks:
            raise ValueError("the clip holds no frames")
        frame   = float(frame)
        numbers = self._frame_numbers
        if numbers is None:
            index = _whole_row_of(self._start_frame, self.frame_count, frame, self._pre_infinity, self._post_infinity)
        else:
            index = _row_of(numbers, frame, self._pre_infinity, self._post_infinity)
        if index is not None:
            return self._live_pose(index)
        return self._pose_between(frame)

    def _pose_between(self, frame: float) -> HierarchyData:
        """the pose a frame number between two rows reads, a HierarchyData
        of its own: every node, as the clip holds them, its framed
        channels, visibility and user channels read at that frame"""
        blocks, shown, user_keys = self._read_between(np.array([float(frame)], dtype=np.float64))
        pose  = HierarchyData(node.copy() for node in self.list)
        place = self._column_place()
        for node in pose.list:
            column = place[node.uuid]
            state  = node.__dict__
            for channel, block in blocks.items():
                state[channel] = np.array(block[0, column], dtype=float)
            if shown is not None:
                state["_visibility"] = bool(shown[0, column])
            keys = user_keys.get(node.uuid)
            if keys:
                attrs    = node.user_defined_attributes
                channels = _user_channels(attrs)
                for name, rows in keys.items():
                    if name in channels:
                        _user_put(attrs, name, channels[name], rows[0])
            node._transform_changed()
        return pose

    # {frame: the pose handed out for it}, held while someone holds it
    _live = None

    def _live_pose(self, index: int) -> "_FramePose":
        """the live pose of the frame at ``index``, one object a frame"""
        live = self._live
        if live is None:
            live = self._live = weakref.WeakValueDictionary()
        pose = live.get(index)
        if pose is None:
            pose        = _FramePose(self, index)
            live[index] = pose
        return pose

    def _refresh_live(self) -> None:
        """the poses handed out read the clip again: its rows may have been
        rebuilt, or what its frames share may have changed"""
        for pose in list(self._live.values()):
            pose._refresh()

    def _refreshed(self, uuids=None) -> None:
        """the clip was written from outside its own methods, the rows of
        the nodes ``uuids`` alone when given: the sources of the rows
        written follow (:meth:`_follow`), and the poses handed out, if
        any, read the clip again"""
        if self._curves:
            self._follow(uuids)
        if self._live:
            self._refresh_live()

    @property
    def keyed(self) -> np.ndarray:
        """(N,) bool, one per node: True where a channel of the node is
        animated, a framed channel (translate, rotate, scale, rotate axis,
        joint orient, shear), its visibility frame by frame or a user
        channel; False where every channel of it holds one value on every
        frame. What a take says of a node: a take keying 12 of 60 joints is
        a clip over all 60, 48 of them False here, held at one value, as an
        fbx take leaves a node it has no curve for. A clip of one frame or
        none keys nothing. Read only"""
        self._settle()
        keyed = np.zeros(len(self.list), dtype=bool)
        if self.frame_count <= 1:
            return keyed
        for channel in self._blocks:
            flags = self._animated.get(channel)
            if flags is not None and len(flags) == len(keyed):
                keyed |= flags
        if self._visible is not None and len(self._visible) > 1 and self._visible.shape[1] == len(keyed):
            keyed |= np.any(self._visible != self._visible[:1], axis=0)
        place = self._column_place()
        for uuid in self._user_keys:
            column = place.get(uuid)
            if column is not None and column < len(keyed):
                keyed[column] = True
        return keyed

    # (the column list, each uuid's column in it)
    _column_place_cache = None

    # (F, N) bool, each node's visibility frame by frame, a column a block
    # column, or None: each node's own on every frame
    _visible = None

    def _column_place(self) -> dict:
        """each uuid's block column, kept until the column list is replaced"""
        cache = self._column_place_cache
        if cache is None or cache[0] is not self._columns:
            place = {uuid: j for j, uuid in enumerate(self._columns)}
            cache = self._column_place_cache = (self._columns, place)
        return cache[1]

    def _realign(self) -> None:
        """keeps the block columns lined up with the node list

        A column belongs to a uuid, not to a position. Base class operations
        reorder nodes by removing and re-adding them -- set_parent sorts the
        new parent ahead of its children -- so alignment is repaired on
        demand rather than maintained by append and pop. A node with no
        column yet is seeded from the pose it already holds.
        """
        wanted = [node.uuid for node in self.list]
        if not self._blocks or wanted == self._columns:
            self._columns = wanted
            return

        source = {uuid: i for i, uuid in enumerate(self._columns)}
        frames = self.frame_count

        for channel, block in self._blocks.items():
            rebuilt = np.empty((frames, len(wanted), 3), dtype=float)
            held    = self._animated.get(channel)
            keyed   = np.zeros(len(wanted), dtype=bool)
            for i, node in enumerate(self.list):
                column = source.get(node.uuid)
                if column is None:
                    rebuilt[:, i] = np.asarray(getattr(node, channel), dtype=float)
                else:
                    rebuilt[:, i] = block[:, column]
                    keyed[i]      = held is not None and column < len(held) and bool(held[column])
            self._blocks[channel]   = rebuilt
            self._animated[channel] = keyed

        # an animated user channel of a node the clip no longer holds goes
        kept = set(wanted)
        for uuid in [uuid for uuid in self._user_keys if uuid not in kept]:
            del self._user_keys[uuid]
        for uuid in [uuid for uuid in self._curves or () if uuid not in kept]:
            for key in list(self._curves[uuid]):
                self._drop_curve(uuid, key)

        if self._visible is not None:
            shown = np.empty((frames, len(wanted)), dtype=bool)
            for i, node in enumerate(self.list):
                column      = source.get(node.uuid)
                shown[:, i] = node.visibility if column is None else self._visible[:, column]
            self._visible = shown

        self._columns = wanted
        self._bind(min(self._frame, max(frames - 1, 0)))

    def _bind(self, frame: int) -> None:
        """points every node's channels at one row of the blocks"""
        if self._blocks:
            frame = self._resolve_frame(frame)
            for channel, block in self._blocks.items():
                row = block[frame]
                # each row is already the channel's float64 (3,): set it as
                # the field directly, without the check every frame repeats
                for i, node in enumerate(self.list):
                    node.__dict__[channel] = row[i]
            if self._visible is not None:
                for node, shown in zip(self.list, self._visible[frame].tolist()):
                    node.__dict__["_visibility"] = shown
            if self._user_keys:
                place = self._column_place()
                nodes = self.list
                for uuid, keys in self._user_keys.items():
                    column = place.get(uuid)
                    if column is None or column >= len(nodes):
                        continue
                    attrs = nodes[column].user_defined_attributes
                    for name, rows in keys.items():
                        spec = attrs.get(name)
                        if spec is None:
                            continue
                        children = _compound_children(attrs, name) if "numberOfChildren" in spec else None
                        _user_put(attrs, name, children, rows[frame])
            self._frame = frame

        for node in self.list:
            node._transform_changed()
        if self._live:
            self._refresh_live()

    # --- sources: the curve a channel's rows are baked from --- #
    # {uuid: {channel: AnimCurveData}}, or None for a clip that holds none.
    # A source whose ``_synced`` holds its channel's rows, as it baked them,
    # is valid: what the rows are baked from. One whose rows were written
    # off its keys holds none and says why in ``_stale``, and one whose own
    # fields disagree holds none either
    _curves = None

    # the clip whose sources a cut of its frames reads, for a read alone
    _lender = None

    # (the columns, {channel: its block}) as the last look over every source
    # found them, to tell the columns written since; and the valid sources
    # packed for one compiled read, until any of them changes
    _fast      = None
    _pack      = None
    _following = False

    def _sources(self) -> dict:
        held = self._curves
        if held is None:
            held = self._curves = {}
        return held

    def _curve_place(self, node, key) -> tuple:
        """``(channel, kind, field, axis)`` of the channel of ``node`` a
        curve drives as ``key``: a framed channel's axis as its property
        names it (``rotate_z``, ``rz``), ``visibility``, or a numeric user
        attribute by its own name, a double3's child by the child's"""
        if not isinstance(key, str):
            raise TypeError(f"a curve drives a channel by its name, eg: 'rotate_z', not {key!r}")
        name = _CURVE_ALIASES.get(key, key)
        if name in _CURVE_CHANNELS:
            return (name, "block") + _CURVE_CHANNELS[name]
        if name == "visibility":
            return name, "visible", None, 0
        attrs    = node.user_defined_attributes
        channels = _user_channels(attrs)
        if name in channels and channels[name] is None:
            return name, "user", name, 0
        parent = attrs[name].get("parent") if name in attrs else None
        if parent in channels and channels[parent] and name in channels[parent]:
            return name, "user", parent, list(channels[parent]).index(name)
        raise KeyError(
            f"{node.name!r} holds no channel {key!r} a curve drives: a curve drives one axis of a framed channel "
            f"(translate_x, rotate_z, scale_y, shear_xy ...), visibility, or a numeric user attribute"
        )

    def _held_node(self, uuid):
        """the clip's own node of ``uuid``, None when it holds none"""
        column = self._column_place().get(uuid)
        if column is None or column >= len(self.list) or self.list[column].uuid != uuid:
            return None
        return self.list[column]

    def _channel_rows(self, node, place) -> np.ndarray:
        """the rows of one channel of ``node``, (F,) float64 of their own"""
        _, kind, field, axis = place
        column = self._column_place()[node.uuid]
        if kind == "block":
            return np.array(self._blocks[field][:, column, axis])
        if kind == "visible":
            if self._visible is None:
                return np.full(self.frame_count, float(bool(node.__dict__.get("_visibility", True))))
            return self._visible[:, column].astype(np.float64)
        rows = self._user_keys.get(node.uuid, {}).get(field)
        if rows is None:
            attrs = node.user_defined_attributes
            return np.full(self.frame_count, _user_row(attrs, field, _user_channels(attrs)[field])[axis])
        return np.array(rows[:, axis])

    def _channel_cast(self, node, place, rows: np.ndarray) -> np.ndarray:
        """``rows`` as the channel holds them, as Maya gives a curve's value
        to a plug of that type (measured): a whole number type the nearest
        whole number, a half away from zero, and a visibility and a bool
        True where that number is not 0, from 0.5 up on either side"""
        _, kind, field, axis = place
        if kind == "block":
            return rows
        if kind == "visible":
            return (np.abs(rows) >= 0.5).astype(np.float64)
        attrs    = node.user_defined_attributes
        children = _user_channels(attrs)[field]
        held     = _user_attr_type(attrs[field if children is None else children[axis]])
        if held == "bool":
            return (np.abs(rows) >= 0.5).astype(np.float64)
        if held in _INT_TYPES or held == "enum":
            return _whole_numbers(rows)
        return rows

    def _channel_write(self, node, place, rows: np.ndarray) -> np.ndarray:
        """writes one channel's rows, in place where it holds rows already;
        returns them as the channel now holds them"""
        _, kind, field, axis = place
        column = self._column_place()[node.uuid]
        rows   = self._channel_cast(node, place, np.asarray(rows, dtype=np.float64))
        if kind == "block":
            self._blocks[field][:, column, axis] = rows
            return np.array(rows)
        if kind == "visible":
            shown            = self._shown()
            shown[:, column] = rows != 0.0
            self._show(shown)
            return np.array(rows)
        attrs    = node.user_defined_attributes
        children = _user_channels(attrs)[field]
        keys     = self._user_keys.setdefault(node.uuid, {})
        held     = keys.get(field)
        if held is None:
            held = keys[field] = np.repeat(_user_row(attrs, field, children)[None], self.frame_count, axis=0)
        held[:, axis] = rows
        _user_put(attrs, field, children, held[self._frame])
        return np.array(rows)

    def _channel_reach(self, place) -> float:
        """how far a curve's tangent holds two values for one (Maya's
        clamped tangent): 0.05 of the channel's own unit, radians for an angle"""
        return CLAMP_TOLERANCE_DEGREES if place[1] == "block" and place[2] in _ANGLE_CHANNELS else CLAMP_TOLERANCE

    def _hold_source(self, node, place, curve) -> None:
        """``curve`` kept as the source of a channel of ``node``, in place
        of the one it held; valid once it is given the rows it bakes"""
        self._pack = self._fast = None
        keys       = self._sources().setdefault(node.uuid, {})
        old        = keys.get(place[0])
        if old is not None and old is not curve:
            old._link = old._synced = old._stale = None
        curve._link    = (weakref.ref(self), node.uuid, place[0])
        curve._stale   = None
        curve._synced  = None
        keys[place[0]] = curve

    def _set_curve(self, node, key, curve) -> "AnimCurveData":
        """
        ``curve`` becomes the source of the channel ``key`` of ``node``, the
        clip's own node, and the channel's rows are baked from it; a curve
        whose fields disagree leaves them as they are until they agree. A
        curve that is a channel's source already is copied. Returns the
        curve the clip holds.
        """
        if not isinstance(curve, AnimCurveData):
            raise TypeError(f"a channel's source is an AnimCurveData, not {type(curve).__name__}")
        if not self._blocks:
            raise ValueError("a clip of no frame holds no curve: build it with frames, eg: ClipData(rig, frames=25)")
        self._realign()
        if self._held_node(node.uuid) is not node:
            raise ValueError(f"node {node.name!r} is no longer a node of the clip")
        place = self._curve_place(node, key)
        if curve._link is not None:
            curve = curve.copy()
        reach = self._channel_reach(place)
        if curve._tolerance != reach:
            # the tangents' names are the caller's word: their slopes follow
            curve._tolerance = reach
            curve._settle()
        self._hold_source(node, place, curve)
        if curve._problem() is None:
            self._bake(node, place, curve)
            self._baked([node])
        return curve

    def _fitted_source(self, node, key, keys: dict, reach: float = 1e-6, snaps=(1.0,), grain: float = 1e-5) -> bool:
        """
        A loader's: ``keys``, what a file holds of one curve (an
        AnimCurveData's keywords), become the source of the channel ``key``
        of ``node`` where the channel's rows are that curve: as it is, or
        times a number plus another, a change of unit or of sign and an
        offset folded in, which the rows themselves give
        (:func:`_fit_rows`, ``snaps`` the factors expected). Returns
        whether it was kept (:meth:`_attach_source`); the rows are never
        written.
        """
        place = self._curve_place(node, key)
        curve = AnimCurveData._read(keys, self._channel_reach(place), grain)
        if curve._problem() is not None:
            return False
        if place[1] == "block":
            fit = _fit_rows(curve.evaluate(self._numbers()), self._channel_rows(node, place), reach, snaps)
            if fit is None:
                return False
            if fit != (1.0, 0.0):
                curve._move(factor=fit[0], lift=fit[1])
        return self._attach_source(node, key, curve, reach, grain=grain)

    def _fitted_sources(self, items, reach: float = 1e-6, snaps=(1.0,), grain: float = 1e-5) -> list:
        """
        :meth:`_fitted_source` for many curves, ``[(node, key, keys)]``:
        whether each was kept, in their order, the answer and the clip a
        call a curve gives, one after the other. ``keys`` are one curve's,
        or a list of them to try in turn, the first kept winning. The
        curves of framed channels are settled and read on the clip's frames
        in one compiled pass (:meth:`_quick_sources`), which finds each
        whose rows are what it plays as it is, the usual case. Any other
        goes through :meth:`_fitted_source` on its own: rows that are the
        curve times a number or plus another, a visibility, a user
        attribute, keys that are not well formed, the curves after the
        first of a list. Two items given for one channel are attached one
        after the other, the last one kept winning.
        """
        items  = [(node, key, list(keys) if isinstance(keys, (list, tuple)) else [keys]) for node, key, keys in items]
        places = [self._curve_place(node, key) for node, key, _ in items]
        snaps  = tuple(float(snap) for snap in snaps)
        # the pass finds a curve whose factor is 1: it has to snap to 1, and to nothing else
        plain  = 1.0 in snaps and all(snap == 1.0 or abs(abs(snap) - 1.0) > 1e-6 for snap in snaps)
        single = len({(node.uuid, place[0]) for (node, _, _), place in zip(items, places)}) == len(items)
        quick  = []
        if plain and single and self.frame_count:
            for index, ((_, _, tries), place) in enumerate(zip(items, places)):
                first = tries[0] if tries else None
                read  = AnimCurveData._parsed(first) if place[1] == "block" and isinstance(first, dict) else None
                if read is not None:
                    quick.append((index, read))
        found = self._quick_sources(items, places, quick, reach, grain) if quick else {}
        kept  = []
        for index, (node, key, tries) in enumerate(items):
            ready = found.get(index)
            if ready is None:
                kept.append(any(self._fitted_source(node, key, one, reach, snaps, grain) for one in tries))
                continue
            self._hold_source(node, places[index], ready[0])
            ready[0]._synced = ready[1]
            kept.append(True)
        return kept

    def _quick_sources(self, items: list, places: list, quick: list, reach: float, grain: float) -> dict:
        """
        The compiled pass of :meth:`_fitted_sources` over the curves
        ``quick``, ``[(index of the item, its first keys parsed)]``, each
        of a framed channel of its own: they are packed end to end, settled
        as a loader's curve is and read on the clip's frames in one call.
        Returns ``{index: (curve, rows)}`` for each whose rows are what it
        plays, to within ``reach`` of the largest (1 at least) and with no
        factor and no offset: the curve :meth:`_fitted_source` makes of the
        same keys, to the bit (the kernels are the same), and its channel's
        rows, for the caller to hold. Any other is left out, for a call of
        its own: a curve that is not fine in itself, one that holds one
        value, rows that are not the curve as it is, and one too near
        either of those to tell here.
        """
        numbers = self._numbers()
        frames  = len(numbers)
        count   = len(quick)
        reads   = [read for _, read in quick]
        sizes   = [len(read[0]) for read in reads]
        starts  = np.zeros(count + 1, dtype=np.int64)
        np.cumsum(sizes, out=starts[1:])
        blank = np.full(max(sizes), np.nan)
        unit  = np.ones(max(sizes))

        def packed(field: int, missing: np.ndarray) -> np.ndarray:
            parts = [missing[:size] if read[field] is None else read[field] for read, size in zip(reads, sizes)]
            return np.concatenate(parts)

        values      = packed(0, blank)
        times       = packed(1, blank)
        ins         = np.array([code for read in reads for code in read[2]], dtype=np.int64)
        outs        = np.array([code for read in reads for code in read[3]], dtype=np.int64)
        in_slopes   = packed(4, blank)
        out_slopes  = packed(5, blank)
        weighted    = np.array([read[6] is not None for read in reads], dtype=np.bool_)
        in_weights  = packed(6, unit)
        out_weights = packed(7, unit)
        pre         = np.array([_CURVE_INFINITIES[read[8]] for read in reads],             dtype=np.int64)
        post        = np.array([_CURVE_INFINITIES[read[9]] for read in reads],             dtype=np.int64)
        reaches     = np.array([self._channel_reach(places[index]) for index, _ in quick], dtype=np.float64)
        holds       = np.zeros(len(times), dtype=np.int64)
        fine        = np.zeros(count, dtype=np.bool_)
        baked       = np.full((frames, count), np.nan)
        from cgmath.hierarchy._numba._anim_curve import _settle_many

        _settle_many(
            starts, times, values, ins, outs, in_slopes, out_slopes, weighted, in_weights, out_weights, reaches,
            float(grain), pre, post, numbers, holds, fine, baked,
        )

        # each curve's rows, a block at a time
        column = self._column_place()
        rows   = np.empty((frames, count), dtype=np.float64)
        blocks = {}
        for j, (index, _) in enumerate(quick):
            _, _, field, axis = places[index]
            found = blocks.setdefault(field, ([], [], []))
            found[0].append(j)
            found[1].append(column[items[index][0].uuid])
            found[2].append(axis)
        for field, (js, columns, axes) in blocks.items():
            rows[:, js] = self._blocks[field][:, columns, axes]

        # _fit_rows's test for a factor of 1 and no offset, every curve at once, with a margin
        # on each of its two thresholds: a curve inside a margin is left for a call of its own
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            most   = np.maximum(1.0, np.abs(rows).max(axis=0))
            peak   = np.maximum(1.0, np.abs(baked).max(axis=0))
            spread = baked - baked.mean(axis=0)
            power  = np.einsum("fc,fc->c", spread, spread)
            factor = np.einsum("fc,fc->c", spread, rows - rows.mean(axis=0)) / power
            held   = fine & np.isfinite(baked).all(axis=0)
            held &= power > 1.000001 * frames * (reach * peak) ** 2
            held &= np.abs(factor - 1.0) <= 5e-8
            held &= np.all(np.abs(baked - rows) <= reach * most, axis=0)

        found = {}
        for j in np.flatnonzero(held).tolist():
            read = reads[j]
            a, b  = int(starts[j]), int(starts[j + 1])
            heavy = bool(weighted[j])
            curve = AnimCurveData._made(
                times[a:b].copy(),
                values[a:b].copy(),
                ins[a:b],
                outs[a:b],
                in_slopes[a:b].copy(),
                out_slopes[a:b].copy(),
                in_weights[a:b].copy() if heavy else None,
                out_weights[a:b].copy() if heavy else None,
                read[8],
                read[9],
                float(reaches[j]),
            )
            found[quick[j][0]] = (curve, np.array(rows[:, j]))
        return found

    def _written_sources(self) -> dict:
        """
        ``{(uuid, channel): (curve, pre, post)}``: the sources a bridge
        writes as keys, to a file or to Maya, where it would write a key a
        row, and the infinities it gives each. A source is written where it
        is valid, where its keys sit on the clip's frames, the first row to
        the last, and where it goes on past them as the clip does: a side
        the clip holds constant takes the curve's own infinity; one the
        clip repeats takes a curve that repeats the same way over the same
        frames, a key on the first row and one on the last. A clip whose
        infinity is linear carries its end rows' slope on, which a curve's
        end tangent need not be: its channels are written from their rows,
        as is every other channel.
        """
        if not self._curves or not self._blocks or not self.frame_count:
            return {}
        numbers = self._numbers()
        first, last = float(numbers[0]), float(numbers[-1])
        reach = _KEY_TOLERANCE * max(1.0, abs(first), abs(last))
        mine  = (self._pre_infinity, self._post_infinity)
        out   = {}
        for uuid, key, curve in self._valid_sources():
            times = np.asarray(curve._times)
            if not len(times) or times[0] < first - reach or times[-1] > last + reach:
                continue
            spans = abs(times[0] - first) <= reach and abs(times[-1] - last) <= reach
            sides = []
            for clips, curves in zip(mine, (curve._pre_infinity, curve._post_infinity)):
                if clips == "constant":
                    sides.append(curves)
                elif clips != "linear" and clips == curves and spans:
                    sides.append(curves)
            if len(sides) == 2:
                out[(uuid, key)] = (curve, sides[0], sides[1])
        return out

    def _attach_source(self, node, key, curve, reach: float = 1e-6, numbers=None, grain=None) -> bool:
        """
        A loader's: ``curve``, built from the keys a channel's rows were
        read off, becomes the channel's source where it gives those rows
        back, each to within ``reach`` of the largest (1 at least), and the
        rows are kept as they are, never baked. Returns whether it was
        kept: a curve that plays anything else, a handle longer than cgmath
        plays as its file does, a channel with more folded in than its
        keys, is left out, and the rows stand alone. The slopes are the
        loader's word: a side whose slope is not its tangent's own becomes
        ``"fixed"``.
        """
        place            = self._curve_place(node, key)
        curve._tolerance = self._channel_reach(place)
        curve._settle(slopes_written=True, grain=grain)
        if curve._problem() is not None:
            return False
        rows  = self._channel_rows(node, place)
        baked = self._channel_cast(node, place, curve.evaluate(self._numbers() if numbers is None else numbers))
        if not np.all(np.abs(baked - rows) <= reach * max(1.0, float(np.abs(rows).max()))):
            return False
        self._hold_source(node, place, curve)
        curve._synced = rows
        return True

    def _drop_curve(self, uuid, key) -> None:
        """the source of a channel let go: its rows stay as they are"""
        keys  = (self._curves or {}).get(uuid) or {}
        curve = keys.pop(key, None)
        if curve is not None:
            curve._link = curve._synced = curve._stale = None
            self._pack  = self._fast = None
        if not keys and self._curves:
            self._curves.pop(uuid, None)

    def _bake(self, node, place, curve) -> None:
        """a channel's rows baked from its source, which is then valid"""
        curve._synced = self._channel_write(node, place, curve.evaluate(self._numbers()))
        curve._stale  = None
        self._pack    = None

    def _baked(self, nodes) -> None:
        """rows of ``nodes`` were baked again: what each cached of its
        transform goes, and the poses handed out read the clip again"""
        for node in nodes:
            node._reset_branch_world_matrices()
        if self._live:
            self._refresh_live()

    def _source_edited(self, curve) -> None:
        """a field of a source was written: its rows follow once its fields agree"""
        link = curve._link
        self._realign()
        node = self._held_node(link[1])
        if node is None or (self._curves or {}).get(link[1], {}).get(link[2]) is not curve:
            return
        self._pack = None
        if curve._problem() is None:
            self._bake(node, self._curve_place(node, link[2]), curve)
            self._baked([node])
        else:
            curve._synced = None

    def _written_uuids(self, held: dict) -> list:
        """the nodes holding a source whose rows may have been written since
        the last look over every source: those of the block columns that
        changed, and those with a source of a visibility or a user channel"""
        fast    = self._fast
        columns = self._columns
        blocks  = self._blocks
        if fast is None or fast[0] != columns or any(blocks[c].shape != b.shape for c, b in fast[1].items()):
            used       = {_CURVE_CHANNELS[key][0] for keys in held.values() for key in keys if key in _CURVE_CHANNELS}
            self._fast = (list(columns), {channel: blocks[channel].copy() for channel in used})
            return list(held)
        moved = np.zeros(len(columns), dtype=bool)
        for channel, before in fast[1].items():
            block = blocks[channel]
            if not np.array_equal(block, before):
                moved |= np.any(block != before, axis=(0, 2))
                fast[1][channel] = block.copy()
        uuids = {columns[i] for i in np.flatnonzero(moved).tolist()}
        uuids.update(uuid for uuid, keys in held.items() if not _CURVE_CHANNELS.keys() >= keys.keys())
        return [uuid for uuid in uuids if uuid in held]

    def _follow(self, uuids=None, realign: bool = True) -> None:
        """
        Brings each source and its channel's rows back in step after a
        write to the rows (of the nodes ``uuids`` alone when given). Rows
        that stayed where the source left them, to the rounding of a solve,
        change nothing. Where every row that moved sits on a key of the
        source, those keys take the rows' values and the channel is baked
        again, so the rows between the keys follow; where one sits between
        two keys the rows stay as written, and the source, kept as it was,
        is no longer what they are baked from.
        """
        held = self._curves
        if not held or not self._blocks or self._following:
            return
        if realign:
            self._realign()
        self._following = True
        baked           = []
        try:
            for uuid in self._written_uuids(held) if uuids is None else [u for u in uuids if u in held]:
                node = self._held_node(uuid)
                if node is not None and self._follow_node(node, held[uuid]):
                    baked.append(node)
        finally:
            self._following = False
        if baked:
            self._baked(baked)

    def _follow_node(self, node, keys: dict) -> bool:
        """:meth:`_follow` for the sources of one node; whether any baked"""
        numbers = None
        baked   = False
        for key, curve in list(keys.items()):
            synced = curve._synced
            if synced is None:
                continue
            try:
                place = self._curve_place(node, key)
            except KeyError:
                self._drop_curve(node.uuid, key)  # a user attribute the node no longer holds
                continue
            rows = self._channel_rows(node, place)
            if rows.shape != synced.shape:
                curve._stale, curve._synced = "the clip's rows were replaced since: the rows play", None
                self._pack = None
                continue
            if np.array_equal(rows, synced):
                continue
            reach = _SOURCE_TOLERANCE * max(1.0, float(np.abs(synced).max()))
            moved = np.flatnonzero(~(np.abs(rows - synced) <= reach))
            if not len(moved):
                continue  # the rounding of a solve
            if numbers is None:
                numbers = self._numbers()
            on, at     = _on_keys(np.asarray(curve._times, dtype=np.float64), numbers[moved])
            self._pack = None
            if on.all():
                values     = curve._own("_values")
                values[at] = rows[moved]
                curve._settle()
                self._bake(node, place, curve)
                baked = True
            else:
                off           = moved[~on]
                curve._synced = None
                curve._stale = (
                    f"{len(moved)} of the {len(rows)} rows of {node.name}.{key} were written since, {len(off)} of "
                    f"them between its keys, the first on frame {_frame_number(numbers[off[0]])}: the rows play"
                )
        return baked

    def _valid_sources(self) -> list:
        """``[(uuid, key, curve)]`` of every source that is valid, each row
        written since taken in first; a cut that reads another clip's gives
        that clip's"""
        owner = self if self._lender is None else self._lender
        owner._follow()
        return [
            (uuid, key, curve)
            for uuid, keys in (owner._curves or {}).items()
            for key, curve in keys.items()
            if curve._synced is not None
        ]

    def _rebake(self, uuids=None) -> int:
        """every source whose fields agree bakes its channel's rows again,
        one whose rows were written since too; returns how many"""
        held = self._curves
        if not held or not self._blocks:
            return 0
        self._realign()
        nodes = []
        count = 0
        for uuid in list(held) if uuids is None else [uuid for uuid in uuids if uuid in held]:
            node = self._held_node(uuid)
            if node is None:
                continue
            for key, curve in list(held[uuid].items()):
                if curve._problem() is None:
                    self._bake(node, self._curve_place(node, key), curve)
                    count += 1
            nodes.append(node)
        if count:
            self._baked(nodes)
        return count

    def _clear_curves(self, uuids=None) -> None:
        """every source let go, of the nodes ``uuids`` alone when given"""
        held = self._curves or {}
        for uuid in list(held) if uuids is None else [uuid for uuid in uuids if uuid in held]:
            for key in list(held[uuid]):
                self._drop_curve(uuid, key)

    def _take_sources(self, other: "_Clip", past=None) -> None:
        """
        A copy of each source of ``other``, a clip of the same nodes whose
        rows this one read off it, each on a frame the sources still
        describe. A valid one is valid here, over this clip's rows; one
        that is not comes as it is. ``past`` is the frame numbers this clip
        read past the rows of ``other``, where a row is what that clip's
        infinity says and not the curve's: a source that reads otherwise
        there is kept, and no longer what the rows are baked from.
        """
        other._follow()
        self._pack = self._fast = None
        rows_past  = None
        if past is not None and len(past):
            rows_past = np.flatnonzero(np.isin(self._numbers(), past))
        for uuid, keys in (other._curves or {}).items():
            node = self._held_node(uuid)
            if node is None:
                continue
            for key, curve in keys.items():
                try:
                    place = self._curve_place(node, key)
                except KeyError:
                    continue
                new        = curve.copy()
                new._link  = (weakref.ref(self), uuid, key)
                new._stale = curve._stale
                if curve._synced is not None:
                    rows = self._channel_rows(node, place)
                    if rows_past is not None and len(rows_past):
                        read  = self._channel_cast(node, place, new.evaluate(self._numbers()[rows_past]))
                        reach = _SOURCE_TOLERANCE * max(1.0, float(np.abs(rows).max()))
                        if not np.all(np.abs(read - rows[rows_past]) <= reach):
                            rows = None
                            new._stale = (
                                f"the clip was read past the rows of the one {node.name}.{key} was baked for, where "
                                f"a row is what that clip's infinity says: the rows play"
                            )
                    new._synced = rows
                self._sources().setdefault(uuid, {})[key] = new

    def _sources_moved(self, scale: float = 1.0, offset: float = 0.0) -> None:
        """every source played on other frames, as the clip's rows now are:
        frame ``f`` at ``f * scale + offset``"""
        self._pack = None
        for keys in (self._curves or {}).values():
            for curve in keys.values():
                curve._move(scale=scale, offset=offset)
                if scale != 1.0:
                    # a key a change of rate leaves a hair off a whole frame sits on it
                    times      = curve._own("_times")
                    times[...] = [_snapped(t) for t in times.tolist()]

    def _sources_stale(self, why: str) -> None:
        """every source kept as it was, and no longer what the rows are baked from"""
        self._pack = None
        for keys in (self._curves or {}).values():
            for curve in keys.values():
                if curve._synced is not None:
                    curve._stale, curve._synced = why, None

    def _sources_turned(self, node, base: str, order, signs) -> None:
        """the sources of the three axes of a channel of ``node`` after an
        edit that turned its axes: axis ``j`` now plays what axis
        ``order[j]`` played, times ``signs[j]``"""
        keys = (self._curves or {}).get(node.uuid)
        if not keys:
            return
        names = [f"{base}_{axis}" for axis in "xyz"]
        if not any(name in keys for name in names):
            return
        self._pack = self._fast = None
        old        = [keys.pop(name, None) for name in names]
        for j, name in enumerate(names):
            curve = old[int(order[j])]
            if curve is None:
                continue
            factor = float(signs[j])
            if factor != 1.0:
                curve._move(factor=factor)
                if curve._synced is not None:
                    curve._synced = curve._synced * factor
            curve._link = (weakref.ref(self), node.uuid, name)
            keys[name]  = curve

    def _check_sources(self, why: str) -> None:
        """every source held against the rows as they now are: one that
        gives them is valid, and one that does not is kept, no longer what
        they are baked from, for the reason ``why``"""
        if not self._curves or not self._blocks:
            return
        self._realign()
        self._pack = self._fast = None
        numbers    = self._numbers()
        for uuid, keys in self._curves.items():
            node = self._held_node(uuid)
            if node is None:
                continue
            for key, curve in keys.items():
                if curve._problem() is not None:
                    curve._synced = None
                    continue
                if curve._synced is None and curve._stale is not None:
                    continue
                place = self._curve_place(node, key)
                rows  = self._channel_rows(node, place)
                baked = self._channel_cast(node, place, curve.evaluate(numbers))
                if np.all(np.abs(baked - rows) <= _SOURCE_TOLERANCE * max(1.0, float(np.abs(rows).max()))):
                    curve._synced, curve._stale = rows, None
                else:
                    curve._synced, curve._stale = None, why

    def _packed_sources(self) -> Optional[tuple]:
        """every valid source packed for one compiled read: ``(sources,
        arrays)``, each source ``(uuid, key)``, kept until one changes"""
        sources = self._valid_sources()
        if not sources:
            return None
        owner = self if self._lender is None else self._lender
        pack  = owner._pack
        if pack is None:
            parts  = [curve._packed() for _, _, curve in sources]
            starts = np.zeros(len(parts) + 1, dtype=np.int64)
            np.cumsum([len(part[0]) for part in parts], out=starts[1:])
            pack = owner._pack = (
                [(uuid, key) for uuid, key, _ in sources],
                (
                    starts,
                    np.concatenate([part[0] for part in parts]),
                    np.concatenate([part[1] for part in parts]),
                    np.concatenate([part[2] for part in parts]),
                    np.concatenate([part[3] for part in parts]),
                    np.array([part[4] for part in parts], dtype=np.bool_),
                    np.concatenate([part[5] for part in parts]),
                    np.concatenate([part[6] for part in parts]),
                    np.concatenate([part[7] for part in parts]),
                    np.array([part[8] for part in parts], dtype=np.int64),
                    np.array([part[9] for part in parts], dtype=np.int64),
                ),
            )
        return pack

    def _read_sources(self, asked: np.ndarray, blocks: dict, shown, user_keys: dict):
        """
        What :meth:`_read_between` read, with each channel that holds a
        valid source read off it wherever the frame lies between two rows:
        a frame on a row keeps the row, and one past the rows reads where
        the clip's infinity folds it back among them, a linear one carried
        on by the rows as any channel is. Returns the visibility rows, made
        when a source needs them.
        """
        pack = self._packed_sources()
        if pack is None:
            return shown
        numbers = self._numbers()
        inside, periods, carried = _folded(numbers, asked, self._pre_infinity, self._post_infinity)
        off = np.flatnonzero(~carried & ~np.isin(inside, numbers))
        if not len(off):
            return shown
        sources, arrays = pack
        read = np.empty((len(off), len(sources)), dtype=np.float64)
        from cgmath.hierarchy._numba._anim_curve import _evaluate_many

        _evaluate_many(*arrays, np.ascontiguousarray(inside[off]), read)
        turns = periods[off]
        place = self._column_place()
        for c, (uuid, key) in enumerate(sources):
            column = place.get(uuid)
            if column is None:
                continue
            node  = self.list[column]
            where = self._curve_place(node, key)
            kind  = where[1]
            rows  = read[:, c]
            if kind == "block":
                block = blocks[where[2]]
                if turns.any():
                    held = self._blocks[where[2]]
                    rows = rows + turns * (held[-1, column, where[3]] - held[0, column, where[3]])
                block[off, column, where[3]] = rows
                continue
            rows = self._channel_cast(node, where, rows)
            if kind == "visible":
                if shown is None:
                    shown = np.repeat(self._shown()[:1], len(asked), axis=0)
                shown[off, column] = rows != 0.0
                continue
            field    = where[2]
            attrs    = node.user_defined_attributes
            children = _user_channels(attrs)[field]
            keys     = user_keys.setdefault(uuid, {})
            held     = keys.get(field)
            if held is None:
                held = keys[field] = np.repeat(_user_row(attrs, field, children)[None], len(asked), axis=0)
            spec = _user_attr_type(attrs[field if children is None else children[where[3]]])
            if turns.any() and spec not in ("bool", "enum"):
                own  = self._channel_rows(node, where)
                rows = rows + turns * (own[-1] - own[0])
            held[off, where[3]] = rows
        return shown

    def _saved_sources(self) -> dict:
        """the sources as a file keeps them, ``{uuid: {channel: the curve's
        tree}}``, one that is no longer what its rows are baked from with
        the reason under ``"stale"``"""
        self._follow()
        out = {}
        for uuid, keys in (self._curves or {}).items():
            if not keys or self._held_node(uuid) is None:
                continue
            trees = {}
            for key, curve in keys.items():
                tree = curve.to_dict()
                if curve._synced is None and curve._stale is not None:
                    tree["stale"] = curve._stale
                trees[key] = tree
            out[uuid] = trees
        return out

    def _load_sources(self, trees) -> None:
        """the sources a file keeps, held again: each valid over the rows
        the file holds, which are never baked on a load"""
        if not trees:
            return
        if not isinstance(trees, dict) or not self._blocks:
            raise ValueError("ClipData curves must be {uuid: {channel: curve}}, of a clip that holds frames")
        for uuid, keys in trees.items():
            node = self._held_node(str(uuid))
            if node is None or not isinstance(keys, dict):
                raise ValueError(f"ClipData curves names {uuid!r}, which is no node of the clip with channels")
            for key, tree in keys.items():
                if isinstance(tree, AnimCurveData):
                    curve, stale = tree.copy(), None
                else:
                    tree  = dict(tree)
                    stale = tree.pop("stale", None)
                    curve = AnimCurveData.from_dict(tree)
                try:
                    place = self._curve_place(node, str(key))
                except KeyError as error:
                    raise ValueError(f"ClipData curves: {error.args[0]}") from None
                curve._tolerance = self._channel_reach(place)
                self._hold_source(node, place, curve)
                if stale is not None:
                    curve._stale = str(stale)
                elif curve._problem() is None:
                    curve._synced = self._channel_rows(node, place)

    def _sources_equal(self, other: "_Clip") -> bool:
        """whether two clips hold the same sources, each as valid as its twin"""
        self._follow()
        other._follow()
        mine   = {uuid: keys for uuid, keys in (self._curves or {}).items() if keys}
        theirs = {uuid: keys for uuid, keys in (other._curves or {}).items() if keys}
        if mine.keys() != theirs.keys():
            return False
        for uuid, keys in mine.items():
            others = theirs[uuid]
            if keys.keys() != others.keys():
                return False
            for key, curve in keys.items():
                if curve != others[key] or (curve._synced is None) != (others[key]._synced is None):
                    return False
        return True

    # --- timebase --- #
    @property
    def frame_count(self) -> int:
        for block in self._blocks.values():
            return int(block.shape[0])
        return 0

    @property
    def frame(self) -> int:
        return self._frame

    @frame.setter
    def frame(self, value: int) -> None:
        self._realign()
        self._bind(value)

    @property
    def start_frame(self):
        """the frame number of the first row, an int where it is whole"""
        numbers = self._frame_numbers
        return self._start_frame if numbers is None else _frame_number(numbers[0])

    @start_frame.setter
    def start_frame(self, value) -> None:
        numbers = self._frame_numbers
        before  = self.start_frame
        if numbers is None:
            self._start_frame = int(value)
        else:
            # every row moves with the first
            self._hold_numbers(numbers + (float(value) - numbers[0]))
        if self._curves and self.start_frame != before:
            # and every key with its row
            self._sources_moved(offset=float(self.start_frame) - float(before))

    @property
    def end_frame(self):
        """the frame number of the last row, an int where it is whole"""
        numbers = self._frame_numbers
        if numbers is None:
            return self._start_frame + self.frame_count - 1
        return _frame_number(numbers[-1])

    @property
    def fps(self) -> float:
        return self._fps

    @fps.setter
    def fps(self, value: float) -> None:
        self._fps = float(value)

    # --- the frame each row sits on, what lies between and beyond --- #
    def _numbers(self) -> np.ndarray:
        """the frame number of each row, (F,) float64, an array of its own"""
        numbers = self._frame_numbers
        if numbers is None:
            return self._start_frame + np.arange(self.frame_count, dtype=np.float64)
        return np.array(numbers, dtype=np.float64)

    def _hold_numbers(self, numbers: np.ndarray) -> None:
        """keeps checked frame numbers, one a row: whole frames one after
        the other as the first frame alone, any others as they are"""
        if _whole_run(numbers):
            self._frame_numbers = None
            if len(numbers):
                self._start_frame = int(numbers[0])
            return
        numbers = np.array(numbers, dtype=np.float64)
        numbers.setflags(write=False)
        self._frame_numbers = numbers
        self._start_frame   = int(np.floor(numbers[0]))

    @property
    def frame_numbers(self) -> np.ndarray:
        """
        The frame number each row sits on, (F,) float64, each above the one
        before it, read only. A clip built from a frame count holds whole
        frames one after the other from ``start_frame``; ``frames=[0, 8,
        24]`` given to the constructor, or an (F,) sequence written here,
        puts the rows on any frames, whole or not. None written here puts
        them back on whole frames from ``start_frame``. What a read between
        two rows gives is ``interpolation``'s to say.
        """
        numbers = self._numbers()
        numbers.setflags(write=False)
        return numbers

    @frame_numbers.setter
    def frame_numbers(self, value) -> None:
        before = self._numbers() if self._curves else None
        if value is None:
            self._frame_numbers = None
        else:
            self._hold_numbers(_row_numbers(value, self.frame_count))
        if before is not None and not np.array_equal(before, self._numbers()):
            # the rows keep their values on other frames: no curve gives them there
            self._follow()
            self._sources_stale("the clip's rows were put on other frame numbers since: the rows play")

    @property
    def interpolation(self) -> str:
        """
        What the clip reads between two rows (:meth:`ClipData.sample`,
        :meth:`ClipData.at`): ``"linear"``, the default, a straight line
        from one row's value to the next's, or ``"step"``, each row held
        until the next. Visibility and a user attribute that holds a whole
        number (a bool, an enum, a long, short, byte or char) hold their row
        either way.
        """
        return self._interpolation

    @interpolation.setter
    def interpolation(self, value: str) -> None:
        self._interpolation = _one_of(value, _INTERPOLATIONS, "interpolation")

    @property
    def rotate_interpolation(self) -> str:
        """
        How ``rotate`` reads between two rows of a linear clip:
        ``"euler"``, the default, each axis on its own, as Maya plays the
        keys of its euler curves, or ``"quaternion"``, along the shorter arc
        between the two rotations, as glTF plays them. ``rotate_axis`` and
        ``joint_orient`` read axis by axis either way.
        """
        return self._rotate_interpolation

    @rotate_interpolation.setter
    def rotate_interpolation(self, value: str) -> None:
        self._rotate_interpolation = _one_of(value, _ROTATE_INTERPOLATIONS, "rotate_interpolation")

    @property
    def pre_infinity(self) -> str:
        """
        What the clip reads before its first row, as Maya names a curve's
        infinity: ``"constant"``, the default, the first row; ``"linear"``,
        the slope of the first two rows carried on; ``"cycle"``, the rows
        again; ``"cycle_relative"``, the rows again, each time from where
        they ended; ``"oscillate"``, the rows backward and forward in turn.
        A period runs from the first row to the last, so the last row of a
        clip that loops repeats its first.
        """
        return self._pre_infinity

    @pre_infinity.setter
    def pre_infinity(self, value: str) -> None:
        self._pre_infinity = _one_of(value, _INFINITIES, "pre_infinity")

    @property
    def post_infinity(self) -> str:
        """what the clip reads after its last row, as :attr:`pre_infinity`
        says before its first"""
        return self._post_infinity

    @post_infinity.setter
    def post_infinity(self, value: str) -> None:
        self._post_infinity = _one_of(value, _INFINITIES, "post_infinity")

    def _timed_as(self, other: "_Clip", span: Optional[slice] = None) -> None:
        """takes the time ``other`` keeps: what lies between and beyond its
        rows, and the frame number of each row, of the rows ``span`` picks
        of it when given (:func:`_picked_numbers`)"""
        for name in self._TIME_DEFAULTS:
            if name != "_frame_numbers":
                setattr(self, name, getattr(other, name))
        numbers = other._frame_numbers
        if span is None:
            self._frame_numbers = numbers
            self._start_frame   = other._start_frame
            return
        start, _, step = span.indices(other.frame_count)
        plain  = numbers is None and abs(step) == 1
        picked = None if plain else _picked_numbers(other._numbers(), span)
        if picked is None or not len(picked):
            self._frame_numbers = None
            self._start_frame   = other._start_frame + (start if numbers is None else 0)
        else:
            self._hold_numbers(picked)

    def _read_between(self, asked: np.ndarray) -> tuple:
        """
        The clip read on each frame number of ``asked``, (Q,) rising:
        ``(blocks, visible, user_keys)`` as the clip holds its own, Q rows
        each, arrays of their own. A frame reads where :func:`_rows_at`
        says: on a row, that row bit for bit; between two rows by
        ``interpolation``, rotate by ``rotate_interpolation``; before the
        first row and after the last by ``pre_infinity`` and
        ``post_infinity``. Visibility and a whole number user attribute
        hold the row at or before the frame. A relative cycle shifts every
        number it carries on, a whole number user attribute too, and leaves
        a visibility, a bool and an enum as they are.
        """
        self._realign()
        if not self._blocks:
            raise ValueError("the clip holds no frames")
        self._settle()
        left, right, weight, periods = _rows_at(self._numbers(), asked, self._pre_infinity, self._post_infinity)
        held   = self._interpolation == "step"
        arcs   = self._rotate_interpolation == "quaternion" and not held
        blocks = {}
        for channel, block in self._blocks.items():
            if channel == "_rotate" and arcs:
                orders = np.array([node.rotate_order for node in self.list], dtype=int)
                rows   = _turned_between(block, orders, left, right, weight)
            else:
                rows = _between(block, left, right, weight, held=held)
            blocks[channel] = _shifted(rows, block, periods)

        place     = self._column_place()
        user_keys = {}
        for uuid, keys in self._user_keys.items():
            column = place.get(uuid)
            attrs  = self.list[column].user_defined_attributes if column is not None and column < len(self.list) else {}
            for name, rows in keys.items():
                kind = _user_attr_type(attrs[name]) if name in attrs else None
                read = _between(rows, left, right, weight, held=held or kind in _HELD_TYPES)
                if kind not in ("bool", "enum"):
                    read = _shifted(read, rows, periods)
                user_keys.setdefault(uuid, {})[name] = read

        shown = None if self._visible is None else _between(self._visible, left, right, weight, held=True)
        if self._curves or self._lender is not None:
            shown = self._read_sources(asked, blocks, shown, user_keys)
        return blocks, shown, user_keys

    def _sampled(self, asked) -> "ClipData":
        """a clip of its own with a row on each frame number of ``asked``,
        each read off this one (:meth:`_read_between`). It keeps the nodes,
        the rate, the take's name and what this clip reads between and
        beyond its rows"""
        asked = _row_numbers(asked)
        if not len(asked):
            raise ValueError("a clip is read on at least one frame")
        blocks, shown, user_keys = self._read_between(asked)

        new            = self.__class__(self, start_frame=self._start_frame, fps=self._fps)
        new._blocks    = blocks
        new._animated  = {c: np.array(k) for c, k in self._animated.items()}
        new._user_keys = user_keys
        new._columns   = list(self._columns)
        new._take      = self._take
        new._visible   = shown
        new._timed_as(self)
        new._hold_numbers(asked)
        new._bind(0)
        if self._curves:
            # the curves the rows were read off, where they still give them
            numbers = self._numbers()
            new._take_sources(self, past=asked[(asked < numbers[0]) | (asked > numbers[-1])])
        return new

    @property
    def frames(self) -> _FrameAxis:
        self._realign()
        return _FrameAxis(self)

    @frames.setter
    def frames(self, value) -> None:
        # ``clip.frames -= pose`` solves every frame in place and hands the
        # axis back to be assigned here: nothing is left to do
        if not (isinstance(value, _FrameAxis) and value._clip is self and value._uuids is None):
            raise AttributeError(
                "clip.frames is not assigned; write through it, eg: "
                "clip.frames[:] = other or clip.frames.rotate = values"
            )

    # --- take --- #
    @property
    def take(self) -> str:
        """the name of the take the clip holds, "" when built by hand

        The loaders set it: an FBX animation stack's name, a blank one (empty
        or whitespace only) ``Take 001``, ``Take 002`` ... by its position; a
        glTF animation's name, a blank or missing one ``animation<i>``; a name
        two takes of one file share told apart as ``ClipList.load_fbx`` tells
        them apart. Saved as
        ``take``, and left out of a save where it is "". A copy, a cut of
        frames, :meth:`get_delta` and :meth:`add_delta` keep it.
        """
        return self._take

    @take.setter
    def take(self, value: str) -> None:
        self._take = _take_name(value)

    # --- construction --- #
    @classmethod
    def from_poses(cls, poses, start_frame: int = 0, fps: float = 24.0, frames=None) -> "ClipData":
        """builds a clip from a sequence of HierarchyData poses

        The nodes are copies of the first pose's, and every pose pairs with
        them by position. Each pose is read once, straight into the blocks,
        and the nodes are bound once, to frame 0. ``frames`` gives each pose
        its frame number, one a pose, each above the one before it; without
        it the poses sit on whole frames from ``start_frame``.
        """
        # a pose given as an iterator of nodes is read as a list
        poses = [pose if isinstance(pose, DataList) else list(pose) for pose in poses]
        if not poses:
            raise ValueError("from_poses needs at least one pose")

        clip     = cls(poses[0], start_frame=start_frame, fps=fps)
        count    = len(clip)
        channels = cls.FRAMED_CHANNELS
        blocks   = {c: np.empty((len(poses), count, 3), dtype=float) for c in channels}

        for i, pose in enumerate(poses):
            for channel, values in _FrameAxis._pose_rows(pose, count, channels).items():
                blocks[channel][i] = values

        clip._blocks    = blocks
        clip._animated  = {c: np.ones(count, dtype=bool) for c in channels}
        clip._user_keys = {}
        clip._columns   = [node.uuid for node in clip.list]
        clip._bind(0)
        if frames is not None:
            clip._hold_numbers(_row_numbers(frames, len(poses)))
        return clip

    @classmethod
    def _adopt(
        cls, hierarchy: HierarchyData, frames: int, start_frame: int, fps: float
    ) -> "ClipData":
        """a clip of ``frames`` frames over the very nodes of ``hierarchy``,
        which is left empty

        The constructor copies every node, so a clip never takes a caller's
        rig. A hierarchy built only to become a clip -- a delta's working
        copy -- is handed over instead of being copied a second time.
        """
        clip              = cls.__new__(cls)
        clip._blocks      = {}
        clip._animated    = {}
        clip._user_keys   = {}
        clip._columns     = []
        clip._frame       = 0
        clip._start_frame = int(start_frame)
        clip._fps         = float(fps)
        clip._take        = ""
        clip.list         = hierarchy.list
        hierarchy.list    = []
        for node in clip.list:
            node._hierarchy = clip

        clip._allocate(int(frames))
        return clip

    def _rooted_copy(self) -> "ClipData":
        """a copy in which a node whose parent the clip lacks is a root

        What an owned copy of a selection does, so what the single pose
        algebra starts from: a delta taken off a clip of part of a rig makes
        such a node a root. A copy's nodes join it as any node joins a
        hierarchy, so the copy is one already. It holds no rest pose: what
        the algebra builds on it is new animation, which the file's rest
        pose does not describe.
        """
        return self._copy_frames(sources=False)

    # --- pose algebra --- #
    @staticmethod
    def _pose_world(nodes) -> np.ndarray:
        """``(n, 4, 4)`` world matrices of ``nodes`` at the pose they hold,
        each owning hierarchy evaluated once (:func:`_pose_matrices`)"""
        return _pose_matrices(nodes)[1]

    def _operand(self, other, nodes, world: bool = True) -> dict:
        """every frame of ``nodes``, taken from ``other``

        ``other`` is either a clip of the same length, or its frame axis,
        paired frame for frame, or one pose for every frame of this clip: a
        hierarchy, a clip of one frame or none, or a selection or view --
        even one of this clip, read at the frame it is bound to. Against a
        clip of one frame, a longer clip is read at its bound frame too.
        ``nodes`` are the nodes to read, in order: other's own, or copies of
        them, so a clip finds their columns by uuid. Returns the framed channels as ``(F, n, 3)`` blocks and,
        with ``world``, the ``(F, n, 4, 4)`` world matrices: a clip's from
        one evaluation of every frame, a pose's from one of the pose
        (:meth:`_pose_world`). A pose is read once, with a frame axis of 1
        rather than F that broadcasts against the frames, so whatever is
        built from it alone is built once.
        """
        frames = self.frame_count
        other, _ = _framed_operand(other)

        # a selection of a clip's nodes is read from the clip it selects
        other  = other._owner if isinstance(other, _ClipView) else other
        framed = isinstance(other, _Clip) and other.frame_count > 1 and frames > 1
        if framed:
            if other.frame_count != frames:
                raise ValueError(
                    f"clips hold {frames} and {other.frame_count} frames"
                )

            other._realign()
            place = {uuid: j for j, uuid in enumerate(other._columns)}
            cols  = [place[node.uuid] for node in nodes]
            out   = {c: other._blocks[c][:, cols] for c in self.FRAMED_CHANNELS}
            if world:
                out["world"] = other.frames.world_matrix[:, cols]
            return out

        # one pose: read once, as a single frame
        count = len(nodes)
        out   = {}
        for channel in self.FRAMED_CHANNELS:
            pose         = np.array([getattr(n, channel) for n in nodes], dtype=float)
            out[channel] = pose.reshape(1, count, 3)
        if world:
            out["world"] = self._pose_world(nodes)[None]
        return out

    def get_delta(self, other, by: str = "index", translate: bool = True) -> "ClipData":
        """The delta of every frame against ``other``, as a clip.

        ``other`` is either one pose, compared against every frame, or another
        clip of the same length, or its frame axis, compared frame for frame.
        A selection or view, even one of this clip, is one pose, read at the
        frame it is bound to; so is a clip of one frame or none. This clip
        holding one frame or none is one pose too, and is compared against
        every frame of a longer clip, as ``pose.get_delta(clip.frames)``.
        Every frame is solved at once, and ``other`` keeps its current frame.
        Rotate is rebuilt from matrices, so each paired node's rotate curve
        goes through ``euler_filter`` with its rotate order, frame 0 kept as
        solved. Both record one axis system and unit, or ValueError is
        raised, as :meth:`HierarchyData.get_delta` says.
        """
        other, _ = _framed_operand(other)
        if self.frame_count < 2 and isinstance(other, _Clip) and other.frame_count > 1:
            return TransformList.get_delta(self, other.frames, by=by, translate=translate)

        if not self._blocks:
            return HierarchyData.get_delta(self, other, by=by, translate=translate)

        clip = self._rooted_copy()
        clip._subtract_all_frames(other, by=by, translate=translate)
        clip._bind(0)
        return clip

    def _subtract_all_frames(self, other, by: str, translate: bool) -> None:
        """:meth:`HierarchyData.__isub__` on every frame at once, in place.

        ``__isub__`` reads only world matrices, scales, shears and the segment
        scale compensate flags, and writes each node on its own -- no node
        solves against another -- so every frame of every node is one batched
        solve. The steps follow ``__isub__`` and the
        ``TransformData.quaternion`` setter it writes through, so the
        channels match a frame by frame solve to rounding. That solve picks
        each frame's euler branch on its own, so the rebuilt rotate curves
        then go through ``euler_filter`` with each node's rotate order,
        frame 0 kept. Nodes left out of the pairing keep their channels.
        Everything is read before anything is written; the caller rebinds.
        """
        self._realign()
        frames = self.frame_count

        nodes_self, nodes_other, parents = self._matched_subset(other, by=by)
        count      = len(nodes_self)
        mine       = self._operand(self, nodes_self)
        theirs     = self._operand(other, nodes_other)
        orders     = np.array([n.rotate_order for n in nodes_self], dtype=int)
        compensate = np.array([bool(n.segment_scale_compensate) for n in nodes_self])

        # scale: additive delta around 1, divided by the parent's delta for
        # segment-scale-compensated joints (the inverse of __iadd__)
        base              = 1 + (mine["_scale"] - theirs["_scale"])
        scale             = base.copy()
        divided           = compensate & (parents > -1)
        scale[:, divided] = base[:, divided] / base[:, parents[divided]]

        # rotate: the frame offset F where `W_self == F * W_other`, written
        # through the quaternion setter: the chain is RO * R * JO, solved for R
        shape = (frames, count, 4, 4)
        flat  = (frames * count, 4, 4)
        offset = local_matrix(
            _rotation(mine["world"]).reshape(flat),
            np.broadcast_to(_rotation(theirs["world"]), shape).reshape(flat),
        )
        M      = quaternion_to_matrix(matrix_to_quaternion(offset)).reshape(shape)
        RO     = _euler_matrices(mine["_rotate_axis"], None)
        JO     = _euler_matrices(mine["_joint_orient"], None)
        L      = local_matrix((np.linalg.inv(RO) @ M).reshape(flat), JO.reshape(flat))
        rotate = _matrices_to_euler(L.reshape(shape), orders)

        # each frame picked its euler branch on its own
        rotate = _filtered(rotate, orders)

        place  = {uuid: j for j, uuid in enumerate(self._columns)}
        cols   = [place[node.uuid] for node in nodes_self]

        # the paired columns take the solved scale and rotate
        self._blocks["_scale"][:, cols]  = scale
        self._blocks["_rotate"][:, cols] = rotate
        self._blocks["_shear"][:, cols]  = mine["_shear"] - theirs["_shear"]

        # translate: a world-space offset; with `translate` off this clip's
        # own bone offsets stay, for add_delta to reuse
        if translate:
            self._blocks["_translate"][:, cols] = (
                mine["world"][..., 3, :3] - theirs["world"][..., 3, :3]
            )

    def add_delta(self, delta, by: str = "index", translate: bool = True) -> "ClipData":
        """Every frame with ``delta`` applied, as a clip.

        ``delta`` is either one delta applied to every frame -- the retarget
        case, where the offset is fixed to the bone -- or a clip of deltas of
        the same length, or its frame axis, paired frame for frame. A
        selection or view, even one of this clip, is one delta, read at the
        frame it is bound to; so is a clip of one frame or none. This clip
        holding one frame or none is one pose, posed by every delta of a
        longer clip of them, as ``pose.add_delta(deltas.frames)``. Every
        frame is solved at once, and a clip of deltas keeps its current
        frame. Rotate is rebuilt from matrices, so each paired node's rotate
        curve goes through ``euler_filter`` with its rotate order, frame 0
        kept as solved. Both record one axis system and unit, or ValueError
        is raised, as :meth:`HierarchyData.add_delta` says.
        """
        delta, _ = _framed_operand(delta)
        if self.frame_count < 2 and isinstance(delta, _Clip) and delta.frame_count > 1:
            return TransformList.add_delta(self, delta.frames, by=by, translate=translate)

        if not self._blocks:
            return HierarchyData.add_delta(self, delta, by=by, translate=translate)

        return self._add_delta_all_frames(delta, by=by, translate=translate)

    def _add_delta_all_frames(self, delta, by: str, translate: bool) -> "ClipData":
        """:meth:`HierarchyData.add_delta` against every frame, vectorised.

        The result is built from the delta, as ``HierarchyData.add_delta``
        is, on this clip's timebase; :meth:`_add_solve` poses it by this
        clip. A clip of deltas brings one delta per frame. A single delta is
        read once, so what is built from it alone -- its orientation
        offsets, rotate axes and joint orients -- is built once and
        broadcast over the frames.
        """
        self._realign()
        frames = self.frame_count

        # the result is built from the delta, as HierarchyData.add_delta is
        new   = delta._owned_copy()
        nodes = list(new.list)

        # the delta's channels: one row per frame for a clip of deltas, one
        # row for a single delta, which broadcasts against the frames
        d = self._operand(delta, nodes, world=False)
        scale, rotate, offset, shear = self._add_solve(new, d, self, by, translate)

        # the result takes over `new`, which nothing else holds, rather than
        # copying every node of it a second time
        clip       = _Clip._adopt(new, frames, self._start_frame, self._fps)
        clip._take = self._take
        clip._timed_as(self)

        # block columns belong to uuids; line the solved rows up through them
        # rather than trusting the clip to keep `new`'s order
        place = {uuid: j for j, uuid in enumerate(clip._columns)}
        cols  = [place[node.uuid] for node in nodes]

        # the solved channels, and the delta's own orientation channels
        clip._blocks["_scale"][:, cols]        = scale
        clip._blocks["_rotate"][:, cols]       = rotate
        clip._blocks["_translate"][:, cols]    = offset
        clip._blocks["_rotate_axis"][:, cols]  = d["_rotate_axis"]
        clip._blocks["_joint_orient"][:, cols] = d["_joint_orient"]
        clip._blocks["_shear"][:, cols]        = shear
        clip._bind(0)
        return clip

    def _add_all_frames(self, source, by: str, translate: bool) -> None:
        """:meth:`HierarchyData.__iadd__` on every frame at once, in place.

        This clip holds the deltas and ``source`` is what they pose: one
        pose, or a clip of the same length, solved by :meth:`_add_solve`.
        Nodes the pairing leaves out keep their channels. Everything is read
        before anything is written; the caller rebinds.
        """
        self._realign()
        blocks = self._blocks
        scale, rotate, offset, shear = self._add_solve(self, blocks, source, by, translate)

        blocks["_scale"][...]     = scale
        blocks["_shear"][...]     = shear
        blocks["_rotate"][...]    = rotate
        blocks["_translate"][...] = offset

    def _add_solve(self, deltas, d: dict, source, by: str, translate: bool) -> tuple:
        """every frame of the deltas ``deltas`` holds, posed by ``source``

        ``d`` holds the deltas' framed channels in ``deltas``' order, one row
        per frame of this clip or one row for every frame; ``source`` is one
        pose, read once, or a clip of this clip's length. Frame by frame,
        ``HierarchyData.__iadd__`` copies the whole rig and solves it node by
        node. Here the same algebra -- step for step, so the channels come
        out the same to rounding -- runs once per level of the deltas'
        hierarchy, batched over the frame axis and the level's nodes: the
        source's world matrices come from one evaluation, and a level solves
        against the final world matrices of the level above. That solve
        picks each frame's euler branch on its own, so the rebuilt rotate
        curves then go through ``euler_filter`` with each node's rotate
        order, frame 0 kept. Returns the ``(F, N, 3)`` scale, rotate,
        translate and shear in ``deltas``' order, a paired node's shear the
        source's plus its delta's; a node the pairing leaves out holds its
        delta's own channels, as it does per frame.
        """
        frames = self.frame_count

        nodes_new, nodes_source, pairing_parents = deltas._matched_subset(source, by=by)

        nodes   = list(deltas.list)
        count   = len(nodes)
        parents = self._parent_indices(nodes)
        row     = {id(node): i for i, node in enumerate(nodes)}

        # rows[k]: the node at pairing position k; paired[i]: node i's place
        # in the pairing, -1 when unpaired
        rows         = np.array([row[id(node)] for node in nodes_new], dtype=int)
        paired       = np.full(count, -1, dtype=int)
        paired[rows] = np.arange(len(rows))

        orders       = np.array([n.rotate_order for n in nodes], dtype=int)
        compensate   = np.array([bool(n.segment_scale_compensate) for n in nodes])
        RO           = _euler_matrices(d["_rotate_axis"], None)  # (F or 1, N, 4, 4)
        RO_inverse   = np.linalg.inv(RO)
        JO           = _euler_matrices(d["_joint_orient"], None)
        R            = _euler_matrices(d["_rotate"][:, rows], orders[rows])

        # F: each paired node's orientation chain RO * R * JO, through a
        # quaternion as TransformData.quaternion reads it
        chain = RO[:, rows] @ R @ JO[:, rows]
        f_delta = quaternion_to_matrix(
            matrix_to_quaternion(chain.reshape(-1, 4, 4))
        ).reshape(chain.shape)

        # scale: the uncompensated base delta, rebuilt over the pairing as
        # HierarchyData.__iadd__ does, then offset by the source scale
        s_pair     = d["_scale"][:, rows]
        base_delta = s_pair.copy()
        for k in self._parent_first_order(pairing_parents):
            if compensate[rows[k]] and pairing_parents[k] > -1:
                base_delta[:, k] = s_pair[:, k] * base_delta[:, pairing_parents[k]]

        # the source in pairing order: one row per frame for a clip, one row
        # for a single pose, which broadcasts against the frames below
        src      = self._operand(source, nodes_source)
        w_source = src["world"]   # (F or 1, P, 4, 4)
        s_source = src["_scale"]  # (F or 1, P, 3)
        h_source = src["_shear"]  # (F or 1, P, 3)

        # output blocks, seeded with the delta's channels for the unpaired nodes
        shape  = (frames, count, 3)
        scale  = np.array(np.broadcast_to(d["_scale"], shape))
        rotate = np.array(np.broadcast_to(d["_rotate"], shape))
        offset = np.array(np.broadcast_to(d["_translate"], shape))
        shear  = np.array(np.broadcast_to(d["_shear"], shape))
        world  = np.empty((frames, count, 4, 4), dtype=float)

        # one level of the deltas' hierarchy at a time, every node of it
        # together, against the final world matrices of the level above.
        # `parents` covers all of `deltas`, so its depths are the owning
        # hierarchy's: the order HierarchyData.__iadd__ solves in
        depth = _chain_depths(parents)
        for level in range(int(depth.max()) + 1):
            idx    = np.flatnonzero(depth == level)
            above  = parents[idx]
            rooted = above > -1

            parent_world            = np.empty((frames, len(idx), 4, 4), dtype=float)
            parent_world[:]         = np.eye(4)
            parent_world[:, rooted] = world[:, above[rooted]]

            # i: the level's paired nodes, k: their places in the pairing
            solved = paired[idx] > -1
            if solved.any():
                i    = idx[solved]
                k    = paired[i]
                many = (frames, len(i), 4, 4)
                flat = (frames * len(i), 4, 4)

                # target world: the source orientation carried into this rig's
                # frame by F, at the source position plus the stored offset.
                # A pose is laid out frame by frame as a clip's world is: a
                # copy of a broadcast keeps the frame axis innermost, and
                # sums over it round differently
                w_other = np.ascontiguousarray(np.broadcast_to(w_source[:, k], many))
                offsets = np.ascontiguousarray(np.broadcast_to(f_delta[:, k], many))
                target = matrix_multiply(
                    offsets.reshape(flat), _rotation(w_other).reshape(flat)
                ).reshape(many)
                if translate:
                    target[..., 3, :3] = w_other[..., 3, :3] + d["_translate"][:, i]

                # a true inverse: a scaled parent's world is not orthogonal
                local = target @ np.linalg.inv(parent_world[:, solved])

                # TransformData.quaternion's setter, step for step: the chain
                # is RO * R * JO, solved for the pure rotate R
                Q      = matrix_to_quaternion(_rotation(local).reshape(flat))
                M      = quaternion_to_matrix(Q).reshape(many)
                orient = np.ascontiguousarray(np.broadcast_to(JO[:, i], many))
                L = local_matrix(
                    (RO_inverse[:, i] @ M).reshape(flat), orient.reshape(flat)
                )
                rotate[:, i] = _matrices_to_euler(L.reshape(many), orders[i])
                scale[:, i]  = s_source[:, k] - 1 + base_delta[:, k]
                shear[:, i]  = h_source[:, k] + d["_shear"][:, i]
                if translate:
                    offset[:, i] = local[..., 3, :3]

            # the level's world for the children below it, factor for factor
            # S * Sh * RO * R * JO * IS * T as TransformData.matrix composes it
            inverse                 = np.ones((frames, len(idx), 3))
            compensated             = rooted & compensate[idx]
            inverse[:, compensated] = scale[:, above[compensated]]

            local_world = (
                _scale_shears(scale[:, idx], shear[:, idx])
                @ RO[:, idx]
                @ _euler_matrices(rotate[:, idx], orders[idx])
                @ JO[:, idx]
                @ _diagonal(1.0 / inverse)
                @ _translation(offset[:, idx])
            )
            world[:, idx] = local_world @ parent_world

        # each frame picked its euler branch on its own; the levels below
        # were solved under the rotate as solved, as they are frame by frame
        rotate[:, rows] = _filtered(rotate[:, rows], orders[rows])
        return scale, rotate, offset, shear

    # --- serialization --- #
    def _subclip(self, span: slice, sources: Optional[str] = None) -> "ClipData":
        """a new clip holding only the frames in ``span``

        The cut always copies. A plain stride would give a numpy view but a
        negative one would not, and a result that sometimes writes back
        through to the parent is worse than one that never does. The cut
        holds a copy of the rest pose, which every frame of the file shares.

        ``sources`` says what becomes of the curves the rows are baked
        from, which play the frames of a cut that runs forward as they
        play the clip's: ``"copy"`` gives the cut its own, ``"lend"``
        lets it read this clip's, for a cut made to be read and let go,
        and None, the default, leaves them out, as a cut that runs
        backward always does.
        """
        self._realign()
        first = span.indices(self.frame_count)[0]

        # the clip itself, not its list: its record is the clip's, whoever
        # owns a node it lists
        new = self.__class__(
            self, start_frame=self._start_frame + first, fps=self._fps
        )
        self._settle()
        new._blocks   = {c: np.array(b[span]) for c, b in self._blocks.items()}
        new._animated = {c: np.array(k) for c, k in self._animated.items()}
        new._user_keys = {
            uuid: {name: np.array(rows[span]) for name, rows in keys.items()} for uuid, keys in self._user_keys.items()
        }
        new._columns = list(self._columns)
        new._take    = self._take
        new._visible = None if self._visible is None else np.array(self._visible[span])
        new._timed_as(self, span)
        new._bind(0)
        if sources and self._curves and span.indices(self.frame_count)[2] > 0:
            if sources == "lend":
                new._lender = self
            else:
                new._take_sources(self)
        return new

    def copy(self) -> "ClipData":
        return self._copy_frames()

    def _copy_frames(self, sources: bool = True) -> "ClipData":
        """a copy of the nodes, the timebase, every frame and the record of
        the axes and unit, with no rest pose; with ``sources`` the curves
        its rows are baked from too, each a copy"""
        self._realign()
        # the clip itself, not its list, as a cut of frames
        new = self.__class__(self, start_frame=self._start_frame, fps=self._fps)
        self._settle()
        new._blocks   = {c: b.copy() for c, b in self._blocks.items()}
        new._animated = {c: np.array(k) for c, k in self._animated.items()}
        new._user_keys = {
            uuid: {name: np.array(rows) for name, rows in keys.items()} for uuid, keys in self._user_keys.items()
        }
        # the blocks are installed behind __init__, so the column list has to
        # come with them: a copy left claiming no columns would have its next
        # realign reseed every frame from the one pose the nodes are bound to
        new._columns = list(self._columns)
        new._take    = self._take
        new._visible = None if self._visible is None else self._visible.copy()
        new._timed_as(self)
        new._bind(self._frame)
        if sources and self._curves:
            new._take_sources(self)
        return new

    def _shown(self) -> np.ndarray:
        """(F, N) bool, each node's visibility on each frame"""
        self._realign()
        if self._visible is not None:
            return self._visible.copy()
        shown = np.array([node.visibility for node in self.list], dtype=bool)
        return np.repeat(shown[None], self.frame_count, axis=0)

    def _show(self, shown) -> None:
        """each node's visibility on each frame, (F, N) bool: held frame by
        frame where a node's changes along the frames, else as the node's own"""
        self._realign()
        shown = np.array(shown, dtype=bool).reshape(self.frame_count, len(self.list))
        if not len(shown) or np.all(shown == shown[:1]):
            self._visible = None
            for node, value in zip(self.list, shown[0].tolist() if len(shown) else ()):
                node.__dict__["_visibility"] = value
            if self._live:
                self._refresh_live()
            return
        self._visible = shown
        self._bind(self._frame)

    def _shown_everywhere(self, node, value: bool) -> None:
        """``node``'s visibility ``value`` on every frame"""
        self._realign()
        column = self._column_place().get(node.uuid)
        if column is not None and self._visible is not None:
            shown                        = self._visible.copy()
            shown[:, column]             = value
            node.__dict__["_visibility"] = value
            self._show(shown)
        if self._curves and node.uuid in self._curves:
            self._follow((node.uuid,), realign=False)

    def __deepcopy__(self, memo):
        # the blocks, columns and bound frame come only through copy()
        new            = self.copy()
        memo[id(self)] = new
        return new

    @classmethod
    def load_glb(
        cls,
        filename:     str,
        scale_factor: float = 100.0,
        animation:    int   = 0,
        fps:          float = 24.0,
        start_frame:  int   = 0,
    ) -> "ClipData":
        """builds a clip from a glb's animation

        glTF keys every property on its own timeline and stores rotation as
        quaternions, so there are no frames to read: the samplers are
        resampled onto a uniform grid at ``fps`` and converted once per
        frame. That conversion picks an euler branch per frame, so the
        result goes through ``euler_filter``.

        The grid starts on the earliest key of the channels read. Keys on
        whole frames give exactly that many frames, both ends included --
        keys at frames 0 and 24 give 25 -- although glTF stores key times
        as float32 seconds, a hair off the frames: a span within one
        float32 spacing of a whole number of frames, the spacing taken at
        the larger in size of the first and last key times (the last key's
        for any clip from 0 on), counts as that number. On a clip of two
        frames or more, when the last key sits a hair after the last frame,
        that frame is sampled on the key itself, so a held (STEP) last key
        still shows, unless a held channel's own key sits exactly on that
        frame, which then keeps it. A last key further between frames adds
        the frame after it. Either way a clip of two frames or more ends on
        or past its last key, so the tail of the animation is inside the
        grid, save a held key a hair after a key of its channel exactly on
        the last frame: that key shows on no frame. Keys all within one
        float32 spacing of each other give one frame, on the earliest key.

        A held (STEP) key shows from the frame it was keyed for. float32
        can store it a hair after that frame's time, so a key up to one
        float32 spacing after a frame, the spacing taken at the key's own
        time, counts as on that frame, and of two keys on one frame that
        way the later shows. A key exactly on a frame keeps it, the last
        frame too, though a second key sits a spacing after it, so a one
        frame clip of two such keys shows the first. Exactly on a frame
        means on the grid's time rounded to float32, whichever side of that
        time float32 put the key: float32 stores a third of the frame times
        at 24 fps a hair early, frame 5 as 0.2083333284 s for
        0.2083333333 s, and such a key keeps its frame too. The grid starts
        on the earliest key's float32 time; when that time rounded up and a
        key's own time rounded down, the key can sit half a spacing or more
        before the grid's frame, off its float32 value, and a second key a
        spacing after it, on that value, then shows there: 14 of 1,621
        generated test files hold such a pair, the key 0.5 to 0.93 of its
        spacings before the frame. The grid's first key is float32 too, so
        a key truly between frames is taken in up to about two spacings
        after a frame: in clips up to 40 minutes in, 0.01 frame after one
        at 60 fps from 17 minutes in and at any rate from 34, never 0.03
        frame or more. An exporter that computes key times in float32
        arithmetic can store a key more than a spacing after its frame, so
        such a held key can still show a frame late, as such a span can
        still count a frame long. A key further after a frame, half a frame
        say, shows from the next frame on. Linear and cubic channels are
        read at the frames' times as they are, with no snap, their last
        frame on the last key as above.

        A file with no animation gives a one frame clip rather than an
        error -- it is an accurate reading of a rig that does not move.
        A channel on a node the rig does not read, such as a mesh, animates
        nothing, even when a joint shares that node's name.
        """
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")

        if GLTF2 is None:
            raise ImportError("pygltflib not found")

        # one parse, for the rig and the take
        model = load_model(os.path.expanduser(filename))
        rig, _ = _glb_rig(HierarchyData, model, scale_factor)

        animations = model.animations or []
        if animation and not -len(animations) <= animation < len(animations):
            raise IndexError(
                f"animation {animation} out of range, the file holds {len(animations)}"
            )

        column = _glb_columns(model, rig, filename)

        # the clip is named as ClipList.load_glb names the take
        take = ""
        if animations:
            raw  = [x.name or "" for x in animations]
            take = _take_names(raw, read=[animation % len(animations)], blank=_blank_animation)[animation]

        return _glb_take_clip(cls, model, rig, column, animations, animation, scale_factor, fps, start_frame, take)

    @classmethod
    def load_fbx(cls, filename, verbose: bool = True) -> "ClipData":
        """the active take of an fbx file over every node, as
        ``cgmath.formats.load_fbx`` reads the file's takes
        (``ClipList.load_fbx`` gives them all), the meshes and skins left
        out; ValueError for a file holding no take; ``verbose`` False
        silences the read's warnings"""
        from cgmath.formats._load import load_takes

        clips = load_takes(filename, verbose)
        if clips is None:
            raise ValueError(f"{filename} holds no take")
        active = clips.active
        return active._engine if isinstance(active, _Part) else active

    def save_fbx(self, filename, as_ascii=False):
        """the clip written as one take, as ``cgmath.formats.save_fbx(filename,
        clip=clip)`` writes it; a clip of no frame writes its nodes alone"""
        if not self.frame_count:
            skeleton = HierarchyData(node.copy() for node in self)
            _save_fbx(filename, skeleton, as_ascii=as_ascii)
            return
        _save_fbx(filename, clip=self, as_ascii=as_ascii)

    @classmethod
    def _channel_name(cls, channel: str) -> str:
        """a framed channel as a file and an error name it: its property's name"""
        return cls.DATA_LIST_CLASS._saved_names()[0].get(channel, channel)

    def to_dict(self) -> dict:
        # the saved block columns follow the saved node order, and the
        # layout is brought up to date
        self._settle()
        tree  = super().to_dict()
        keyed = tree.get("animated")
        if isinstance(keyed, dict):
            # as the shear block, a shear all zero leaves its layout out
            tree["animated"] = {
                self._channel_name(c): np.array(k, dtype=bool)
                for c, k in keyed.items()
                if c != "_shear" or np.any(self._blocks.get(c, 0.0))
            }
        blocks = tree.get("blocks")
        if isinstance(blocks, dict):
            # a shear block all zero is left out, as a node leaves a zero
            # shear out: a clip holding no shear saves as it always has
            tree["blocks"] = {
                self._channel_name(c): block
                for c, block in blocks.items()
                if c != "_shear" or np.any(self._blocks[c])
            }
            # visibility held frame by frame, (F, N) bool, beside them
            if self._visible is not None:
                tree["blocks"]["visibility"] = self._visible.copy()
        # a clip with no take name saves as one did before it had any
        if tree.get("take", None) == "":
            del tree["take"]
        # and so does one with a row on every frame, linear between them and
        # constant beyond: the time fields are saved where they say otherwise
        names = type(self)._saved_names()[0]
        for field, default in self._TIME_DEFAULTS.items():
            key = names.get(field, field)
            if key in tree and (tree[key] is None or (isinstance(tree[key], str) and tree[key] == default)):
                del tree[key]
        # and so does one no curve is the source of: "curves" names the
        # curves its rows are baked from, {uuid: {channel: curve}}
        curves = self._saved_sources()
        if curves:
            tree["curves"] = curves
        return tree

    @classmethod
    def _from_state(cls, data: dict) -> "ClipData":
        # each channel back to its field's own name, "translate" to
        # "_translate"; the blocks hold only numbers: one array each now,
        # rather than a walk over every json row looking for objects to rebuild
        # a file saved while a clip had a current frame names it: read past
        data.pop("frame", None)
        data.pop("_frame", None)
        blocks = data.get("_blocks")
        if isinstance(blocks, dict):
            blocks = cls.DATA_LIST_CLASS._as_fields(blocks, "the blocks")
            arrays = {}
            for channel, block in blocks.items():
                try:
                    arrays[channel] = np.asarray(block, dtype=None if channel == "_visibility" else np.float64)
                except (TypeError, ValueError):
                    arrays[channel] = block  # _post_load names what is wrong with it
            data["_blocks"] = arrays
        keyed = data.get("_animated")
        if isinstance(keyed, dict):
            data["_animated"] = cls.DATA_LIST_CLASS._as_fields(keyed, "the layout")
        # the curves the rows are baked from are held once the rows are
        curves = data.pop("curves", None)
        clip   = super()._from_state(data)
        clip._load_sources(curves)
        return clip

    def _post_load(self) -> None:
        """
        Checks the loaded blocks and binds the nodes to the saved frame. A
        node's channels are views of one row of the blocks, which no file
        keeps, so they are rebound here. A file with no shear block holds
        none: to_dict leaves an all zero one out, and a file older than
        shear never had one, so it comes back as zeros.

        Raises
        ------
        ValueError
            The blocks are not one (F, N, 3) array per framed channel, all
            of the same F, N the node count; shear alone may be missing.
        TypeError
            The rest pose is not a :class:`HierarchyData`, or is a clip.
        """
        super()._post_load()

        # a channel is named as a file names it: "translate"; visibility
        # held frame by frame is no framed channel
        count  = len(self.list)
        blocks = {}
        held   = dict(self._blocks or {})
        shown  = held.pop("_visibility", None)
        for channel, block in held.items():
            name = self._channel_name(channel)
            if channel not in self.FRAMED_CHANNELS:
                raise ValueError(f"ClipData has no framed channel {name!r}")

            try:
                block = np.asarray(block, dtype=np.float64)
            except (TypeError, ValueError):
                raise ValueError(
                    f"ClipData block {name} must have shape (F, {count}, 3), "
                    f"got rows of different lengths"
                ) from None
            if block.size == 0 and block.ndim:
                # json keeps no shape for an empty row: (F, 0) is (F, 0, 3)
                block = block.reshape(len(block), 0, 3)
            if block.ndim != 3 or not len(block) or block.shape[1:] != (count, 3):
                raise ValueError(
                    f"ClipData block {name} must have shape (F, {count}, 3) "
                    f"with F at least 1, got {block.shape}"
                )
            blocks[channel] = block

        if blocks and "_shear" not in blocks:
            first            = next(iter(blocks.values()))
            blocks["_shear"] = np.zeros(first.shape, dtype=np.float64)
        if blocks and set(blocks) != set(self.FRAMED_CHANNELS):
            missing = sorted(self._channel_name(x) for x in set(self.FRAMED_CHANNELS) - set(blocks))
            raise ValueError(f"ClipData is missing the blocks {missing}")
        if len({block.shape[0] for block in blocks.values()}) > 1:
            raise ValueError("ClipData blocks hold different frame counts")

        if shown is not None:
            frames = len(next(iter(blocks.values()))) if blocks else 0
            shown  = np.asarray(shown)
            if shown.dtype.kind != "b" or shown.shape != (frames, count) or not frames:
                raise ValueError(
                    f"ClipData block visibility must be (F, {count}) bool, F the blocks' frames, "
                    f"got {shown.dtype} {shown.shape}"
                )
            shown = shown.copy()

        # each channel's layout, every channel animated in a file older
        # than the layout, which held F rows of each
        saved    = self.__dict__.get("_animated")
        animated = {}
        for channel in blocks:
            keyed = saved.get(channel) if isinstance(saved, dict) else None
            if keyed is None:
                keyed = np.full(count, not saved, dtype=bool)
            keyed = np.asarray(keyed)
            if keyed.dtype.kind != "b" or keyed.shape != (count,):
                raise ValueError(
                    f"ClipData layout {self._channel_name(channel)} must be ({count},) bool, got {keyed.dtype} "
                    f"{keyed.shape}"
                )
            animated[channel] = keyed.copy()

        frames    = len(next(iter(blocks.values()))) if blocks else 0
        user_keys = {}
        saved     = self.__dict__.get("_user_keys")
        for uuid, keys in (saved or {}).items():
            if not isinstance(keys, dict):
                raise ValueError(f"ClipData user_keys of {uuid!r} must be a dict of rows")
            for name, rows in keys.items():
                rows = np.asarray(rows, dtype=np.float64)
                if rows.ndim != 2 or rows.shape[0] != frames or rows.shape[1] not in (1, 3):
                    raise ValueError(
                        f"ClipData user_keys {uuid!r} {name!r} must be ({frames}, 1) or ({frames}, 3), got {rows.shape}"
                    )
                user_keys.setdefault(str(uuid), {})[str(name)] = rows.copy()

        self._blocks      = blocks
        self._animated    = animated
        self._user_keys   = user_keys
        self._columns     = [node.uuid for node in self.list]
        self._start_frame = int(self._start_frame)
        self._fps         = float(self._fps)
        self._frame       = int(self._frame) if blocks else 0
        self._visible     = shown

        # the frame each row sits on, and what lies between and beyond them
        numbers             = self.__dict__.get("_frame_numbers")
        self._frame_numbers = None
        if numbers is not None:
            try:
                self._hold_numbers(_row_numbers(numbers, frames))
            except (TypeError, ValueError) as error:
                raise ValueError(f"ClipData frame_numbers: {error}") from None
        for name, choices in (
            ("_interpolation", _INTERPOLATIONS),
            ("_rotate_interpolation", _ROTATE_INTERPOLATIONS),
            ("_pre_infinity", _INFINITIES),
            ("_post_infinity", _INFINITIES),
        ):
            setattr(self, name, _one_of(getattr(self, name), choices, f"ClipData {name[1:]}"))
        self._bind(self._frame)

    def __eq__(self, other) -> bool:
        """the same nodes, timebase, loaded frame, blocks and layout"""
        if not isinstance(other, _Clip) or isinstance(other, _View):
            return False

        # a column belongs to a uuid: line both clips up with their nodes
        self._settle()
        other._settle()
        if not (super().__eq__(other) and np.array_equal(self._shown(), other._shown())):
            return False
        return self._sources_equal(other)

    __hash__ = HierarchyData.__hash__


# ---------------------------------- VIEWS ----------------------------------- #


def _owns(held) -> bool:
    """whether ``held`` is a hierarchy or a clip that owns its nodes: no view
    of one, and no list built by hand"""
    return isinstance(held, HierarchyData) and not isinstance(held, _View)


def _selection(node, nodes) -> TransformList:
    """the nodes a query of ``node`` gives, as a view of the hierarchy or
    clip that owns it; a plain list for a node no hierarchy holds"""
    owner = getattr(node, "_hierarchy", None)
    return owner._view(nodes) if isinstance(owner, HierarchyData) else TransformList(nodes)


class _View:
    """
    A selection of a hierarchy's or a clip's nodes: an object of the class
    it was taken from, holding the very nodes its :attr:`owner` holds.

    ``hierarchy[1:3]``, ``hierarchy.match(...)``, ``get_roots()``,
    ``get_children()`` and ``get_branch()`` give a ``HierarchyData`` that is
    a view, the same calls on a clip a ``ClipData`` that is one, and a view
    of a view views the owner. A write to a view reaches the owner. A view
    holds its nodes as a list built by hand does: adding a node to it, or
    taking one off, changes the selection and never the owner. ``copy()``,
    a save and a pickle give an object of the same class that owns its
    nodes, a node whose parent the selection leaves out made a root.
    """

    _STATE = ("_owner",)
    _OWNER = None  # the class a view is of, and its copy gives

    def __init__(self, iterable=None, owner=None):
        self._owner = owner
        TransformList.__init__(self, iterable)

    @property
    def owner(self):
        return self._owner

    @property
    def is_view(self) -> bool:
        return True

    def _view(self, nodes) -> "TransformList":
        return type(self)(nodes, owner=self._owner)

    # a file is loaded as a hierarchy or a clip that owns its nodes
    load_fbx = _NoRoute("a view is not loaded from a file: load the class it is a view of")
    load_glb = _NoRoute("a view is not loaded from a file: load the class it is a view of")

    def __setattr__(self, name: str, value) -> None:
        # as a list built by hand takes a write; a refusal names the class a view is of
        try:
            TransformList.__setattr__(self, name, value)
        except AttributeError as error:
            raise AttributeError(str(error).replace(type(self).__name__, self._OWNER.__name__)) from None

    def __getattr__(self, name: str):
        try:
            return TransformList.__getattr__(self, name)
        except AttributeError as error:
            raise AttributeError(str(error).replace(type(self).__name__, self._OWNER.__name__)) from None

    # a view holds its nodes as a plain list does: none of the owner's ways
    # of taking a node in, which would claim it
    __setitem__ = TransformList.__setitem__
    __delitem__ = TransformList.__delitem__
    _holds      = TransformList._holds
    append      = TransformList.append
    extend      = TransformList.extend
    insert      = TransformList.insert
    pop         = TransformList.pop
    sort        = TransformList.sort
    __eq__      = TransformList.__eq__
    __hash__    = TransformList.__hash__

    def renew_uuids(self, *args, **kwargs):
        raise TypeError("a view renews no uuid: call renew_uuids() on its owner")

    def __reduce__(self):
        # a view pickles as its copy, which owns its nodes
        return self._owned_copy().__reduce__()

    def __repr__(self) -> str:
        return f"{self._OWNER.__name__}({[node.name for node in self.list]!r}, view)"


class _HierarchyView(_View, HierarchyData):
    """a selection of a HierarchyData's nodes (:class:`_View`)"""

    _OWNER = HierarchyData


_SHARED = "{name} changes what every frame of a clip shares: call it on the clip, not on the pose of one frame"

# what a pose of one frame may write: the channels, matrices and visibility a
# clip holds frame by frame
_FRAME_WRITES = frozenset(name for name in vars(_FrameAxis) if not name.startswith("_"))


def _refused_on_a_frame(name: str, base):
    """``base``'s ``name`` for the pose of one frame of a clip, or a node of
    it: it would change what every frame shares, so it raises, but while the
    pose is being filled from the clip"""
    inherited = getattr(base, name)

    def method(self, *args, **kwargs):
        if "_filling" in self.__dict__:
            return inherited(self, *args, **kwargs)
        raise TypeError(_SHARED.format(name=f"{name}()"))

    method.__name__ = name
    method.__doc__  = f"refused: {_SHARED.format(name=name + '()')}"
    return method


class _OnAFrame:
    """
    What makes a node class the class of its nodes on one frame of a clip
    (:func:`_frame_class`): the node of the pose of a frame
    (:class:`_FramePose`) is of its own class, a TransformData, an
    SDFSphere, whose framed channels are the clip's own rows of that frame,
    so a write to one lands in the clip, on that frame alone. What every
    frame shares, its name, parent, rotate order, type and whatever else its
    class holds, is the clip's: a write to it raises. ``copy()`` gives a
    node of its class, of its own.
    """

    _STATE  = ("_source",)
    _OWNER  = None  # the class the node is of, and its copy gives
    _source = None  # the clip's own node this is a frame of

    @classmethod
    def _field_label(cls, name: str) -> str:
        return cls._OWNER._field_label(name)  # an error names the class a caller knows

    def __setattr__(self, name: str, value) -> None:
        if name[:1] != "_" and name not in _FRAME_WRITES and name in self._OWNER._writable():
            owner = self.__dict__.get("_hierarchy")
            if owner is None or "_filling" not in owner.__dict__:
                raise AttributeError(_SHARED.format(name=name))
        try:
            self._OWNER.__setattr__(self, name, value)
        except AttributeError as error:
            raise AttributeError(str(error).replace(type(self).__name__, self._OWNER.__name__)) from None

    def __getattr__(self, name: str):
        try:
            return self._OWNER.__getattr__(self, name)
        except AttributeError as error:
            raise AttributeError(str(error).replace(type(self).__name__, self._OWNER.__name__)) from None

    def copy(self) -> TransformData:
        """a node of its class, of its own, holding the values of this frame"""
        with _Copying():
            return self._OWNER.from_dict(_tree_copy(self.to_dict()))

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        new            = self.copy()
        memo[id(self)] = new
        return new

    def __reduce__(self):
        return self.copy().__reduce__()

    @classmethod
    def from_dict(cls, data: dict) -> TransformData:
        return cls._OWNER.from_dict(data)

    def __repr__(self) -> str:
        return self._OWNER.__repr__(self).replace(type(self).__name__, self._OWNER.__name__)


for _name in (
    "set_parent",
    "set_rotate_order",
    "set_node_type",
    "set_rotate_to_joint_orient",
    "set_joint_orient_to_rotate",
    "swapaxes",
    "add_prefix",
    "add_suffix",
    "add_user_attribute",
):
    setattr(_OnAFrame, _name, _refused_on_a_frame(_name, TransformData))


class _FrameNode(_OnAFrame, TransformData):
    """a TransformData on one frame of a clip (:class:`_OnAFrame`)"""

    _OWNER = TransformData


_FRAME_CLASSES = {TransformData: _FrameNode}
_OWN_STATE     = {}


def _own_state(cls: type) -> frozenset:
    """the private state ``cls`` declares up its classes (``_STATE``): what a
    node holds beside its fields"""
    held = _OWN_STATE.get(cls)
    if held is None:
        held = _OWN_STATE[cls] = frozenset(name for base in cls.__mro__ for name in vars(base).get("_STATE", ()))
    return held


def _frame_class(cls: type) -> type:
    """the class of ``cls``'s nodes on one frame of a clip: ``cls`` itself,
    what every frame shares refused (:class:`_OnAFrame`)"""
    held = _FRAME_CLASSES.get(cls)
    if held is None:
        held                = type(f"_Frame{cls.__name__}", (_OnAFrame, cls), {"_OWNER": cls, "__module__": __name__})
        held.__doc__        = f"a {cls.__name__} on one frame of a clip (:class:`_OnAFrame`)"
        _FRAME_CLASSES[cls] = held
    return held


def _frame_state(node: _FrameNode, source: TransformData, clip: "ClipData", frame: int, column: int) -> None:
    """``node`` made the clip's node ``source`` on ``frame``: everything
    ``source`` holds, its framed channels the clip's rows of that frame, its
    visibility and user channels that frame's values"""
    # the private state a node holds beside its fields is its own: the
    # hierarchy that holds it, the rigs that list it, an SDF primitive's
    # field. The fields are the clip's node's; its caches are dropped
    own   = _own_state(type(node))
    state = node.__dict__
    kept  = {key: state[key] for key in own if key in state}
    state.clear()
    state.update((key, value) for key, value in source.__dict__.items() if key not in own)
    state.update(kept)
    state.pop("_world_matrix", None)
    state.pop("_world_version", None)
    state["_source"] = source
    for channel, block in clip._blocks.items():
        state[channel] = block[frame, column]
    if clip._visible is not None:
        state["_visibility"] = bool(clip._visible[frame, column])
    attrs = state.get("user_defined_attributes")
    if attrs:
        attrs = state["user_defined_attributes"] = copy.deepcopy(attrs)
        keys  = clip._user_keys.get(source.uuid)
        if keys:
            channels = _user_channels(attrs)
            for name, rows in keys.items():
                if name in channels:
                    _user_put(attrs, name, channels[name], rows[frame])


def _set_free(node: _FrameNode) -> None:
    """``node`` cut from its clip: a TransformData of its own, holding the
    values it read last"""
    state = node.__dict__
    for channel in _Clip.FRAMED_CHANNELS:
        if channel in state:
            state[channel] = np.array(state[channel], dtype=float)
    state.pop("_source", None)
    state.pop("_hierarchy", None)
    object.__setattr__(node, "__class__", type(node)._OWNER)


class _FramePose(HierarchyData):
    """
    The pose of one frame of a clip, live: a HierarchyData that is a view
    (``is_view`` True, ``owner`` the clip), handed out by
    :meth:`ClipData.at`.

    Its nodes are the clip's on that frame: a channel, a matrix, a
    visibility or a user channel read through them is the frame's value, and
    a write lands in the clip, on that frame alone; a constant channel so
    written becomes animated. Everything a HierarchyData answers of a pose,
    ``world_matrix``, ``match_matrix``, ``get_delta``, it answers of this
    frame. Two frames can be held at once.

    What every frame shares is the clip's: a name, a parent, a rotate order,
    a node added or taken off. Set through a pose, each raises, naming the
    clip; set on the clip, the poses held follow. ``copy()``, a save and a
    pickle give a HierarchyData that owns its nodes.
    """

    _STATE = ("_clip", "_frame", "_filling", "_twins")
    _OWNER = HierarchyData

    def __init__(self, clip: "ClipData", frame: int):
        self._clip  = clip
        self._frame = int(frame)
        clip._realign()
        self._fill()

    def _fill(self) -> None:
        """the nodes read from the clip: each kept, a node the clip gained
        added, one it lost set free"""
        clip  = self._clip
        frame = self._frame
        place = clip._column_place()
        held  = {id(node.__dict__.get("_source")): node for node in self.__dict__.get("list", ())}
        nodes = []
        for source in clip.list:
            column = place.get(source.uuid)
            if column is None:
                continue  # no column yet: the clip's next line-up brings it
            node = held.pop(id(source), None)
            if node is None:
                node = object.__new__(_frame_class(type(source)))
            _frame_state(node, source, clip, frame, column)
            nodes.append(node)
        for node in held.values():
            _set_free(node)

        state  = self.__dict__
        listed = state.get("list")
        # each of the clip's own nodes to its node here
        state["_twins"] = {id(node.__dict__["_source"]): node for node in nodes}
        if listed is not None and not held and len(listed) == len(nodes) and all(a is b for a, b in zip(listed, nodes)):
            # the same nodes in the same order: they read the clip again
            # where they are, and the list a caller holds is the list still
            _structure_changed(self)
            for node in nodes:
                node._transform_changed()
            return

        for node in nodes:
            node.__dict__.pop("_hierarchy", None)
        for key in HierarchyData._STATE:
            state.pop(key, None)
        state["_filling"] = True
        try:
            HierarchyData.__init__(self, nodes)
        finally:
            del state["_filling"]

    def _refresh(self) -> None:
        """the clip's rows were rebuilt, or what its frames share changed"""
        clip = self._clip
        if self._frame >= clip.frame_count:
            # the frame is gone: a pose of its own, holding what it read last
            for node in self.list:
                _set_free(node)
                node._hierarchy = self
            object.__setattr__(self, "__class__", HierarchyData)
            return
        self._fill()

    @property
    def owner(self):
        return ClipData._of(self._clip)

    @property
    def is_view(self) -> bool:
        return True

    # --- what a node written through this pose tells the clip --- #
    # a node's visibility written here is the frame's, whatever the clip holds
    _visible = True

    def _played(self, node, name: str) -> None:
        """a framed channel of ``node`` was written on this frame"""
        clip = self._clip
        clip._played(node, name)
        if clip._frame == self._frame:
            # the clip's own node reads the same row
            source = node.__dict__.get("_source")
            if source is not None:
                source._reset_branch_world_matrices()

    def _user_played(self, node, name: str, writes: list) -> None:
        """a user attribute of ``node`` written on this frame: an animated
        channel takes it, anything else is shared by every frame"""
        clip     = self._clip
        attrs    = node.user_defined_attributes
        channels = _user_channels(attrs)
        channel  = name if name in channels else attrs[name].get("parent")
        if channel not in channels:
            raise AttributeError(_SHARED.format(name=name))
        clip._user_played(node, name, writes, frame=self._frame)
        clip._bind(clip._frame)

    def _shown_everywhere(self, node, value: bool) -> None:
        """``node``'s visibility ``value`` on this frame (the name a node's
        visibility setter calls on the hierarchy that holds it frame by frame)"""
        clip   = self._clip
        column = clip._column_place().get(node.uuid)
        if column is not None:
            shown                      = clip._shown()
            shown[self._frame, column] = value
            clip._show(shown)
            clip._bind(clip._frame)
            if clip._curves and node.uuid in clip._curves:
                clip._follow((node.uuid,), realign=False)

    # --- a pose of its own --- #
    def copy(self) -> HierarchyData:
        return self._owned_copy()

    def __copy__(self):
        return self._owned_copy()

    def __deepcopy__(self, memo):
        new            = self._owned_copy()
        memo[id(self)] = new
        return new

    def __reduce__(self):
        return self._owned_copy().__reduce__()

    @classmethod
    def from_dict(cls, data: dict) -> HierarchyData:
        return HierarchyData.from_dict(data)

    load_fbx = _NoRoute("the pose of a frame is not loaded from a file: load a HierarchyData")
    load_glb = _NoRoute("the pose of a frame is not loaded from a file: load a HierarchyData")

    def __setattr__(self, name: str, value) -> None:
        try:
            HierarchyData.__setattr__(self, name, value)
        except AttributeError as error:
            raise AttributeError(str(error).replace(type(self).__name__, "HierarchyData")) from None

    def __getattr__(self, name: str):
        try:
            return HierarchyData.__getattr__(self, name)
        except AttributeError as error:
            raise AttributeError(str(error).replace(type(self).__name__, "HierarchyData")) from None

    def __repr__(self) -> str:
        return f"HierarchyData({[node.name for node in self.list]!r}, view)"


for _name in (
    "append",
    "extend",
    "insert",
    "pop",
    "sort",
    "clear",
    "remove",
    "reverse",
    "renew_uuids",
    "__delitem__",
    "__setitem__",
    "add_prefix",
    "add_suffix",
    "strip_namespace",
    "add_user_attribute",
    "set_parent",
    "set_rotate_order",
    "set_rotate_to_joint_orient",
    "set_joint_orient_to_rotate",
    "swapaxes",
):
    setattr(_FramePose, _name, _refused_on_a_frame(_name, HierarchyData))
del _name


class _ViewAxis(_FrameAxis):
    """
    The frame axis of a view of a clip: the clip's own, over the nodes
    viewed. A channel read or written through it covers every frame of
    those nodes, in the clip.

    A name or a place is one of the view's: ``view.frames[[0]]`` is the
    view's first node, and a node the view leaves out is not reached. An
    integer moves the clip to that frame and hands the view back; a slice
    gives a clip of those frames that owns its nodes. ``view.frames - pose``
    is ``view - pose``, and as an operand of the pose algebra the axis
    stands for every frame of the nodes viewed. The algebra in place and a
    pose written to a frame go through the clip's own ``frames``.
    """

    __slots__ = ("_view",)

    def __init__(self, view: "_ClipView"):
        _FrameAxis.__init__(self, view._owner, view._rows())
        self._view = view

    def __getitem__(self, query):
        """str or sequence scopes to nodes of the view, slice cuts frames, int scrubs"""
        if isinstance(query, str) or _is_sequence(query):
            return _FrameAxis.__getitem__(self, query)
        if isinstance(query, slice):
            return self._view.copy().frames[query]
        self._clip.frame = query
        return self._view

    def __setitem__(self, query, value) -> None:
        raise TypeError(
            "a view's frames write channels, eg: view.frames.rotate = values; a pose is written to a frame "
            "through the clip's own frames, clip.frames[frame] = pose"
        )

    def _every(self, op: str) -> "ClipData":
        raise TypeError(
            f"{op} is not solved in place through a view's frames: view - pose and view.add_delta(delta) give "
            f"a clip of it, every frame"
        )

    def __sub__(self, other):
        """``view.frames - other``: the view's :meth:`_ClipView.get_delta`, every frame"""
        return self._view.get_delta(other)


class _ClipView(_View, _Clip):
    """
    A selection of a ClipData's nodes (:class:`_View`): it keeps the clip's
    frames. ``frames`` is the clip's frame axis over its nodes, ``at()``,
    ``frame``, ``frame_count``, ``start_frame``, ``end_frame``, ``fps``,
    ``take`` and ``keyed`` are the clip's, and ``copy()``, a save,
    ``get_delta()`` and ``add_delta()`` cover every frame.
    """

    _OWNER  = _Clip
    _blocks = {}  # a view holds no frames of its own: its owner's, through frames

    def _rows(self) -> list:
        """the place in the clip of each node viewed; ValueError for one the
        clip no longer holds"""
        clip  = self._owner
        place = {id(node): at for at, node in enumerate(clip.list)}
        try:
            return [place[id(node)] for node in self.list]
        except KeyError:
            gone = next(node.name for node in self.list if id(node) not in place)
            raise ValueError(f"node {gone!r} is no longer a node of the clip this views") from None

    @property
    def frames(self) -> "_FrameAxis":
        """the clip's frame axis, over the nodes viewed: a channel read or
        written through it covers every frame"""
        self._owner._realign()
        return _ViewAxis(self)

    @frames.setter
    def frames(self, value) -> None:
        # an augmented write through the axis hands the axis back
        if not (isinstance(value, _FrameAxis) and value._clip is self._owner):
            raise AttributeError("frames is not assigned; write through it, eg: view.frames.rotate_x = values")

    @property
    def frame(self):
        return self._owner.frame

    @frame.setter
    def frame(self, value) -> None:
        self._owner.frame = value

    frame_count  = property(lambda self: self._owner.frame_count)
    start_frame  = property(lambda self: self._owner.start_frame)
    end_frame    = property(lambda self: self._owner.end_frame)
    fps          = property(lambda self: self._owner.fps)
    take         = property(lambda self: self._owner.take)
    _start_frame = property(lambda self: self._owner._start_frame)
    _fps         = property(lambda self: self._owner._fps)
    _take        = property(lambda self: self._owner._take)

    # the frame each row sits on and what lies between and beyond: the clip's
    frame_numbers         = property(lambda self: self._owner.frame_numbers)
    interpolation         = property(lambda self: self._owner.interpolation)
    rotate_interpolation  = property(lambda self: self._owner.rotate_interpolation)
    pre_infinity          = property(lambda self: self._owner.pre_infinity)
    post_infinity         = property(lambda self: self._owner.post_infinity)
    _frame_numbers        = property(lambda self: self._owner._frame_numbers)
    _interpolation        = property(lambda self: self._owner._interpolation)
    _rotate_interpolation = property(lambda self: self._owner._rotate_interpolation)
    _pre_infinity         = property(lambda self: self._owner._pre_infinity)
    _post_infinity        = property(lambda self: self._owner._post_infinity)

    @property
    def keyed(self) -> np.ndarray:
        """(N,) bool, one a node viewed: the clip's ``keyed`` of them"""
        return np.asarray(self._owner.keyed)[self._rows()]

    def at(self, frame) -> HierarchyData:
        """the pose of the nodes viewed at frame number ``frame``, live: a
        view of the clip's pose of that frame (:meth:`ClipData.at`)"""
        rows = self._rows()
        pose = self._owner.at(frame)
        if not isinstance(pose, _FramePose):
            # between two rows: the nodes viewed, in a pose of its own
            return _HierarchyView([pose.list[row] for row in rows], owner=pose)
        mine = {id(node.__dict__.get("_source")): node for node in pose.list}
        return pose._view([mine[id(node)] for node in self.list])

    def _owned_copy(self) -> _Clip:
        """a clip of the nodes viewed that owns them, every frame, in the
        view's order; a node whose parent the view leaves out a root"""
        rows = self._rows()
        clip = self._owner.copy()
        kept = [clip.list[at] for at in rows]
        held = {id(node) for node in kept}
        for at in reversed(range(len(clip.list))):
            if id(clip.list[at]) not in held:
                del clip[at]
        rank = {id(node): place for place, node in enumerate(kept)}
        if [id(node) for node in clip.list] != [id(node) for node in kept]:
            clip.sort(key=lambda node: rank[id(node)])
        # a node whose parent the view leaves out is a root, by its parent_uuid too
        names = {node.uuid for node in clip.list}
        for node in clip.list:
            if node.parent_uuid is not None and node.parent_uuid not in names:
                node.parent_uuid = None
        clip._settle()  # its blocks lined up with the nodes left
        return clip

    def copy(self) -> _Clip:
        return self._owned_copy()

    def __deepcopy__(self, memo):
        new            = self._owned_copy()
        memo[id(self)] = new
        return new

    def to_dict(self) -> dict:
        return self._owned_copy().to_dict()

    def _every_frame(self, operand, solve) -> _Clip:
        """a clip of ``solve(nodes, operand)`` at each frame of the clip: the
        nodes viewed as the pose they hold on that frame, under the parents
        they have, and ``operand`` the pose it is, or for a whole
        ``clip.frames`` of as many frames its pose on that frame. The clip
        is left on the frame it was on"""
        clip = self._owner
        operand, all = _framed_operand(operand)
        if all and operand.frame_count != clip.frame_count:
            raise ValueError(
                f"the operand holds {operand.frame_count} frames, the clip {clip.frame_count}: a clip.frames operand "
                f"pairs frame for frame"
            )
        nodes = TransformList(self.list)
        held  = clip.frame
        poses = []
        # the operand's rows, by the frame each sits on: a row pairs with a row
        rows = operand._numbers().tolist() if all else None
        try:
            for at in range(clip.frame_count):
                clip.frame = at
                poses.append(solve(nodes, operand.at(rows[at]) if all else operand))
        finally:
            clip.frame = held
        made      = _Clip.from_poses(poses, start_frame=clip._start_frame, fps=clip.fps)
        made.take = clip.take
        made._timed_as(clip)
        return made

    def get_delta(self, other, by: str = "index", translate: bool = True) -> _Clip:
        """``self - other`` on every frame of the clip, a new ClipData: at
        each frame the delta a selection of a hierarchy gives
        (:meth:`TransformList.get_delta`). ``other`` is one pose, or a
        whole ``clip.frames`` of as many frames, paired frame for frame"""
        return self._every_frame(other, lambda nodes, pose: TransformList.get_delta(nodes, pose, by=by, translate=translate))

    def add_delta(self, delta, by: str = "index", translate: bool = True) -> _Clip:
        """the nodes viewed with ``delta`` applied on every frame of the
        clip, a new ClipData (:meth:`TransformList.add_delta` at each
        frame). ``delta`` is one pose, or a whole ``clip.frames``"""
        return self._every_frame(delta, lambda nodes, pose: TransformList.add_delta(nodes, pose, by=by, translate=translate))

    def save_fbx(self, filename, *args, **kwargs):
        """the nodes viewed written as a take, every frame (:meth:`ClipData.save_fbx`)"""
        return self._owned_copy().save_fbx(filename, *args, **kwargs)


HierarchyData._view = lambda self, nodes: _HierarchyView(nodes, owner=self)
_Clip._view         = lambda self, nodes: _ClipView(nodes, owner=self)


# ---------------------------------- CLIPS ----------------------------------- #
# The public ClipData: a clip, or a part of one. The storage and the solvers
# are _Clip's, above; nothing here holds a value of its own.

# the storage answers to the name its files, its errors and its callers know
_Clip.__name__     = "ClipData"
_Clip.__qualname__ = "ClipData"


_NO_FRAME = (
    "a clip has no current frame: clip.frames[i] is the pose of frame i (a frame by its number: "
    "clip.at(n)), and a member read on the clip itself answers for every frame"
)
_NO_TAKE_FRAME = (
    "a ClipList has no current frame: clips.frames[i] is each take's pose of frame i, and a member read on "
    "the list answers for every frame of every take"
)
_FRAMES_PICK_FRAMES = (
    "clip.frames[...] picks frames, an index or a slice; nodes are picked on the clip: "
    'clip["name"], clip[[0, 2]], clip.match("L_*")'
)

# the members a clip answers frame by frame, read and written through the
# frame axis: every property _FrameAxis defines
_FRAMED = tuple(
    sorted(name for name, member in vars(_FrameAxis).items() if isinstance(member, property) and not name.startswith("_"))
)
# of them, the ones a write solves channels for; the others are written as
# the arrays they are
_SOLVED = frozenset(("matrix", "m", "world_matrix", "wm", "quaternion"))

# what every frame shares, read and written on the nodes themselves
_SHARED_OF_NODES = (
    "name",
    "namespace",
    "uuid",
    "unique_name",
    "indices",
    "rotate_order",
    "ro",
    "rotate_axes",
    "node_type",
    "segment_scale_compensate",
    "ssc",
    "radius",
    "radi",
    "draw_style",
    "ds",
)
_SHARED_OF_A_NODE = (
    "name",
    "uuid",
    "unique_name",
    "index",
    "parent_uuid",
    "parent_name",
    "rotate_order",
    "ro",
    "rotate_axes",
    "node_type",
    "segment_scale_compensate",
    "ssc",
    "radius",
    "radi",
    "draw_style",
    "ds",
    "user_defined_attributes",
)


def _span_of(frames: range) -> slice:
    """the slice that picks ``frames`` out of the frames they count"""
    stop = frames.stop
    if frames.step < 0 and stop < 0:
        stop = None
    return slice(frames.start, stop, frames.step)


def _unwrap(value):
    """a part of a clip as the engine takes it: its own nodes"""
    if isinstance(value, _ClipNode):
        return value._node
    if isinstance(value, ClipData):
        return value._nodes()
    if type(value) in (list, tuple):
        return type(value)(_unwrap(item) for item in value)
    return value


def _match_operand(value):
    """an operand of match_matrix, match_rotate or match_translate as the
    engine takes it: a clip, a part of one or one node of one as the frame
    axis over its nodes, every frame of it, each node under the parent it
    has"""
    if isinstance(value, _Frames):
        value = value._part
    if isinstance(value, _Part):
        return value._axis(value._spanned())
    return value


def _algebra_operand(value):
    """an operand of the pose algebra as the engine takes it: a clip as its
    frame axis, every frame; a pick of its nodes as the storage's own
    selection of them, every frame, under the parents they have"""
    if isinstance(value, _Frames):
        value = value._part
    if isinstance(value, _ClipNode):
        raise TypeError("the pose algebra takes poses and clips, not one node of a clip")
    if isinstance(value, ClipData):
        engine = value._spanned()
        if value._sel is None:
            return _FrameAxis(engine)
        return engine._view([engine.list[row] for row in value._sel._rows()])
    return value


def _public(value):
    """a result of the engine as a caller holds it: a clip as a ClipData"""
    if isinstance(value, _ClipView):
        return ClipData._over(value._owner, value, None)
    if isinstance(value, _Clip):
        return ClipData._of(value)
    return value


def _clip_from_tree(tree: dict) -> "ClipData":
    """a pickled ClipData back: its plain tree, loaded"""
    return ClipData.from_dict(_arrays_back(tree))


def _framed_member(name: str) -> property:
    held = getattr(_FrameAxis, name)

    def getter(self):
        return self._read(name)

    def setter(self, value) -> None:
        if held.fset is None:
            raise AttributeError(f"{name!r} is a read-only property of ClipData")
        self._write(name, value)

    doc            = held.__doc__ or f"``{name}`` on every frame, one value a frame of each node covered"
    getter.__doc__ = doc
    return property(getter, setter, doc=doc)


def _shared_member(name: str) -> property:
    def getter(self):
        return getattr(self._nodes(), name)

    def setter(self, value) -> None:
        setattr(self._nodes(), name, _unwrap(value))
        self._touched()

    doc            = getattr(getattr(TransformList, name, None), "__doc__", None)
    doc            = doc or f"what every frame shares: each node's ``{name}``"
    getter.__doc__ = doc
    return property(getter, setter, doc=doc)


def _node_call(name: str, wrap: bool):
    def method(self, *args, **kwargs):
        result = getattr(self._nodes(), name)(*_unwrap(args), **{key: _unwrap(value) for key, value in kwargs.items()})
        self._touched()
        return self._wrapped(result) if wrap else result

    held                 = getattr(_Clip, name)
    method.__name__      = name
    method.__qualname__  = f"ClipData.{name}"
    method.__doc__       = held.__doc__
    method.__signature__ = inspect.signature(held)
    return method


class _NodeCurves(MutableMapping):
    """
    ``clip["tip"].curves``: the curves one node's channels are baked from,
    ``{channel: AnimCurveData}``, live. A channel is named as its property,
    ``rotate_z``, or by Maya's short name, ``rz``; assigning a curve bakes
    the channel's rows from it, and deleting one leaves the rows as they
    are (:attr:`ClipData.curves`).
    """

    __slots__ = ("_engine", "_node", "_locked")

    def __init__(self, engine: "_Clip", node: TransformData, locked: bool = False):
        self._engine = engine
        self._node   = node
        self._locked = locked

    def _keys(self) -> dict:
        engine = self._engine
        engine._follow((self._node.uuid,))
        return (engine._curves or {}).get(self._node.uuid) or {}

    def _name(self, key) -> str:
        return self._engine._curve_place(self._node, key)[0]

    def _writable(self) -> None:
        if self._locked:
            raise AttributeError(
                "a curve is the source of a channel on every frame: set it on the clip or a node of it, not on a "
                "part of its frames"
            )

    def __getitem__(self, key) -> AnimCurveData:
        held = self._keys().get(self._name(key))
        if held is None:
            raise KeyError(f"{self._node.name!r} holds no curve for {key!r}")
        return held

    def __setitem__(self, key, curve) -> None:
        self._writable()
        self._engine._set_curve(self._node, key, curve)

    def __delitem__(self, key) -> None:
        self._writable()
        name = self._name(key)
        if name not in self._keys():
            raise KeyError(f"{self._node.name!r} holds no curve for {key!r}")
        self._engine._drop_curve(self._node.uuid, name)

    def attach(self, key, keys: dict, tolerance: float = 1e-6) -> bool:
        """
        A bridge's way in: the keys a channel's rows were read off become
        the channel's curve, and the rows stay as they were read.

            kept = clip["tip"].curves.attach("rotate_z", {"values": [0, 45, 0], "times": [0, 12, 24], "tangents": "auto"})

        ``keys`` are AnimCurveData's keywords as the host holds the curve,
        Maya or a file: ``values`` and ``times``, the tangents by name, and
        the slope the host plays on each side (``in_slopes``,
        ``out_slopes``) where it gives one: a side whose slope is its
        tangent's own keeps its name, any other becomes ``"fixed"`` with
        the slope read. An assignment, ``curves[key] = curve``, bakes the
        rows from the curve; this never writes one. The curve is kept only
        where the rows already are what it plays, each row within
        ``tolerance`` of the largest (1 at least): as it is, or times a
        number plus another, a change of unit or an offset the reader
        folded in, which the curve then takes. Returns whether it was
        kept; one that is not leaves the channel as it was (a channel with
        more folded into it than its keys, a handle longer than cgmath
        plays as its host does, a curve that holds one value).

        Raises
        ------
        AttributeError
            On a part of a clip's frames: a curve is a channel's source on
            every frame.
        KeyError
            ``key`` names no channel of the node a curve drives.
        """
        self._writable()
        if not isinstance(keys, dict) or "values" not in keys:
            raise TypeError("attach() takes AnimCurveData's keywords as a dict, eg: {'values': [...], 'times': [...]}")
        engine = self._engine
        engine._realign()
        if not engine._blocks or engine._held_node(self._node.uuid) is not self._node:
            return False
        return engine._fitted_source(self._node, key, keys, reach=tolerance)

    def __contains__(self, key) -> bool:
        try:
            return self._name(key) in self._keys()
        except (KeyError, TypeError):
            return False

    def __iter__(self):
        return iter(list(self._keys()))

    def __len__(self) -> int:
        return len(self._keys())

    @property
    def valid(self) -> bool:
        """whether every curve of the node is what its channel's rows are baked from"""
        return all(curve._synced is not None for curve in self._keys().values())

    @property
    def mismatches(self) -> dict:
        """``{channel: why}`` for each curve that is not valid, in words"""
        return {key: curve.mismatch for key, curve in self._keys().items() if curve._synced is None}

    def __repr__(self) -> str:
        return f"<curves of {self._node.name!r}: {', '.join(self._keys()) or 'none'}>"


class _Curves(Mapping):
    """
    ``clip.curves``: the curves the rows are baked from, ``{uuid: {channel:
    AnimCurveData}}``, each node covered that holds one, in the nodes'
    order. A node is found by its uuid, its name or itself; one that holds
    no curve is not listed, and is given its first on the node:
    ``clip["tip"].curves["rotate_z"] = curve`` (:attr:`ClipData.curves`).
    """

    __slots__ = ("_part",)

    def __init__(self, part: "_Part"):
        self._part = part

    def _held(self) -> list:
        """the nodes covered that hold a curve"""
        part   = self._part
        engine = part._engine
        engine._follow(part._source_uuids())
        held = engine._curves or {}
        return [node for node in part._user_nodes() if held.get(node.uuid)]

    def _node_of(self, query):
        if isinstance(query, _ClipNode):
            query = query._node
        for node in self._held():
            if node is query or node.uuid == query or node.name == query:
                return node
        raise KeyError(
            f"no node covered holds a curve as {query!r}; a node is given its first on the node, eg: "
            f"clip['tip'].curves['rotate_z'] = curve"
        )

    def __getitem__(self, query) -> _NodeCurves:
        part = self._part
        return _NodeCurves(part._engine, self._node_of(query), locked=part._span is not None)

    def __contains__(self, query) -> bool:
        try:
            self._node_of(query)
        except KeyError:
            return False
        return True

    def __iter__(self):
        return iter([node.uuid for node in self._held()])

    def __len__(self) -> int:
        return len(self._held())

    @property
    def valid(self) -> bool:
        """whether every curve is what its channel's rows are baked from; True of a clip that holds none"""
        held = self._part._engine._curves or {}
        return all(curve._synced is not None for node in self._held() for curve in held[node.uuid].values())

    @property
    def mismatches(self) -> dict:
        """``{uuid: {channel: why}}`` for each curve that is not valid, in words"""
        held = self._part._engine._curves or {}
        out  = {}
        for node in self._held():
            found = {key: curve.mismatch for key, curve in held[node.uuid].items() if curve._synced is None}
            if found:
                out[node.uuid] = found
        return out

    def attach(self, keys: dict, tolerance: float = 1e-6) -> dict:
        """
        A bridge's way in for the curves of many channels at once:
        ``{node: {channel: keys}}``, each ``keys`` what
        ``clip[node].curves.attach(channel, keys)`` takes, AnimCurveData's
        keywords as the host holds the curve, and a node its uuid, its
        name or itself.

            kept = clip.curves.attach({
                "hip":  {"rotate_x": {"values": [0, 45, 0], "times": [0, 12, 24], "tangents": "auto"}},
                "knee": {"rotate_z": {"values": [0, 80], "times": [0, 24]}},
            })

        Returns ``{uuid: {channel: kept}}``, a channel named as it was
        given: whether its curve was kept, by the rule of an attach of one
        (the rows are never written, and a curve is kept only where the
        rows already are what it plays, each within ``tolerance`` of the
        largest, 1 at least). The answers are those of one attach a curve;
        the curves are settled and read on the clip's frames in one
        compiled pass, which for the 660 curves of a 220 joint skeleton
        takes a tenth of the time (measured).

        Raises
        ------
        AttributeError
            On a part of a clip's frames: a curve is a channel's source on
            every frame.
        KeyError
            A node the clip does not cover, or a name that is no channel
            of its node a curve drives.
        """
        part = self._part
        if part._span is not None:
            raise AttributeError(
                "a curve is the source of a channel on every frame: set it on the clip or a node of it, not on a "
                "part of its frames"
            )
        if not isinstance(keys, Mapping):
            raise TypeError("attach() takes {node: {channel: keys}}, each keys AnimCurveData's keywords as a dict")
        engine = part._engine
        engine._realign()
        nodes   = part._user_nodes()
        by_uuid = {node.uuid: node for node in nodes}
        by_name = {}
        for node in nodes:
            by_name.setdefault(node.name, node)
        items = []
        for query, channels in keys.items():
            if isinstance(query, _ClipNode):
                query = query._node
            node = query if isinstance(query, TransformData) else by_uuid.get(query) or by_name.get(query)
            if node is None or by_uuid.get(node.uuid) is not node:
                raise KeyError(f"the clip covers no node as {query!r}")
            if not isinstance(channels, Mapping):
                raise TypeError("attach() takes {node: {channel: keys}}, each keys AnimCurveData's keywords as a dict")
            for channel, one in channels.items():
                if not isinstance(one, dict) or "values" not in one:
                    raise TypeError(
                        "attach() takes AnimCurveData's keywords as a dict, eg: {'values': [...], 'times': [...]}"
                    )
                items.append((node, channel, one))
        if not engine._blocks:
            kept = [False] * len(items)
        else:
            kept = engine._fitted_sources(items, reach=tolerance)
        out = {}
        for (node, channel, _), held in zip(items, kept):
            out.setdefault(node.uuid, {})[channel] = bool(held)
        return out

    def to_keys(self) -> dict:
        """
        ``{uuid: {channel: AnimCurveData}}``: the curves a bridge writes as
        keys, to Maya or to a file, in place of a key a row; each a copy of
        its own that holds the infinities it is written with.

        A curve is listed where it says all its channel plays: it is valid,
        its keys sit on the clip's frames, the first row to the last, and
        it goes on past them as the clip does. A side the clip holds
        ``"constant"`` takes the curve's own infinity; one the clip repeats
        takes a curve that repeats the same way over the same frames, a key
        on the first row and one on the last. A clip whose infinity is
        ``"linear"`` carries its end rows' slope on, which a curve's end
        tangent need not be: its channels, and every channel not listed
        here, are written from their rows.
        """
        part = self._part
        if part._span is not None:
            return part.copy().curves.to_keys()
        covered = part._source_uuids()
        covered = None if covered is None else set(covered)
        out     = {}
        for (uuid, key), (curve, before, after) in part._engine._written_sources().items():
            if covered is not None and uuid not in covered:
                continue
            made = curve.copy()
            object.__setattr__(made, "_pre_infinity", before)
            object.__setattr__(made, "_post_infinity", after)
            out.setdefault(uuid, {})[key] = made
        return out

    def __repr__(self) -> str:
        held  = self._part._engine._curves or {}
        nodes = self._held()
        count = sum(len(held[node.uuid]) for node in nodes)
        return f"<{count} curves of {len(nodes)} nodes>"


class _Part:
    """
    What a ClipData and one node of a clip share: a part of a clip, some of
    its nodes over some of its frames, answering for every frame of it.

    ``_engine`` is the clip's storage, ``_span`` the frames of it this part
    covers, None for all. A member a clip holds frame by frame is read
    through the clip's frame axis and cut to the span; a write to one goes
    back through it.
    """

    __slots__ = ("_engine", "_span", "__weakref__")
    _OWN      = frozenset(("_engine", "_span", "_sel", "_node"))

    # --- the frames covered --- #
    def _frames(self) -> range:
        """the clip's frames this part covers, as positions in the clip"""
        count = self._engine.frame_count
        return range(count) if self._span is None else range(*self._span.indices(count))

    @property
    def frame_count(self) -> int:
        """how many frames it covers"""
        return len(self._frames())

    def _span_numbers(self) -> np.ndarray:
        """the frame number of each frame covered, (F,) float64: each row's
        own, or for frames picked backward the first one's and on from it
        (:func:`_picked_numbers`)"""
        numbers = self._engine._numbers()
        return numbers if self._span is None else _picked_numbers(numbers, self._span)

    def _plain_rows(self) -> Optional[tuple]:
        """``(first frame number, count)`` when the frames covered are whole
        frames one after the other, with no array of them made; else None"""
        engine = self._engine
        if engine._frame_numbers is not None:
            return None
        frames = self._frames()
        if frames.step not in (1, -1):
            return None
        return engine._start_frame + (frames.start if len(frames) else 0), len(frames)

    def _row_at(self, frame: float) -> Optional[int]:
        """the place, among the frames covered, of the row a frame number
        reads as it is (:func:`_row_of`); None for a frame that reads
        between two rows, or past them by an infinity that is not constant"""
        engine = self._engine
        plain  = self._plain_rows()
        if plain is not None:
            return _whole_row_of(plain[0], plain[1], frame, engine._pre_infinity, engine._post_infinity)
        return _row_of(self._span_numbers(), frame, engine._pre_infinity, engine._post_infinity)

    @property
    def start_frame(self):
        """the frame number of its first frame, an int where it is whole"""
        plain = self._plain_rows()
        if plain is not None:
            return plain[0]
        numbers = self._span_numbers()
        return _frame_number(numbers[0]) if len(numbers) else self._engine.start_frame

    @start_frame.setter
    def start_frame(self, value) -> None:
        self._whole("start_frame").start_frame = value

    @property
    def end_frame(self):
        """the frame number of its last frame, an int where it is whole"""
        plain = self._plain_rows()
        if plain is not None:
            return plain[0] + plain[1] - 1
        numbers = self._span_numbers()
        return _frame_number(numbers[-1]) if len(numbers) else self._engine.start_frame - 1

    @property
    def frame_numbers(self) -> np.ndarray:
        """
        The frame number each frame covered sits on, (F,) float64, each
        above the one before it, read only (:attr:`_Clip.frame_numbers`). A
        clip built from a frame count holds whole frames one after the
        other from ``start_frame``; ``ClipData(rig, frames=[0, 8, 24])``, or
        an (F,) sequence written here, puts its rows on any frames, whole
        or not, and None written here puts them back on whole frames. What
        a read between two rows gives is :attr:`interpolation`'s to say.
        Set on the clip, not on a part of it.
        """
        numbers = self._span_numbers()
        numbers.setflags(write=False)
        return numbers

    @frame_numbers.setter
    def frame_numbers(self, value) -> None:
        self._whole("frame_numbers").frame_numbers = value

    @property
    def interpolation(self) -> str:
        """
        What the clip reads between two rows (:meth:`ClipData.sample`,
        :meth:`ClipData.at`): ``"linear"``, the default, a straight line
        from one row's value to the next's, or ``"step"``, each row held
        until the next. Visibility and a user attribute that holds a whole
        number (a bool, an enum, a long, short, byte or char) hold their row
        either way. Set on the clip, not on a part of it.
        """
        return self._engine.interpolation

    @interpolation.setter
    def interpolation(self, value: str) -> None:
        self._whole("interpolation").interpolation = value

    @property
    def rotate_interpolation(self) -> str:
        """
        How ``rotate`` reads between two rows of a linear clip:
        ``"euler"``, the default, each axis on its own, as Maya plays the
        keys of its euler curves, or ``"quaternion"``, along the shorter arc
        between the two rotations, as glTF plays them. Set on the clip, not
        on a part of it.
        """
        return self._engine.rotate_interpolation

    @rotate_interpolation.setter
    def rotate_interpolation(self, value: str) -> None:
        self._whole("rotate_interpolation").rotate_interpolation = value

    @property
    def pre_infinity(self) -> str:
        """
        What the clip reads before its first row, as Maya names a curve's
        infinity: ``"constant"``, the default, the first row; ``"linear"``,
        the slope of the first two rows carried on; ``"cycle"``, the rows
        again; ``"cycle_relative"``, the rows again, each time from where
        they ended; ``"oscillate"``, the rows backward and forward in turn.
        A period runs from the first row to the last, so the last row of a
        clip that loops repeats its first. Set on the clip, not on a part
        of it.
        """
        return self._engine.pre_infinity

    @pre_infinity.setter
    def pre_infinity(self, value: str) -> None:
        self._whole("pre_infinity").pre_infinity = value

    @property
    def post_infinity(self) -> str:
        """what the clip reads after its last row, as :attr:`pre_infinity`
        says before its first"""
        return self._engine.post_infinity

    @post_infinity.setter
    def post_infinity(self, value: str) -> None:
        self._whole("post_infinity").post_infinity = value

    @property
    def fps(self) -> float:
        return self._engine.fps

    @fps.setter
    def fps(self, value: float) -> None:
        self._whole("fps").fps = value

    @property
    def take(self) -> str:
        """the name of the take the clip holds (:attr:`_Clip.take`)"""
        return self._engine.take

    @take.setter
    def take(self, value: str) -> None:
        self._whole("take").take = value

    @property
    def times(self) -> np.ndarray:
        """the time of each frame in seconds: its frame number over the rate"""
        return self._span_numbers() / self.fps

    @property
    def frames(self) -> "_Frames":
        """
        The frames: ``clip.frames[i]`` is the pose of frame ``i``, live, a
        HierarchyData that is a view of the clip (of one node, the node on
        that frame); ``clip.frames[a:b]`` those frames, a view;
        ``len(clip.frames)`` their count, and iterating gives each pose.
        ``clip.frames[i] = pose`` and ``clip.frames[a:b] = other`` write
        them. A member read on ``clip.frames`` is the clip's own.
        """
        return _Frames(self)

    @frames.setter
    def frames(self, value) -> None:
        # ``clip.frames -= pose`` solves in place and hands the frames back
        if not (isinstance(value, _Frames) and value._part._engine is self._engine):
            raise AttributeError("frames is not assigned; write through it, eg: clip.frames[2] = pose")

    def _spanned(self) -> "_Clip":
        """storage holding the frames covered, every node of the clip: the
        clip's own, or a cut of the frames of a view of them"""
        engine = self._engine
        engine._realign()
        return engine if self._span is None else engine._subclip(self._span, sources="lend")

    def _whole(self, what: str) -> "_Clip":
        """the engine, for a write only the clip itself takes"""
        if self.is_view:
            raise AttributeError(f"{what} is the clip's: set it on the clip, not on a part of it")
        return self._engine

    # --- what it holds frame by frame --- #
    def _read(self, name: str):
        value = getattr(self._axis(), name)
        return value if self._span is None else value[self._span]

    def _write(self, name: str, value) -> None:
        if self._span is None:
            setattr(self._axis(), name, value)
        elif name in _SOLVED:
            self._on_cut(lambda axis: setattr(axis, name, value))
        else:
            # the frames of the span written into the whole array
            axis              = self._axis()
            whole             = np.array(getattr(axis, name))
            whole[self._span] = np.broadcast_to(np.asarray(value, dtype=whole.dtype), whole[self._span].shape)
            setattr(axis, name, whole)
        self._engine._refreshed(self._source_uuids())

    def _on_cut(self, write) -> None:
        """a write the engine solves, on the frames of the span alone: made
        on a cut of them, the cut then pasted back"""
        engine = self._engine
        cut    = engine._subclip(self._span)
        write(self._axis(cut))
        _FrameAxis(engine)[self._span] = cut

    def _solve(self, name: str, *args, **kwargs) -> None:
        args = tuple(_match_operand(arg) for arg in args)
        if self._span is None:
            getattr(self._axis(), name)(*args, **kwargs)
        else:
            self._on_cut(lambda axis: getattr(axis, name)(*args, **kwargs))
        self._engine._refreshed(self._source_uuids())

    # --- the curves the rows are baked from --- #
    @property
    def curves(self):
        """
        The curves the rows are baked from, by channel: ``clip["tip"].curves``
        is one node's, ``{channel: AnimCurveData}``, and ``clip.curves``
        every node's that holds one, ``{uuid: {channel: AnimCurveData}}``.

            clip["tip"].curves["rotate_z"] = AnimCurveData([0, 45, 0], [0, 12, 24], tangents="auto")
            clip["tip"].curves["rotate_z"].values[1] = 60     # the rows follow
            clip["tip"].rotate_z                              # (25,), the curve on each row's frame
            clip.at(6.5)                                      # the curve there, between two rows
            del clip["tip"].curves["rotate_z"]                # the rows stay

        A channel is one axis of a framed channel, named as its property
        (``translate_x``, ``rotate_z``, ``scale_y``, ``shear_xy``,
        ``rotate_axis_x``, ``joint_orient_x``, or Maya's short name,
        ``rz``), ``visibility``, or a numeric user attribute by its own
        name. A clip holds none until one is given, by hand or by the
        loader of a file that keeps keys; the rows are then the curve on
        the frame of each row, and the table reads as it always does:
        ``clip.rotate`` is still (F, N, 3).

        The curve and the rows stay in step. A write to the curve, a field
        whole or a slice of one, bakes the rows again. A write to the rows
        is never refused: where every row written sits on a key of the
        curve, the keys take the values and the rows between them follow;
        where one sits between two keys the rows stay as written and the
        curve, kept as it was, is no longer what they are baked from:
        ``curve.valid`` reads False and ``curve.mismatch`` says why. Such a
        curve is not read, by :meth:`at`, :meth:`sample` or a file's
        writer, until :meth:`rebake` bakes it again; :meth:`clear_curves`
        drops it. ``clip.curves.valid`` is True when every curve is, and
        ``clip.curves.mismatches`` gives the reason of each that is not.

        Between two rows :meth:`at` and :meth:`sample` read a valid curve
        in place of :attr:`interpolation`'s line; a frame on a row reads
        the row, and one past the rows what the clip's ``pre_infinity`` and
        ``post_infinity`` say. A curve keeps infinities of its own, which a
        file written from the clip, and Maya, are given.

        A copy, a cut of frames that runs forward, a pick of nodes,
        ``sample`` and ``resample`` keep the curves, each a copy; an edit
        that keeps what a curve plays keeps it valid (a rename, a shift of
        ``start_frame``, ``set_parent(world_space=False)``, a scale under
        ``swapaxes``, a rotate under ``swapaxes(swap_rotate_order=True)``),
        and one that solves a channel again leaves its curve not valid. A
        curve is set and dropped on the clip or a node of it, over every
        frame, not on a part of its frames.

        A bridge to Maya or to a file has two calls of its own:
        clip["tip"].curves.attach(channel, keys) holds the keys a
        channel's rows were read off, the rows left as read
        (clip.curves.attach({node: {channel: keys}}) holds those of
        many channels in one pass), and clip.curves.to_keys() lists
        the curves to write as keys in place of a key a row.
        """
        return _Curves(self)

    def rebake(self) -> int:
        """
        Bakes the rows again from the curves they have (:attr:`curves`),
        every curve whose own fields agree, of the nodes covered: the way
        back for a channel whose rows were written off its curve's keys,
        the curve winning. Returns how many channels it baked.
        """
        if self._span is not None:
            raise AttributeError("rebake covers every frame: call it on the clip or a node of it, not a part of its frames")
        return self._engine._rebake(self._source_uuids())

    def clear_curves(self) -> None:
        """
        Drops the curves the rows are baked from (:attr:`curves`), of the
        nodes covered: the rows stay as they are and stand alone, read
        between them by :attr:`interpolation`.
        """
        if self._span is not None:
            raise AttributeError(
                "clear_curves covers every frame: call it on the clip or a node of it, not a part of its frames"
            )
        self._engine._clear_curves(self._source_uuids())

    def match_matrix(self, other) -> None:
        """matches world matrices on every frame at once (:meth:`_FrameAxis.match_matrix`)"""
        self._solve("match_matrix", other)

    def match_rotate(self, other) -> None:
        """matches world orientations on every frame at once (:meth:`_FrameAxis.match_rotate`)"""
        self._solve("match_rotate", other)

    def match_translate(self, other, x: bool = True, y: bool = True, z: bool = True) -> None:
        """matches world positions on every frame at once (:meth:`_FrameAxis.match_translate`)"""
        self._solve("match_translate", other, x=x, y=y, z=z)

    def aim_at(self, target, aim_axis=0, up_axis=1, up=(0.0, 1.0, 0.0)):
        """turns the nodes on every frame at once, each frame as
        :meth:`TransformData.aim_at` turns a node (:meth:`_FrameAxis.aim_at`);
        returns the clip, or the node of one"""
        self._solve("aim_at", target, aim_axis, up_axis, up)
        return self

    def orient_chain(self, *args, **kwargs) -> None:
        """refused: orient_chain edits the rest pose a clip is made from
        (:meth:`TransformList.orient_chain`)"""
        raise TypeError(
            "orient_chain edits the rest pose a clip is made from: "
            "run it on the HierarchyData before making the clip"
        )

    def get_parent_matrix(self) -> np.ndarray:
        """every frame's parent matrix (:attr:`parent_matrix`)"""
        return self.parent_matrix

    def to_attributes(self, mapping: dict = MAYA_ATTRIBUTE_MAP) -> List[dict]:
        """every node's attributes over the frames covered, a list of dicts:
        a framed channel one [x, y, z] a frame, anything else the value every
        frame shares (:meth:`_FrameAxis.to_attributes`); of one node, its dict"""
        return self._axis(self._spanned()).to_attributes(mapping)

    def __getattr__(self, name: str):
        if name in self._OWN or (name[:2] == "__" and name[-2:] == "__"):
            raise AttributeError(name)
        if name == "frame":
            raise AttributeError(_NO_FRAME)
        if name[:1] == "_":
            # the clip's own storage, for the code that reads and writes it
            return getattr(self._engine, name)
        try:
            return self._read(name)  # a user channel held frame by frame
        except AttributeError:
            pass
        if self._has_user(name):
            return getattr(self._shared(), name)  # a user attribute every frame shares
        raise AttributeError(f"'ClipData' object has no attribute {name!r}")

    def __setattr__(self, name: str, value) -> None:
        if name in self._OWN:
            object.__setattr__(self, name, value)
        elif name == "frame":
            raise AttributeError(_NO_FRAME)
        elif name[:1] == "_":
            setattr(self._engine, name, value)
        elif hasattr(type(self), name):
            object.__setattr__(self, name, value)
        else:
            try:
                self._write(name, value)  # a user channel held frame by frame
            except AttributeError:
                if not self._has_user(name):
                    raise AttributeError(
                        f"'ClipData' object has no attribute {name!r}, and no node has a user attribute of that "
                        f"name; add_user_attribute() creates one"
                    ) from None
                # a user attribute every frame shares
                setattr(self._shared(), name, value)
                self._touched()

    def __dir__(self):
        users = {name for node in self._user_nodes() for name in node.user_defined_attributes}
        return sorted({name for name in object.__dir__(self) if not name.startswith("_")} | users)


for _name in _FRAMED:
    setattr(_Part, _name, _framed_member(_name))


class ClipData(_Part):
    """
    A skeleton over F frames: one table of values, nodes by frames.

        clip = ClipData(rig, frames=300, start_frame=1001, fps=24.0)

    A clip answers for all of itself. A member read on it covers every
    frame, and a write to one covers every frame:

        clip.translate                       # (300, N, 3)
        clip.world_matrix                    # (300, N, 4, 4)
        clip.rotate_y += 5                   # every node, every frame
        clip.world_matrix = W                # (300, N, 4, 4), one solve

    ``clip[...]`` picks nodes and ``clip.frames[...]`` picks frames, and
    the two combine in either order. Picking several keeps the class;
    picking one drops its axis:

        clip.match("L_*")                    # a ClipData: those nodes, every frame
        clip[1:3], clip[[0, 2]]              # the same, by place
        clip["hips"]                         # one node on every frame
        clip["hips"].translate               # (300, 3)
        clip.frames[10:20]                   # a ClipData: every node, ten frames
        clip.frames[12]                      # a HierarchyData: the pose of frame 12
        clip.frames[12]["hips"]              # a TransformData: one node, one frame
        clip.at(1013)                        # the pose of the frame numbered 1013

    Every pick is a view: it holds no value of its own, a write to it
    lands in the clip, ``is_view`` is True and ``owner`` is the clip.
    ``copy()`` gives a ClipData, or a HierarchyData for the pose of a
    frame, that owns what it holds. A clip has no current frame.

    Only the channels a pose write solves are held frame by frame:
    translate, rotate, scale, shear, rotate axis and joint orient,
    visibility, and a numeric user attribute (a number, a bool, an enum, a
    double3 or float3), keyable or not. Names, uuids, parenting,
    rotate order, node type are shared by every frame: read and set on the
    clip, a pick of its nodes or one node, a rig edit there (``set_parent``,
    ``set_rotate_order``, ``swapaxes``, ...) covers every frame, and none
    of it is set through the pose of one frame.

    The pose algebra covers every frame: ``clip - rest`` and
    ``clip.get_delta(rest)`` give a clip of deltas, ``clip -= rest`` solves
    in place, and a clip given where a pose is taken, ``rest.get_delta(clip)``,
    stands for every frame of it.

    A row sits on a frame number: every whole frame from ``start_frame``
    for a frame count, or the numbers given, rising, whole or not:

        keys = ClipData(rig, frames=[0, 8, 24])    # three rows
        keys.frame_numbers                         # array([0., 8., 24.])
        keys.sample()                              # a clip, a row on frames 0 to 24
        keys.sample([3, 3.5, 4])                   # a clip, a row on each
        keys.at(3.5)                               # the pose there, of its own
        keys.resample(30.0)                        # a clip at 30 fps, as long

    Between two rows a clip is read, never stored, and none of the four
    changes it; a frame on a row reads that row bit for bit, and
    ``at`` there is the row's live pose. ``interpolation`` says how:
    "linear", a straight line from row to row, or "step", the row before.
    ``rotate_interpolation`` reads rotate axis by axis, "euler", as Maya's
    curves do, or along the shorter arc, "quaternion". ``pre_infinity`` and
    ``post_infinity`` say what lies before the first row and after the
    last, as Maya names a curve's infinity: "constant", "linear", "cycle",
    "cycle_relative" or "oscillate". Visibility, and a user attribute
    holding whole numbers, a bool or an enum, hold the row before. The five
    are the clip's own, set on it and not on a pick, and a file names each
    only where it differs from a row a frame read along straight lines.
    """

    __slots__ = ("_sel",)

    FRAMED_CHANNELS = _Clip.FRAMED_CHANNELS

    def __init__(
        self,
        iterable           = None,
        frames             = None,
        start_frame: int   = 0,
        fps:         float = 24.0,
        take:        str   = "",
    ):
        if isinstance(iterable, _Part):
            raise TypeError(
                "a ClipData is built from one pose and a frame count: give a pose of the clip, "
                "clip.frames[i], or copy it, clip.copy()"
            )
        self._bound(_Clip(iterable, frames=frames, start_frame=start_frame, fps=fps, take=take), None, None)

    def _bound(self, engine: "_Clip", sel, span) -> None:
        object.__setattr__(self, "_engine", engine)
        object.__setattr__(self, "_sel",    sel)
        object.__setattr__(self, "_span",   span)
        if sel is None and span is None:
            engine.__dict__["_public"] = weakref.ref(self)

    @classmethod
    def _of(cls, engine: "_Clip") -> "ClipData":
        """the ClipData of a clip's storage, one object while it is held"""
        held = engine.__dict__.get("_public")
        made = None if held is None else held()
        if made is None:
            made = object.__new__(ClipData)
            made._bound(engine, None, None)
        return made

    @classmethod
    def _over(cls, engine: "_Clip", sel, span) -> "ClipData":
        """a view of a clip: the nodes ``sel``, None for all, over ``span``"""
        made = object.__new__(ClipData)
        made._bound(engine, sel, span)
        return made

    # --- views --- #
    @property
    def is_view(self) -> bool:
        """whether this is a part of a clip, holding no value of its own"""
        return self._sel is not None or self._span is not None

    @property
    def owner(self) -> Optional["ClipData"]:
        """the clip this is a part of, None for a clip itself"""
        return ClipData._of(self._engine) if self.is_view else None

    def _nodes(self):
        """the nodes covered, as the engine holds them: the clip's own, or
        the selection of them"""
        return self._engine if self._sel is None else self._sel

    _shared = _nodes

    def _user_nodes(self) -> list:
        return self._nodes().list

    def _has_user(self, name: str) -> bool:
        """whether a node covered has a user attribute ``name``"""
        return any(_has_user_attr(node, name) for node in self._nodes().list)

    @property
    def user_channels(self) -> dict:
        """
        The user attributes the clip animates, ``{uuid: {name: rows}}``: each
        node covered that holds one, in the nodes' order, and for each
        attribute its rows over the frames covered, ``(F, 1)``, or ``(F, 3)``
        for a double3 or float3. Read only: the arrays take no write, and a
        channel is written as ``clip[node].name = rows``.

        An attribute is listed when the clip holds a row a frame for it: a
        number, a bool, an enum or a vector, keyable or not, given rows that
        differ, or keyed in the file it was read from. One held still is a
        value of its node, ``clip[node].name``, and is left out, as are
        text, arrays and multis, which a clip never animates. A clip that
        animates none gives ``{}``.
        """
        engine = self._engine
        engine._realign()
        held = {}
        for node in self._nodes().list:
            keys = engine._user_keys.get(node.uuid)
            if not keys:
                continue
            channels = _user_channels(node.user_defined_attributes)
            found    = {}
            for name, rows in keys.items():
                if name not in channels:
                    continue
                rows = (rows if self._span is None else rows[self._span]).view()
                rows.setflags(write=False)
                found[name] = rows
            if found:
                held[node.uuid] = found
        return held

    def _places(self) -> Optional[list]:
        return None if self._sel is None else self._sel._rows()

    def _source_uuids(self) -> Optional[list]:
        """the uuids of the nodes covered, None for every node of the clip"""
        return None if self._sel is None else [node.uuid for node in self._sel.list]

    def _axis(self, engine: Optional["_Clip"] = None) -> _FrameAxis:
        """the frame axis over the nodes covered, of the clip or of a cut of it"""
        columns = self._places()
        engine  = self._engine if engine is None else engine
        engine._realign()
        return _FrameAxis(engine, columns)

    def _solid(self) -> "_Clip":
        """storage of exactly this part: the clip's own for a clip itself,
        a copy for a view"""
        return self._cut() if self.is_view else self._engine

    def _cut(self) -> "_Clip":
        """a copy of this part alone, owning its nodes: the frames covered,
        the nodes covered in the order held, one whose parent is left out a
        root"""
        engine = self._engine
        clip   = engine._copy_frames() if self._span is None else engine._subclip(self._span, sources="copy")
        if self._sel is not None:
            rows = self._sel._rows()
            kept = [clip.list[at] for at in rows]
            held = {id(node) for node in kept}
            for at in reversed(range(len(clip.list))):
                if id(clip.list[at]) not in held:
                    del clip[at]
            rank = {id(node): place for place, node in enumerate(kept)}
            if [id(node) for node in clip.list] != [id(node) for node in kept]:
                clip.sort(key=lambda node: rank[id(node)])
            names = {node.uuid for node in clip.list}
            for node in clip.list:
                if node.parent_uuid is not None and node.parent_uuid not in names:
                    node.parent_uuid = None
            clip._settle()
        return clip

    def _touched(self) -> None:
        """what every frame shares may have changed: the poses handed out
        follow; the blocks line up with the nodes at the next read"""
        engine = self._engine
        if engine._curves:
            # a rig edit solves rows again: their sources follow
            engine._follow()
        if engine._live:
            engine._realign()
            engine._refresh_live()

    def _wrapped(self, value):
        """a result of the engine as a caller holds it"""
        if isinstance(value, TransformData):
            return _ClipNode._on(self._engine, value, self._span) if value._hierarchy is self._engine else value
        if isinstance(value, _ClipView):
            return ClipData._over(value._owner, value, self._span if value._owner is self._engine else None)
        if isinstance(value, _Clip):
            return ClipData._of(value)
        return value

    # --- the node axis --- #
    def __len__(self) -> int:
        return len(self._nodes().list)

    def __iter__(self):
        engine, span = self._engine, self._span
        for node in list(self._nodes().list):
            yield _ClipNode._on(engine, node, span)

    def __getitem__(self, query):
        """
        A name or a place gives that node on every frame; a slice, a list
        of names or places, or a mask gives a ClipData of those nodes, a
        view. Frames are picked on :attr:`frames`.
        """
        nodes = self._nodes()
        if isinstance(query, slice) or _is_sequence(query):
            if _is_sequence(query):
                query = [nodes.index(item) if isinstance(item, str) else item for item in query]
            return ClipData._over(self._engine, nodes[query], self._span)
        return _ClipNode._on(self._engine, nodes[query], self._span)

    def __delitem__(self, query) -> None:
        del self._nodes()[query]
        self._touched()

    def __setitem__(self, query, value) -> None:
        self._nodes()[query] = _unwrap(value)
        self._touched()

    def __contains__(self, item) -> bool:
        return _unwrap(item) in self._nodes()

    @property
    def list(self) -> list:
        """the nodes as the clip stores them, for the code that reads what
        every frame shares off them; their channels are no frame's to read"""
        return self._nodes().list

    @property
    def keyed(self) -> np.ndarray:
        """(N,) bool, one a node: True where a channel of it is animated
        (:attr:`_Clip.keyed`); one frame, or none, keys nothing"""
        keyed   = np.asarray(self._engine.keyed)
        columns = self._places()
        keyed   = keyed if columns is None else keyed[columns]
        return keyed if self.frame_count > 1 else np.zeros(len(keyed), dtype=bool)

    # --- the frame axis --- #
    def _framed(self, query: slice) -> "ClipData":
        """the frames ``query`` picks of the ones covered, a view"""
        return ClipData._over(self._engine, self._sel, _span_of(self._frames()[query]))

    def _frame_pose(self, index) -> HierarchyData:
        """the pose of the frame at ``index`` of the ones covered, live"""
        frames = self._frames()
        count  = len(frames)
        index  = operator.index(index)
        if not count or not -count <= index < count:
            raise IndexError(f"frame {index} out of range for {count} frames")
        return self._pose_of(frames[index])

    def _pose_of(self, frame: int) -> HierarchyData:
        engine = self._engine
        engine._realign()
        pose = engine._live_pose(frame)
        if self._sel is None:
            return pose
        self._sel._rows()
        return pose._view([pose._twins[id(node)] for node in self._sel.list])

    def at(self, frame) -> HierarchyData:
        """
        The pose at frame number ``frame``.

        On a frame a row sits on it is live: a HierarchyData that is a view
        of that frame (``is_view`` True, ``owner`` the clip). A write to
        one of its nodes lands in the clip, on that frame alone; ``copy()``
        gives a HierarchyData of its own.

        Between two rows it is the pose read there, as :meth:`sample` reads
        it: a HierarchyData of its own, no view, and a write to it stays out
        of the clip (``clip.at(12.4)`` blends frames 12 and 13 of a linear
        clip). Before the first row and after the last it is what
        ``pre_infinity`` and ``post_infinity`` say: the end row, live, for
        a constant one, a pose of its own for any other. For a pick of
        nodes, a pose that is not live is a view of those nodes in a pose
        of its own, under the parents they have.

        A clip of no frame holds the one pose its nodes do: a HierarchyData
        of its own, a copy.
        """
        if not self._engine._blocks:
            return HierarchyData(node.copy() for node in self._nodes().list)
        frames = self._frames()
        if not len(frames):
            raise ValueError("the clip holds no frames")
        frame = float(frame)
        index = self._row_at(frame)
        if index is not None:
            return self._pose_of(frames[index])
        pose = self._spanned()._pose_between(frame)
        if self._sel is None:
            return pose
        return _HierarchyView([pose.list[row] for row in self._sel._rows()], owner=pose)

    def sample(self, frames=None) -> "ClipData":
        """
        A clip of its own with a row on each frame number of ``frames``,
        each read off this one:

            clip = ClipData(rig, frames=[0, 8, 24])
            clip.sample()                        # 25 rows, frames 0 to 24
            clip.sample([0, 0.5, 1])             # those three
            clip.sample(np.arange(-24, 49))      # past both ends, by its infinity

        On a frame a row sits on it is that row bit for bit. Between two
        rows it is a straight line from one to the next, or the row before
        for a ``"step"`` clip (:attr:`interpolation`); rotate goes axis by
        axis, or along the shorter arc for ``rotate_interpolation``
        ``"quaternion"``. Visibility and a whole number user attribute hold
        the row at or before the frame. Before the first row and after the
        last it reads what :attr:`pre_infinity` and :attr:`post_infinity`
        say.

        ``frames`` are numbers that rise, whole or not. With none it is
        every whole frame from the one at or before the first row to the
        one at or after the last: a row a frame, the table a clip built
        from a frame count holds. The result keeps the nodes, the rate, the
        take's name and this clip's interpolation and infinities; a part of
        a clip samples the frames and nodes it covers.
        """
        solid = self._solid()
        solid._realign()
        if frames is None:
            numbers = solid._numbers()
            if not len(numbers):
                raise ValueError("the clip holds no frames")
            frames = np.arange(np.floor(numbers[0]), np.ceil(numbers[-1]) + 1.0)
        return ClipData._of(solid._sampled(frames))

    def resample(self, fps: float) -> "ClipData":
        """
        A clip of its own at ``fps`` frames a second that plays as this one
        does, second for second: a row on every whole frame of the new rate
        between its ends, each read as :meth:`sample` reads it.

            clip = ClipData(rig, frames=25, fps=24.0)    # frames 0 to 24, one second
            clip.resample(30.0)                          # frames 0 to 30, one second

        The first row and the last stay at their own times, so the clip
        lasts as long and one that loops still does: an end that falls
        between two frames of the new rate keeps a row of its own there
        (``frame_numbers`` says where; ``sample()`` of the result gives
        whole frames alone). Setting ``clip.fps`` instead keeps every row
        on its frame number and plays the clip faster or slower.
        """
        fps = float(fps)
        if not fps > 0.0:
            raise ValueError(f"fps must be positive, got {fps}")
        solid = self._solid()
        solid._realign()
        numbers = solid._numbers()
        if not len(numbers):
            raise ValueError("the clip holds no frames")
        ratio = fps / solid._fps
        first = _snapped(numbers[0] * ratio)
        last  = _snapped(numbers[-1] * ratio)
        whole = np.arange(np.floor(first) + 1.0, np.ceil(last))
        rows  = np.concatenate([[first], whole, [last]]) if last > first else np.array([first])
        # each row read at its own time, on this clip's frames, the two
        # ends on the very rows they are
        asked     = rows / ratio
        asked[0]  = numbers[0]
        asked[-1] = numbers[-1]
        made      = solid._sampled(asked)
        made._fps = fps
        made._hold_numbers(rows)
        if made._curves:
            # the keys sit where their frames now are
            made._sources_moved(scale=ratio)
        return ClipData._of(made)

    def _paste(self, query, value) -> None:
        """``clip.frames[query] = value``: one pose written to a frame, or
        down a run of them, or a clip of as many frames pasted over a run"""
        if self._sel is not None:
            raise TypeError(
                "a pose is written to a frame of the clip itself: clip.frames[i] = pose; a pick of its nodes "
                "writes its members, eg: clip.match('L_*').rotate = values"
            )
        frames = self._frames()
        if isinstance(value, _Frames):
            value = value._part
        if isinstance(query, slice):
            span = _span_of(frames[query])
            if isinstance(value, ClipData):
                value = value._solid()
        else:
            if isinstance(value, _Part):
                raise TypeError("a clip holds every frame: write one pose, eg: clip.frames[i] = other.frames[i]")
            count = len(frames)
            index = operator.index(query)
            if not count or not -count <= index < count:
                raise IndexError(f"frame {index} out of range for {count} frames")
            span = frames[index]
        _FrameAxis(self._engine)[span] = value
        self._engine._refreshed()

    # --- the pose algebra, every frame --- #
    def get_delta(self, other, by: str = "index", translate: bool = True) -> "ClipData":
        """
        The delta of every frame against ``other``, a new ClipData
        (:meth:`_Clip.get_delta`). ``other`` is one pose, compared against
        every frame, or a clip of as many frames, compared frame for frame.
        """
        return _public(self._algebra().get_delta(_algebra_operand(other), by=by, translate=translate))

    def add_delta(self, delta, by: str = "index", translate: bool = True) -> "ClipData":
        """
        Every frame with ``delta`` applied, a new ClipData
        (:meth:`_Clip.add_delta`). ``delta`` is one delta, applied to every
        frame, or a clip of as many frames, applied frame for frame.
        """
        return _public(self._algebra().add_delta(_algebra_operand(delta), by=by, translate=translate))

    def _algebra(self):
        """what solves the algebra for this part: the clip, its selection
        of nodes under the parents they have, or a cut of its frames"""
        if self._span is not None:
            return self._cut()
        return self._nodes()

    def __sub__(self, other):
        return self.get_delta(other)

    def __add__(self, other):
        """``deltas + rig``: ``rig.add_delta(deltas)``, as two poses add"""
        if isinstance(other, _Frames):
            other = other._part
        if not isinstance(other, (TransformList, ClipData)):
            return NotImplemented
        return _public(other.add_delta(self))

    def __radd__(self, other):
        """``delta + clip``, a pose on the left: ``clip.add_delta(delta)``"""
        if not isinstance(other, TransformList):
            return NotImplemented
        return self.add_delta(other)

    def _in_place(self, op: str, other, by: str, translate: bool):
        if self.is_view:
            raise TypeError(
                f"{op} solves every frame of a clip in place: on a part of one, clip - pose and "
                f"clip.add_delta(delta) give a clip of it"
            )
        other = _algebra_operand(other)
        if isinstance(other, (_FrameAxis, _ClipView)):
            # a clip of other frames can not be solved against in place
            mine   = self.frame_count
            theirs = other._clip.frame_count if isinstance(other, _FrameAxis) else other.frame_count
            if theirs > 1 and theirs != mine:
                raise ValueError(
                    f"clips hold {mine} and {theirs} frames: an in place solve keeps its frames; against one "
                    f"frame of the other, use other.frames[i]"
                )
        axis = _FrameAxis(self._engine)
        (axis.__isub__ if op == "-=" else axis.__iadd__)(other, by=by, translate=translate)
        self._engine._refreshed()
        return self

    def __isub__(self, other, by: str = "index", translate: bool = True):
        return self._in_place("-=", other, by, translate)

    def __iadd__(self, other, by: str = "index", translate: bool = True):
        return self._in_place("+=", other, by, translate)

    # --- a clip of its own --- #
    def copy(self) -> "ClipData":
        """a ClipData that owns what it holds: this clip, or this part of one"""
        return ClipData._of(self._cut())

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        new            = self.copy()
        memo[id(self)] = new
        return new

    def __reduce__(self):
        return (_clip_from_tree, (_plain(self._solid().to_dict()),))

    def __eq__(self, other) -> bool:
        if not isinstance(other, ClipData):
            return NotImplemented
        return self._solid() == other._solid()

    def __ne__(self, other) -> bool:
        same = self.__eq__(other)
        return same if same is NotImplemented else not same

    def __hash__(self) -> int:
        return hash(self._solid())

    def __repr__(self) -> str:
        names = [node.name for node in self._nodes().list]
        return f"ClipData({names!r}, view)" if self.is_view else f"ClipData({names!r})"

    # --- files --- #
    def to_dict(self) -> dict:
        return self._solid().to_dict()

    def save_fbx(self, filename, as_ascii=False):
        """the clip written as one take, as ``cgmath.formats.save_fbx(filename,
        clip=clip)`` writes it; a clip of no frame writes its nodes alone"""
        solid = self._solid()
        if not solid.frame_count:
            return solid.save_fbx(filename, as_ascii=as_ascii)
        return _save_fbx(filename, clip=ClipData._of(solid), as_ascii=as_ascii)


for _name in _SHARED_OF_NODES:
    setattr(ClipData, _name, _shared_member(_name))

for _name, _wrap in (
    ("match", True),
    ("get", True),
    ("get_roots", True),
    ("get_children", True),
    ("get_branch", True),
    ("get_parents", True),
    ("pop", False),
    ("index", False),
    ("count", False),
    ("append", False),
    ("extend", False),
    ("insert", False),
    ("remove", False),
    ("clear", False),
    ("reverse", False),
    ("sort", False),
    ("renew_uuids", False),
    ("reset_cached_data", False),
    ("add_prefix", False),
    ("add_suffix", False),
    ("strip_namespace", False),
    ("add_user_attribute", False),
    ("set_parent", False),
    ("set_rotate_order", False),
    ("set_rotate_to_joint_orient", False),
    ("set_joint_orient_to_rotate", False),
    ("swapaxes", False),
):
    setattr(ClipData, _name, _node_call(_name, _wrap))


def _loader(name: str):
    def load(cls, *args, **kwargs) -> "ClipData":
        return _public(getattr(_Clip, name)(*args, **kwargs))

    held               = inspect.getattr_static(_Clip.__mro__[[name in vars(base) for base in _Clip.__mro__].index(True)], name)
    load.__name__      = name
    load.__qualname__  = f"ClipData.{name}"
    load.__doc__       = getattr(_Clip, name).__doc__
    load.__signature__ = inspect.signature(held.__func__)
    return classmethod(load)


def _saver(name: str):
    def save(self, *args, **kwargs):
        return getattr(self._solid(), name)(*args, **kwargs)

    held               = getattr(_Clip, name)
    save.__name__      = name
    save.__qualname__  = f"ClipData.{name}"
    save.__doc__       = held.__doc__
    save.__signature__ = inspect.signature(held)
    return save


for _name in ("from_dict", "from_bytes", "from_json", "from_poses", "load", "load_json", "load_npz", "load_pickle", "load_fbx", "load_glb"):
    setattr(ClipData, _name, _loader(_name))
for _name in ("save", "save_json", "save_npz", "save_pickle", "to_bytes", "to_json"):
    setattr(ClipData, _name, _saver(_name))


class _ClipNode(_Part):
    """
    One node of a clip, on every frame: ``clip["hips"]``.

    A member a clip holds frame by frame reads one value a frame,
    ``translate`` (F, 3), ``world_matrix`` (F, 4, 4), ``visibility`` (F,),
    and a write takes one value for every frame or one a frame. What every
    frame shares, ``name``, ``rotate_order``, ``node_type``, is read and
    set here as on a TransformData, and a rig edit, ``set_parent``,
    ``swapaxes``, ``set_rotate_order``, covers every frame.
    ``node.frames[i]`` is the plain node on frame ``i``, a TransformData,
    live. ``is_view`` is True and ``owner`` is the clip; ``copy()`` gives a
    ClipData holding this node alone.
    """

    __slots__ = ("_node",)

    @classmethod
    def _on(cls, engine: "_Clip", node: TransformData, span) -> "_ClipNode":
        made = object.__new__(cls)
        object.__setattr__(made, "_engine", engine)
        object.__setattr__(made, "_node",   node)
        object.__setattr__(made, "_span",   span)
        return made

    is_view = True

    @property
    def owner(self) -> ClipData:
        return ClipData._of(self._engine)

    def _column(self) -> int:
        engine = self._engine
        engine._realign()
        column = engine._column_place().get(self._node.uuid)
        if column is None or engine.list[column] is not self._node:
            raise ValueError(f"node {self._node.name!r} is no longer a node of the clip")
        return column

    def _axis(self, engine: Optional["_Clip"] = None) -> _FrameAxis:
        column = self._column()
        return _FrameAxis(self._engine if engine is None else engine, [column], single=True)

    _touched = ClipData._touched

    def _source_uuids(self) -> list:
        return [self._node.uuid]

    def _node_curves(self) -> _NodeCurves:
        self._column()
        return _NodeCurves(self._engine, self._node, locked=self._span is not None)

    curves = property(_node_curves, doc=_Part.curves.__doc__)

    def _shared(self) -> TransformData:
        """the clip's own node: what every frame shares is read and set on it"""
        return self._node

    def _user_nodes(self) -> list:
        return [self._node]

    def _has_user(self, name: str) -> bool:
        return _has_user_attr(self._node, name)

    @property
    def keyed(self) -> bool:
        """whether a channel of the node is animated; one frame, or none,
        keys nothing"""
        return self.frame_count > 1 and bool(np.asarray(self._engine.keyed)[self._column()])

    def _framed(self, query: slice) -> "_ClipNode":
        return _ClipNode._on(self._engine, self._node, _span_of(self._frames()[query]))

    def _frame_pose(self, index) -> TransformData:
        """the node on the frame at ``index`` of the ones covered, live"""
        frames = self._frames()
        count  = len(frames)
        index  = operator.index(index)
        if not count or not -count <= index < count:
            raise IndexError(f"frame {index} out of range for {count} frames")
        self._column()
        return self._engine._live_pose(frames[index])._twins[id(self._node)]

    def at(self, frame) -> TransformData:
        """the node at frame number ``frame`` (:meth:`ClipData.at`): live on
        a frame a row sits on; between two rows, or past them by an
        infinity that is not constant, the node of a pose of its own"""
        frames = self._frames()
        if not len(frames):
            raise ValueError("the clip holds no frames")
        frame = float(frame)
        index = self._row_at(frame)
        if index is not None:
            return self._frame_pose(index)
        return self._spanned()._pose_between(frame).list[self._column()]

    def _paste(self, query, value) -> None:
        raise TypeError("a node's frames are written through its members, eg: clip['hips'].translate = values")

    def _wrapped(self, value):
        return ClipData._wrapped(self, value)

    def to_attributes(self, mapping: dict = MAYA_ATTRIBUTE_MAP) -> dict:
        return _Part.to_attributes(self, mapping)[0]

    def get_parent(self) -> Optional["_ClipNode"]:
        """the node's parent, on every frame; None for a root"""
        parent = self._node.get_parent()
        return self._wrapped(parent) if isinstance(parent, TransformData) else parent

    def copy(self) -> ClipData:
        """a ClipData of its own holding this node alone, every frame covered"""
        return ClipData._over(self._engine, self._engine._view([self._node]), self._span).copy()

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        new            = self.copy()
        memo[id(self)] = new
        return new

    def __reduce__(self):
        return self.copy().__reduce__()

    def __isub__(self, other, *args, **kwargs):
        raise TypeError("the pose algebra takes poses and clips, not one node of a clip")

    __iadd__ = __isub__

    def __eq__(self, other) -> bool:
        if not isinstance(other, _ClipNode):
            return NotImplemented
        return self._node is other._node and self._frames() == other._frames()

    def __hash__(self) -> int:
        return hash((id(self._node), self._span))

    def __repr__(self) -> str:
        return f"<{self._node.name!r} on {self.frame_count} frames of a clip>"

    def __str__(self) -> str:
        return str(self._node)  # its name, as a TransformData's


def _shared_of_a_node(name: str) -> property:
    def getter(self):
        return getattr(self._node, name)

    def setter(self, value) -> None:
        setattr(self._node, name, _unwrap(value))
        self._touched()

    doc            = getattr(getattr(TransformData, name, None), "__doc__", None)
    doc            = doc or f"what every frame shares: the node's ``{name}``"
    getter.__doc__ = doc
    return property(getter, setter, doc=doc)


def _call_of_a_node(name: str, wrap: bool):
    def method(self, *args, **kwargs):
        result = getattr(self._node, name)(*_unwrap(args), **{key: _unwrap(value) for key, value in kwargs.items()})
        self._touched()
        return self._wrapped(result) if wrap else result

    method.__name__ = name
    method.__doc__  = getattr(TransformData, name).__doc__
    return method


for _name in _SHARED_OF_A_NODE:
    setattr(_ClipNode, _name, _shared_of_a_node(_name))
for _name, _wrap in (
    ("get_root", True),
    ("get_children", True),
    ("get_branch", True),
    ("set_parent", False),
    ("set_rotate_order", False),
    ("set_node_type", False),
    ("set_rotate_to_joint_orient", False),
    ("set_joint_orient_to_rotate", False),
    ("swapaxes", False),
    ("add_prefix", False),
    ("add_suffix", False),
    ("add_user_attribute", False),
):
    setattr(_ClipNode, _name, _call_of_a_node(_name, _wrap))
del _name, _wrap


class _Frames:
    """
    ``clip.frames``: the frames of a clip, or of a part of one.

    An index gives the pose of that frame, live; a slice those frames, a
    view; ``len()`` their count, and iterating each pose in turn. An index
    or a slice assigned writes a pose, or pastes a clip of as many frames.
    A member read or written here is the clip's own, every frame:
    ``clip.frames.translate`` is ``clip.translate``. Nodes are picked on
    the clip, not here.
    """

    __slots__ = ("_part",)

    def __init__(self, part: _Part):
        object.__setattr__(self, "_part", part)

    def __len__(self) -> int:
        return self._part.frame_count

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, query):
        if isinstance(query, slice):
            return self._part._framed(query)
        if isinstance(query, str) or _is_sequence(query):
            raise TypeError(_FRAMES_PICK_FRAMES)
        return self._part._frame_pose(query)

    def __setitem__(self, query, value) -> None:
        if isinstance(query, str) or _is_sequence(query):
            raise TypeError(_FRAMES_PICK_FRAMES)
        self._part._paste(query, value)

    def match(self, *args, **kwargs):
        raise TypeError(_FRAMES_PICK_FRAMES)

    def __getattr__(self, name: str):
        return getattr(self._part, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._part, name, value)

    def __dir__(self):
        return sorted(set(object.__dir__(self)) | set(dir(self._part)))

    def __isub__(self, other, by: str = "index", translate: bool = True):
        self._part.__isub__(other, by=by, translate=translate)
        return self

    def __iadd__(self, other, by: str = "index", translate: bool = True):
        self._part.__iadd__(other, by=by, translate=translate)
        return self

    def __sub__(self, other):
        return self._part - other

    def __add__(self, other):
        return self._part + other

    def __repr__(self) -> str:
        return f"<frames 0..{max(len(self) - 1, 0)} of {self._part!r}>"


# ---------------------------------- TAKES ----------------------------------- #


class PerTake(list):
    """One value per take of a :class:`ClipList`, in take order.

    What a ClipList's per-take members read, ``clips.fps`` or
    ``clips.frames.rotate``. Its arithmetic works element by element:
    against another PerTake pairwise (ValueError when the lengths differ),
    against anything else with that value for every take. An in-place form
    (``+=``, ``*=`` ...) gives a new PerTake and changes no element, so
    ``clips.frames.rotate += 5`` reaches the takes through the setter.
    Written, a PerTake gives each take its own value; anything else, a plain
    list included, is one value for every take.
    """

    # numpy defers to the reflected operators: np.float64(2) * values
    __array_ufunc__ = None

    def _pairs(self, other):
        """each element with its partner in ``other``"""
        if isinstance(other, PerTake):
            if len(other) != len(self):
                raise ValueError(f"{len(self)} takes against {len(other)}: a PerTake holds one value per take")
            return zip(self, other)
        return ((value, other) for value in self)

    def __neg__(self) -> "PerTake":
        return PerTake(-value for value in self)

    def __pos__(self) -> "PerTake":
        return PerTake(+value for value in self)

    def __abs__(self) -> "PerTake":
        return PerTake(abs(value) for value in self)


def _per_take_operator(op) -> tuple:
    """a PerTake's binary operator and its reflected form, element by element"""

    def binary(self, other):
        return PerTake(op(a, b) for a, b in self._pairs(other))

    def reflected(self, other):
        return PerTake(op(b, a) for a, b in self._pairs(other))

    return binary, reflected


for _name, _op in (
    ("add", operator.add),
    ("sub", operator.sub),
    ("mul", operator.mul),
    ("truediv", operator.truediv),
    ("floordiv", operator.floordiv),
    ("mod", operator.mod),
    ("pow", operator.pow),
    ("matmul", operator.matmul),
):
    _binary, _reflected = _per_take_operator(_op)
    _binary.__name__, _reflected.__name__ = f"__{_name}__", f"__r{_name}__"
    setattr(PerTake, f"__{_name}__", _binary)
    setattr(PerTake, f"__r{_name}__", _reflected)
    # list's own += extends and *= repeats: each in-place form is the binary one
    setattr(PerTake, f"__i{_name}__", _binary)
del _name, _op, _binary, _reflected


# the frame rates a saved take may have, each with its fbx.FbxTime.EMode's
# name: the rates the sdk's modes report, but eCustom (no custom rate can be
# set in Maya 2025's binding), eFrames30Drop (it reports 0) and
# eNTSCDropFrame (it repeats 30000/1001)
_FBX_FRAME_RATES = (
    (24000.0 / 1001.0, "eFilmFullFrame"),
    (24.0, "eFrames24"),
    (25.0, "ePAL"),
    (30000.0 / 1001.0, "eNTSCFullFrame"),
    (30.0, "eFrames30"),
    (48.0, "eFrames48"),
    (50.0, "eFrames50"),
    (60000.0 / 1001.0, "eFrames59dot94"),
    (60.0, "eFrames60"),
    (72.0, "eFrames72"),
    (96.0, "eFrames96"),
    (100.0, "eFrames100"),
    (120000.0 / 1001.0, "eFrames119dot88"),
    (120.0, "eFrames120"),
    (1000.0, "eFrames1000"),
)

def _fbx_rate_mode(fps: float) -> Optional[str]:
    """the name of the fbx.FbxTime.EMode of ``fps`` (to 1e-9 relative), None
    for a rate no mode carries"""
    for rate, mode in _FBX_FRAME_RATES:
        if abs(fps - rate) <= 1e-9 * rate:
            return mode
    return None


def _take_rig(clip) -> list:
    """what one rig is made of, per node: name, parent's name, node_type,
    rotate_order, segment_scale_compensate"""
    names = {node.uuid: node.name for node in clip}
    return [
        (node.name, names.get(node.parent_uuid), node.node_type, int(node.rotate_order), bool(node.segment_scale_compensate))
        for node in clip
    ]


def _storage(target) -> Optional["_Clip"]:
    """the storage of the clip a per-take target belongs to: a ClipData, a
    part of one, its frames, or one node of it; None for anything else"""
    if isinstance(target, _Frames):
        target = target._part
    if isinstance(target, _Part):
        return target._engine
    if isinstance(target, _Clip) and not isinstance(target, _View):
        return target
    return None


def _take_label(target, index: int) -> str:
    """the take a target belongs to, as an error names it"""
    take = getattr(_storage(target), "_take", "")
    return f"take {index} ({take!r})" if take else f"take {index}"


def _take_values(value, targets: list, name: str) -> list:
    """the value each of ``targets`` takes for ``name``: a PerTake's own,
    anything else whole for each, every one checked before any is written

    A value for an array a target holds must fit its shape, read one way:
    first a one-node frame axis's rule (an (F, 1) column takes a flat
    (F,)), then ``np.broadcast_to`` the shape it holds. ValueError names
    the take that does not fit, or a PerTake of another length.
    """
    if isinstance(value, PerTake):
        if len(value) != len(targets):
            raise ValueError(f"{len(value)} values for {len(targets)} takes: a PerTake holds one per take")
        values = list(value)
    else:
        values = [value] * len(targets)
    for index, (target, item) in enumerate(zip(targets, values)):
        current = getattr(target, name, None)
        if not isinstance(current, np.ndarray) or isinstance(item, (str, bytes)):
            continue
        try:
            array = np.asarray(item, dtype=float)
        except (TypeError, ValueError):
            continue  # the take's own setter says what is wrong with it
        if current.ndim == 2 and current.shape[1] == 1 and array.shape == (current.shape[0],):
            array = array[:, None]
        try:
            np.broadcast_to(array, current.shape)
        except ValueError:
            raise ValueError(
                f"{_take_label(target, index)} holds {name} as {current.shape}, which {array.shape} "
                f"does not fit; no take was written"
            ) from None
    return values


# the members a write solves into a node's channels: put back through their
# own setter they would be solved again, so their channels are put back
_TAKE_SOLVED   = ("matrix", "world_matrix", "quaternion")
_TAKE_CHANNELS = ("translate", "rotate", "scale", "shear", "rotate_axis", "joint_orient")

# the members a write folds through the take: a joint that becomes another
# type folds its joint orient into rotate on every frame and resets its
# segment_scale_compensate, radius and draw_style, so the whole take is held
_TAKE_WHOLE = ("node_type",)

# what a whole take's hold leaves as it is: a node's links to the rigs that
# own or list it, and its cached world matrix, which the put back drops; a
# clip's node list and blocks, held apart, its structure counts, which the
# put back moves on, and the caches they key
_HOLD_NODE_SKIP = ("_hierarchy", "_listers", "_world_matrix")
_HOLD_CLIP_SKIP = (
    "list",
    "_blocks",
    "_index_version",
    "_structure_version",
    "_rig_index_cache",
    "_parent_rows_cache",
    "_column_place_cache",
)


def _take_of(target) -> Optional["ClipData"]:
    """the storage of the take a write to ``target`` reaches: a clip's, its
    frames', a part of it's, or the one the nodes of a list belong to; None
    for a list of no node"""
    clip = _storage(target)
    if clip is not None:
        return clip
    for node in getattr(target, "list", ()):
        return node._hierarchy
    return None


def _held_copy(value):
    """a copy of an array or a dict a hold keeps beside it, None for any
    other value, which a write replaces rather than changes"""
    if isinstance(value, np.ndarray):
        return np.array(value)
    if isinstance(value, dict):
        return dict(value)
    return None


def _take_whole(clip) -> Optional[tuple]:
    """one take held whole, for :func:`_put_whole`: every frame block, the
    array and a copy of it, the clip's own fields (the columns, the bound
    frame, the timebase, the record, the name, the rest pose), its nodes in
    their order, parents among their fields, and every node's own fields,
    an array or a dict with a copy of it. It walks the nodes, not the
    frames; None for no clip"""
    if clip is None:
        return None
    blocks = {channel: (block, block.copy()) for channel, block in clip._blocks.items()}
    own    = {name: value for name, value in clip.__dict__.items() if name not in _HOLD_CLIP_SKIP}
    if "_columns" in own:
        own["_columns"] = list(own["_columns"])
    if "_animated" in own:
        own["_animated"] = {channel: np.array(keyed) for channel, keyed in own["_animated"].items()}
    if "_user_keys" in own:
        own["_user_keys"] = {
            uuid: {name: np.array(rows) for name, rows in keys.items()} for uuid, keys in own["_user_keys"].items()
        }
    if own.get("_curves"):
        # each source as it is: its place, and what says whether it is valid
        own["_curves"] = (
            own["_curves"],
            {
                uuid: {key: (curve, curve._link, curve._stale, curve._synced) for key, curve in keys.items()}
                for uuid, keys in own["_curves"].items()
            },
        )
    own.pop("_pack", None)
    own.pop("_fast", None)
    nodes = list(clip.list)
    fields = [
        {name: (value, _held_copy(value)) for name, value in node.__dict__.items() if name not in _HOLD_NODE_SKIP}
        for node in nodes
    ]
    return clip, clip._blocks, blocks, own, nodes, fields


def _put_whole(held: Optional[tuple]) -> None:
    """a take as :func:`_take_whole` held it, put back in place: the same
    clip, block arrays and node objects, each field written straight back,
    never through a setter that solves or folds; then its caches retired
    and its nodes bound to its frame again"""
    if held is None:
        return
    clip, kept, blocks, own, nodes, fields = held
    for block, copied in blocks.values():
        block[...] = copied
    kept.clear()
    kept.update((channel, block) for channel, (block, _) in blocks.items())
    for name in [name for name in clip.__dict__ if name not in _HOLD_CLIP_SKIP and name not in own]:
        del clip.__dict__[name]
    clip.__dict__.update(own)
    clip.__dict__["_blocks"] = kept
    if isinstance(own.get("_curves"), tuple):
        sources, state = own["_curves"]
        sources.clear()
        for uuid, keys in state.items():
            sources[uuid] = {}
            for key, (curve, link, stale, synced) in keys.items():
                curve._link, curve._stale, curve._synced = link, stale, synced
                sources[uuid][key] = curve
        clip.__dict__["_curves"] = sources
        clip._check_sources("an edit that failed was undone, and it had changed the curve: the rows play")
    clip.list[:] = nodes
    for node, values in zip(nodes, fields):
        for name in [name for name in node.__dict__ if name not in _HOLD_NODE_SKIP and name not in values]:
            del node.__dict__[name]
        for name, (value, copied) in values.items():
            if isinstance(copied, np.ndarray):
                value[...] = copied
            elif copied is not None:
                value.clear()
                value.update(copied)
            node.__dict__[name] = value
    _structure_changed(clip)
    clip._bind(clip._frame)


def _take_held(target, name: str) -> tuple:
    """what a write of ``name`` can change on one take's ``target``, as it
    is, for :func:`_put_back`: the member's value, an array copied, or the
    channels of a member solved into them; and a clip's rest pose, which a
    relabel of its axes or unit replaces. A member that folds through the
    take (``_TAKE_WHOLE``, ``node_type``) holds the whole take instead
    (:func:`_take_whole`)"""
    if name in _TAKE_WHOLE:
        return None, None, _take_whole(_take_of(target))
    held = []
    for member in _TAKE_CHANNELS if name in _TAKE_SOLVED else (name,):
        value = getattr(target, member)
        held.append((member, np.array(value) if isinstance(value, np.ndarray) else value))
    return held, None, None


def _put_back(target, held: tuple) -> None:
    """``target`` as :func:`_take_held` held it"""
    values, _, whole = held
    if values is None:
        _put_whole(whole)
        return
    for member, value in values:
        setattr(target, member, value)


def _per_take(name: str, writable: bool = True, copied: bool = False) -> property:
    """a property of a ClipList, or of its takes' frame axes or views, that
    reads ``name`` from every take as a PerTake and, ``writable``, writes it to
    every take or none: each checked first (:func:`_take_values`), and when a
    take's own setter refuses, the takes written before it put back as they
    were (:func:`_take_held`: the member, the channels a solved member writes,
    or the whole take for ``node_type``, which folds) and the error raised.
    ``copied``: one value, not a PerTake, is copied for each take, so each
    holds its own"""

    def getter(self) -> PerTake:
        return PerTake(getattr(target, name) for target in self._take_targets())

    def setter(self, value) -> None:
        targets = self._take_targets()
        values  = _take_values(value, targets, name)
        if copied and not isinstance(value, PerTake):
            values = [item.copy() if isinstance(item, HierarchyData) else item for item in values]
        held = [_take_held(target, name) for target in targets]
        done = 0
        try:
            for target, item in zip(targets, values):
                setattr(target, name, item)
                done += 1
        except BaseException:
            for target, kept in zip(targets[: done + 1], held):
                _put_back(target, kept)
            raise

    doc = f"``{name}`` of every take, a PerTake"
    if writable:
        doc += "; a write reaches every take or none"
    if copied:
        doc += ", one value copied for each take"
    getter.__name__ = name
    getter.__doc__  = doc
    setter.__name__ = name
    if not writable:
        return property(getter, doc=doc)
    return property(getter, setter, doc=doc)


class _Takes:
    """The same frame axis or view of every take of a :class:`ClipList`.

    ``clips.frames`` and ``clips.match("L_*")`` give one; it reads and
    writes its members on every take, as a ClipList does:
    ``clips.match("L_*").rotate_y += 5``. On ``clips.frames``, ``[k]``
    gives a PerTake of each take's pose of frame ``k``, live, and ``[a:b]``
    a ClipList of each take's cut; nodes are picked with ``clips.match()``,
    or on one take, ``clips[0]["hips"]``. An item assignment, ``clips.frames[1:3] = other`` or
    ``clips.frames[2] = pose``, one value for every take or a PerTake of
    one each, reaches every take or none: a PerTake of another length
    changes no take, and when a take refuses, every take it reached is put
    back whole, as it was, and the error raised.
    """

    __slots__ = ("_targets", "_owner")

    def __init__(self, targets, owner):
        self._targets = list(targets)
        self._owner   = owner

    def _take_targets(self) -> list:
        return list(self._targets)

    def __len__(self) -> int:
        return len(self._targets)

    def __repr__(self) -> str:
        return f"<{len(self._targets)} takes of {type(self._targets[0]).__name__ if self._targets else 'nothing'}>"

    def __getitem__(self, query):
        if self._targets and all(isinstance(target, _Frames) for target in self._targets):
            # every take's frames: an index is each take's pose of that
            # frame, a slice a ClipList of each take's cut
            if isinstance(query, (int, np.integer)) and not isinstance(query, bool):
                poses = []
                for index, target in enumerate(self._targets):
                    try:
                        poses.append(target[int(query)])
                    except IndexError:
                        raise IndexError(
                            f"frame {query} is past {_take_label(target, index)}, which holds {len(target)} frames"
                        ) from None
                return PerTake(poses)
            if isinstance(query, slice):
                cuts = ClipList(target[query].copy() for target in self._targets)
                if isinstance(self._owner, ClipList) and len(cuts) == len(self._owner):
                    cuts._active = self._owner._active  # the cut of the active take is active
                return cuts
        return _Takes([target[query] for target in self._targets], self._owner)

    def __setitem__(self, query, value) -> None:
        values = list(value) if isinstance(value, PerTake) else [value] * len(self._targets)
        if len(values) != len(self._targets):
            raise ValueError(f"{len(values)} values for {len(self._targets)} takes: a PerTake holds one per take")
        held = [_take_whole(_take_of(target)) for target in self._targets]
        done = 0
        try:
            for target, item in zip(self._targets, values):
                target[query] = item
                done += 1
        except BaseException:
            for kept in held[: done + 1]:
                _put_whole(kept)
            raise

    def match(self, *args, exclude: bool = False, exact: bool = True) -> "_Takes":
        """every take's ``match``, as a _Takes"""
        return _Takes([target.match(*args, exclude=exclude, exact=exact) for target in self._targets], self._owner)

    # every frame of every take: the framed channels and what reads them
    translate             = _per_take("translate")
    rotate                = _per_take("rotate")
    scale                 = _per_take("scale")
    rotate_axis           = _per_take("rotate_axis")
    joint_orient          = _per_take("joint_orient")
    translate_x           = _per_take("translate_x")
    translate_y           = _per_take("translate_y")
    translate_z           = _per_take("translate_z")
    rotate_x              = _per_take("rotate_x")
    rotate_y              = _per_take("rotate_y")
    rotate_z              = _per_take("rotate_z")
    scale_x               = _per_take("scale_x")
    scale_y               = _per_take("scale_y")
    scale_z               = _per_take("scale_z")
    rotate_axis_x         = _per_take("rotate_axis_x")
    rotate_axis_y         = _per_take("rotate_axis_y")
    rotate_axis_z         = _per_take("rotate_axis_z")
    joint_orient_x        = _per_take("joint_orient_x")
    joint_orient_y        = _per_take("joint_orient_y")
    joint_orient_z        = _per_take("joint_orient_z")
    shear                 = _per_take("shear")
    shear_xy              = _per_take("shear_xy")
    shear_xz              = _per_take("shear_xz")
    shear_yz              = _per_take("shear_yz")
    visibility            = _per_take("visibility")
    matrix                = _per_take("matrix")
    world_matrix          = _per_take("world_matrix")
    quaternion            = _per_take("quaternion")
    parent_matrix         = _per_take("parent_matrix",         writable=False)
    inverse_matrix        = _per_take("inverse_matrix",        writable=False)
    world_inverse_matrix  = _per_take("world_inverse_matrix",  writable=False)
    parent_inverse_matrix = _per_take("parent_inverse_matrix", writable=False)
    t    = _per_take("translate")
    r    = _per_take("rotate")
    s    = _per_take("scale")
    ra   = _per_take("rotate_axis")
    jo   = _per_take("joint_orient")
    tx   = _per_take("translate_x")
    ty   = _per_take("translate_y")
    tz   = _per_take("translate_z")
    rx   = _per_take("rotate_x")
    ry   = _per_take("rotate_y")
    rz   = _per_take("rotate_z")
    sx   = _per_take("scale_x")
    sy   = _per_take("scale_y")
    sz   = _per_take("scale_z")
    rax  = _per_take("rotate_axis_x")
    ray  = _per_take("rotate_axis_y")
    raz  = _per_take("rotate_axis_z")
    jox  = _per_take("joint_orient_x")
    joy  = _per_take("joint_orient_y")
    joz  = _per_take("joint_orient_z")
    sh   = _per_take("shear")
    shxy = _per_take("shear_xy")
    shxz = _per_take("shear_xz")
    shyz = _per_take("shear_yz")
    m    = _per_take("matrix")
    wm   = _per_take("world_matrix")
    pm   = _per_take("parent_matrix",         writable=False)
    im   = _per_take("inverse_matrix",        writable=False)
    wim  = _per_take("world_inverse_matrix",  writable=False)
    pim  = _per_take("parent_inverse_matrix", writable=False)


# what a rig edit of a ClipList says after its first line (_every_take)
_EVERY_TAKE_DOC = (
    "Every take is held whole first, its frames, nodes and fields; when a "
    "take refuses, every take is put back as it was, the same clip and node "
    "objects, and the error raised."
)


def _every_take(member):
    """a rig edit of a ClipList's takes, one line of its body: the method
    :func:`forward` makes of ``member``, every take or none. Every take is
    held whole first (:func:`_take_whole`), and when a take refuses, every
    take is put back in place (:func:`_put_whole`) and the error raised.
    ``help()``, REFERENCE.md and the forward-line guard see the line as a
    forwarded method with the item's parameters; :func:`_every_take_text`
    gives it its first line once the class is made"""
    forwarded = forward(member, doc=_EVERY_TAKE_DOC)

    def edit(self, *args, **kwargs):
        held = [_take_whole(_storage(clip)) for clip in self.list]
        try:
            return forwarded(self, *args, **kwargs)
        except BaseException:
            for kept in held:
                _put_whole(kept)
            raise

    for name in ("__name__", "__qualname__", "__doc__", "__signature__"):
        if hasattr(forwarded, name):
            setattr(edit, name, getattr(forwarded, name))
    edit.__wrapped__ = member
    setattr(edit, FORWARD_MARK, getattr(forwarded, FORWARD_MARK))
    return edit


def _every_take_text(cls) -> None:
    """the first line of each rig edit of ``cls`` that :func:`_every_take`
    made, once DataList has finished its line: every take or none, where a
    forward() line says on every item, in order"""
    for raw in vars(cls).values():
        spec = getattr(raw, FORWARD_MARK, None)
        if spec is not None and spec.doc is _EVERY_TAKE_DOC:
            raw.__doc__ = _forward_doc(spec, f"{spec.label}() on every take, every take or none")


# what one rig is made of, per node, as _take_rig lists it
_RIG_PARTS = ("name", "parent", "node_type", "rotate_order", "segment_scale_compensate")


def _same_rig(first, clip, label: str, kept: str) -> None:
    """``clip`` is over ``first``'s skeleton, or ValueError says where it is
    not: the node count, then node by node, by position, what one rig is
    made of (:func:`_take_rig`): name, parent's name, node_type,
    rotate_order and segment_scale_compensate. ``label`` names the take
    checked, ``kept`` the take it is checked against"""
    rule = "every take of a ClipList is over one skeleton, the first take's"
    if len(clip) != len(first):
        raise ValueError(f"{label} holds {len(clip)} nodes, {kept} {len(first)}: {rule}")
    for column, (a, b) in enumerate(zip(_take_rig(first), _take_rig(clip))):
        if a != b:
            part, mine, theirs = next((part, x, y) for part, x, y in zip(_RIG_PARTS, a, b) if x != y)
            node = f"node {column}" if part == "name" else f"node {column} ({a[0]!r})"
            raise ValueError(f"{node}'s {part} is {theirs!r} in {label} and {mine!r} in {kept}: {rule}")


def _adopt_uuids(first, clip) -> None:
    """``clip``'s nodes take ``first``'s uuids, position by position, where
    they differ: each node, its parent link, its block column and its user
    keys move together, so every frame stays with its node, and nothing
    else changes; the clip's caches are retired. A uuid read off the clip
    before it joined is stale"""
    moved = {b.uuid: a.uuid for a, b in zip(first.list, clip.list) if a.uuid != b.uuid}
    if not moved:
        return
    clip._realign()
    clip._columns   = [moved.get(uuid, uuid) for uuid in clip._columns]
    clip._user_keys = {moved.get(uuid, uuid): keys for uuid, keys in clip._user_keys.items()}
    _rename_sources(clip, moved)
    for node in clip.list:
        if node.uuid in moved:
            object.__setattr__(node, "uuid", moved[node.uuid])
        if node.parent_uuid in moved:
            object.__setattr__(node, "parent_uuid", moved[node.parent_uuid])
        for lister in node._listers:
            _structure_changed(lister())
    _structure_changed(clip)


def _rename_sources(clip, mapping: dict) -> None:
    """the curves a clip's rows are baked from, each under the uuid
    ``mapping`` gives its node"""
    engine = clip._engine if isinstance(clip, ClipData) else clip
    held   = engine._curves
    if not held:
        return
    engine._curves = {mapping.get(uuid, uuid): keys for uuid, keys in held.items()}
    engine._pack   = engine._fast = None
    for uuid, keys in engine._curves.items():
        for key, curve in keys.items():
            curve._link = (weakref.ref(engine), uuid, key)


def _renew_uuids(rig, mapping: dict) -> None:
    """every node of ``rig`` takes the uuid ``mapping`` holds for its own,
    ``mapping`` grown with a fresh one where it holds none, its parent link
    rewired; the nodes stay the same objects. A ClipData's block columns and
    user keys move with their nodes, as :func:`_adopt_uuids` moves them, and
    the rig's caches are retired"""
    for node in rig.list:
        mapping.setdefault(node.uuid, generate_uuid())
    if isinstance(rig, (_Clip, ClipData)):
        rig._realign()
        rig._columns   = [mapping.get(uuid, uuid) for uuid in rig._columns]
        rig._user_keys = {mapping.get(uuid, uuid): keys for uuid, keys in rig._user_keys.items()}
        _rename_sources(rig, mapping)
    for node in rig.list:
        object.__setattr__(node, "uuid", mapping[node.uuid])
        if node.parent_uuid in mapping:
            object.__setattr__(node, "parent_uuid", mapping[node.parent_uuid])
        for lister in node._listers:
            _structure_changed(lister())
    _structure_changed(rig)


class ClipList(DataList[ClipData]):
    """Every take of a file, one :class:`ClipData` each, over one skeleton.

    The takes are in file order, one of them active. ``ClipList.load_glb``
    reads a file's animations, each a clip of its own; a take is found by
    its name (``clips["idle"]``, ``"idle" in clips``, ``clips.get("idle")``,
    ``clips.index("idle")``) or its position, and ``clips.take`` lists the
    names.

    Every take is over the skeleton of the first take appended: the same
    nodes, by position, in name, parent, node_type, rotate_order and
    segment_scale_compensate. A clip over any other rig is refused by
    ``append``, ``insert``, ``extend``, an item assignment and a load,
    ValueError naming the first difference, and the list stays as it was.
    A take that joins takes the skeleton's uuids, node by node, its parent
    links, block columns and user keys with them, so one uuid names one
    joint in every take (two loads of one rig, or two rigs built by hand,
    come with their own); its frames and names are as they were. A take
    keys the nodes it moves and holds the others at one value,
    ``clip.keyed`` says which.

    One take is active, ``clips.active``, the ClipData itself: the first
    take until set, by a take's name, its position or the take itself;
    ``Scene.animate(clips)`` plays it, and a save keeps its position as
    ``active``.

    A member of the takes is passed on by a line of its own in the class: a
    value reads as a :class:`PerTake`, one per take (``clips.fps``,
    ``clips.translate``, ``clips.t``), and a write gives every take that value,
    or each its own from a PerTake, every take or none: a value one take cannot
    hold, by its shape or by that take's own setter, changes no take, a
    ``node_type`` that folds a joint's orient into its rotate among them.
    ``clips.frames`` and ``clips.match(...)`` give the same for every take's
    frame axis or selection, an item assignment (``clips.frames[1:3] = other``)
    among them, and chain. A name the class does not declare raises
    AttributeError, on an empty list too.

    The rig edits (``set_rotate_order``, ``swapaxes``,
    ``set_rotate_to_joint_orient``, ``set_joint_orient_to_rotate``,
    ``set_parent``) run on every take, every take or none, as
    ``strip_namespace`` renames every take or none: when a take refuses, every
    take is put back whole, as it was, and the error raised. ``sort`` orders by
    take. ``get_delta`` and ``add_delta`` pair another ClipList by take name,
    any other operand going to every take. ``save`` keeps every take's tree;
    ``Scene.animate`` plays a ClipList of one take. ``sample`` and
    ``resample`` give a ClipList of every take read that way, the active
    take the same one.

    An editor completes every member; it shows a rig edit, a forwarded
    method, as ``(*args, **kwargs)``, its parameters showing in ``help()``
    and REFERENCE.md (a later release gives editors the real ones).
    """

    # saved beside the takes: the active take's position, as "active"
    LIST_FIELDS = ("_active",)

    # the take set active, or None: the first take
    _STATE       = ("_active_clip",)
    _active_clip = None

    def _take_targets(self) -> list:
        return list(self.list)

    # --- one skeleton --- #
    def _admit(self, clip, kept=None) -> None:
        """``clip`` may join the takes ``kept`` (the list's, unless given):
        a ClipData over their skeleton (:func:`_same_rig`), which then
        takes their uuids (:func:`_adopt_uuids`); the first take of an
        empty list defines the skeleton. TypeError for anything else"""
        if not isinstance(clip, ClipData):
            raise TypeError(f"a ClipList holds ClipData objects, not {type(clip).__name__}: {clip!r}")
        if clip.is_view:
            raise TypeError("a ClipList holds clips that own their nodes, not a view of one: pass its copy()")
        kept = self.list if kept is None else kept
        if not kept:
            return
        first = kept[0]
        at    = next((i for i, c in enumerate(self.list) if c is first), 0)
        label = f"take {clip._take!r}" if clip._take else "the take"
        _same_rig(first, clip, label, _take_label(first, at))
        _adopt_uuids(first, clip)

    def append(self, clip) -> None:
        """appends a take over the list's skeleton, the first take's, its
        nodes taking the skeleton's uuids; the first take appended defines
        the skeleton. ValueError names the first difference, TypeError
        anything but a ClipData"""
        self._admit(clip)
        super().append(clip)

    def insert(self, index, clip) -> None:
        """inserts a take, as :meth:`append` admits one"""
        self._admit(clip)
        super().insert(index, clip)

    def __setitem__(self, index, value) -> None:
        """an item assignment, as :meth:`append` admits one, against the
        takes that stay: a take replaced says nothing"""
        if isinstance(index, slice):
            gone   = set(range(*index.indices(len(self.list))))
            kept   = [clip for i, clip in enumerate(self.list) if i not in gone]
            values = list(value)
            for clip in values:
                self._admit(clip, kept)
                kept.append(clip)
            super().__setitem__(index, values)
            return
        at = int(index)
        if at < 0:
            at += len(self.list)
        if not 0 <= at < len(self.list):
            raise IndexError("list assignment index out of range")
        self._admit(value, [clip for i, clip in enumerate(self.list) if i != at])
        super().__setitem__(at, value)

    # --- the active take --- #
    @property
    def active(self) -> Optional[ClipData]:
        """the active take, a ClipData: the one set, while it is in the list,
        else the first take; None for an empty list. Set by a take's name,
        its position or the take itself; None makes the first take active
        again. ``Scene.animate(clips)`` plays it, and a save keeps its
        position as ``active``. ValueError for a name no take holds or two
        share, a position out of range or a clip not in the list"""
        clip = self._active_clip
        if clip is not None and any(c is clip for c in self.list):
            return clip
        return self.list[0] if self.list else None

    @active.setter
    def active(self, value) -> None:
        if value is None:
            self._active_clip = None
        elif isinstance(value, ClipData):
            if not any(c is value for c in self.list):
                raise ValueError(f"active: the clip is not a take of the list; the takes are {self.take}")
            self._active_clip = value
        elif isinstance(value, str):
            found = [c for c in self.list if c._take == value]
            if not found:
                raise ValueError(f"active: no take named {value!r}; the takes are {self.take}")
            if len(found) > 1:
                raise ValueError(f"active: {len(found)} takes are named {value!r}; set it by position")
            self._active_clip = found[0]
        elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            if not -len(self.list) <= int(value) < len(self.list):
                raise ValueError(f"active: take {int(value)} is out of range for {len(self.list)} takes")
            self._active_clip = self.list[int(value)]
        else:
            raise TypeError(
                f"active takes a take's name, its position or the take itself, not {type(value).__name__}: {value!r}"
            )

    @property
    def _active(self) -> Optional[int]:
        """the active take's position, what a file keeps as ``active``; None
        for an empty list"""
        clip = self.active
        return None if clip is None else next(i for i, c in enumerate(self.list) if c is clip)

    @_active.setter
    def _active(self, value) -> None:
        self.active = None if value is None else int(value)

    # --- lookup by take --- #
    def __getitem__(self, query):
        """a take by its name; anything else as a DataList takes it"""
        if isinstance(query, str):
            for clip in self.list:
                if clip.take == query:
                    return clip
            raise KeyError(f"no take named {query!r}; the takes are {self.take}")
        return super().__getitem__(query)

    def __contains__(self, item) -> bool:
        """whether a take of that name, or that clip, is in the list"""
        if isinstance(item, str):
            return any(clip.take == item for clip in self.list)
        return any(clip is item for clip in self.list)

    def index(self, value, start=0, stop=None) -> int:
        """the position of the first take named ``value``, or of that clip,
        searched from ``start`` up to ``stop`` as ``list.index`` searches;
        ValueError when there is none"""
        start, stop, _ = slice(start, stop).indices(len(self))
        for i in range(start, stop):
            clip = self.list[i]
            if clip is value or (isinstance(value, str) and clip.take == value):
                return i
        raise ValueError(f"{value!r} is not a take of the list; the takes are {self.take}")

    def get(self, take: str, default=None):
        """the first take named ``take``, or ``default``"""
        for clip in self.list:
            if clip.take == take:
                return clip
        return default

    @property
    def take(self) -> List[str]:
        """every take's name, in order; written, one name for every take or
        a PerTake of one each, every one checked first"""
        return [clip.take for clip in self.list]

    @take.setter
    def take(self, value) -> None:
        values = _take_values(value, list(self.list), "take")
        for item in values:
            _take_name(item)
        for clip, item in zip(self.list, values):
            clip.take = item

    def sort(self, key=None, reverse: bool = False) -> None:
        """orders the takes, by their names unless ``key`` says otherwise"""
        self.list.sort(key=key or (lambda clip: clip.take), reverse=reverse)

    def renew_uuids(self, mapping: Optional[dict] = None) -> dict:
        """``renew_uuids(mapping)`` on every take with one mapping: the takes
        share one skeleton's uuids and keep sharing the new ones; returns
        the mapping, grown"""
        mapping = {} if mapping is None else mapping
        for clip in self.list:
            clip.renew_uuids(mapping)
        return mapping

    def strip_namespace(self, namespace: Optional[str] = None) -> None:
        """``strip_namespace()`` on every take, every take or none: a take
        that refuses puts back the names of the takes stripped before it,
        their rest poses' too, and raises"""
        held = [[node.name for node in clip] for clip in self.list]
        done = 0
        try:
            for clip in self.list:
                clip.strip_namespace(namespace)
                done += 1
        except ValueError:
            for clip, names in zip(self.list[: done + 1], held):
                for node, name in zip(clip, names):
                    node.name = name
            raise

    # --- every take's frames and selections --- #
    @property
    def frames(self) -> _Takes:
        """every take's frame axis, as a _Takes"""
        return _Takes([clip.frames for clip in self.list], self)

    def match(self, *args, exclude: bool = False, exact: bool = True) -> _Takes:
        """every take's ``match``, the nodes it selects on every frame, as a
        _Takes"""
        return _Takes([clip.match(*args, exclude=exclude, exact=exact) for clip in self.list], self)

    @property
    def frame(self):
        raise AttributeError(_NO_TAKE_FRAME)

    @frame.setter
    def frame(self, value) -> None:
        raise AttributeError(_NO_TAKE_FRAME)

    # --- the pose algebra, take by take --- #
    def _paired(self, other) -> list:
        """each take with what it is paired with: another ClipList's take of
        its name, or ``other`` itself"""
        if not isinstance(other, ClipList):
            return [(clip, other) for clip in self.list]
        mine, theirs = self.take, other.take
        if len(mine) == len(theirs) and not any(mine) and not any(theirs):
            return list(zip(self.list, other.list))  # unnamed takes built by hand: by position
        repeated = sorted({x for x in mine if mine.count(x) > 1} | {x for x in theirs if theirs.count(x) > 1})
        if repeated:
            raise ValueError(f"takes named twice cannot be paired by name: {repeated}")
        missing = [x for x in mine if x not in theirs]
        if missing:
            raise ValueError(f"the other list holds no take {missing[0]!r}; it holds {theirs}")
        return [(clip, other[clip.take]) for clip in self.list]

    def get_delta(self, other, by: str = "index", translate: bool = True) -> "ClipList":
        """every take's :meth:`ClipData.get_delta`, against another
        ClipList's take of its name or against ``other`` itself; the active
        take's delta is active"""
        new         = ClipList(clip.get_delta(item, by=by, translate=translate) for clip, item in self._paired(other))
        new._active = self._active
        return new

    def add_delta(self, delta, by: str = "index", translate: bool = True) -> "ClipList":
        """every take's :meth:`ClipData.add_delta`, with another ClipList's
        take of its name or with ``delta`` itself; the active take's result
        is active"""
        new         = ClipList(clip.add_delta(item, by=by, translate=translate) for clip, item in self._paired(delta))
        new._active = self._active
        return new

    # --- the rig edits, on every take or none --- #
    set_rotate_order           = _every_take(ClipData.set_rotate_order)
    swapaxes                   = _every_take(ClipData.swapaxes)
    set_rotate_to_joint_orient = _every_take(ClipData.set_rotate_to_joint_orient)
    set_joint_orient_to_rotate = _every_take(ClipData.set_joint_orient_to_rotate)
    set_parent                 = _every_take(ClipData.set_parent)

    def save_fbx(self, filename, as_ascii=False) -> None:
        """every take written to one file, as ``cgmath.formats.save_fbx(filename,
        clip=clips)`` writes them: the nodes at the active take's first frame,
        one animation stack a take, the active take's the file's current one"""
        _save_fbx(filename, clip=self, as_ascii=as_ascii)

    # --- reading a file's takes --- #
    @classmethod
    def load_fbx(cls, filename, verbose: bool = True) -> "ClipList":
        """every take of an fbx file over every node, as
        ``cgmath.formats.load_fbx`` reads them, the meshes and skins left
        out: a ClipList in file order, the file's active take active, empty
        for a file holding no take; ``verbose`` False silences the read's
        warnings"""
        from cgmath.formats._load import load_takes

        if cls is not ClipList:
            raise NotImplementedError(f"{cls.__name__}.load_fbx: {_FORK} reads a ClipList")
        clips = load_takes(filename, verbose)
        return ClipList() if clips is None else clips

    @classmethod
    def load_glb(
        cls,
        filename:     str,
        scale_factor: float = 100.0,
        fps:          float = 24.0,
    ) -> "ClipList":
        """every animation of a glb file, one :class:`ClipData` each

        One parse and one rig for the whole file; every take, a glTF
        animation, in file order, read as ``ClipData.load_glb(filename,
        animation=i)`` reads it and named as that names it, each holding its
        own copy of the file's node pose as its rest pose. It reads every
        take, so it takes no take argument: pick one from the list
        (``clips["idle"]``, ``clips[1]``), or read one alone with
        ``ClipData.load_glb(filename, animation=i)``. A file with no
        animation gives an empty list.
        """
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")
        if GLTF2 is None:
            raise ImportError("pygltflib not found")

        model = load_model(os.path.expanduser(filename))
        rig, _ = _glb_rig(HierarchyData, model, scale_factor)
        animations = model.animations or []
        raw        = [x.name or "" for x in animations]
        names      = _take_names(raw, blank=_blank_animation)
        column     = _glb_columns(model, rig, filename)
        clips      = []
        for index, name in enumerate(names):
            clips.append(_public(_glb_take_clip(_Clip, model, rig, column, animations, index, scale_factor, fps, 0, name)))
        return cls(clips)

    # --- every take's timebase --- #
    fps         = _per_take("fps")
    start_frame = _per_take("start_frame")
    end_frame   = _per_take("end_frame", writable=False)
    frame_count = _per_take("frame_count", writable=False)

    # --- the frame every take's rows sit on, what lies between and beyond --- #
    frame_numbers        = _per_take("frame_numbers")
    interpolation        = _per_take("interpolation")
    rotate_interpolation = _per_take("rotate_interpolation")
    pre_infinity         = _per_take("pre_infinity")
    post_infinity        = _per_take("post_infinity")

    def sample(self, frames=None) -> "ClipList":
        """every take's :meth:`ClipData.sample`, a ClipList of its own: with
        no ``frames`` each take on its own whole frames; the active take's
        result is active"""
        new         = ClipList(clip.sample(frames) for clip in self.list)
        new._active = self._active
        return new

    def resample(self, fps: float) -> "ClipList":
        """every take's :meth:`ClipData.resample`, a ClipList of its own;
        the active take's result is active"""
        new         = ClipList(clip.resample(fps) for clip in self.list)
        new._active = self._active
        return new

    # --- the curves every take's rows are baked from --- #
    curves = _per_take("curves", writable=False)

    def rebake(self) -> int:
        """every take's :meth:`ClipData.rebake`; returns how many channels
        were baked again, over every take"""
        return sum(clip.rebake() for clip in self.list)

    def clear_curves(self) -> None:
        """every take's :meth:`ClipData.clear_curves`"""
        for clip in self.list:
            clip.clear_curves()

    # --- every take's nodes, on every frame --- #
    translate = _per_take("translate")
    rotate = _per_take("rotate")
    scale  = _per_take("scale")
    rotate_axis  = _per_take("rotate_axis")
    joint_orient = _per_take("joint_orient")
    translate_x  = _per_take("translate_x")
    translate_y  = _per_take("translate_y")
    translate_z  = _per_take("translate_z")
    rotate_x     = _per_take("rotate_x")
    rotate_y     = _per_take("rotate_y")
    rotate_z     = _per_take("rotate_z")
    scale_x = _per_take("scale_x")
    scale_y = _per_take("scale_y")
    scale_z = _per_take("scale_z")
    rotate_axis_x  = _per_take("rotate_axis_x")
    rotate_axis_y  = _per_take("rotate_axis_y")
    rotate_axis_z  = _per_take("rotate_axis_z")
    joint_orient_x = _per_take("joint_orient_x")
    joint_orient_y = _per_take("joint_orient_y")
    joint_orient_z = _per_take("joint_orient_z")
    shear = _per_take("shear")
    shear_xy                 = _per_take("shear_xy")
    shear_xz                 = _per_take("shear_xz")
    shear_yz                 = _per_take("shear_yz")
    rotate_order             = _per_take("rotate_order")
    segment_scale_compensate = _per_take("segment_scale_compensate")
    visibility               = _per_take("visibility")
    radius = _per_take("radius")
    draw_style = _per_take("draw_style")
    matrix = _per_take("matrix")
    world_matrix          = _per_take("world_matrix")
    quaternion            = _per_take("quaternion")
    parent_matrix         = _per_take("parent_matrix", writable=False)
    inverse_matrix        = _per_take("inverse_matrix", writable=False)
    world_inverse_matrix  = _per_take("world_inverse_matrix", writable=False)
    parent_inverse_matrix = _per_take("parent_inverse_matrix", writable=False)
    uuid  = _per_take("uuid", writable=False)
    keyed = _per_take("keyed", writable=False)
    node_type = _per_take("node_type")
    t    = _per_take("translate")
    r    = _per_take("rotate")
    s    = _per_take("scale")
    ra   = _per_take("rotate_axis")
    jo   = _per_take("joint_orient")
    tx   = _per_take("translate_x")
    ty   = _per_take("translate_y")
    tz   = _per_take("translate_z")
    rx   = _per_take("rotate_x")
    ry   = _per_take("rotate_y")
    rz   = _per_take("rotate_z")
    sx   = _per_take("scale_x")
    sy   = _per_take("scale_y")
    sz   = _per_take("scale_z")
    rax  = _per_take("rotate_axis_x")
    ray  = _per_take("rotate_axis_y")
    raz  = _per_take("rotate_axis_z")
    jox  = _per_take("joint_orient_x")
    joy  = _per_take("joint_orient_y")
    joz  = _per_take("joint_orient_z")
    sh   = _per_take("shear")
    shxy = _per_take("shear_xy")
    shxz = _per_take("shear_xz")
    shyz = _per_take("shear_yz")
    ro   = _per_take("rotate_order")
    ssc  = _per_take("segment_scale_compensate")
    v    = _per_take("visibility")
    radi = _per_take("radius")
    ds   = _per_take("draw_style")
    m    = _per_take("matrix")
    wm   = _per_take("world_matrix")
    pm   = _per_take("parent_matrix",         writable=False)
    im   = _per_take("inverse_matrix",        writable=False)
    wim  = _per_take("world_inverse_matrix",  writable=False)
    pim  = _per_take("parent_inverse_matrix", writable=False)


def _check_per_take(cls, item: type) -> None:
    """every per-take member of ``cls`` names a member ``item`` has, so a
    misspelt line fails at import rather than on the first read"""
    for name, raw in vars(cls).items():
        if isinstance(raw, property) and getattr(raw.fget, "__qualname__", "").startswith("_per_take."):
            if not hasattr(item, raw.fget.__name__):
                raise TypeError(f"{cls.__name__}.{name} reads {raw.fget.__name__!r}, which {item.__name__} lacks")


_check_per_take(ClipList, ClipData)
_check_per_take(_Takes, _FrameAxis)
_every_take_text(ClipList)


# ------------------------------- FILE LOADERS ------------------------------- #


def load(filename: str, mode: Optional[str] = None, **kwargs) -> "HierarchyData":
    """
    The hierarchy the file holds, read as ``mode`` says or as the file
    reads (fbx, glb, or cgmath's own npz / json / pickle), as
    ``HierarchyData.load()`` reads it: an fbx or a glb gives the rig,
    ``kwargs`` going to ``HierarchyData.load_fbx`` / ``load_glb``:
    ``load("rig.fbx", pose="bind")``. A cgmath file takes none and gives a
    :class:`HierarchyData`, whatever class saved it; a saved
    :class:`ClipData` is loaded with ``ClipData.load()``.
    """
    return HierarchyData.load(filename, mode, **kwargs)


def load_fbx(filename: str, verbose: bool = True) -> "HierarchyData":
    """The fbx's skeleton: ``HierarchyData.load_fbx()``."""
    return HierarchyData.load_fbx(filename, verbose=verbose)


def load_glb(
    filename:     str,
    scale_factor: float         = 100.0,
    pose_frame:   Optional[int] = None,
) -> "HierarchyData":
    """The glb's joint hierarchy, names as in the file: ``HierarchyData.load_glb()``."""
    return HierarchyData.load_glb(filename, scale_factor, pose_frame)
