"""Unified transforms math module.

Exposes every public vector, axis, euler, matrix, and quaternion
function under a single namespace using **Numba-style fully-qualified
names** that mirror the underlying compiled kernels.

Old API (the split ``vector`` / ``axis`` / ``euler`` / ``matrix`` /
``quaternion`` modules, dropped when this package was extracted)::

    M = quaternion.to_matrix(q)
    q = matrix.to_quaternion(M)
    P = matrix.point(p, M)
    v = vector.cross(a, b)

New API (this module)::

    from cgmath.transforms import (
        quaternion_to_matrix,
        matrix_to_quaternion,
        matrix_point_multiply,
        vector_cross,
    )
    M = quaternion_to_matrix(q)
    q = matrix_to_quaternion(M)
    P = matrix_point_multiply(p, M)
    v = vector_cross(a, b)

The split modules are not part of this package; the unified names
below are the only supported API.

All Numba kernel imports are deferred to first call -- importing this
module is cheap and does not trigger any JIT compilation.

Naming convention
-----------------

For every public function ``foo`` in module ``X``, the unified name is
``X_foo`` (e.g. ``quaternion.slerp`` -> :func:`quaternion_slerp`).
Where the original function already had a domain-style name (e.g.
``matrix_delta``, ``axis.angle_to_quaternion``), the prefix is kept.

Constants
---------

Maya rotate-order indices::

    XYZ = 0, YZX = 1, ZXY = 2, XZY = 3, YXZ = 4, ZYX = 5

XYZ axis indices::

    X = 0, Y = 1, Z = 2
"""

from __future__ import annotations

import typing

import numpy as np
from cgmath.transforms._numba import sized as _sized
from cgmath.transforms.utils import _match_depth, _set_dimension


# axes as mapped by Maya's rotate order indices
XYZ = 0
YZX = 1
ZXY = 2
XZY = 3
YXZ = 4
ZYX = 5

# XYZ axes indices
X = 0
Y = 1
Z = 2

# a dot product from _TINY to _HUGE kept its sign: outside, its products
# can have underflowed or overflowed. Of two quaternions whose largest
# components multiply to _ROUNDED or more, the products that underflowed
# moved it by under 2^-113 of that: under _TINY it is then a tie to within
# rounding, its sign as good as any taken again
_TINY    = np.finfo(np.float64).tiny
_HUGE    = np.finfo(np.float64).max
_ROUNDED = 2.0**-960


# ===========================================================================
# QUATERNION
# ===========================================================================


def quaternion_slerp(quat0, quat1, weight=0.5, shortest=True):
    """Spherical linear interpolation between two lists of quaternions.

    Mirrors the legacy ``quaternion.slerp``.
    Backed by ``_quaternion_slerp``.

    The arc's angle comes from the difference and the sum of the two
    quaternions, not the ``acos`` of their dot product, so nearly parallel
    ones keep their precision. Both are normalised first, 1e-300 to 1e300
    long. A weight of 0 or 1 returns ``quat0`` or ``quat1`` exactly
    (``quat1`` negated where the arc asked for needs it), any other weight
    a unit quaternion. A zero quaternion has no rotation to normalise, nor
    an arc to pick: between the ends the result is
    ``quat0 + weight * (quat1 - quat0)``. Between the ends, a nan or an inf
    component gives nans; at weight 0 or 1 the end comes back as given,
    even when the other quaternion holds it.

    Args:
        quat0: ``(qi, qj, qk, qw)`` or stack ``(N, 4)``. weight=0 endpoint.
        quat1: ``(qi, qj, qk, qw)`` or stack ``(N, 4)``. weight=1 endpoint.
        weight: scalar or ``(N,)`` blend weights in ``[0, 1]``.
        shortest: take the shortest arc when ``True`` (default). ``False``
            takes the other one, which between two quaternions of one
            rotation has no axis to turn about: the result stays at
            ``quat0``.

    Returns:
        ``(N, 4)`` interpolated quaternions.
    """
    from cgmath.transforms._numba._quaternion import _quaternion_slerp

    quat0  = _set_dimension(quat0,  2)
    quat1  = _set_dimension(quat1,  2)
    weight = _set_dimension(weight, 1)

    quat0, quat1, weight = _match_depth(quat0, quat1, weight)

    dot = np.einsum("...i,...i", quat0, quat1)

    # quaternions whose lengths multiply to under about 1e-308 or over about
    # 1e308 can leave the dot product underflowed or overflowed, its sign
    # lost: where it is not finite, or under _TINY from two whose largest
    # components multiply to under _ROUNDED, it is taken again from the two
    # divided by their largest components. Under _TINY from longer ones it
    # is kept: both arcs are as long to within rounding, and taken again
    # its sign would be the rounding of another sum. A zero quaternion, a
    # nan or an inf has no arc to pick: its dot product comes back nan, and
    # quat1 stays as given
    size = np.abs(dot)
    if size.size and not (size.min() >= _TINY and size.max() <= _HUGE):
        odd  = ~((size >= _TINY) & (size <= _HUGE))
        big0 = np.abs(quat0[odd]).max(axis=-1)
        big1 = np.abs(quat1[odd]).max(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            a     = quat0[odd] / big0[:, None]
            b     = quat1[odd] / big1[:, None]
            again = np.einsum("...i,...i", a, b)
            kept  = np.isfinite(dot[odd]) & (big0 * big1 >= _ROUNDED)
        dot[odd] = np.where(kept, dot[odd], again)

    if shortest:
        sign = dot < 0.0
    else:
        sign = dot >= 0.0
    # np.where rather than fancy-index assignment: _set_dimension hands back
    # the caller's own array when it is already (N, 4) float, so writing in
    # place would negate quaternions the caller still holds
    quat1 = np.where(sign[..., None], -quat1, quat1)

    return _sized(_quaternion_slerp, len(quat0))(quat0, quat1, weight)


def quaternion_dot(quat0, quat1):
    """Dot product between two lists of quaternions.

    Mirrors the legacy ``quaternion.dot``.
    Backed by ``_vector_dot`` (quaternion dot is just 4-vector dot).

    Returns:
        ``(N,)`` floats.
    """
    from cgmath.transforms._numba._vector import _vector_dot

    quat0 = _set_dimension(quat0, 2)
    quat1 = _set_dimension(quat1, 2)
    quat0, quat1 = _match_depth(quat0, quat1)

    return _sized(_vector_dot, len(quat0))(quat0, quat1)


def quaternion_conjugate(quat):
    """Per-quaternion conjugate.  Backed by ``_quaternion_conjugate``."""
    from cgmath.transforms._numba._quaternion import _quaternion_conjugate

    quat = _set_dimension(quat, 2)
    return _sized(_quaternion_conjugate, len(quat))(quat)


def quaternion_inverse(quat):
    """Per-quaternion inverse.  Backed by ``_quaternion_inverse``."""
    from cgmath.transforms._numba._quaternion import _quaternion_inverse

    quat = _set_dimension(quat, 2)
    return _sized(_quaternion_inverse, len(quat))(quat)


def quaternion_negate(quat):
    """Per-quaternion negation.  Backed by ``_quaternion_negate``."""
    from cgmath.transforms._numba._quaternion import _quaternion_negate

    quat = _set_dimension(quat, 2)
    return _sized(_quaternion_negate, len(quat))(quat)


def quaternion_multiply(quat0, quat1):
    """Hamilton product of two lists of quaternions.

    Backed by ``_quaternion_multiply``.
    """
    from cgmath.transforms._numba._quaternion import _quaternion_multiply

    quat0 = _set_dimension(quat0, 2)
    quat1 = _set_dimension(quat1, 2)
    quat0, quat1 = _match_depth(quat0, quat1)

    return _sized(_quaternion_multiply, len(quat0))(quat0, quat1)


def quaternion_add(quat0, quat1):
    """Component-wise quaternion addition.  Backed by ``_quaternion_add``."""
    from cgmath.transforms._numba._quaternion import _quaternion_add

    quat0 = _set_dimension(quat0, 2)
    quat1 = _set_dimension(quat1, 2)
    quat0, quat1 = _match_depth(quat0, quat1)

    return _sized(_quaternion_add, len(quat0))(quat0, quat1)


def quaternion_sub(quat0, quat1):
    """Component-wise quaternion subtraction.  Backed by ``_quaternion_sub``."""
    from cgmath.transforms._numba._quaternion import _quaternion_sub

    quat0 = _set_dimension(quat0, 2)
    quat1 = _set_dimension(quat1, 2)
    quat0, quat1 = _match_depth(quat0, quat1)

    return _sized(_quaternion_sub, len(quat0))(quat0, quat1)


def quaternion_to_matrix(quat):
    """Convert quaternions to 4x4 rotation matrices.

    Backed by ``_quaternion_to_matrix``.
    """
    from cgmath.transforms._numba._quaternion import _quaternion_to_matrix

    quat = _set_dimension(quat, 2)
    return _sized(_quaternion_to_matrix, len(quat))(quat)


def quaternion_normalize(quat):
    """Normalise quaternions to unit length.

    Backed by ``_vector_normalize`` (treats the 4-tuple as a vector).
    """
    from cgmath.transforms._numba._vector import _vector_normalize

    quat = _set_dimension(quat, 2)
    return _sized(_vector_normalize, len(quat))(quat)


def quaternion_to_euler(quat, axes=XYZ):
    """Convert quaternions to euler angles for a given rotate order.

    Backed by ``_quaternion_to_matrix`` -> ``_matrix_to_euler``.

    Args:
        quat: ``(N, 4)`` quaternions.
        axes: rotate-order index (``XYZ`` .. ``ZYX``) or per-quaternion list.

    Returns:
        ``(N, 3)`` euler angles (radians).
    """
    from cgmath.transforms._numba._matrix import _matrix_to_euler
    from cgmath.transforms._numba._quaternion import _quaternion_to_matrix

    quat = _set_dimension(quat, 2)
    axes = _set_dimension(axes, 1, dtype=np.int32)
    quat, axes = _match_depth(quat, axes)

    matrix = _sized(_quaternion_to_matrix, len(quat))(quat)
    return _sized(_matrix_to_euler, len(quat))(matrix, axes)


def quaternion_random(n, seed=None):
    """Generate ``n`` random unit quaternions.

    Backed by ``_euler_to_quaternion`` with random euler input.
    """
    from cgmath.transforms._numba._euler import _euler_to_quaternion

    np.random.seed(seed)
    eu = np.radians(360 - np.random.random((n, 3)) * 720)
    return _sized(_euler_to_quaternion, n)(eu, np.zeros(n, dtype="int32"))


def quaternion_log(quat):
    """Logarithm of unit quaternions -> ``(N, 3)`` rotation vectors.

    The rotation vector is ``axis * angle`` (the Lie-algebra tangent at
    identity). Inverse of :func:`quaternion_exp`. Backed by ``_quaternion_log``.
    """
    from cgmath.transforms._numba._quaternion import _quaternion_log

    quat = _set_dimension(quat, 2)
    return _sized(_quaternion_log, len(quat))(quat)


def quaternion_exp(rotation_vector):
    """Exponential of ``(N, 3)`` rotation vectors -> ``(N, 4)`` unit quaternions.

    Inverse of :func:`quaternion_log`. Backed by ``_quaternion_exp``.
    """
    from cgmath.transforms._numba._quaternion import _quaternion_exp

    rotation_vector = _set_dimension(rotation_vector, 2)
    return _sized(_quaternion_exp, len(rotation_vector))(rotation_vector)


def quaternion_nlerp(quat0, quat1, weight=0.5, shortest=True):
    """Normalised linear interpolation between two lists of quaternions.

    A cheap, small-angle-accurate alternative to :func:`quaternion_slerp`
    (does not preserve constant angular velocity). Backed by ``_quaternion_nlerp``.

    Args:
        quat0: ``(qi, qj, qk, qw)`` or stack ``(N, 4)``. weight=0 endpoint.
        quat1: ``(qi, qj, qk, qw)`` or stack ``(N, 4)``. weight=1 endpoint.
        weight: scalar or ``(N,)`` blend weights in ``[0, 1]``.
        shortest: take the shortest arc when ``True`` (default).

    Returns:
        ``(N, 4)`` unit quaternions.
    """
    from cgmath.transforms._numba._quaternion import _quaternion_nlerp

    quat0  = _set_dimension(quat0,  2)
    quat1  = _set_dimension(quat1,  2)
    weight = _set_dimension(weight, 1)
    quat0, quat1, weight = _match_depth(quat0, quat1, weight)

    dot = np.einsum("...i,...i", quat0, quat1)
    if shortest:
        sign = dot < 0.0
    else:
        sign = dot >= 0.0
    # see quaternion_slerp: never write into the caller's array
    quat1 = np.where(sign[..., None], -quat1, quat1)

    return _sized(_quaternion_nlerp, len(quat0))(quat0, quat1, weight)


def quaternion_intermediate(quat_prev, quat_cur, quat_next):
    """Squad inner-quadrangle control quaternions ``s_i`` from three keys.

    ``s = q_cur * exp(-(log(q_cur^-1 * q_next) + log(q_cur^-1 * q_prev)) / 4)``.
    The relative rotations are hemisphere-canonicalised (shortest arc) before
    the log so the control point follows the intended path. All inputs are
    ``(N, 4)`` unit quaternions. Used to feed :func:`quaternion_squad`.
    """
    from cgmath.transforms._numba._quaternion import (
        _quaternion_conjugate,
        _quaternion_exp,
        _quaternion_log,
        _quaternion_multiply,
    )

    quat_prev = _set_dimension(quat_prev, 2)
    quat_cur  = _set_dimension(quat_cur,  2)
    quat_next = _set_dimension(quat_next, 2)
    quat_prev, quat_cur, quat_next = _match_depth(quat_prev, quat_cur, quat_next)

    count    = len(quat_cur)
    multiply = _sized(_quaternion_multiply, count)
    log      = _sized(_quaternion_log, count)

    # unit quats: conjugate == inverse
    cur_inv  = _sized(_quaternion_conjugate, count)(quat_cur)
    rel_next = multiply(cur_inv, quat_next)
    rel_prev = multiply(cur_inv, quat_prev)

    # shortest-arc canonicalisation so the log takes the intended branch
    rel_next[rel_next[:, 3] < 0.0] = -rel_next[rel_next[:, 3] < 0.0]
    rel_prev[rel_prev[:, 3] < 0.0] = -rel_prev[rel_prev[:, 3] < 0.0]

    inner = _sized(_quaternion_exp, count)(-(log(rel_next) + log(rel_prev)) / 4.0)
    return multiply(quat_cur, inner)


def quaternion_squad(quat0, control0, control1, quat1, weight=0.5):
    """Cubic (C1-continuous) quaternion spline segment (spherical-and-quadrangle).

    ``squad = slerp(slerp(q0, q1, t), slerp(s0, s1, t), 2t(1-t))`` where
    ``control0``/``control1`` are the :func:`quaternion_intermediate` control
    quaternions of the segment endpoints. Reduces to :func:`quaternion_slerp`
    when the controls lie on the geodesic. Backed by :func:`quaternion_slerp`.

    Args:
        quat0: ``(N, 4)`` weight=0 endpoint.
        control0: ``(N, 4)`` control quaternion at ``quat0``.
        control1: ``(N, 4)`` control quaternion at ``quat1``.
        quat1: ``(N, 4)`` weight=1 endpoint.
        weight: scalar or ``(N,)`` blend weights in ``[0, 1]``.

    Returns:
        ``(N, 4)`` unit quaternions.
    """
    quat0    = _set_dimension(quat0,    2)
    control0 = _set_dimension(control0, 2)
    control1 = _set_dimension(control1, 2)
    quat1    = _set_dimension(quat1,    2)
    weight   = _set_dimension(weight,   1)
    quat0, control0, control1, quat1, weight = _match_depth(
        quat0, control0, control1, quat1, weight
    )

    base  = quaternion_slerp(quat0, quat1, weight)
    ctrl  = quaternion_slerp(control0, control1, weight)
    blend = 2.0 * weight * (1.0 - weight)
    return quaternion_slerp(base, ctrl, blend)


# ===========================================================================
# MATRIX
# ===========================================================================


def matrix_identity(count):
    """Build a stack of identity 4x4 matrices.  Backed by ``_matrix_identity``."""
    from cgmath.transforms._numba._matrix import _matrix_identity

    return _sized(_matrix_identity, count)(count)


def matrix_to_euler(matrix, axes=XYZ):
    """Convert 4x4 transform matrices to euler angles.

    Backed by ``_matrix_to_euler``.
    """
    from cgmath.transforms._numba._matrix import _matrix_to_euler

    matrix = _set_dimension(matrix, 3, reshape_matrix=True)
    axes   = _set_dimension(axes, 1, dtype=np.int32)
    matrix, axes = _match_depth(matrix, axes)

    return _sized(_matrix_to_euler, len(matrix))(matrix, axes)


def matrix_to_quaternion(matrix):
    """Convert 4x4 transform matrices to quaternions.

    Backed by ``_matrix_to_quaternion``.
    """
    from cgmath.transforms._numba._matrix import _matrix_to_quaternion

    matrix = _set_dimension(matrix, 3, reshape_matrix=True)
    return _sized(_matrix_to_quaternion, len(matrix))(matrix)


def matrix_normalize(matrix):
    """Re-orthonormalise the rotation block of transform matrices.

    Backed by ``_matrix_normalize``.
    """
    from cgmath.transforms._numba._matrix import _matrix_normalize

    matrix = _set_dimension(matrix, 3, reshape_matrix=True)
    return _sized(_matrix_normalize, len(matrix))(matrix)


def matrix_inverse(matrix):
    """Invert a list of 4x4 transform matrices.  Backed by ``_matrix_inverse``."""
    from cgmath.transforms._numba._matrix import _matrix_inverse

    matrix = _set_dimension(matrix, 3, reshape_matrix=True)
    return _sized(_matrix_inverse, len(matrix))(matrix)


def matrix_transpose(matrix):
    """Transpose a list of 4x4 transform matrices.  Backed by ``_matrix_transpose``."""
    from cgmath.transforms._numba._matrix import _matrix_transpose

    matrix = _set_dimension(matrix, 3, reshape_matrix=True)
    return _sized(_matrix_transpose, len(matrix))(matrix)


def matrix_point_multiply(point, matrix):
    """Transform points by 4x4 matrices.  ``P * M`` row-vector convention.

    Backed by ``_matrix_point_multiply``.

    Args:
        point: ``(N, 3)`` or single ``(3,)`` point(s).
        matrix: ``(N, 4, 4)`` or single ``(4, 4)`` matrix.

    Returns:
        ``(N, 3)`` transformed points.
    """
    from cgmath.transforms._numba._matrix import _matrix_point_multiply

    point  = _set_dimension(point, 2)
    matrix = _set_dimension(matrix, 3, reshape_matrix=True)
    point, matrix = _match_depth(point, matrix)

    return _sized(_matrix_point_multiply, len(point))(point[:, :3], matrix)


def matrix_multiply(matrix0, matrix1):
    """Multiply pairs of 4x4 transform matrices.

    Backed by ``_matrix_multiply``.
    """
    from cgmath.transforms._numba._matrix import _matrix_multiply

    matrix0 = _set_dimension(matrix0, 3, reshape_matrix=True)
    matrix1 = _set_dimension(matrix1, 3, reshape_matrix=True)
    matrix0, matrix1 = _match_depth(matrix0, matrix1)

    return _sized(_matrix_multiply, len(matrix0))(matrix0, matrix1)


def matrix_slerp(matrix0, matrix1, weight=0.5, shortest=True):
    """Spherical interpolation of rotation between two lists of matrices.

    Translation is **ignored**.  Backed by ``_matrix_to_quaternion`` ->
    ``_quaternion_slerp`` -> ``_quaternion_to_matrix``.
    """
    from cgmath.transforms._numba._matrix import _matrix_to_quaternion
    from cgmath.transforms._numba._quaternion import (
        _quaternion_slerp,
        _quaternion_to_matrix,
    )

    matrix0 = _set_dimension(matrix0, 3, reshape_matrix=True)
    matrix1 = _set_dimension(matrix1, 3, reshape_matrix=True)
    weight  = _set_dimension(weight, 1)
    matrix0, matrix1, weight = _match_depth(matrix0, matrix1, weight)

    count         = len(matrix0)
    to_quaternion = _sized(_matrix_to_quaternion, count)
    q0            = to_quaternion(matrix0)
    q1            = to_quaternion(matrix1)

    dot = np.einsum("...i,...i", q0, q1)
    if shortest:
        sign = dot < 0.0
    else:
        sign = dot >= 0.0
    q1[sign] = -q1[sign]

    q = _sized(_quaternion_slerp, count)(q0, q1, weight)
    return _sized(_quaternion_to_matrix, count)(q)


def matrix_interpolate(matrix0, matrix1, weight=0.5, shortest=True):
    """Decomposed SRT interpolation between two lists of transform matrices.

    Scale: lerp.  Rotation: slerp (shortest-arc by default).  Translation: lerp.
    """
    from cgmath.transforms._numba._matrix import _matrix_to_quaternion
    from cgmath.transforms._numba._quaternion import (
        _quaternion_slerp,
        _quaternion_to_matrix,
    )
    from cgmath.transforms._numba._vector import _vector_lerp

    matrix0 = _set_dimension(matrix0, 3, reshape_matrix=True)
    matrix1 = _set_dimension(matrix1, 3, reshape_matrix=True)
    weight  = _set_dimension(weight, 1)
    matrix0, matrix1, weight = _match_depth(matrix0, matrix1, weight)

    # the scale is divided out in place below
    matrix0 = matrix0.copy()
    matrix1 = matrix1.copy()

    scale0  = np.einsum("...i,...i", matrix0[:, :3, :3], matrix0[:, :3, :3]) ** 0.5
    scale1  = np.einsum("...i,...i", matrix1[:, :3, :3], matrix1[:, :3, :3]) ** 0.5

    matrix0[:, 0, :3] /= scale0[:, 0][:, None]
    matrix0[:, 1, :3] /= scale0[:, 1][:, None]
    matrix0[:, 2, :3] /= scale0[:, 2][:, None]

    matrix1[:, 0, :3] /= scale1[:, 0][:, None]
    matrix1[:, 1, :3] /= scale1[:, 1][:, None]
    matrix1[:, 2, :3] /= scale1[:, 2][:, None]

    count         = len(matrix0)
    to_quaternion = _sized(_matrix_to_quaternion, count)
    lerp          = _sized(_vector_lerp, count)
    q0            = to_quaternion(matrix0)
    q1            = to_quaternion(matrix1)

    dot = np.einsum("...i,...i", q0, q1)
    if shortest:
        sign = dot < 0.0
    else:
        sign = dot >= 0.0
    q1[sign] = -q1[sign]

    q        = _sized(_quaternion_slerp, count)(q0, q1, weight)
    matrix   = _sized(_quaternion_to_matrix, count)(q)

    scale = lerp(scale0, scale1, weight)
    matrix[:, 0, :3] *= scale[:, 0][:, None]
    matrix[:, 1, :3] *= scale[:, 1][:, None]
    matrix[:, 2, :3] *= scale[:, 2][:, None]

    matrix[:, 3, :3] = lerp(matrix0[:, 3, :3], matrix1[:, 3, :3], weight)

    return matrix


def matrix_local(matrix, parent_matrix):
    """Return matrix expressed in the local space of ``parent_matrix``.

    Backed by ``_matrix_multiply`` of ``matrix`` and ``_matrix_inverse(parent)``.
    """
    from cgmath.transforms._numba._matrix import _matrix_inverse, _matrix_multiply

    matrix        = _set_dimension(matrix, 3, reshape_matrix=True)
    parent_matrix = _set_dimension(parent_matrix, 3, reshape_matrix=True)
    matrix, parent_matrix = _match_depth(matrix, parent_matrix)

    inverse = _sized(_matrix_inverse, len(matrix))(parent_matrix)
    return _sized(_matrix_multiply, len(matrix))(matrix, inverse)


def matrix_random(n, seed=None, random_position=False):
    """Generate ``n`` random 4x4 rotation matrices.

    Backed by ``_euler_to_matrix`` with random euler input.
    """
    from cgmath.transforms._numba._euler import _euler_to_matrix

    np.random.seed(seed)
    euler = np.radians(360 - np.random.random((n, 3)) * 720)
    M     = _sized(_euler_to_matrix, n)(euler, np.zeros(n, dtype=np.int32))
    if random_position:
        M[:, 3, :3] = 1 - np.random.random((n, 3)) * 2
    return M


def matrix_flatten(matrix: typing.List[typing.List[float]]) -> typing.List[float]:
    """Flatten a 4x4 matrix to a Maya-style flat 16-element list.

    Pure Python helper (no Numba backing).
    """
    if len(matrix) == 16:
        return matrix
    return [item for sublist in matrix for item in sublist]


def matrix_decompose(
    matrix: np.ndarray,
) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose a 4x4 matrix into ``(translation, rotation, scale)`` 4x4s.

    Pure-NumPy SVD; no Numba backing.  Mirrors
    the legacy ``matrix.decompose_matrix_as_matrices``.
    """
    translation    = matrix[3, :3]
    rotation_scale = matrix[:3, :3]
    U, S, Vt = np.linalg.svd(rotation_scale)
    rotation_matrix              = np.dot(U, Vt)
    scale_matrix                 = np.diag(S)
    translation_matrix           = np.eye(4)
    translation_matrix[3, :3]    = translation
    full_rotation_matrix         = np.eye(4)
    full_rotation_matrix[:3, :3] = rotation_matrix
    full_scale_matrix            = np.eye(4)
    full_scale_matrix[:3, :3]    = scale_matrix
    return translation_matrix, full_rotation_matrix, full_scale_matrix


def matrix_weighted_rotational(
    matrices: typing.List[np.ndarray], weights: typing.List[float]
) -> np.ndarray:
    """Weighted average of 3x3 rotation matrices via scipy ``Rotation``.

    Mirrors the legacy ``matrix.compute_weighed_rotational_matrices``.
    """
    from scipy.spatial.transform import Rotation

    if len(matrices) != len(weights):
        raise ValueError(
            f"length mismatch: got {[len(matrices), len(weights)]}; "
            f"matrices and weights must be the same length"
        )

    weighted_sum = np.sum(
        [matrix * weight for matrix, weight in zip(matrices, weights)], axis=0
    )
    resultant_rotation = Rotation.from_matrix(weighted_sum)
    return resultant_rotation.as_matrix()


def matrix_weighted_transformation(
    transformation_matrices: typing.List[np.ndarray],
    weights:                 typing.List[float],
    flatten:                 bool                    = False,
) -> np.ndarray:
    """Compute a weighted average of 4x4 transformation matrices.

    Mirrors the legacy ``matrix.compute_weighted_transformation``.
    """
    transformation_matrices = np.array(transformation_matrices)
    weights                 = np.array(weights)

    if len(transformation_matrices) != len(weights):
        raise ValueError(
            f"length mismatch: got "
            f"{[len(transformation_matrices), len(weights)]}; "
            f"matrices and weights must be the same length"
        )

    weights_normalized   = weights / np.sum(weights)

    weighted_translation = np.zeros((1, 3))
    rotation_matrices    = []
    weighted_scale       = np.zeros((3, 3))

    for i, matrix in enumerate(transformation_matrices):
        translation_matrix, rotation_matrix, scale_matrix = matrix_decompose(matrix)
        rotation_matrices.append(rotation_matrix[:3, :3])
        weight = weights_normalized[i]
        weighted_translation += weight * np.array(translation_matrix[3, :3])
        weighted_scale       += weight * np.array(scale_matrix[:3, :3])

    weighted_rotation = matrix_weighted_rotational(
        rotation_matrices, weights_normalized
    )
    scale_matrix          = np.eye(4)
    result_matrix         = np.eye(4)
    result_matrix[:3, :3] = weighted_rotation
    scale_matrix[:3, :3]  = weighted_scale
    result_matrix[:3, :3] = np.dot(weighted_rotation, weighted_scale)
    result_matrix[3, :3]  = weighted_translation

    if flatten:
        result_matrix = matrix_flatten(result_matrix)

    return result_matrix


def matrix_delta(
    parent_matrix: typing.List[float], child_matrix: typing.List[float]
) -> typing.List[float]:
    """Offset transform between a parent and child matrix.

    Mirrors the legacy ``matrix.matrix_delta``.
    """
    parent_inverse = matrix_inverse(parent_matrix)
    return matrix_multiply(child_matrix, parent_inverse)


# ===========================================================================
# EULER
# ===========================================================================


def euler_to_matrix(euler, axes=XYZ):
    """Convert euler angles to 4x4 transform matrices.

    Backed by ``_euler_to_matrix``.
    """
    from cgmath.transforms._numba._euler import _euler_to_matrix

    euler = _set_dimension(euler, 2)
    axes  = _set_dimension(axes, 1, dtype=np.int32)
    euler, axes = _match_depth(euler, axes)

    return _sized(_euler_to_matrix, len(euler))(euler, axes)


def euler_to_quaternion(euler, axes=XYZ):
    """Convert euler angles to quaternions.

    Backed by ``_euler_to_quaternion``.
    """
    from cgmath.transforms._numba._euler import _euler_to_quaternion

    euler = _set_dimension(euler, 2)
    axes  = _set_dimension(axes, 1, dtype=np.int32)
    euler, axes = _match_depth(euler, axes)

    return _sized(_euler_to_quaternion, len(euler))(euler, axes)


def euler_slerp(
    euler0, euler1, weight=0.5, axes0=XYZ, axes1=XYZ, axes=XYZ, shortest=True
):
    """Spherical interpolation between two lists of euler angles.

    Backed by ``_euler_to_quaternion`` -> ``_quaternion_slerp`` ->
    ``_quaternion_to_matrix`` -> ``_matrix_to_euler``.

    Turns along the shorter arc between the two rotations, as
    :func:`quaternion_slerp` does, and as Maya's pairBlend does in its
    quaternion mode: ``(0, 0, 0)`` to ``(350, 0, 0)`` degrees half way is
    ``(-5, 0, 0)``, and ``shortest=False`` gives the other arc's
    ``(175, 0, 0)``.

    A half turn apart, both arcs are as long, and the sign of the two
    quaternions' dot product picks one, as in :func:`quaternion_slerp`.
    Where it is 0 or rounds above, the default turns the way ``euler1``'s
    quaternion as converted says, and ``shortest=False`` the other way.
    Where it rounds below 0, as on about 15 to 32% of a 5 degree grid's
    half turns, depending on how the half turn was added, the two swap:
    ``(-170, 30, 60)`` to ``(10, 30, 60)`` degrees half way is
    ``(100, 30, 60)``, and ``(-80, 30, 60)`` with ``shortest=False``.

    Args:
        euler0: ``(N, 3)`` radians, in ``axes0``. weight=0 endpoint.
        euler1: ``(N, 3)`` radians, in ``axes1``. weight=1 endpoint.
        weight: scalar or ``(N,)`` blend weights in ``[0, 1]``.
        axes0: rotate order of ``euler0``, one or one per row.
        axes1: rotate order of ``euler1``, one or one per row.
        axes: rotate order of the result, one or one per row.
        shortest: take the shorter arc when ``True`` (default). ``False``
            takes the other one. Between two angles of one rotation, such
            as a whole turn apart, it runs between two quaternions
            opposite to within rounding. Where they come out opposite to
            within about 2^-50 it has no axis to turn about and the
            result stays at ``euler0``'s rotation; otherwise it turns a
            whole turn about an axis the rounding picks, a half turn off
            half way: ``(152.81, 0, 0)`` to ``(512.81, 0, 0)`` degrees
            gives ``(-27.19, 0, 0)``. Which of the two happens depends on
            how the angles themselves round, sometimes even within a turn
            of zero, so do not rely on ``shortest=False`` between two
            angles of one rotation. The default stays at the rotation at
            any angle.

    Returns:
        ``(N, 3)`` euler angles (radians), in ``axes``.
    """
    from cgmath.transforms._numba._euler import _euler_to_quaternion
    from cgmath.transforms._numba._matrix import _matrix_to_euler
    from cgmath.transforms._numba._quaternion import (
        _quaternion_slerp,
        _quaternion_to_matrix,
    )

    euler0 = _set_dimension(euler0, 2)
    euler1 = _set_dimension(euler1, 2)
    weight = _set_dimension(weight, 1)
    axes0  = _set_dimension(axes0, 1, dtype=np.int32)
    axes1  = _set_dimension(axes1, 1, dtype=np.int32)
    axes   = _set_dimension(axes,  1, dtype=np.int32)

    euler0, euler1, weight, axes0, axes1, axes = _match_depth(
        euler0, euler1, weight, axes0, axes1, axes
    )

    count         = len(euler0)
    to_quaternion = _sized(_euler_to_quaternion, count)
    q0            = to_quaternion(euler0, axes0)
    q1            = to_quaternion(euler1, axes1)

    # the two as converted take whichever arc their signs give: (0, 0, 0) to
    # (350, 0, 0) degrees went the 350 degree way round. The arc is picked
    # as quaternion_slerp picks it. Converted from angles, both are unit and
    # their dot product never needs taking again; a nan has no arc to pick.
    # q1 is the conversion's own array, negated in place
    dot = np.einsum("...i,...i", q0, q1)
    if shortest:
        sign = dot < 0.0
    else:
        sign = dot >= 0.0
    np.negative(q1, out=q1, where=sign[..., None])

    q      = _sized(_quaternion_slerp, count)(q0, q1, weight)
    matrix = _sized(_quaternion_to_matrix, count)(q)

    return _sized(_matrix_to_euler, count)(matrix, axes)


def euler_reorder(euler, from_axes, to_axes):
    """Convert euler angles from one rotate order to another.

    Mirrors the legacy ``euler.to_euler`` (renamed to make
    the intent unambiguous in the unified namespace).
    Backed by ``_euler_to_matrix`` -> ``_matrix_to_euler``.
    """
    from cgmath.transforms._numba._euler import _euler_to_matrix
    from cgmath.transforms._numba._matrix import _matrix_to_euler

    euler     = _set_dimension(euler, 2)
    from_axes = _set_dimension(from_axes, 1, dtype=np.int32)
    to_axes   = _set_dimension(to_axes, 1, dtype=np.int32)
    euler, from_axes, to_axes = _match_depth(euler, from_axes, to_axes)

    M = _sized(_euler_to_matrix, len(euler))(euler, from_axes)
    return _sized(_matrix_to_euler, len(euler))(M, to_axes)


def euler_filter(euler, axes):
    """Remove branch jumps from euler angles sampled over time.

    Frames run along the first axis. Every frame is replaced by whichever
    representation of the same rotation sits closest to the frame before
    it, so the curves stop stepping by 180 or 360 degrees and every frame
    keeps its rotation to rounding, except a frame after one within 1e-6
    radians of the gimbal, which may turn by up to 2e-6 radians (0.000115
    degree). Rounding is that of the angles themselves, a few last bits of
    the largest: 2e-13 radians on angles a thousand radians out, 3e-10 a
    million out.

    ``axes`` is required rather than defaulting: the flip identity depends
    on the rotate order, so the wrong one would quietly stop preserving
    the pose instead of producing a differently valid answer.

    Motion faster than half a turn per frame cannot be recovered, being
    indistinguishable from the same motion running backwards.

    The choice follows maya's filterCurve: the cost sums the axes, a tie
    keeps the frame's own representation, an axis exactly half a turn away
    takes the turn nearer its own value, and a frame after one whose middle
    angle is within 1e-6 radians of +-90 degrees shares the move of its
    outer axes evenly between them. The share turns the frame's rotation
    unless the frame sits at that gimbal too, by twice its distance from
    the pole at most. It is taken where it turns the frame by 2e-6 radians
    or less: on every frame within 1e-6 radians of the same pole, so a run
    of keys a hair off the pole loses the zigzag of its outer axes as in
    filterCurve, and on a frame further off only where it turns it that
    little. The values are filterCurve's up to the first frame filterCurve
    turns by more, off the gimbal after a frame at it: there the frame
    keeps its representation and its rotation, and the two can part from
    that frame on. The two can also part where the last bit of the
    arithmetic decides: between two representations exactly as far apart
    or on an axis exactly half a turn away, on keys more than three turns
    out, and after a frame whose middle angle sits on the last bit of
    those 1e-6 radians, which one may read as at the gimbal and the other
    not. A second pass can decide such a tie the other way, as it can in
    filterCurve: the rotation is the same either way.

    A frame holding a nan or an inf on any axis is left as it is, and the
    next finite frame is filtered against the last finite one, so a single
    degenerate key -- a rotate rebuilt from a matrix scaled to zero -- stays
    on its own frame rather than spreading to the rest of its curve.
    """
    return _euler_filter_by(euler, axes, False)


def _euler_filter_by(euler, axes, squares):
    """:func:`euler_filter`, ``squares`` True by the fbx sdk's cost"""
    from cgmath.transforms._numba._euler import MAYA_EA, _euler_filter

    euler = _set_dimension(euler, 2)
    if euler.shape[-1] != 3:
        raise ValueError(f"expected a trailing axis of 3, got {euler.shape[-1]}")

    axes = _set_dimension(axes, 1, dtype=np.intp)
    if axes.size and (axes.min() < 0 or axes.max() >= len(MAYA_EA)):
        raise ValueError(f"axes must be in 0..{len(MAYA_EA) - 1}")

    shape  = euler.shape
    frames = shape[0]
    if frames < 2 or euler.size == 0:
        return euler.copy()

    curves = euler.reshape(frames, -1, 3)
    count  = curves.shape[1]

    # the axis the flip reflects rather than turns is the middle one of the
    # rotate order, which the kernel reads off MAYA_EA
    try:
        per_curve = np.ascontiguousarray(np.broadcast_to(axes, (count,)))
    except ValueError:
        raise ValueError(
            f"length mismatch: got {[count, len(axes)]}; every input must "
            f"be length {count} or 1"
        ) from None

    # both candidates slide onto the turn nearest the previous frame, then
    # the shorter move wins. summing the axes rather than squaring them is
    # what maya's filterCurve does: cgmath's _tests/test_euler_maya.py checks
    # it against maya 2025 on every key of 222 curves, and its half turns and
    # gimbal shares on 810 more (_tests/test_assets/maya_euler.npz). the two
    # costs can pick differently on a step of under a degree near gimbal;
    # with the middle axis 20 or more degrees from +-90, only once the pose
    # moves 20 degrees or more in a frame. the kernel solves every curve at
    # once and filters in place, so it gets a copy the caller never sees
    out = np.array(curves, dtype=np.float64, order="C", copy=True)

    # the threads share out the curves; a curve's frames run in order, so a
    # single curve is one thread's work however long it is, and runs on one
    _sized(_euler_filter, frames * count if count > 1 else 1)(out, per_curve, squares)

    return out.reshape(shape)


def euler_random(n, seed=None):
    """Generate ``n`` random euler angles in radians."""
    np.random.seed(seed)
    return np.radians(360 - np.random.random((n, 3)) * 720)


# ===========================================================================
# AXIS / ANGLE
# ===========================================================================


def axis_angle_to_quaternion(axis, angle=0.0):
    """Convert axis-angle pairs to quaternions.  Backed by ``_axis_angle_to_quaternion``."""
    from cgmath.transforms._numba._axis import _axis_angle_to_quaternion

    axis  = _set_dimension(axis, 2)
    angle = _set_dimension(angle, 1)
    axis, angle = _match_depth(axis, angle)

    return _sized(_axis_angle_to_quaternion, len(axis))(axis, angle)


def axis_angle_to_matrix(axis, angle=0.0):
    """Convert axis-angle pairs to 4x4 rotation matrices.

    Backed by ``_axis_angle_to_matrix``.
    """
    from cgmath.transforms._numba._axis import _axis_angle_to_matrix

    axis  = _set_dimension(axis, 2)
    angle = _set_dimension(angle, 1)
    axis, angle = _match_depth(axis, angle)

    return _sized(_axis_angle_to_matrix, len(axis))(axis, angle)


def axis_angle_to_euler(axis, angle=0.0, axes=XYZ):
    """Convert axis-angle pairs to euler angles.

    Backed by ``_axis_angle_to_matrix`` -> ``_matrix_to_euler``.
    """
    from cgmath.transforms._numba._axis import _axis_angle_to_matrix
    from cgmath.transforms._numba._matrix import _matrix_to_euler

    axis  = _set_dimension(axis, 2)
    angle = _set_dimension(angle, 1)
    axes  = _set_dimension(axes, 1, dtype=np.int32)
    axis, angle, axes = _match_depth(axis, angle, axes)

    M = _sized(_axis_angle_to_matrix, len(axis))(axis, angle)
    return _sized(_matrix_to_euler, len(axis))(M, axes)


# ===========================================================================
# VECTOR
# ===========================================================================


def vector_to_matrix(vector0, vector1, aim_axis=X, up_axis=Y):
    """Build 4x4 rotation matrices from aim + up vector pairs.

    Backed by ``_vector_to_matrix``.
    """
    from cgmath.transforms._numba._vector import _vector_to_matrix

    vector0  = _set_dimension(vector0, 2)
    vector1  = _set_dimension(vector1, 2)
    aim_axis = _set_dimension(aim_axis, 1, dtype=np.int32) % 3
    up_axis  = _set_dimension(up_axis, 1, dtype=np.int32) % 3
    vector0, vector1, aim_axis, up_axis = _match_depth(
        vector0, vector1, aim_axis, up_axis
    )

    to_matrix = _sized(_vector_to_matrix, len(vector0))
    return to_matrix(vector0, vector1, aim_axis, up_axis)


def vector_to_quaternion(vector0, vector1, aim_axis=X, up_axis=Y):
    """Build quaternions from aim + up vector pairs.

    Backed by ``_vector_to_matrix`` -> ``_matrix_to_quaternion``.
    """
    from cgmath.transforms._numba._matrix import _matrix_to_quaternion
    from cgmath.transforms._numba._vector import _vector_to_matrix

    vector0  = _set_dimension(vector0, 2)
    vector1  = _set_dimension(vector1, 2)
    aim_axis = _set_dimension(aim_axis, 1, dtype=np.int32) % 3
    up_axis  = _set_dimension(up_axis, 1, dtype=np.int32) % 3
    vector0, vector1, aim_axis, up_axis = _match_depth(
        vector0, vector1, aim_axis, up_axis
    )

    to_matrix = _sized(_vector_to_matrix, len(vector0))
    M         = to_matrix(vector0, vector1, aim_axis, up_axis)
    return _sized(_matrix_to_quaternion, len(vector0))(M)


def vector_to_euler(vector0, vector1, aim_axis=X, up_axis=Y, axes=XYZ):
    """Build euler angles from aim + up vector pairs.

    Backed by ``_vector_to_matrix`` -> ``_matrix_to_euler``.
    """
    from cgmath.transforms._numba._matrix import _matrix_to_euler
    from cgmath.transforms._numba._vector import _vector_to_matrix

    vector0  = _set_dimension(vector0, 2)
    vector1  = _set_dimension(vector1, 2)
    aim_axis = _set_dimension(aim_axis, 1, dtype=np.int32) % 3
    up_axis  = _set_dimension(up_axis, 1, dtype=np.int32) % 3
    axes     = _set_dimension(axes, 1, dtype=np.int32)
    vector0, vector1, aim_axis, up_axis, axes = _match_depth(
        vector0, vector1, aim_axis, up_axis, axes
    )

    to_matrix = _sized(_vector_to_matrix, len(vector0))
    M         = to_matrix(vector0, vector1, aim_axis, up_axis)
    return _sized(_matrix_to_euler, len(vector0))(M, axes)


def vector_cross(vector0, vector1):
    """Cross product of two lists of vectors.  Backed by ``_vector_cross``."""
    from cgmath.transforms._numba._vector import _vector_cross

    vector0 = _set_dimension(vector0, 2)
    vector1 = _set_dimension(vector1, 2)
    vector0, vector1 = _match_depth(vector0, vector1)

    return _sized(_vector_cross, len(vector0))(vector0, vector1)


def vector_dot(vector0, vector1):
    """Dot product of two lists of vectors.  Backed by ``_vector_dot``."""
    from cgmath.transforms._numba._vector import _vector_dot

    vector0 = _set_dimension(vector0, 2)
    vector1 = _set_dimension(vector1, 2)
    vector0, vector1 = _match_depth(vector0, vector1)

    return _sized(_vector_dot, len(vector0))(vector0, vector1)


def vector_magnitude(vector):
    """Magnitude (L2 norm) of vectors.  Backed by ``_vector_magnitude``."""
    from cgmath.transforms._numba._vector import _vector_magnitude

    vector = _set_dimension(vector, 2)
    return _sized(_vector_magnitude, len(vector))(vector)


def vector_normalize(vector):
    """Normalise vectors to unit length.  Backed by ``_vector_normalize``."""
    from cgmath.transforms._numba._vector import _vector_normalize

    vector = _set_dimension(vector, 2)
    return _sized(_vector_normalize, len(vector))(vector)


def vector_slerp(vector0, vector1, weight=0.5):
    """Spherical interpolation between two lists of vectors.

    ``(vector0 * sin((1 - weight) * angle) + vector1 * sin(weight * angle))
    / sin(angle)``, ``angle`` the one between the two, on the vectors as
    given. The direction goes from ``vector0``'s to ``vector1``'s along the
    great arc between them. Between two of one length it turns at a steady
    rate and keeps the length; between two of different lengths it does
    neither: ``(0, 0, -5)`` to ``(10, 0, 0)`` half way is
    ``(7.07, 0, -3.54)``. Backed by ``_vector_slerp``.

    * A weight of 0 or 1 returns ``vector0`` or ``vector1`` exactly.
    * Parallel vectors lerp, the formula's limit, and nearly parallel ones
      turn by an angle as precise as their own.
    * Nearly opposite vectors of one length turn along their arc. Of
      different lengths they grow as ``1 / (pi - angle)``, as the formula
      does: ``(1, 0, 0)`` to ``(-2, 1e-6, 0)`` half way is
      ``(-2e6, 2, 0)``.
    * Opposite vectors have no plane to turn in, and the formula no
      answer: the direction turns toward the world axis along
      ``vector0``'s smallest component, the first of a tie -- through +Y
      from +X or -X, through +X from +-Y and +-Z -- and the length goes
      linearly from one's to the other's, the formula's limit between two
      of one length. Nearly opposite ones turn in their own plane, so the
      result jumps as a pair passes through opposite, as any choice of
      plane would.
    * A zero vector has no direction: the result is
      ``vector0 + weight * (vector1 - vector0)``.
    * Vectors 1e-300 to 1e300 long. Between the ends, a nan or an inf
      component gives nans; at weight 0 or 1 the end comes back as given,
      even when the other vector holds it.

    Args:
        vector0: ``(x, y, z)`` or stack ``(N, 3)``. weight=0 endpoint.
        vector1: ``(x, y, z)`` or stack ``(N, 3)``. weight=1 endpoint.
        weight: scalar or ``(N,)`` blend weights in ``[0, 1]``.

    Returns:
        ``(N, 3)`` interpolated vectors.
    """
    from cgmath.transforms._numba._vector import _vector_slerp

    vector0 = _set_dimension(vector0, 2)
    vector1 = _set_dimension(vector1, 2)
    weight  = _set_dimension(weight,  1)
    vector0, vector1, weight = _match_depth(vector0, vector1, weight)

    return _sized(_vector_slerp, len(vector0))(vector0, vector1, weight)


def vector_lerp(vector0, vector1, weight=0.5):
    """Linear interpolation between two lists of vectors.

    Backed by ``_vector_lerp``.  NaNs are mapped to 0.
    """
    from cgmath.transforms._numba._vector import _vector_lerp

    vector0 = _set_dimension(vector0, 2)
    vector1 = _set_dimension(vector1, 2)
    weight  = _set_dimension(weight,  1)
    vector0, vector1, weight = _match_depth(vector0, vector1, weight)

    lerp = _sized(_vector_lerp, len(vector0))
    return np.nan_to_num(lerp(vector0, vector1, weight))


def vector_arc_to_quaternion(vector0, vector1):
    """Shortest-arc rotation between two lists of vectors as quaternions.

    Backed by ``_vector_arc_to_quaternion``.
    """
    from cgmath.transforms._numba._vector import _vector_arc_to_quaternion

    vector0 = _set_dimension(vector0, 2)
    vector1 = _set_dimension(vector1, 2)
    vector0, vector1 = _match_depth(vector0, vector1)

    return _sized(_vector_arc_to_quaternion, len(vector0))(vector0, vector1)


def vector_arc_to_matrix(vector0, vector1):
    """Shortest-arc rotation between two lists of vectors as 4x4 matrices.

    Backed by ``_vector_arc_to_quaternion`` -> ``_quaternion_to_matrix``.
    """
    from cgmath.transforms._numba._quaternion import _quaternion_to_matrix
    from cgmath.transforms._numba._vector import _vector_arc_to_quaternion

    vector0 = _set_dimension(vector0, 2)
    vector1 = _set_dimension(vector1, 2)
    vector0, vector1 = _match_depth(vector0, vector1)

    quat = _sized(_vector_arc_to_quaternion, len(vector0))(vector0, vector1)
    return _sized(_quaternion_to_matrix, len(vector0))(quat)


def vector_arc_to_euler(vector0, vector1, axes=XYZ):
    """Shortest-arc rotation between two lists of vectors as euler angles.

    Backed by ``_vector_arc_to_quaternion`` -> ``_quaternion_to_matrix``
    -> ``_matrix_to_euler``.
    """
    from cgmath.transforms._numba._matrix import _matrix_to_euler
    from cgmath.transforms._numba._quaternion import _quaternion_to_matrix
    from cgmath.transforms._numba._vector import _vector_arc_to_quaternion

    vector0 = _set_dimension(vector0, 2)
    vector1 = _set_dimension(vector1, 2)
    axes    = _set_dimension(axes, 1, dtype=np.int32)
    vector0, vector1, axes = _match_depth(vector0, vector1, axes)

    quat   = _sized(_vector_arc_to_quaternion, len(vector0))(vector0, vector1)
    matrix = _sized(_quaternion_to_matrix, len(vector0))(quat)
    return _sized(_matrix_to_euler, len(vector0))(matrix, axes)


def vector_angle(vector0, vector1):
    """Arc angle (radians) between two lists of vectors.

    Backed by ``_vector_arc``.
    """
    from cgmath.transforms._numba._vector import _vector_arc

    vector0 = _set_dimension(vector0, 2)
    vector1 = _set_dimension(vector1, 2)
    vector0, vector1 = _match_depth(vector0, vector1)

    return _sized(_vector_arc, len(vector0))(vector0, vector1)


def vector_random(n, seed=None, normalize=False):
    """Generate ``n`` random vectors in ``[-1, 1]^3``.

    When ``normalize=True`` returns unit-length vectors via
    ``_vector_normalize``.
    """
    from cgmath.transforms._numba._vector import _vector_normalize

    if seed is not None:
        np.random.seed(seed)
    if normalize:
        return _sized(_vector_normalize, n)(1 - np.random.random((n, 3)) * 2)
    return 1 - np.random.random((n, 3)) * 2


# ===========================================================================
# Public re-export list
# ===========================================================================

__all__ = [
    # constants
    "XYZ",
    "YZX",
    "ZXY",
    "XZY",
    "YXZ",
    "ZYX",
    "X",
    "Y",
    "Z",
    # quaternion
    "quaternion_slerp",
    "quaternion_dot",
    "quaternion_conjugate",
    "quaternion_inverse",
    "quaternion_negate",
    "quaternion_multiply",
    "quaternion_add",
    "quaternion_sub",
    "quaternion_to_matrix",
    "quaternion_normalize",
    "quaternion_to_euler",
    "quaternion_random",
    "quaternion_log",
    "quaternion_exp",
    "quaternion_nlerp",
    "quaternion_intermediate",
    "quaternion_squad",
    # matrix
    "matrix_identity",
    "matrix_to_euler",
    "matrix_to_quaternion",
    "matrix_normalize",
    "matrix_inverse",
    "matrix_transpose",
    "matrix_point_multiply",
    "matrix_multiply",
    "matrix_slerp",
    "matrix_interpolate",
    "matrix_local",
    "matrix_random",
    "matrix_flatten",
    "matrix_decompose",
    "matrix_weighted_rotational",
    "matrix_weighted_transformation",
    "matrix_delta",
    # euler
    "euler_to_matrix",
    "euler_to_quaternion",
    "euler_slerp",
    "euler_reorder",
    "euler_random",
    "euler_filter",
    # axis / angle
    "axis_angle_to_quaternion",
    "axis_angle_to_matrix",
    "axis_angle_to_euler",
    # vector
    "vector_to_matrix",
    "vector_to_quaternion",
    "vector_to_euler",
    "vector_cross",
    "vector_dot",
    "vector_magnitude",
    "vector_normalize",
    "vector_slerp",
    "vector_lerp",
    "vector_arc_to_quaternion",
    "vector_arc_to_matrix",
    "vector_arc_to_euler",
    "vector_angle",
    "vector_random",
]