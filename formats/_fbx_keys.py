"""
A curve's own keys, to and from an fbx file: what an
:class:`~cgmath.hierarchy.anim_curve.AnimCurveData` holds of an
``FbxAnimCurve``, both ways.

A clip read off a file holds a row a frame, the file's curves sampled, and
beside each channel whose rows are one curve's own, that curve's keys
(``clip.curves``): :func:`read_keys` reads them and :func:`write_keys`
writes them back, so a file loaded and saved keeps the keys it was authored
with, where a key a row would bake them.

Times are frame numbers at the take's rate and slopes value per frame, as a
curve holds them; a file holds ticks and value per second. The caller
passes its own ``fbx`` module, as for :mod:`cgmath.formats._fbx_io`.
"""

from __future__ import annotations

from itertools import repeat

import numpy as np

from cgmath.formats._fbx_io import EXTRAPOLATION_ON, extrapolate

__all__ = ["named_modes", "playable", "read_keys", "sparse", "write_keys"]

# an fbx extrapolation by its number in the sdk's EExtrapolationType, as a
# curve's infinity names it (constant is 1; relative repetition is 5, which
# the python binding leaves unnamed); any other number reads as constant
INFINITY_OF = {2: "cycle", 3: "oscillate", 4: "linear", 5: "cycle_relative"}

# the bits of a key's tangent mode: auto works the slope out from the keys
# around, alone (Maya's spline), with the clamp (its clamped) or with the
# progressive clamp (its auto), which holds the time independent bit too;
# tcb and user hold the slope the file gives. A name read off a mode stands
# only where the slope read is that tangent's own, which the curve checks
# (``AnimCurveData``): any other is "fixed"
TANGENT_AUTO        = 0x100
TANGENT_TCB         = 0x200
TANGENT_USER        = 0x400
TANGENT_CLAMP       = 0x1000
TANGENT_INDEPENDENT = 0x2000
TANGENT_PROGRESSIVE = 0x6000

# the mode a key is written with whose tangents are all one of these names:
# auto, time independent as Maya's spline is (the sdk adds that bit to any
# auto mode it is given, measured), with its clamp or its progressive clamp
NAMED_MODES = {
    "spline":  TANGENT_AUTO | TANGENT_INDEPENDENT,
    "clamped": TANGENT_AUTO | TANGENT_CLAMP | TANGENT_INDEPENDENT,
    "auto":    TANGENT_AUTO | TANGENT_PROGRESSIVE,
}

# the share of a span a handle that is not weighted reaches along time, and
# the shares the sdk keeps a weighted one within
HANDLE_THIRD = 1.0 / 3.0
HANDLE_MIN   = 1e-4
HANDLE_MAX   = 0.99


def _number(member) -> int:
    """an sdk enum as its number, whichever binding hands it over"""
    return int(getattr(member, "value", member))


def _member(kind, number: int):
    """the member of the sdk enum ``kind`` that is ``number``, whichever binding hands it over"""
    try:
        return kind(number)
    except (TypeError, ValueError):
        return number


def named_modes(ins, outs, in_slopes, out_slopes, values, cubic, heads, tails) -> np.ndarray:
    """
    The tangent mode each key is written with: one of :data:`NAMED_MODES`
    for a key whose tangents a file names, 0 for any other, which holds its
    slopes as numbers. The keys of one curve or of many end to end:
    ``ins`` and ``outs`` their tangents, ``in_slopes`` and ``out_slopes``
    their slopes, ``values`` as the file holds them (32-bit), ``cubic``
    whether each key starts a cubic span (a curve's last key does, as the
    file holds it), ``heads`` and ``tails`` each curve's first and last key.

    A key's mode rules, and names (:func:`read_keys`), the two sides of the
    cubic span it starts, its own left side where it starts one, and the
    next key's left side where that key starts none; an end key's far side
    is its near one. A key is named where each of those sides is one name
    of :data:`NAMED_MODES`, whose slope the sdk works out as cgmath's rule
    does (``AnimCurveData``), "clamped" only where the sdk's clamp
    surely flattens what cgmath's does: on a neighbour of the same value
    across a cubic span, on the key's own mode. The sdk's clamp reaches
    1e-4 (measured, ``_native.keys``), cgmath's as far as its curve says,
    0.05 by default: a key cgmath's rule flattens beside a neighbour of
    another value holds its slope as a number. A key that starts no cubic span
    names no side and holds its slopes as numbers: on a key that starts a
    constant span the bit of auto is the one that holds the next key's
    value. Nor is a key that follows a straight span named: the sdk gives
    its left side the span's own slope, but Maya, reading the file, gives a
    key's mode to both its sides and bends the span (measured, Maya 2025).
    """
    count = len(ins)
    modes = np.zeros(count, dtype=np.int64)
    if not count:
        return modes
    ins, outs  = np.asarray(ins), np.asarray(outs)
    in_slopes  = np.asarray(in_slopes,  dtype=np.float64)
    out_slopes = np.asarray(out_slopes, dtype=np.float64)
    values     = np.asarray(values,     dtype=np.float32)
    heads      = np.asarray(heads,      dtype=np.bool_)
    tails      = np.asarray(tails,      dtype=np.bool_)
    starts     = np.asarray(cubic, dtype=np.bool_) | tails
    at         = np.arange(count)
    after      = np.minimum(at + 1, count - 1)
    before     = np.maximum(at - 1, 0)
    leaves     = starts & ~tails
    enters     = ~heads & leaves[before]
    lone       = heads & tails
    # the sides a key's mode rules and names
    names_out = leaves | (tails & enters) | lone
    names_in  = (enters & starts) | (heads & leaves) | lone
    rules     = leaves & ~starts[after]
    # a key the straight span before it ends: one that starts no cubic span and holds no value
    after_line = ~heads & ~leaves[before] & ~np.isin(outs[before], ("step", "stepnext"))

    # where the sdk's clamped slope is 0: the slope from the key before to
    # the key after, an end key's its one secant, flattened between two keys
    # where the clamp counts and a neighbour across a cubic span holds its value
    level_before = ~heads & (values == values[before])
    level_after  = ~tails & (values == values[after])
    inner        = ~(heads | tails)
    chord_flat   = np.where(inner, values[after] == values[before], level_before | level_after) | lone
    clamped_flat = chord_flat | (inner & ((level_before & leaves[before]) | (level_after & leaves)))

    for name, bits in NAMED_MODES.items():
        fits = (names_out | names_in | rules) & ~after_line
        fits &= ~names_out | (outs == name)
        fits &= ~names_in | (ins == name)
        fits &= ~rules | (ins[after] == name)
        if name == "clamped":
            fits &= ~leaves | ((out_slopes == 0.0) == clamped_flat)
            fits &= ~(enters & starts) | ((in_slopes == 0.0) == clamped_flat)
            fits &= ~rules | ((in_slopes[after] == 0.0) == chord_flat[after])
        modes[fits] = bits
    return modes


def sparse(curve, frames, fps: float, per_second: int) -> bool:
    """
    Whether ``curve`` holds keys worth keeping beside the rows read off it
    on ``frames``, the take's frame numbers, rising: two keys at least,
    and a key on half the rows between its first key and its last at
    most. A curve keyed on every row is a baked one: the rows are all it
    holds.
    """
    count = curve.KeyGetCount() if curve is not None else 0
    if count < 2:
        return False
    scale = float(fps) / float(per_second)
    first = curve.KeyGetTime(0).Get() * scale
    last  = curve.KeyGetTime(count - 1).Get() * scale
    rows  = int(np.searchsorted(frames, last + 1e-6, side="right") - np.searchsorted(frames, first - 1e-6, side="left"))
    return 2 * count <= rows + 1


def read_keys(curve, fps: float, per_second: int, sdk) -> dict:
    """
    The keys of an fbx curve as an ``AnimCurveData`` takes them, its
    keywords: ``times`` in frames at ``fps``, ``values``, each side's
    tangent and its slope in value per frame, the handles' lengths in
    frames where a key weights one, and the two infinities.

    A segment the file steps is a ``"step"`` out tangent, ``"stepnext"``
    where it takes the next key's value; a straight one is ``"linear"`` on
    both of its sides; a cubic one holds the slopes the sdk reads, each
    named by the tangent mode that rules it where the mode works the slope
    out (auto alone, with its clamp or its progressive clamp: Maya's
    spline, clamped and auto) and ``"fixed"`` otherwise: the key's own,
    and on a key's left side the key before's where the key starts no
    cubic span itself. The far side of an end key holds the slope the sdk
    carries on past it, which is the near side's: a file holds one slope
    on an end key (measured). An extrapolation counts as an infinity where
    it goes on for good (:data:`EXTRAPOLATION_ON`).
    """
    kinds    = sdk.FbxAnimCurveDef
    curved   = kinds.EInterpolationType.eInterpolationCubic
    linear   = kinds.EInterpolationType.eInterpolationLinear
    constant = kinds.EInterpolationType.eInterpolationConstant
    held     = kinds.EConstantMode.eConstantNext
    count    = curve.KeyGetCount()
    keys     = range(count)
    scale    = float(fps) / float(per_second)

    # one sdk call per key and field, looped in C by map() and np.fromiter
    times  = np.fromiter(map(sdk.FbxTime.Get, map(curve.KeyGetTime, keys)), np.int64, count) * scale
    near   = np.round(times)
    times  = np.where(np.abs(times - near) <= 1e-9 * np.maximum(1.0, np.abs(near)), near, times)
    values = np.fromiter(map(curve.KeyGetValue, keys), np.float64, count)
    how    = list(map(curve.KeyGetInterpolation, keys))
    steps  = np.fromiter((kind == constant for kind in how), np.bool_, count)
    lines  = np.fromiter((kind == linear for kind in how), np.bool_, count)
    modes  = np.fromiter(map(_number, map(curve.KeyGetTangentMode, keys, repeat(True, count))), np.int64, count)
    right  = np.fromiter(map(curve.KeyGetRightDerivative, keys), np.float64, count) / fps
    left   = np.fromiter(map(curve.KeyGetLeftDerivative, keys), np.float64, count) / fps

    # the tangent a mode names: auto alone, with the clamp, with the
    # progressive one. KeyGetTangentMode hands every bit of a key's mode
    # over only when asked to include them (its second argument): alone it
    # leaves out the clamps and time independent (measured)
    named       = np.full(count, "fixed", dtype="<U10")
    auto        = ((modes & TANGENT_AUTO) != 0) & ((modes & (TANGENT_TCB | TANGENT_USER)) == 0)
    named[auto] = "spline"
    named[auto & ((modes & TANGENT_CLAMP) != 0)]                         = "clamped"
    named[auto & ((modes & TANGENT_PROGRESSIVE) == TANGENT_PROGRESSIVE)] = "auto"

    # a key's left slope is ruled by its own mode where it starts a cubic
    # span, else by the key before's (measured): its in side is named so
    starts     = np.fromiter((kind == curved for kind in how), np.bool_, count)
    ins        = named.copy()
    ins[1:]    = np.where(starts[1:], named[1:], named[:-1])
    outs       = named.copy()
    in_slopes  = left.copy()
    out_slopes = right.copy()
    if count > 1:
        spans  = np.diff(times)
        secant = np.diff(values) / spans
        first  = steps[:-1]  # the segment leaving key i, by key i
        line   = lines[:-1] & ~first
        outs[:-1][line]        = "linear"
        ins[1:][line]          = "linear"
        out_slopes[:-1][line]  = secant[line]
        in_slopes[1:][line]    = secant[line]
        ins[1:][first]         = "flat"
        out_slopes[:-1][first] = 0.0
        in_slopes[1:][first]   = 0.0
        for i in np.flatnonzero(first).tolist():
            outs[i] = "stepnext" if curve.KeyGetConstantMode(i) == held else "step"
        # an end key's far side: named as its near side, the slope the sdk's
        ins[0]   = outs[0] if outs[0] not in ("step", "stepnext") else "flat"
        outs[-1] = ins[-1]

    made = {
        "values":        values,
        "times":         times,
        "in_tangents":   ins,
        "out_tangents":  outs,
        "in_slopes":     in_slopes,
        "out_slopes":    out_slopes,
        "pre_infinity":  "constant",
        "post_infinity": "constant",
    }
    for side, kind, turns in (
        ("pre_infinity", curve.GetPreExtrapolation(), curve.GetPreExtrapolationCount()),
        ("post_infinity", curve.GetPostExtrapolation(), curve.GetPostExtrapolationCount()),
    ):
        if int(turns) == EXTRAPOLATION_ON:
            made[side] = INFINITY_OF.get(_number(kind), "constant")

    if count > 1:
        cubic    = ~(steps[:-1] | lines[:-1])
        weighted = np.zeros(count - 1, dtype=np.bool_), np.zeros(count - 1, dtype=np.bool_)
        if cubic.any():
            weighted[0][cubic] = [bool(curve.KeyIsRightTangentWeighted(i)) for i in np.flatnonzero(cubic).tolist()]
            weighted[1][cubic] = [bool(curve.KeyIsLeftTangentWeighted(i + 1)) for i in np.flatnonzero(cubic).tolist()]
        if weighted[0].any() or weighted[1].any():
            share_out = np.full(count - 1, HANDLE_THIRD)
            share_in  = np.full(count - 1, HANDLE_THIRD)
            for i in np.flatnonzero(weighted[0]).tolist():
                share_out[i] = curve.KeyGetRightTangentWeight(i)
            for i in np.flatnonzero(weighted[1]).tolist():
                share_in[i] = curve.KeyGetLeftTangentWeight(i + 1)
            # a handle's length along time, in frames; an end key's far
            # side reaches as its near side does
            out_reach           = np.empty(count)
            in_reach            = np.empty(count)
            out_reach[:-1]      = share_out * spans
            in_reach[1:]        = share_in * spans
            out_reach[-1]       = in_reach[-1]
            in_reach[0]         = out_reach[0]
            made["in_weights"]  = in_reach
            made["out_weights"] = out_reach
    return made


def playable(source, pre: str | None = None, post: str | None = None) -> bool:
    """
    Whether an fbx curve plays ``source``, an ``AnimCurveData``, as it is,
    going on past its keys as ``pre`` and ``post`` say (the source's own
    infinities unless given). Two things a file cannot hold (measured on
    the sdk): a slope of its own on the far side of an end key, so a
    linear infinity carries the near side's slope on and the curve's must
    be that one; and a weighted handle outside the share of its span the
    sdk keeps one to (:data:`HANDLE_MIN`, :data:`HANDLE_MAX`). A handle's
    length is kept to about 1e-4 of its span besides, so a weighted curve
    comes back within about 2e-4 of its range.
    """
    count = len(source.times)
    if count < 2:
        return True
    pre  = source.pre_infinity if pre is None else pre
    post = source.post_infinity if post is None else post
    ins, outs = np.asarray(source.in_tangents), np.asarray(source.out_tangents)
    in_slopes, out_slopes = np.asarray(source.in_slopes, dtype=np.float64), np.asarray(source.out_slopes, dtype=np.float64)
    for linear, far, near in (
        (pre == "linear", in_slopes[0], 0.0 if outs[0] in ("step", "stepnext") else out_slopes[0]),
        (post == "linear", out_slopes[-1], 0.0 if outs[-2] in ("step", "stepnext") else in_slopes[-1]),
    ):
        if linear and not abs(far - near) <= 1e-9 * max(1.0, abs(far), abs(near)):
            return False
    if not source.weighted:
        return True
    spans = np.diff(np.asarray(source.times, dtype=np.float64))
    reach = np.asarray(source.out_weights, dtype=np.float64)[:-1] / spans, np.asarray(source.in_weights, dtype=np.float64)[1:] / spans
    loose = np.isin(outs[:-1], ("step", "stepnext")) | ((outs[:-1] == "linear") & (ins[1:] == "linear"))
    fits  = (reach[0] >= HANDLE_MIN) & (reach[0] <= HANDLE_MAX) & (reach[1] >= HANDLE_MIN) & (reach[1] <= HANDLE_MAX)
    return bool(np.all(loose | fits))


def write_keys(
    curve,
    source,
    times:  list,
    sdk,
    fps:    float,
    factor: float        = 1.0,
    lift:   float        = 0.0,
    pre:    str   | None = None,
    post:   str   | None = None,
    flat:   bool         = False,
) -> None:
    """
    ``curve`` given the keys of ``source``, an ``AnimCurveData``, and
    nothing else: one fbx key a key, on the ``FbxTime`` of ``times``, its
    value times ``factor`` plus ``lift``. A ``"step"`` or ``"stepnext"``
    out tangent steps its segment, two ``"linear"`` sides make it a
    straight one, and any other is a cubic one holding the two slopes, in
    value per second, and the handles' reach where the curve weights them.
    A key whose tangents a file names (``"spline"``, ``"clamped"``,
    ``"auto"``, :func:`named_modes`) holds that mode, and the file works
    the slopes it rules out of the keys around, as the curve does; any
    other slope is written as a number, so the file plays the curve
    wherever it is read. The curve goes on past its keys as ``pre`` and
    ``post`` say, the source's own infinities unless given
    (:func:`extrapolate`, ``flat`` as it takes it). What a file cannot
    hold of a curve :func:`playable` tells beforehand.
    """
    kinds    = sdk.FbxAnimCurveDef
    cubic    = kinds.EInterpolationType.eInterpolationCubic
    linear   = kinds.EInterpolationType.eInterpolationLinear
    constant = kinds.EInterpolationType.eInterpolationConstant
    broken   = kinds.ETangentMode.eTangentBreak
    standard = kinds.EConstantMode.eConstantStandard
    held     = kinds.EConstantMode.eConstantNext
    values   = (np.asarray(source.values, dtype=np.float64) * factor + lift).tolist()
    frames   = np.asarray(source.times, dtype=np.float64)
    ins      = np.asarray(source.in_tangents).tolist()
    outs     = np.asarray(source.out_tangents).tolist()
    count    = len(values)
    rate     = float(fps) * factor
    pre      = source.pre_infinity if pre is None else pre
    post     = source.post_infinity if post is None else post

    how = []
    for i in range(count):
        if i < count - 1 and outs[i] in ("step", "stepnext"):
            how.append(constant)
        elif i < count - 1 and outs[i] == "linear" and ins[i + 1] == "linear":
            how.append(linear)
        else:
            how.append(cubic)
    ends = np.arange(count)
    modes = named_modes(
        ins,
        outs,
        source.in_slopes,
        source.out_slopes,
        np.asarray(values, dtype=np.float64).astype(np.float32),
        [kind == cubic for kind in how],
        ends == 0,
        ends == count - 1,
    ).tolist()
    tangents = [broken if not mode else _member(kinds.ETangentMode, mode) for mode in modes]

    curve.KeyModifyBegin()
    try:
        curve.KeyClear()
        places = []
        for i in range(count):
            place = curve.KeyAdd(times[i])
            place = place[0] if isinstance(place, tuple) else place
            curve.KeySet(place, times[i], values[i], how[i], tangents[i])
            if how[i] == constant:
                curve.KeySetConstantMode(place, held if outs[i] == "stepnext" else standard)
            places.append(place)

        in_slopes  = (np.asarray(source.in_slopes, dtype=np.float64) * rate).tolist()
        out_slopes = (np.asarray(source.out_slopes, dtype=np.float64) * rate).tolist()
        reach      = None
        if source.weighted and count > 1:
            spans = np.diff(frames)
            reach = (
                np.clip(np.asarray(source.out_weights, dtype=np.float64)[:-1] / spans, HANDLE_MIN, HANDLE_MAX).tolist(),
                np.clip(np.asarray(source.in_weights, dtype=np.float64)[1:] / spans, HANDLE_MIN, HANDLE_MAX).tolist(),
            )
        for i in range(count - 1):
            if how[i] != cubic:
                continue
            # the next key's left slope is ruled by its own mode where it
            # starts a cubic span, else by this key's; a named mode's the
            # file works out
            if not modes[i]:
                curve.KeySetRightDerivative(places[i], out_slopes[i])
            if not modes[i + 1 if how[i + 1] == cubic else i]:
                curve.KeySetLeftDerivative(places[i + 1], in_slopes[i + 1])
            if reach is not None:
                curve.KeySetRightTangentWeight(places[i], reach[0][i])
                curve.KeySetLeftTangentWeight(places[i + 1], reach[1][i])
    finally:
        curve.KeyModifyEnd()
    if count > 1:
        extrapolate(curve, pre, post, sdk, held=all(kind == constant for kind in how[:-1]), flat=flat)
