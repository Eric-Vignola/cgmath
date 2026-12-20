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

import numpy as np

from cgmath.formats._fbx_io import EXTRAPOLATION_ON, extrapolate

__all__ = ["playable", "read_keys", "sparse", "write_keys"]

# an fbx extrapolation by its number in the sdk's EExtrapolationType, as a
# curve's infinity names it (constant is 1; relative repetition is 5, which
# the python binding leaves unnamed); any other number reads as constant
INFINITY_OF = {2: "cycle", 3: "oscillate", 4: "linear", 5: "cycle_relative"}

# the bits of a key's tangent mode: auto works the slope out from the keys
# around, alone (Maya's spline), with the clamp (its clamped) or with the
# progressive clamp (its auto); tcb and user hold the slope the file gives.
# A name read off a mode stands only where the slope read is that tangent's
# own, which the curve checks (``AnimCurveData``): any other is "fixed"
TANGENT_AUTO        = 0x100
TANGENT_TCB         = 0x200
TANGENT_USER        = 0x400
TANGENT_CLAMP       = 0x1000
TANGENT_PROGRESSIVE = 0x4000

# the share of a span a handle that is not weighted reaches along time, and
# the shares the sdk keeps a weighted one within
HANDLE_THIRD = 1.0 / 3.0
HANDLE_MIN   = 1e-4
HANDLE_MAX   = 0.99


def _number(member) -> int:
    """an sdk enum as its number, whichever binding hands it over"""
    return int(getattr(member, "value", member))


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
    named by its key's tangent mode where the mode works the slope out
    (auto, clamped) and ``"fixed"`` otherwise. The far side of an end key
    holds the slope the sdk carries on past it, which is the near side's:
    a file holds one slope on an end key (measured). An extrapolation
    counts as an infinity where it goes on for good
    (:data:`EXTRAPOLATION_ON`).
    """
    kinds    = sdk.FbxAnimCurveDef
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
    modes  = np.fromiter(map(_number, map(curve.KeyGetTangentMode, keys)), np.int64, count)
    right  = np.fromiter(map(curve.KeyGetRightDerivative, keys), np.float64, count) / fps
    left   = np.fromiter(map(curve.KeyGetLeftDerivative, keys), np.float64, count) / fps

    # the tangent a mode names: auto alone, with the clamp, with the progressive one
    named       = np.full(count, "fixed", dtype="<U10")
    auto        = ((modes & TANGENT_AUTO) != 0) & ((modes & (TANGENT_TCB | TANGENT_USER)) == 0)
    named[auto] = "spline"
    named[auto & ((modes & TANGENT_CLAMP) != 0)]       = "clamped"
    named[auto & ((modes & TANGENT_PROGRESSIVE) != 0)] = "auto"

    ins        = named.copy()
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
    A slope is written as a number, whatever its tangent's name, so the
    file plays the curve wherever it is read; the name itself the file
    does not keep. The curve goes on past its keys as ``pre`` and ``post``
    say, the source's own infinities unless given (:func:`extrapolate`,
    ``flat`` as it takes it). What a file cannot hold of a curve
    :func:`playable` tells beforehand.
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

    curve.KeyModifyBegin()
    try:
        curve.KeyClear()
        places = []
        for i in range(count):
            place = curve.KeyAdd(times[i])
            place = place[0] if isinstance(place, tuple) else place
            curve.KeySet(place, times[i], values[i], how[i], broken)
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
            curve.KeySetRightDerivative(places[i], out_slopes[i])
            curve.KeySetLeftDerivative(places[i + 1], in_slopes[i + 1])
            if reach is not None:
                curve.KeySetRightTangentWeight(places[i], reach[0][i])
                curve.KeySetLeftTangentWeight(places[i + 1], reach[1][i])
    finally:
        curve.KeyModifyEnd()
    if count > 1:
        extrapolate(curve, pre, post, sdk, held=all(kind == constant for kind in how[:-1]), flat=flat)
