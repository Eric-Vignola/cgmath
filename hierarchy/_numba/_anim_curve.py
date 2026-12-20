"""The kernels of an animation curve: a tangent's rule, and the curve read
at a time. :mod:`cgmath.hierarchy.anim_curve` loads them on first use, so
importing ``cgmath.hierarchy`` loads no numba."""

import math

import numpy as np
from numba import njit

from cgmath.hierarchy.anim_curve import (
    _AUTO,
    _CARRIED,
    _CLAMPED,
    _CONSTANT,
    _CYCLE_RELATIVE,
    _FIXED,
    _FLAT,
    _LINEAR,
    _OSCILLATE,
    _PLATEAU,
    _SPLINE,
    _STEP,
    _STEPNEXT,
)

@njit(cache=True)
def _rule_slope(code, side, i, times, values, tolerance):
    """the slope a ruled tangent gives key ``i`` on its in (0) or out (1) side"""
    count = len(times)
    if count < 2 or code == _FLAT:
        return 0.0
    before = i > 0
    after  = i < count - 1
    rise   = (values[i] - values[i - 1]) / (times[i] - times[i - 1]) if before else 0.0
    fall   = (values[i + 1] - values[i]) / (times[i + 1] - times[i]) if after else 0.0
    if code == _LINEAR:
        # the outer side of an end key is flat
        return rise if side == 0 else fall
    if before and after:
        chord = (values[i + 1] - values[i - 1]) / (times[i + 1] - times[i - 1])
    elif after:
        chord = fall
    else:
        chord = rise
    if code == _SPLINE:
        return chord
    if code == _CLAMPED:
        near = np.inf
        if before:
            near = min(near, abs(values[i] - values[i - 1]))
        if after:
            near = min(near, abs(values[i + 1] - values[i]))
        return 0.0 if near <= tolerance else chord
    # plateau and auto: flat on an end key and on a peak, and never past
    # three times the slope to either neighbour, where the curve would
    # overshoot it: plateau goes flat there, auto keeps that much
    if not (before and after):
        return 0.0
    if (values[i] - values[i - 1]) * (values[i + 1] - values[i]) <= 0.0:
        return 0.0
    most = 3.0 * min(abs(rise), abs(fall))
    if abs(chord) <= most:
        return chord
    if code == _PLATEAU:
        return 0.0
    return most if chord > 0.0 else -most


@njit(cache=True)
def _side_slope(side, i, times, values, in_codes, out_codes, in_slopes, out_slopes, tolerance):
    """the slope key ``i`` takes on its in (0) or out (1) side by its ruled
    tangent. The outer side of an end key, clamped or plateau, takes the
    slope of the side that faces the curve, whatever tangent that side is"""
    count = len(times)
    code  = in_codes[i] if side == 0 else out_codes[i]
    outer = (side == 0 and i == 0) or (side == 1 and i == count - 1)
    if outer and count > 1 and (code == _CLAMPED or code == _PLATEAU):
        inner = out_codes[i] if side == 0 else in_codes[i]
        if _LINEAR <= inner <= _AUTO:
            return _rule_slope(inner, 1 - side, i, times, values, tolerance)
        if inner == _STEP or inner == _STEPNEXT:
            return 0.0
        return out_slopes[i] if side == 0 else in_slopes[i]
    return _rule_slope(code, side, i, times, values, tolerance)


@njit(cache=True)
def _resolve(times, values, in_codes, out_codes, in_slopes, out_slopes, tolerance):
    """every ruled key side given its rule's slope, in place; a side that
    holds a value is flat"""
    for i in range(len(times)):
        for side in range(2):
            code   = in_codes[i] if side == 0 else out_codes[i]
            slopes = in_slopes if side == 0 else out_slopes
            if _LINEAR <= code <= _AUTO:
                slopes[i] = _side_slope(side, i, times, values, in_codes, out_codes, in_slopes, out_slopes, tolerance)
            elif code == _STEP or code == _STEPNEXT:
                slopes[i] = 0.0


@njit(cache=True)
def _off_rule(times, values, in_codes, out_codes, in_slopes, out_slopes, tolerance, grain, off_in, off_out):
    """marks each ruled key side whose slope is not its rule's, to within
    ``grain`` of the larger of the two, 1 at least"""
    for i in range(len(times)):
        for side in range(2):
            code  = in_codes[i] if side == 0 else out_codes[i]
            slope = in_slopes[i] if side == 0 else out_slopes[i]
            off   = False
            if _LINEAR <= code <= _AUTO:
                ruled = _side_slope(side, i, times, values, in_codes, out_codes, in_slopes, out_slopes, tolerance)
                off   = not abs(slope - ruled) <= grain * max(1.0, abs(ruled), abs(slope))
            if side == 0:
                off_in[i] = off
            else:
                off_out[i] = off


@njit(cache=True)
def _bezier_time(a, b, x):
    """where the bezier 0, a, b, 1 reads ``x``, in [0, 1]: Newton's method
    kept inside a bracket that halves when a step leaves it"""
    low  = 0.0
    high = 1.0
    u    = x
    for _ in range(64):
        v = 1.0 - u
        f = 3.0 * v * v * u * a + 3.0 * v * u * u * b + u * u * u - x
        if f == 0.0:
            break
        if f < 0.0:
            low = u
        else:
            high = u
        slope = 3.0 * v * v * a + 6.0 * v * u * (b - a) + 3.0 * u * u * (1.0 - b)
        step  = u - f / slope if slope != 0.0 else 0.5 * (low + high)
        if not (low < step < high):
            step = 0.5 * (low + high)
        if step == u:
            break
        u = step
    return u


@njit(cache=True)
def _segment(t, t0, v0, t1, v1, m0, m1, weighted, h0, h1, hold):
    """the curve between two keys at time ``t``: ``m0`` the slope leaving
    the first key, ``m1`` the one entering the second, ``h0`` and ``h1`` the
    lengths of their handles along time when ``weighted``"""
    if hold == 1:
        return v0
    if hold == 2:
        return v1
    span = t1 - t0
    if not weighted:
        # a cubic in time: the handles are a third of the span each
        x  = t - t0
        d1 = span * m0
        d2 = span * m1
        dy = v1 - v0
        c0 = (d1 + d2 - dy - dy) / (span * span * span)
        c1 = (dy + dy + dy - d1 - d1 - d2) / (span * span)
        return x * (x * (x * c0 + c1) + m0) + v0
    a = h0 / span
    c = h1 / span
    if a > 1.0 or c > 1.0:
        # a handle longer than the span: time stays a function of the
        # bezier's parameter inside a*a + c*c + a*c - 2*a - 2*c + 1 <= 0,
        # and a handle past that is shortened along its own direction
        most = 4.0 / 3.0
        if a < most:
            c = min(c, 0.5 * ((2.0 - a) + math.sqrt(max(a * (4.0 - 3.0 * a), 0.0))))
        elif c < most:
            a = min(a, 0.5 * ((2.0 - c) + math.sqrt(max(c * (4.0 - 3.0 * c), 0.0))))
        else:
            a = most
            c = most
    y1 = v0 + m0 * a * span
    y2 = v1 - m1 * c * span
    u  = _bezier_time(a, 1.0 - c, (t - t0) / span)
    v  = 1.0 - u
    return v * v * v * v0 + 3.0 * v * v * u * y1 + 3.0 * v * u * u * y2 + u * u * u * v1


@njit(cache=True)
def _evaluate(times, values, in_slopes, out_slopes, weighted, in_weights, out_weights, holds, pre, post, asked, out):
    """one curve read at each time of ``asked``, into ``out``"""
    count = len(times)
    if count == 0:
        for q in range(len(asked)):
            out[q] = np.nan
        return
    first = times[0]
    last  = times[count - 1]
    run   = last - first
    for q in range(len(asked)):
        t     = asked[q]
        shift = 0.0
        if count == 1:
            out[q] = values[0]
            continue
        if t < first or t > last:
            early = t < first
            kind  = pre if early else post
            if kind == _CONSTANT:
                out[q] = values[0] if early else values[count - 1]
                continue
            if kind == _CARRIED:
                # the outer tangent of the end key, carried on
                if early:
                    out[q] = values[0] + in_slopes[0] * (t - first)
                else:
                    out[q] = values[count - 1] + out_slopes[count - 1] * (t - last)
                continue
            # a period runs from the first key to the last: after them it is
            # [0, run), before them (0, run]
            offset = t - first
            turns  = math.ceil(offset / run) - 1.0 if early else math.floor(offset / run)
            phase  = offset - turns * run
            if kind == _OSCILLATE and turns % 2.0 != 0.0:
                phase = run - phase
            elif kind == _CYCLE_RELATIVE:
                shift = turns * (values[count - 1] - values[0])
            t = first + phase
        low  = 0
        high = count - 1
        while high - low > 1:
            middle = (low + high) // 2
            if times[middle] <= t:
                low = middle
            else:
                high = middle
        if t <= times[low]:
            out[q] = shift + values[low]
        elif t >= times[high]:
            out[q] = shift + values[high]
        else:
            out[q] = shift + _segment(
                t, times[low], values[low], times[high], values[high], out_slopes[low], in_slopes[high], weighted,
                out_weights[low], in_weights[high], holds[low],
            )


@njit(cache=True)
def _evaluate_many(
    starts, times, values, in_slopes, out_slopes, weighted, in_weights, out_weights, holds, pre, post, asked, out,
):
    """curves packed end to end, curve ``c`` the keys ``starts[c]`` to
    ``starts[c + 1]``, each read at every time of ``asked`` into
    ``out[:, c]``"""
    reads = np.empty(len(asked), dtype=np.float64)
    for c in range(len(starts) - 1):
        a = starts[c]
        b = starts[c + 1]
        _evaluate(
            times[a:b], values[a:b], in_slopes[a:b], out_slopes[a:b], weighted[c], in_weights[a:b], out_weights[a:b],
            holds[a:b], pre[c], post[c], asked, reads,
        )
        out[:, c] = reads


@njit(cache=True)
def _settle_many(
    starts, times, values, in_codes, out_codes, in_slopes, out_slopes, weighted, in_weights, out_weights, tolerances,
    grain, pre, post, asked, holds, fine, out,
):
    """curves packed end to end as :func:`_evaluate_many` takes them, each
    as a reader holds it: settled in place as a loader's curve is (a ruled
    side whose slope is not its rule's to within ``grain`` becomes fixed,
    code 0, every other ruled side takes its rule's slope), checked
    (``fine[c]``: times that rise, numbers that are finite, handles longer
    than 0) and, where it is fine, read at every time of ``asked`` into
    ``out[:, c]``, its held sides marked in ``holds``"""
    total   = len(times)
    off_in  = np.zeros(total, dtype=np.bool_)
    off_out = np.zeros(total, dtype=np.bool_)
    reads   = np.empty(len(asked), dtype=np.float64)
    for c in range(len(starts) - 1):
        a     = starts[c]
        b     = starts[c + 1]
        t     = times[a:b]
        v     = values[a:b]
        ic    = in_codes[a:b]
        oc    = out_codes[a:b]
        si    = in_slopes[a:b]
        so    = out_slopes[a:b]
        count = b - a
        good  = count > 0
        for i in range(count):
            if not (math.isfinite(t[i]) and math.isfinite(v[i])):
                good = False
            if i > 0 and not t[i] - t[i - 1] > 0.0:
                good = False
        if good:
            _off_rule(t, v, ic, oc, si, so, tolerances[c], grain, off_in[a:b], off_out[a:b])
            for i in range(count):
                if off_in[a + i] and math.isfinite(si[i]):
                    ic[i] = _FIXED
                if off_out[a + i] and math.isfinite(so[i]):
                    oc[i] = _FIXED
            _resolve(t, v, ic, oc, si, so, tolerances[c])
            for i in range(count):
                if not (math.isfinite(si[i]) and math.isfinite(so[i])):
                    good = False
                if weighted[c] and not (in_weights[a + i] > 0.0 and out_weights[a + i] > 0.0):
                    good = False
        fine[c] = good
        if good:
            for i in range(count):
                if oc[i] == _STEP:
                    holds[a + i] = 1
                elif oc[i] == _STEPNEXT:
                    holds[a + i] = 2
                else:
                    holds[a + i] = 0
            _evaluate(
                t, v, si, so, weighted[c], in_weights[a:b], out_weights[a:b], holds[a:b], pre[c], post[c], asked, reads
            )
            out[:, c] = reads
