"""
The takes of a binary fbx file: its animation stacks, each sampled on
every frame of its span off the one layer that holds curves, as
``cgmath.formats._load._takes`` reads them through the SDK.

A stack (``AnimationStack``) holds layers (``AnimationLayer``), a layer
curve nodes (``AnimationCurveNode``), each on one property of an object
and holding a curve (``AnimationCurve``) for each of its channels:
``d|X``, ``d|Y`` and ``d|Z`` on a vector, one channel named after it on a
number. :class:`Layer` is a layer's curves and where each one sits.
"""

import numpy as np

from cgmath.formats._native import keys as native_keys

__all__ = ["Layer", "evaluate", "frame_rate", "read_takes"]

# the frames a second of each time mode, by its number, as the SDK's
# FbxTime.GetFrameRate gives them (2020.3): 0 is the default mode, 30; 7,
# eFrames30Drop, which the SDK gives 0, is the NTSC rate as load_fbx reads it
_RATES = {
    0:  30.0,
    1:  120.0,
    2:  100.0,
    3:  60.0,
    4:  50.0,
    5:  48.0,
    6:  30.0,
    7:  29.97002997002997,
    8:  29.97002997002997,
    9:  29.97002997002997,
    10: 25.0,
    11: 24.0,
    12: 1000.0,
    13: 23.976023976023978,
    15: 96.0,
    16: 72.0,
    17: 59.94005994005994,
    18: 119.88011988011988,
}

# curves x frames entries sampled in one batch: a few arrays that size are alive at once
_SAMPLE_BUDGET = 2**22

_PIVOTS = ("RotationPivot", "ScalingPivot", "RotationOffset", "ScalingOffset")

# the extrapolations that read the keys again, by the SDK's number: a
# repetition, a mirrored one, a climbing one
_REPEAT, _MIRROR, _CLIMB = 2, 3, 5


def frame_rate(doc, filename: str = "") -> float:
    """the frames a second of a file: its time mode's, or its custom rate
    under the custom mode (14); ValueError for a file holding neither"""
    settings = doc.settings
    rate     = _RATES.get(int(settings.get("TimeMode", 0)))
    if rate is None:
        rate = float(settings.get("CustomFrameRate", -1.0))
        if not rate > 0.0:
            raise ValueError(
                f"load_fbx: {filename!r} holds no frame rate: its time mode is {int(settings.get('TimeMode', 0))} and "
                f"its custom rate {rate}"
            )
    return rate


class Layer:
    """
    One layer of a take: ``obj`` its object, ``curves`` every curve it
    holds (:class:`~cgmath.formats._native.keys.Curves`), a curve being
    named by its row there.
    """

    def __init__(self, doc, obj):
        self.obj  = obj
        self.name = obj.name
        on        = {}
        channels  = {}
        records   = []
        for node in doc.sources(obj, kind="AnimationCurveNode"):
            for target, name in doc.targets(node):
                if target is not None and name is not None:
                    # the first curve node on a property is the property's
                    on.setdefault((target.id, name), node.id)
            held = {}
            for name, curves in doc.on_properties(node).items():
                for curve in curves:
                    if curve.kind == "AnimationCurve":
                        held.setdefault(name, len(records))
                        records.append(curve.record)
            # the node's first channel, the one a number's curve sits on
            lead              = next((name for name in node.rows if name.startswith("d|")), None)
            channels[node.id] = (held, lead)
        self._on       = on
        self._channels = channels
        self.curves    = native_keys.Curves(records, doc.converts)

    @property
    def muted(self) -> bool:
        return bool(self.obj.get("Mute", False))

    def span(self):
        """``(first, last)`` key time in ticks over every curve of the layer
        holding a key, None for a layer holding none"""
        curves = self.curves
        keyed  = curves.counts > 0
        if not keyed.any():
            return None
        starts = curves.starts[keyed]
        return int(curves.when[starts].min()), int(curves.when[starts + curves.counts[keyed] - 1].max())

    def keyed(self, target, name: str) -> bool:
        """whether the layer holds a curve node on the property ``name`` of
        the object ``target``, with a curve or none"""
        return (target.id, name) in self._on

    def row(self, target, name: str, channel=None):
        """the curve on the property ``name`` of ``target``, as its row in
        ``curves``: the one of the channel ``"X"``, ``"Y"`` or ``"Z"``, or
        of the property's first channel with None; None for no curve"""
        node = self._on.get((target.id, name))
        if node is None:
            return None
        held, lead = self._channels[node]
        return held.get(lead if channel is None else "d|" + channel)

    def value(self, row: int, tick: int) -> float:
        """a curve's value at a time, in ticks, as the SDK's ``Evaluate``
        hands it back (:func:`evaluate`): a 32-bit number; with no key, the
        value it rests at"""
        return evaluate(self.curves, row, int(tick))


def _single(value) -> float:
    """a double rounded to 32 bits, as the SDK holds a curve's numbers"""
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.float32(value))


def evaluate(curves, row: int, tick: int) -> float:
    """
    One curve's value at one tick, in the arithmetic of the SDK's
    ``FbxAnimCurve::Evaluate``, which hands back a 32-bit number (measured
    on SDK 2020.3, bit for bit on 344,000 random evaluations of every
    interpolation, slope mode and way of going on past the keys; the
    weighted span alone is not to the bit, see :func:`_weighted`).
    ``curves`` is a :class:`~cgmath.formats._native.keys.Curves`, ``row``
    the curve, ``tick`` the time in the SDK's ticks.

    With no key the curve gives the value it rests at, on a key that key's
    value, between two keys :func:`_between`. Before the first key or after
    the last, as the curve's extrapolation says: the end key's value
    (constant, and keep slope with a count other than -1); keep slope the
    end key's slope carried on, ``value + f(slope * seconds)`` (``f`` a
    rounding to 32 bits, the sum in 32 bits); a repetition, a mirrored one
    or a climbing one the curve at the tick inside its keys that
    ``cgmath.hierarchy.hierarchy._fbx_extrapolated`` names, a climbing one
    raised ``n`` times the last key's value less the first's, ``f(n *
    rise)`` added in 32 bits; past its count of periods the end key's value,
    raised ``count`` times for a climbing one. A kind the SDK does not know
    gives 0 for its count of periods, then the end key's value.
    """
    count = int(curves.counts[row])
    if not count:
        return _single(curves.default[row])
    start = int(curves.starts[row])
    end   = start + count - 1
    first = int(curves.when[start])
    last  = int(curves.when[end])
    if first <= tick <= last:
        return _inside(curves, start, count, tick)

    before = tick < first
    kind, times = (int(x) for x in (curves.pre[row] if before else curves.post[row]))
    edge = start if before else end
    held = float(curves.value32[edge])
    if kind == native_keys.FLAT_PAST or times < 1:
        return held
    if kind == native_keys.SLOPE_PAST:
        if times != native_keys.EXTRAPOLATION_ON:
            return held
        slope   = float((curves.left if before else curves.right)(np.array([edge]))[0])
        seconds = (tick - int(curves.when[edge])) / native_keys.SDK_TICKS
        return _single(held + _single(slope * seconds))
    span = last - first
    if span <= 0:
        return held

    reach  = first - tick if before else tick - last
    period = reach // span + 1
    offset = reach - (period - 1) * span
    rise   = _single(float(curves.value32[end]) - float(curves.value32[start]))
    sign   = -1 if before else 1
    if kind not in (_REPEAT, _MIRROR, _CLIMB):
        return 0.0 if period <= times else held
    if period > times:
        return _single(held + _single(times * sign * rise)) if kind == _CLIMB else held
    ahead = first + offset if before else last - offset
    back  = last - offset if before else first + offset
    value = _inside(curves, start, count, ahead if kind == _MIRROR and period % 2 == 1 else back)
    if kind == _CLIMB:
        value = _single(value + _single(period * sign * rise))
    return value


def _inside(curves, start: int, count: int, tick: int) -> float:
    """the value of the curve whose keys are ``start`` to ``start + count``
    at a tick from its first key to its last"""
    key = start + int(np.searchsorted(curves.when[start : start + count], tick, side="right")) - 1
    if int(curves.when[key]) == tick:
        return float(curves.value32[key])
    return _between(curves, key, tick)


def _between(curves, key: int, tick: int) -> float:
    """
    The value of the span ``key`` starts at a tick strictly inside it.
    ``u`` is the share of the span gone, the ticks gone over the span's, a
    double; ``f`` rounds to 32 bits. Constant: the key's value, or the next
    key's where its flag says. Linear: ``f(v0 + f(v1 - v0) * u)``, the
    product and sum in double.

    Cubic: the bezier of the key's value ``v0``, its right handle ``p1 = f(v0
    + o1)``, the next key's left handle ``p2 = f(v1 - o2)`` and its value
    ``v1``, where ``o1 = f(f(s1 * t) / 3)`` and ``o2 = f(f(s2 * t) / 3)``, ``s1``
    and ``s2`` the two slopes, ``t`` the span's seconds in 32 bits. It is
    worked out by de Casteljau, every lerp ``f(a + d * u)`` in double: the
    first three from ``v0``, ``p1`` and ``p2`` by the steps ``o1``, ``f(f(p2 -
    v0) - o1)`` and ``o2``; the next two and the last by the 32-bit
    differences of the points before. A weighted span is :func:`_weighted`.
    """
    flags = int(curves.flags[key])
    kind  = flags & 0xE
    v0    = float(curves.value32[key])
    v1    = float(curves.value32[key + 1])
    if kind == native_keys.CONSTANT:
        return v1 if flags & native_keys.NEXT else v0
    if kind not in (native_keys.LINEAR, native_keys.CUBIC):
        return 0.0
    t0 = int(curves.when[key])
    t1 = int(curves.when[key + 1])
    u  = (tick - t0) / (t1 - t0)
    if kind == native_keys.LINEAR:
        return _single(v0 + _single(v1 - v0) * u)

    here, after = np.array([key]), np.array([key + 1])
    seconds = _single((t1 - t0) / native_keys.SDK_TICKS)
    s1      = float(curves.right(here)[0])
    s2      = float(curves.left(after)[0])
    if curves.right_weighted(here)[0] or curves.left_weighted(after)[0]:
        w1 = float(curves.right_weight(here)[0])
        w2 = float(curves.left_weight(after)[0])
        return _weighted(v0, v1, _single(s1 * seconds), _single(s2 * seconds), w1, w2, u)
    o1 = _single(_single(s1 * seconds) / 3.0)
    o2 = _single(_single(s2 * seconds) / 3.0)
    p1 = _single(v0 + o1)
    p2 = _single(v1 - o2)
    d2 = _single(_single(p2 - v0) - o1)
    a  = _single(v0 + o1 * u)
    b  = _single(p1 + d2 * u)
    c  = _single(p2 + o2 * u)
    ab = _single(a + _single(b - a) * u)
    bc = _single(b + _single(c - b) * u)
    return _single(ab + _single(bc - ab) * u)


def _weighted(v0: float, v1: float, out_arm: float, in_arm: float, w1: float, w2: float, u: float) -> float:
    """
    A weighted span's value: the bezier whose time runs 0, ``w1``, ``1 -
    w2``, 1 across the span and whose value runs ``v0``, ``p1 = f(v0 +
    o1)``, ``p2 = f(v1 - o2)``, ``v1``, where ``o1 = f(out_arm * w1)``,
    ``o2 = f(in_arm * w2)`` and the arms are the slopes times the span's
    seconds in 32 bits. Its share ``s`` is found by halving [0, 1] in 32
    bits until the time at the middle, in double, lies within 2**-25 of
    ``f(u)``; the value at ``s`` is summed in double and rounded to 32 bits.

    Measured against the SDK on 228,000 evaluations of weighted spans: the
    same number on half of them, within 4 32-bit steps of the span's largest
    point on all but 32, within 16 on all but 16; those 16 lie on spans whose
    time bezier is nearly flat (its least slope under 0.01), where the SDK's
    own solver stops far from the root
    """
    first = _single(w1)
    other = _single(1.0 - _single(w2))
    goal  = _single(u)
    lo    = 0.0
    hi    = 1.0
    share = None
    for _ in range(40):
        mid  = _single(0.5 * (lo + hi))
        rest = 1.0 - mid
        time = 3.0 * rest * rest * mid * first + 3.0 * rest * mid * mid * other + mid**3
        if abs(time - goal) <= 2.0**-25:
            share = mid
            break
        if time < goal:
            lo = mid
        else:
            hi = mid
    if share is None:
        share = _single(0.5 * (lo + hi))
    p1   = _single(v0 + _single(out_arm * w1))
    p2   = _single(v1 - _single(in_arm * w2))
    rest = 1.0 - share
    return _single(rest**3 * v0 + 3.0 * rest * rest * share * p1 + 3.0 * rest * share * share * p2 + share**3 * v1)


def _span(doc, stack, first: bool = True) -> tuple:
    """a stack's span in ticks: the one the file's ``Takes`` hold under its
    name, else its own. ``first`` says no stack before it holds its name:
    of the stacks of one name the SDK gives the ``Takes`` span to the
    first alone, the others keep their own (measured)"""
    found = doc.spans.get(stack.name) if first else None
    if found is not None:
        return found
    return doc.ticks(int(stack.get("LocalStart", 0))), doc.ticks(int(stack.get("LocalStop", 0)))


def read_takes(reading, nodes) -> tuple:
    """``(takes, active)``: every animation stack of the file, in its order,
    each sampled on every frame of its span widened to its keys, its name,
    fps, frame numbers and values off the one layer holding curves; and the
    position of the active one, the stack the file marks, else the first.
    ``(None, 0)`` for a file holding no stack. ``nodes`` is what
    :func:`cgmath.formats._native.read.read_nodes` made of the file's nodes"""
    from cgmath.formats._load import FORK
    from cgmath.hierarchy.hierarchy import _take_names

    doc    = reading.doc
    stacks = doc.by_kind.get("AnimationStack", [])
    if not stacks:
        return None, 0
    raw    = [stack.name for stack in stacks]
    names  = _take_names(raw)
    marked = doc.active_take
    active = next((i for i, name in enumerate(raw) if name == marked), 0)

    fps        = frame_rate(doc, reading.filename)
    per_second = native_keys.SDK_TICKS

    takes = []
    met   = set()
    for stack, name in zip(stacks, names):
        start, stop = _span(doc, stack, stack.name not in met)
        met.add(stack.name)
        first = int(round(start * fps / per_second))
        last  = int(round(stop * fps / per_second))
        if last < first:
            first, last = last, first

        # the layer holding curves: one holding none (an Unreal export
        # carries empty ones) is passed over; curves on two layers, or on a
        # muted one, blend, which cgmath does not read
        held  = [Layer(doc, layer) for layer in doc.sources(stack, kind="AnimationLayer")]
        keyed = [(layer, layer.span()) for layer in held]
        keyed = [(layer, keys) for layer, keys in keyed if keys is not None]
        if len(keyed) > 1:
            raise NotImplementedError(
                f"load_fbx: the take {stack.name!r} holds {len(keyed)} animation layers with curves; {FORK} reads one"
            )
        layer, keys = keyed[0] if keyed else (None, None)
        if layer is not None and layer.muted:
            raise NotImplementedError(
                f"load_fbx: the take {stack.name!r} holds its curves on a muted layer, which {FORK} does not read"
            )

        # the take covers its stored span and every key: an Unreal export
        # stores the span a frame short of its last key (measured), a Maya
        # export can store one wider than its keys
        if keys is not None:
            first = min(first, int(np.floor(keys[0] * fps / per_second + 1e-6)))
            last  = max(last, int(np.ceil(keys[1] * fps / per_second - 1e-6)))
        frames = np.arange(first, last + 1)
        ticks  = np.round(frames * (per_second / fps)).astype(np.int64)

        curves = []
        for (node, _), entry in zip(reading.found, nodes):
            if layer is None:
                curves.append(({"translate": [None] * 3, "rotate": [None] * 3, "scale": [None] * 3, "visibility": [None]}, {}))
                continue
            if entry["pivots"] is not None and any(layer.keyed(node, prop) for prop in _PIVOTS):
                raise ValueError(
                    f"load_fbx: node {entry['name']!r} keys its pivots in take {stack.name!r}, which {FORK} "
                    f"does not read"
                )
            row = layer.row
            held = {
                channel: [row(node, prop, component) for component in "XYZ"]
                for channel, prop in (("translate", "Lcl Translation"), ("rotate", "Lcl Rotation"), ("scale", "Lcl Scaling"))
            }
            # the node's visibility, one curve, stepped as Maya keys it
            held["visibility"] = [row(node, "Visibility")]
            users              = {}
            for attr, spec in entry["attrs"].items():
                if not node.has(attr):
                    continue
                if spec.get("attributeType") in ("double3", "float3"):
                    users[attr] = [row(node, attr, component) for component in "XYZ"]
                elif "numberOfChildren" not in spec:
                    users[attr] = [row(node, attr)]
            curves.append((held, users))

        takes.append({
            "name":   name,
            "fps":    fps,
            "frames": frames,
            "ticks":  ticks,
            "layer":  layer,
            "values": _sampled(layer, curves, ticks),
            "keys":   _source_keys(layer, curves, frames, fps),
        })
    return takes, active


def _sampled(layer, curves, ticks) -> list:
    """each node's ({channel: [component value or (F,) values]}, {user
    attribute: [...]}), None for a component with no curve; a curve of one
    key its value, of more its values on every frame"""
    many, where = [], []
    out    = []
    counts = [] if layer is None else layer.curves.counts.tolist()
    for n, (held, users) in enumerate(curves):
        done = ({}, {})
        for side, group in enumerate((held, users)):
            for channel, rows in group.items():
                values = []
                for k, row in enumerate(rows):
                    count = 0 if row is None else counts[row]
                    if count == 0:
                        values.append(None)
                    elif count == 1:
                        values.append(float(layer.curves.value[layer.curves.starts[row]]))
                    else:
                        values.append(None)
                        many.append(row)
                        where.append((n, side, channel, k))
                done[side][channel] = values
        out.append(done)
    if many:
        batch = max(1, _SAMPLE_BUDGET // max(1, len(ticks)))
        for lo in range(0, len(many), batch):
            sampled = native_keys.sample(layer.curves.take(many[lo : lo + batch]), ticks)
            for values, (n, side, channel, k) in zip(sampled, where[lo : lo + batch]):
                out[n][side][channel][k] = np.array(values, dtype=np.float64)
    return out


def _source_keys(layer, curves, frames, fps: float) -> list:
    """each node's ({channel: [keys or None]}, {user attribute: [...]}), laid
    out as :func:`_sampled` lays the values: the keys of each curve that
    holds fewer than a key a row, as an AnimCurveData takes them, None for
    any other curve"""
    read = {}
    if layer is not None:
        thin = np.flatnonzero(native_keys.sparse(layer.curves, np.asarray(frames, dtype=np.float64), fps))
        read = dict(zip(thin.tolist(), native_keys.read_keys_many(layer.curves, thin, fps)))
    out = []
    for held, users in curves:
        done = ({}, {})
        for side, group in enumerate((held, users)):
            for channel, rows in group.items():
                done[side][channel] = [read.get(row) for row in rows]
        out.append(done)
    return out
