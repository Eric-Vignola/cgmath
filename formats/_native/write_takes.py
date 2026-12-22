"""
The takes of a clip written as a file's animation stacks, by cgmath alone:
the twin of ``cgmath.formats._write._write_takes`` and ``_write_take``,
which key the same curves through the SDK, and of the SDK's own writing of
a key (``_write._keys``, ``_write._visibility_keys``,
``cgmath.formats._fbx_keys.write_keys``, ``cgmath.formats._fbx_io.extrapolate``).

A take is an ``AnimationStack`` holding one ``AnimationLayer``. A property
a take keys holds an ``AnimationCurveNode`` in the layer, named ``T``,
``R``, ``S`` for a node's translation, rotation and scaling and by the
property's own name for any other, with one channel a curve: ``d|X``,
``d|Y``, ``d|Z`` for a vector, ``d|<name>`` for a number. An
``AnimationCurve`` holds its keys' times, in the file's ticks, their values
as float32, and what the keys are: its flags (``KeyAttrFlags``), four
float32 (``KeyAttrDataFloat``: the slope leaving the key, the slope
reaching the next, both handles' reach as two 16 bit counts of 1/9999, and
a velocity) and the count of keys in a row that are so
(``KeyAttrRefCount``). A curve of 16 keys or fewer holds one entry a key;
a longer one holds one entry for each run of keys that are alike
(measured: :data:`RUNS_FROM`).

What the SDK writes for the calls the SDK path makes (measured, SDK
2020.3.10, on curves written through that path and read back as records):

- a row keyed linear holds the flags 0x2104, one keyed constant 0x2002, a
  visibility's 0x2: no slope, the reach at its default;
- a key of a curve written from its own keys (``write_keys``) holds 0xC00
  and its kind: 0x8 cubic, 0x4 linear, 0x2 constant, with 0x100 where it
  holds the next key's value; a cubic one the two slopes as float32, and
  on a weighted curve 0x3000000 and the two reaches, each ``reach * 9999``
  cut to a whole count; the last key holds neither slope nor reach. A key
  whose tangents the file names (``named_modes``) holds its mode in place
  of 0xC00, 0x2100 spline, 0x3100 clamped or 0x6100 auto, and 0 for each
  slope its mode rules;
- a curve that goes on past its keys holds a ``Pre-Extrapolation`` and a
  ``Post-Extrapolation`` record, each the letter of its kind and a count of
  -1; a side that holds its end key holds no record;
- a curve's ``Default`` is the property's own value as a float32, its
  channel's value in the curve node that value as it is.
"""

import numpy as np

from cgmath.formats._native.records import Char, Leaf, Node
from cgmath.formats._native.scene import file_ticks

__all__ = ["MODES", "frame_ticks", "plain_keys", "past_keys", "source_keys", "source_keys_many", "write_takes"]

# the SDK's ticks in a second
SDK_TICKS = 141120000

# the number of each time mode cgmath writes, by its name in the SDK
MODES = {
    "eFrames120":      1,
    "eFrames100":      2,
    "eFrames60":       3,
    "eFrames50":       4,
    "eFrames48":       5,
    "eFrames30":       6,
    "eNTSCFullFrame":  9,
    "ePAL":            10,
    "eFrames24":       11,
    "eFrames1000":     12,
    "eFilmFullFrame":  13,
    "eFrames96":       15,
    "eFrames72":       16,
    "eFrames59dot94":  17,
    "eFrames119dot88": 18,
}

# a key's flags: how it reaches the next key, and what its tangents are
_CONSTANT, _LINEAR, _CUBIC = 0x2, 0x4, 0x8
_NEXT     = 0x100      # a constant key that holds the next key's value
_AUTO     = 0x100      # a cubic or linear key's tangent mode: auto
_USER     = 0x400
_BREAK    = 0x800
_TIMELESS = 0x2000     # time independent
_WEIGHTED = 0x3000000  # the handle leaving the key and the one reaching the next both hold a reach

# the two reaches of a key that holds none of its own: 3333 / 9999 each
_REACH = 0x0D050D05

# the fewest keys of a curve whose alike keys the SDK writes as one entry a run
RUNS_FROM = 17

# the version of a curve's keys, as every curve says it
_KEY_VER = Leaf("KeyVer", 4009)

# the letter of each way a curve goes on past its keys
_PAST = {"linear": "K", "cycle": "R", "cycle_relative": "A", "oscillate": "M"}

# the name of a node's curve node for each of its channels, and its property
_BLOCKS = (("_translate", "T", "Lcl Translation"), ("_rotate", "R", "Lcl Rotation"), ("_scale", "S", "Lcl Scaling"))


def frame_ticks(frames, one: int) -> np.ndarray:
    """the SDK's tick of each frame number of ``frames``, ``one`` the ticks
    of a frame: a whole frame that many times ``one``, a frame between two
    at its own tick, as ``cgmath.formats._fbx_io.frame_times`` puts them"""
    return np.array(
        [int(frame) * one if float(frame).is_integer() else int(round(float(frame) * one)) for frame in frames],
        dtype=np.int64,
    )


def _records(ticks, values, flags, data, default: float, past=()) -> list:
    """the records of a curve: ``ticks`` in the SDK's unit, ``data`` (n, 4) float32"""
    count = len(ticks)
    flags = np.asarray(flags, dtype=np.int32)
    data  = np.ascontiguousarray(data, dtype=np.float32)
    runs  = None
    if count >= RUNS_FROM:
        # one entry a run of keys holding the same flags and the same four numbers, bit for bit
        bits       = data.view(np.int32)
        starts     = np.ones(count, dtype=bool)
        starts[1:] = (flags[1:] != flags[:-1]) | (bits[1:] != bits[:-1]).any(axis=1)
        first      = np.flatnonzero(starts)
        runs       = np.diff(np.append(first, count)).astype(np.int32)
        flags, data  = flags[first], data[first]
    return _curve_records(ticks, values, flags, data, runs, default, past)


def _curve_records(ticks, values, flags, data, runs, default: float, past) -> list:
    count = len(flags)
    return [
        Leaf("Default", float(np.float32(default))),
        _KEY_VER,
        Leaf("KeyTime", np.ascontiguousarray(file_ticks(ticks), dtype=np.int64)),
        Leaf("KeyValueFloat", np.asarray(values, dtype=np.float64).astype(np.float32)),
        Leaf("KeyAttrFlags", np.asarray(flags, dtype=np.int32)),
        Leaf("KeyAttrDataFloat", np.ascontiguousarray(data, dtype=np.float32).reshape(-1)),
        Leaf("KeyAttrRefCount", np.ones(count, dtype=np.int32) if runs is None else runs),
        *past,
    ]


def _plain(count: int) -> np.ndarray:
    """(count, 4) float32: no slope, the reach at its default"""
    data = np.zeros((count, 4), dtype=np.float32)
    data.view(np.int32)[:, 2] = _REACH
    return data


def past_keys(pre: str, post: str, held: bool = False, flat: bool = False) -> list:
    """the records that make a curve go on before its first key as a
    clip's infinity ``pre`` says and after its last as ``post`` says, none
    for a side that holds its end key: the twin of
    ``cgmath.formats._fbx_io.extrapolate``, ``held`` and ``flat`` as it
    takes them"""
    out = []
    for name, infinity in (("Pre-Extrapolation", pre), ("Post-Extrapolation", post)):
        if flat and infinity == "cycle_relative":
            infinity = "cycle"
        letter = _PAST.get(infinity)
        if letter is None or (held and infinity == "linear"):
            continue
        side = Node(name)
        side.add("Type", Char(ord(letter)))
        side.add("Repetition", -1)
        out.append(side)
    return out


def plain_keys(ticks, values, constant: bool, default: float, past=(), bare: bool = False, shared=None) -> list:
    """the records of a curve keyed a row: one key at each of ``ticks``,
    linear, or ``constant``, each holding its own value to the next;
    ``bare`` for a visibility's keys. The twin of ``_write._keys`` and
    ``_write._visibility_keys``. ``shared`` a dict the caller keeps for
    the curves of one take, all on the first so many of the same ticks:
    what such curves hold alike, their times and their keys' flags, is
    then made once"""
    count = len(ticks)
    flag  = _CONSTANT if bare else _TIMELESS | _CONSTANT if constant else _TIMELESS | _AUTO | _LINEAR
    alike = None if shared is None else shared.get((count, flag))
    if alike is None:
        made  = _records(ticks, (), np.full(count, flag, dtype=np.int32), _plain(count), 0.0)
        alike = (made[2], made[4], made[5], made[6])
        if shared is not None:
            shared[(count, flag)] = alike
    return [
        Leaf("Default", float(np.float32(default))),
        _KEY_VER,
        alike[0],
        Leaf("KeyValueFloat", np.asarray(values, dtype=np.float64).astype(np.float32)),
        alike[1],
        alike[2],
        alike[3],
        *past,
    ]


def source_keys(source, ticks, fps: float, default: float, pre=None, post=None, flat: bool = False) -> list:
    """the records of a curve given the keys of ``source``, an
    ``AnimCurveData``, on ``ticks``: the twin of
    ``cgmath.formats._fbx_keys.write_keys`` with no factor and no lift"""
    from cgmath.formats._fbx_keys import HANDLE_MAX, HANDLE_MIN, named_modes

    values = np.asarray(source.values, dtype=np.float64)
    frames = np.asarray(source.times, dtype=np.float64)
    ins    = np.asarray(source.in_tangents)
    outs   = np.asarray(source.out_tangents)
    count  = len(values)
    rate   = float(fps)
    pre    = source.pre_infinity if pre is None else pre
    post   = source.post_infinity if post is None else post

    # how each key reaches the next; the last is cubic, as a key with none after it
    stepped = np.zeros(count, dtype=bool)
    nexts   = np.zeros(count, dtype=bool)
    lines   = np.zeros(count, dtype=bool)
    if count > 1:
        nexts[:-1]   = outs[:-1] == "stepnext"
        stepped[:-1] = (outs[:-1] == "step") | nexts[:-1]
        lines[:-1]   = ~stepped[:-1] & (outs[:-1] == "linear") & (ins[1:] == "linear")
    cubic = ~stepped & ~lines
    ends  = np.arange(count)
    modes = named_modes(
        ins, outs, source.in_slopes, source.out_slopes, values.astype(np.float32), cubic, ends == 0, ends == count - 1
    )
    flags = np.where(stepped, _CONSTANT, np.where(lines, _LINEAR, _CUBIC)).astype(np.int32)
    flags        |= np.where(modes != 0, modes, _USER | _BREAK).astype(np.int32)
    flags[nexts] |= _NEXT
    data = _plain(count)
    if count > 1:
        # a slope a named mode rules the file works out: the next key's
        # left one by its own mode where it starts a cubic span, else by this key's
        spans               = cubic[:-1]
        own                 = spans & (modes[:-1] == 0)
        ruled               = spans & (np.where(cubic[1:], modes[1:], modes[:-1]) == 0)
        data[:-1, 0][own]   = (np.asarray(source.out_slopes, dtype=np.float64) * rate)[:-1][own]
        data[:-1, 1][ruled] = (np.asarray(source.in_slopes, dtype=np.float64) * rate)[1:][ruled]
        if source.weighted:
            gaps  = np.diff(frames)
            right = np.clip(np.asarray(source.out_weights, dtype=np.float64)[:-1] / gaps, HANDLE_MIN, HANDLE_MAX)
            left  = np.clip(np.asarray(source.in_weights, dtype=np.float64)[1:] / gaps, HANDLE_MIN, HANDLE_MAX)
            reach = _counts(right) | (_counts(left) << 16)
            data.view(np.int32)[:-1, 2][spans] = reach[spans]
            flags[:-1][spans] |= _WEIGHTED
    past = ()
    if count > 1:
        past = past_keys(pre, post, held=bool(np.all(stepped[:-1])), flat=flat)
    return _records(ticks, values, flags, data, default, past)


def source_keys_many(items, one: int, fps: float) -> list:
    """:func:`source_keys` of many curves in one pass, the same records to
    the byte: ``items`` a list of ``(source, default, pre, post, flat)``,
    each curve on the ticks of its own keys' frames (:func:`frame_ticks`,
    ``one`` the ticks of a frame); the records of each, in the list's order"""
    from cgmath.formats._fbx_keys import HANDLE_MAX, HANDLE_MIN, named_modes

    if not items:
        return []
    rate    = float(fps)
    sources = [item[0] for item in items]
    values  = [np.asarray(source.values, dtype=np.float64) for source in sources]
    sizes   = np.array([len(held) for held in values], dtype=np.int64)
    values  = np.concatenate(values)
    frames  = np.concatenate([np.asarray(source.times, dtype=np.float64) for source in sources])
    ins     = np.concatenate([np.asarray(source.in_tangents) for source in sources])
    outs    = np.concatenate([np.asarray(source.out_tangents) for source in sources])
    leaving = np.concatenate([np.asarray(source.out_slopes, dtype=np.float64) for source in sources]) * rate
    coming  = np.concatenate([np.asarray(source.in_slopes, dtype=np.float64) for source in sources]) * rate
    total   = len(values)
    offs    = np.zeros(len(items) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offs[1:])
    firsts = offs[:-1][sizes > 0]
    last   = np.zeros(total, dtype=bool)
    last[offs[1:][sizes > 0] - 1] = True
    lead = np.flatnonzero(~last)

    # how each key reaches the next; a curve's last is cubic, as a key with none after it
    nexts         = np.zeros(total, dtype=bool)
    stepped       = np.zeros(total, dtype=bool)
    lines         = np.zeros(total, dtype=bool)
    nexts[lead]   = outs[lead] == "stepnext"
    stepped[lead] = (outs[lead] == "step") | nexts[lead]
    lines[lead]   = ~stepped[lead] & (outs[lead] == "linear") & (ins[lead + 1] == "linear")
    cubic         = ~stepped & ~lines
    heads         = np.zeros(total, dtype=bool)
    heads[firsts] = True
    modes         = named_modes(ins, outs, coming, leaving, values.astype(np.float32), cubic, heads, last)
    flags         = np.where(stepped, _CONSTANT, np.where(lines, _LINEAR, _CUBIC)).astype(np.int32)
    flags        |= np.where(modes != 0, modes, _USER | _BREAK).astype(np.int32)
    flags[nexts] |= _NEXT
    # a slope a named mode rules the file works out (source_keys)
    data           = _plain(total)
    spans          = lead[cubic[lead]]
    own            = spans[modes[spans] == 0]
    ruled          = spans[np.where(cubic[spans + 1], modes[spans + 1], modes[spans]) == 0]
    data[own, 0]   = leaving[own]
    data[ruled, 1] = coming[ruled + 1]
    heavy          = np.repeat(np.array([bool(source.weighted) for source in sources]), sizes)
    if heavy.any():
        right = np.zeros(total)
        left  = np.zeros(total)
        for at, source in enumerate(sources):
            if source.weighted:
                right[offs[at] : offs[at + 1]] = np.asarray(source.out_weights, dtype=np.float64)
                left[offs[at] : offs[at + 1]]  = np.asarray(source.in_weights, dtype=np.float64)
        wide = lead[heavy[lead]]
        gaps = frames[wide + 1] - frames[wide]
        reach = _counts(np.clip(right[wide] / gaps, HANDLE_MIN, HANDLE_MAX)) | (
            _counts(np.clip(left[wide + 1] / gaps, HANDLE_MIN, HANDLE_MAX)) << 16
        )
        on = cubic[wide]
        data.view(np.int32)[wide[on], 2] = reach[on]
        flags[wide[on]] |= _WEIGHTED

    # one entry a key, or, from RUNS_FROM keys on, a run of keys alike
    starts = np.ones(total, dtype=bool)
    long   = np.repeat(sizes >= RUNS_FROM, sizes)
    if long.any():
        bits         = data.view(np.int32)
        same         = np.zeros(total, dtype=bool)
        same[1:]     = (flags[1:] == flags[:-1]) & (bits[1:] == bits[:-1]).all(axis=1)
        same[firsts] = False
        starts       = ~(same & long)
    entry  = np.flatnonzero(starts)
    runs   = np.diff(np.append(entry, total)).astype(np.int32)
    seen   = np.concatenate(([0], np.cumsum(starts))).tolist()
    flags  = flags[entry]
    data   = data[entry]
    held   = np.concatenate(([0], np.cumsum(stepped))).tolist()

    filed  = np.ascontiguousarray(file_ticks(frame_ticks(frames.tolist(), one)), dtype=np.int64)
    single = values.astype(np.float32)
    offs   = offs.tolist()
    gone   = {}
    out    = []
    for at, (source, default, pre, post, flat) in enumerate(items):
        a, b = offs[at], offs[at + 1]
        c, d = seen[a], seen[b]
        past = ()
        if b - a > 1:
            pre  = source.pre_infinity if pre is None else pre
            post = source.post_infinity if post is None else post
            key  = (pre, post, held[b - 1] - held[a] == b - 1 - a, flat)
            past = gone.get(key)
            if past is None:
                past = gone[key] = past_keys(pre, post, held=key[2], flat=flat)
        out.append([
            Leaf("Default", float(np.float32(default))),
            _KEY_VER,
            Leaf("KeyTime", filed[a:b]),
            Leaf("KeyValueFloat", single[a:b]),
            Leaf("KeyAttrFlags", flags[c:d]),
            Leaf("KeyAttrDataFloat", data[c:d].reshape(-1)),
            Leaf("KeyAttrRefCount", runs[c:d]),
            *past,
        ])
    return out


def _counts(reach) -> np.ndarray:
    """a handle's reach, a share of its span, as the count of 1/9999 the SDK
    stores: cut to a whole count, and never under 1"""
    counts = (np.asarray(reach, dtype=np.float64).astype(np.float32) * np.float32(9999.0)).astype(np.int32)
    return np.maximum(counts, 1)


def _curve(scene, node, channel: str, records):
    """a curve of ``records`` made, on the channel ``channel`` of the curve
    node ``node``; the curve"""
    curve = scene.make("FbxAnimCurve")
    curve.tail.extend(records)
    scene.connect(curve, node, channel)
    return curve


def _curve_node(scene, layer, owner, prop: str, name: str, channels) -> object:
    """a curve node made in ``layer`` on the property ``prop`` of ``owner``:
    ``channels`` its ``(name, data type, value)``"""
    node = scene.make("FbxAnimCurveNode", name)
    for channel, dtype, value in channels:
        node.add(channel, dtype, value, animatable=True)
    scene.connect(node, layer)
    scene.connect(node, owner, prop)
    owner.animate(prop)
    return node


def write_takes(scene, nodes, clips) -> None:
    """every take of ``clips``, one animation stack each in the list's
    order, named ``take`` or by position, the file's time mode the takes'
    one frame rate, the active take's stack the file's current one.
    ``nodes`` the file's nodes (``Made``) in the order of the clip's"""
    from cgmath.hierarchy.hierarchy import _axis_keyed, _blank_take, _fbx_rate_mode

    rate = float(clips[0].fps)
    mode = _fbx_rate_mode(rate)
    scene.settings["TimeMode"] = (MODES[mode],)
    one    = int(round(SDK_TICKS / rate))
    active = clips.active
    held   = ""
    # the user channels a take animates: every take keys those, so one that
    # holds such a channel still keeps its own value
    driven = {(uuid, attr) for clip in clips for uuid, keys in clip._user_keys.items() for attr in keys}
    for index, clip in enumerate(clips):
        name = clip.take.strip() or _blank_take(index)
        # a file's rotation curves run axis by axis: an arc between rows
        # set apart is keyed on every whole frame
        _write_take(scene, nodes, _axis_keyed(clip), name, one, driven)
        if clip is active:
            held = name
    scene.active = held


def _write_take(scene, nodes, clip, name: str, one: int, driven) -> None:
    """one take: a stack named ``name`` spanning the clip's frames, a
    BaseLayer, and the curves of every channel of every node, as
    ``_write._write_take`` keys them"""
    from cgmath.formats._fbx_keys import playable
    from cgmath.formats._write import _stepping
    from cgmath.formats.fbx import _user_property_value
    from cgmath.hierarchy.hierarchy import _HELD_TYPES, _user_attr_type, _user_channels

    times = frame_ticks(np.asarray(clip.frame_numbers, dtype=np.float64).tolist(), one)
    first, last = int(times[0]), int(times[-1])
    # the sdk writes no span (0, 0) and reads another in its place: one tick
    # past 0, which a read puts on frame 0
    if first == 0 and last == 0:
        last = 1
    stack = scene.make("FbxAnimStack", name)
    for prop, tick in (("LocalStart", first), ("LocalStop", last), ("ReferenceStart", first), ("ReferenceStop", last)):
        stack.set(prop, file_ticks(tick))
    scene.takes.append((name, first, last))
    layer = scene.make("FbxAnimLayer", "BaseLayer")
    scene.connect(layer, stack)

    stepped = clip.interpolation == "step"
    past    = (clip.pre_infinity, clip.post_infinity)
    # a row a whole frame: a whole number user channel is keyed linear;
    # between rows set apart it holds its row, as the clip reads it
    apart = clip._frame_numbers is not None

    clip._settle()
    sources = clip._written_sources()
    uuids   = [node.uuid for node in clip]
    rate    = float(clip.fps)

    # what the take's curves keyed a row hold alike, and the records that
    # make one go on past its keys
    shared = {}
    goes   = {}
    # the curves that take their own keys, and those keys: written in one pass, after the rest
    owned = []

    def curve(held, channel: str, records) -> None:
        if type(records) is tuple:
            owned.append((_curve(scene, held, channel, ()), records))
        else:
            _curve(scene, held, channel, records)

    def keyed(rows, default, held=False, flat=False, source=None, to_value=None):
        if source is not None and len(rows) > 1:
            keys, before, after = source
            if to_value is not None:
                keys = _stepping(keys, to_value)
            if keys is not None and playable(keys, before, after):
                return (keys, default, before, after, flat)
        gone = ()
        if len(rows) > 1:
            gone = goes.get((held or stepped, flat))
            if gone is None:
                gone = goes[(held or stepped, flat)] = past_keys(past[0], past[1], held=held or stepped, flat=flat)
        return plain_keys(times[: len(rows)], rows, held or stepped, default, gone, shared=shared)

    for channel, short, prop in _BLOCKS:
        block = np.asarray(clip._blocks[channel], dtype=np.float64)
        moved = clip._keyed(channel)
        for column, node in enumerate(nodes):
            value = node.get(prop)
            held  = _curve_node(scene, layer, node, prop, short, [(f"d|{axis}", "Number", value[i]) for i, axis in enumerate("XYZ")])
            rows  = block[:, column] if moved[column] else block[:1, column]
            for axis, component in enumerate("XYZ"):
                source = sources.get((uuids[column], f"{channel[1:]}_{'xyz'[axis]}"))
                curve(held, f"d|{component}", keyed(rows[:, axis], value[axis], source=source))

    # a node's visibility, where the take changes it: one stepped key a
    # row, 1 or 0, as Maya's own export keys it, or its curve's own keys,
    # 1 or 0 each; a constant one is the node's own value, written with
    # the nodes
    shown = clip._shown()
    for column, node in enumerate(nodes):
        if np.all(shown[:, column] == shown[0, column]):
            continue
        value  = node.get("Visibility")[0]
        held   = _curve_node(scene, layer, node, "Visibility", "Visibility", [("d|Visibility", "Visibility", value)])
        source = sources.get((uuids[column], "visibility"))
        keys   = None if source is None else _stepping(source[0], lambda value: float(value != 0.0))
        if keys is not None and playable(keys, source[1], source[2]):
            at = frame_ticks(np.asarray(keys.times, dtype=np.float64).tolist(), one)
            _curve(scene, held, "d|Visibility", source_keys(keys, at, rate, value, pre=source[1], post=source[2], flat=True))
            continue
        gone = past_keys(past[0], past[1], held=True, flat=True) if len(times) > 1 else ()
        _curve(scene, held, "d|Visibility", plain_keys(times, np.where(shown[:, column], 1.0, 0.0), True, value, gone, bare=True, shared=shared))

    # each user property the take keys: one curve, or three for a vector. A
    # keyable one is keyed whether it moves or not. One that is not keyable
    # is keyed where a take of the file animates it, and flagged animatable
    # for it: an fbx property takes no curve otherwise, and Maya's own
    # export of a driven attribute that is not keyable writes the same. One
    # no take animates is left as the nodes wrote it
    for item, node in zip(clip, nodes):
        attrs = item.user_defined_attributes
        keys  = clip._user_keys.get(item.uuid, {})
        for attr, children in _user_channels(attrs).items():
            prop = node.props.get(attr)
            if prop is None:
                continue
            rows = keys.get(attr)
            if rows is None and not attrs[attr].get("keyable") and (item.uuid, attr) not in driven:
                continue
            if rows is None:
                rows = np.array([[float(attrs[x]["value"]) for x in ((attr,) if children is None else children)]])
            rows = np.asarray(rows, dtype=np.float64)
            if children is None:
                # an enum keys its field's place in the list, as its property holds it
                if attrs[attr].get("attributeType") == "enum":
                    rows = np.array([[float(_user_property_value(attrs[attr], int(x)))] for x in rows[:, 0]])
                held = _curve_node(scene, layer, node, attr, attr, [(f"d|{attr}", prop.dtype, prop.values[0])])
                kind = _user_attr_type(attrs[attr])
                cast = None
                if kind == "enum":
                    cast = lambda value, spec=attrs[attr]: float(_user_property_value(spec, int(round(value))))  # noqa: E731
                elif kind == "bool":
                    cast = lambda value: float(value != 0.0)  # noqa: E731
                elif kind in _HELD_TYPES:
                    cast = lambda value: float(np.copysign(np.floor(abs(value) + 0.5), value))  # noqa: E731
                records = keyed(
                    rows[:, 0], float(prop.values[0]), held=apart and kind in _HELD_TYPES, flat=kind in ("bool", "enum"),
                    source=sources.get((item.uuid, attr)), to_value=cast,
                )
                curve(held, f"d|{attr}", records)
                continue
            held = _curve_node(scene, layer, node, attr, attr, [(f"d|{axis}", "Number", prop.values[i]) for i, axis in enumerate("XYZ")])
            for axis, component in enumerate("XYZ"):
                records = keyed(rows[:, axis], float(prop.values[axis]), source=sources.get((item.uuid, children[axis])))
                curve(held, f"d|{component}", records)

    for (made, _), records in zip(owned, source_keys_many([item for _, item in owned], one, rate)):
        made.tail.extend(records)
