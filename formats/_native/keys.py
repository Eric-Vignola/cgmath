"""
The keys of a binary fbx file's curves: their slopes, their weights and
their values on a grid of times, worked out from the file's own arrays as
the SDK works them out.

A curve record (``AnimationCurve``) holds its keys' times (``KeyTime``, in
ticks), their values (``KeyValueFloat``, 32-bit) and their attributes: one
int of flags (``KeyAttrFlags``) and four 32-bit numbers
(``KeyAttrDataFloat``) for each run of keys alike (``KeyAttrRefCount``). A
key's flags hold the interpolation of the span it starts (constant 0x2,
linear 0x4, cubic 0x8), its tangent mode (auto 0x100, TCB 0x200, user
0x400, break 0x800; clamp 0x1000, time independent 0x2000, progressive
clamp 0x6000) and whether its handles are weighted (its right one
0x1000000, the next key's left one 0x2000000); on a constant span 0x100
holds the next key's value instead of its own. The four numbers are the
key's right slope, the next key's left slope, both handles' weights as two
16-bit counts of 1/9999, and a velocity; on a TCB key they are tension,
continuity and bias; on an auto key the two slopes are parameters, 0 as
every exporter writes them. A curve whose arrays do not go together is
read as the SDK reads it: an array whose bytes hold another count of
values than it says holds none; no flags or no run lengths, no key; run
lengths of another count than the flags, one key a flag; as many keys as
the times and the runs both hold; values of another count than the times
all 0; attribute numbers all 0 unless a quarter of their count, rounded
down, is the count of the flags. A negative run length is refused.

No file holds the slope of an auto or a TCB key: the SDK works it out from
the keys around, and so does :meth:`Curves.right` and :meth:`Curves.left`,
by the rules measured on SDK 2020.3 through ``KeyGetRightDerivative`` and
``KeyGetLeftDerivative`` (over 100,000 random keys of every mode, every
mix of the mode bits and odd times and sizes, both sides to the bit):

- a linear span's two slopes are its secant, a constant span's are 0, and
  an end key's far side is its near side;
- on a cubic span the key that starts it gives its right slope by its own
  mode, and the key that ends it its left slope by its own mode when that
  key starts a cubic span itself, else by the mode of the key before;
- user: the stored slope. TCB: the Kochanek-Bartels tangent over the two
  secants around, an end key's the one secant scaled the same way; a TCB
  key with the break bit is of no mode, its slopes 0;
- auto: an end key takes its secant; a key between two takes the slope
  from the key before to the key after where it is time independent and
  holds no parameter ``p`` (one under 0.01 counts as none), the mean of
  the two secants where it is not time independent, or, where ``p`` is
  not 0, the secant before weighed by (100 - p) / 200 and the one after
  by (100 + p) / 200. A parameter past 500 either way adds
  (|p| - 500)**2 / 250 to the slope, signed as p on an end key and as p
  times the secant after less the one before on a key between two (as p
  where the two are equal). The clamp flattens a key within 1e-4 of a
  neighbour across a cubic span, an end key too, on the key's own mode
  only, and on a break key the side of that neighbour only. The
  progressive clamp takes the time independent slope whatever the
  parameter, flattens an end key and a key its two secants do not agree
  in sign on, and holds the rest to three times the smaller secant; with
  the clamp bit too, it flattens a key level with a neighbour as well;
- after a TCB key a key's left slope is its own right slope (0 on a
  curve's last user key, a last auto key's as if it held no parameter),
  save for a user break key, which takes the TCB slope by the numbers of
  the key before, and an auto break key not under the progressive clamp,
  which takes the secant before, flat under the clamp where the key is
  level with the key before;
- a weight is its stored count over 9999 where its flag is on, a third
  otherwise.

The SDK works a slope out in 32 bits and doubles, and which way depends on
the key: a linear span and a time independent auto key holding no
parameter divide the 32-bit difference of two values by the seconds
between as a double and round once, on a key's left side from the later
key back, so that a level span's 0 is -0 there; any other auto key
divides by the seconds rounded to 32 bits, takes the mean of two such
secants in 32 bits, or weighs them by its parameter as doubles; the
progressive limit is three times the smaller secant as a double over the
32-bit seconds; and a TCB slope rounds each secant's term, its rise
times its factor over its seconds, to 32 bits, sums the two in 32 bits
and rounds the sum times a half and the tension again. The same is done
here, so a file's curves sample to the values the SDK's own slopes give.

A time is in the SDK's ticks, 141,120,000 a second, which every frame
rate divides: a file counts 46,186,158,000 a second, and
:func:`sdk_ticks` turns its times as the SDK does on reading one.

:func:`sample` is ``cgmath.hierarchy.hierarchy._fbx_sample_curves`` on
these arrays, and :func:`read_keys` ``cgmath.formats._fbx_keys.read_keys``.
"""

import zlib

import numpy as np

from cgmath.formats._fbx_io import EXTRAPOLATION_ON
from cgmath.formats._fbx_keys import HANDLE_THIRD, INFINITY_OF, TANGENT_AUTO, TANGENT_TCB, TANGENT_USER
from cgmath.formats._native.records import FbxFormatError

__all__ = ["Curves", "FILE_TICKS", "SDK_TICKS", "read_keys", "read_keys_many", "sample", "sdk_ticks", "sparse"]

# the ticks a second a time is worked in, the SDK's own, and those a file counts
SDK_TICKS  = 141120000
FILE_TICKS = 46186158000

# FILE_TICKS over SDK_TICKS, in lowest terms, and the half a tick the SDK adds before it floors
_PER_TICK = (7697693, 23520)
_HALF     = 164

CONSTANT, LINEAR, CUBIC          = 0x2, 0x4, 0x8
NEXT = 0x100
AUTO, TCB, USER, BREAK           = 0x100, 0x200, 0x400, 0x800
CLAMP, INDEPENDENT, PROGRESSIVE  = 0x1000, 0x2000, 0x6000
WEIGHTED_RIGHT, WEIGHTED_LEFT    = 0x1000000, 0x2000000

# the layouts of a curve's keys this module reads: 4009, which every file
# from version 7.2 on holds, and 4007, a 7.1 file's, which lays the keys out
# the same way (the SDK's getters on a 7.1 file of 2,600 keys of every mode
# give what is read here); 4008, between the two, was never seen
KEY_VERSIONS = (4007, 4008, 4009)

# a third as the SDK holds it, in 32 bits
_THIRD = float(np.float32(1.0) / np.float32(3.0))

# how close two values are for the clamp to flatten a key between them, in 32 bits
_NEAR = np.float32(1e-4)

# how a curve goes on past its keys, by the SDK's number: constant 1, a
# repetition 2, a mirrored one 3, keep slope 4, a repetition that climbs 5.
# A file holds a letter for it, and any other byte reads as 0, which the SDK
# gives the value 0 past the keys
FLAT_PAST, SLOPE_PAST = 1, 4
_REPEATS   = {2: "repeat", 3: "mirror", 5: "offset"}
_PAST      = {ord("C"): 1, ord("R"): 2, ord("M"): 3, ord("K"): 4, ord("A"): 5}

_NO_TIMES  = np.zeros(0, dtype=np.int64)
_NO_VALUES = np.zeros(0, dtype=np.float32)
_NO_FLAGS  = np.zeros(0, dtype=np.int32)

# a curve record's five key arrays, in the order :func:`_mended` hands them back
_KEY_ARRAYS = ("KeyTime", "KeyValueFloat", "KeyAttrFlags", "KeyAttrDataFloat", "KeyAttrRefCount")


def _single(values: np.ndarray) -> np.ndarray:
    """doubles rounded to 32 bits, as the SDK hands a slope over"""
    with np.errstate(over="ignore"):
        return values.astype(np.float32).astype(np.float64)


def _mode(flags):
    """the tangent mode of keys of ``flags``: auto, TCB, user or 0 for none,
    the break bit left out; a TCB key with the break bit is of none, its
    slopes 0 and the key after it as after any other"""
    mode = flags & 0x700
    return np.where((flags & (0x700 | BREAK)) == (TCB | BREAK), 0, mode)


def sdk_ticks(ticks):
    """a file's times, in its ticks, as the SDK reads them into its own:
    the nearest tick, a time 164 of the file's ticks or less short of one
    put on it (measured on 7,400 times of every size and sign, all equal).
    An int for an int, an int64 array for anything else"""
    whole, rest = np.divmod(np.asarray(ticks, dtype=np.int64) + _HALF, _PER_TICK[0])
    out = whole * _PER_TICK[1] + rest * _PER_TICK[1] // _PER_TICK[0]
    return int(out) if isinstance(ticks, (int, np.integer)) else out


def _whole(array) -> np.ndarray:
    """a key array's values, none where its bytes hold another count of
    values than it says: plain bytes of another size, or packed ones that
    unpack to more (fewer are cut to the count, zeros after, as any array)"""
    want = array.count * array.dtype.itemsize
    if array._packed == 1:
        try:
            whole = len(zlib.decompress(array._buf[array._at:array._at + array._size])) <= want
        except zlib.error:
            whole = False
    else:
        whole = array._packed == 0 and array._size == want
    return array.get() if whole else array.get()[:0]


def _mended(record):
    """the five key arrays of a curve whose arrays do not go together, as
    the SDK reads them (measured on SDK 2020.3, each the same across runs
    and neighbouring bytes): an array whose bytes hold another count of
    values than it says holds none; a curve with no flags or no record of
    run lengths holds no key; run lengths of another count than the flags
    are one key a flag; the keys are as many as both the times and the runs
    hold, the runs cut to them; values of another count than the times are
    all 0; attribute numbers are all 0 unless a quarter of their count,
    rounded down, is the count of the flags, and past four a flag they are
    left out. None for a curve of no key; an error on a negative run
    length, which the SDK reads in a way of no rule found"""
    found = {}
    for kid in record.kids:
        if kid.name in _KEY_ARRAYS:
            found[kid.name] = _whole(kid.values[0])
    when, value, flag, four, run = (found.get(name) for name in _KEY_ARRAYS)
    if when is None or flag is None or run is None or not len(when) or not len(flag):
        return None
    run = np.ones(len(flag), dtype=np.int64) if len(run) != len(flag) else run.astype(np.int64)
    if (run < 0).any():
        raise FbxFormatError(f"the curve {record.values[0]} holds a run of keys of length {int(run.min())}")
    count = min(len(when), int(run.sum()))
    if not count:
        return None
    if value is None or len(value) != len(when):
        value = np.zeros(len(when), dtype=np.float32)
    if four is None or len(four) // 4 != len(flag):
        four = np.zeros(4 * len(flag), dtype=np.float32)
    run = np.diff(np.minimum(np.cumsum(run), count), prepend=0)
    return when[:count], value[:count], flag, four[:4 * len(flag)], run


class Curves:
    """
    Curves laid end to end: curve ``row`` holds the keys ``starts[row]`` to
    ``starts[row] + counts[row]``, each a time in ``when`` (ticks,
    ``per_second`` a second), a value in ``value`` and its flags in
    ``flags``; ``pre`` and ``post`` are each curve's ``(kind, count)`` of
    how it goes on past its keys, (m, 2), and ``default`` the value each
    holds with no key.

    ``records`` are the curves' ``AnimationCurve`` records. ``convert``
    says their times are in a file's ticks (:data:`FILE_TICKS`), to turn
    into the SDK's; False for a file that holds the SDK's own.
    """

    def __init__(self, records=(), convert: bool = True):
        times, values, flags, data, runs = [], [], [], [], []
        count     = len(records)
        resting   = np.zeros(count)
        counts    = np.zeros(count,      dtype=np.int64)
        held      = np.zeros(count,      dtype=np.int64)
        pre       = np.zeros((count, 2), dtype=np.int64)
        post      = np.zeros((count, 2), dtype=np.int64)
        pre[:, 0] = post[:, 0] = FLAT_PAST
        for row, record in enumerate(records):
            when = value = flag = four = run = None
            for kid in record.kids:
                name = kid.name
                if name == "KeyTime":
                    when = kid.values[0].get()
                elif name == "KeyValueFloat":
                    value = kid.values[0].get()
                elif name == "KeyAttrFlags":
                    flag = kid.values[0].get()
                elif name == "KeyAttrDataFloat":
                    four = kid.values[0].get()
                elif name == "KeyAttrRefCount":
                    run = kid.values[0].get()
                elif name == "Default":
                    resting[row] = float(kid.values[0])
                elif name == "KeyVer":
                    if kid.values[0] not in KEY_VERSIONS:
                        raise FbxFormatError(f"a curve's keys are of version {kid.values[0]}, not 4007 to 4009")
                elif name == "Pre-Extrapolation" or name == "Post-Extrapolation":
                    side = pre if name[1] == "r" else post
                    # the count is unsigned: -1 is 2**32 - 1, on for good
                    side[row] = (_PAST.get(int(kid.value("Type", 67)), 0), int(kid.value("Repetition", 0)) & 0xFFFFFFFF)
            if when is None or not len(when):
                continue
            if (value is None or flag is None or four is None or run is None or len(value) != len(when)
                    or len(four) != 4 * len(flag) or len(run) != len(flag) or int(run.sum()) != len(when)):
                arrays = _mended(record)
                if arrays is None:
                    continue
                when, value, flag, four, run = arrays
            counts[row] = len(when)
            held[row]   = len(flag)
            times.append(when)
            values.append(value)
            flags.append(flag)
            data.append(four)
            runs.append(run)
        self.per_second = SDK_TICKS
        self.default    = resting
        self.counts     = counts
        self.starts     = np.cumsum(counts) - counts
        self.pre        = pre
        self.post       = post
        self.when       = np.concatenate(times).astype(np.int64, copy=False) if times else _NO_TIMES
        if convert and len(self.when):
            self.when = sdk_ticks(self.when)
        self.value32 = np.concatenate(values).astype(np.float32, copy=False) if values else _NO_VALUES
        self.value   = self.value32.astype(np.float64)
        # the attributes, one a run of keys, and the run each key is of
        self._run_flags = np.concatenate(flags).astype(np.int64) if flags else np.zeros(0, dtype=np.int64)
        self._run_data  = np.ascontiguousarray(np.concatenate(data), dtype=np.float32).reshape(-1, 4) if data else np.zeros((0, 4), dtype=np.float32)
        try:
            self._run = np.repeat(np.arange(len(self._run_flags)), np.concatenate(runs)) if runs else np.zeros(0, dtype=np.int64)
        except ValueError:
            # runs that sum to their keys with a negative one among them: refused as any negative run is
            for row, run in zip(np.flatnonzero(counts), runs):
                if int(run.min()) < 0:
                    found = FbxFormatError(f"the curve {records[row].values[0]} holds a run of keys of length {int(run.min())}")
                    raise found from None
            raise
        self._lazy = {}

    def __len__(self):
        return len(self.counts)

    def take(self, rows) -> "Curves":
        """the curves ``rows`` alone, in that order"""
        rows            = np.asarray(rows, dtype=np.int64)
        counts          = self.counts[rows]
        starts          = np.cumsum(counts) - counts
        keys            = np.repeat(self.starts[rows] - starts, counts) + np.arange(int(counts.sum()))
        made            = Curves.__new__(Curves)
        made.per_second = self.per_second
        made.default    = self.default[rows]
        made.counts     = counts
        made.starts     = starts
        made.pre        = self.pre[rows]
        made.post       = self.post[rows]
        made.when       = self.when[keys]
        made.value32    = self.value32[keys]
        made.value      = self.value[keys]
        made._run_flags = self._run_flags
        made._run_data  = self._run_data
        made._run       = self._run[keys]
        made._lazy      = {}
        return made

    def keys(self, row: int) -> np.ndarray:
        """the keys of one curve, as places in ``when``"""
        return np.arange(self.starts[row], self.starts[row] + self.counts[row])

    # ------------------------------------------------------ per key, lazy

    @property
    def flags(self) -> np.ndarray:
        """each key's flags"""
        found = self._lazy.get("flags")
        if found is None:
            found = self._lazy["flags"] = self._run_flags[self._run]
        return found

    @property
    def owner(self) -> np.ndarray:
        """the curve each key is of"""
        found = self._lazy.get("owner")
        if found is None:
            found = self._lazy["owner"] = np.repeat(np.arange(len(self.counts)), self.counts)
        return found

    def _ends(self) -> tuple:
        """(is the first key of its curve, is the last), one a key"""
        found = self._lazy.get("ends")
        if found is None:
            head  = np.zeros(len(self.when), dtype=bool)
            tail  = np.zeros(len(self.when), dtype=bool)
            keyed = self.counts > 0
            head[self.starts[keyed]]                     = True
            tail[(self.starts + self.counts - 1)[keyed]] = True
            found = self._lazy["ends"] = (head, tail)
        return found

    def _secants(self, single: bool = False) -> np.ndarray:
        """the slope of the span each key starts, value a second, 0 on a
        curve's last key: the 32-bit difference of the two values over the
        seconds between, as a double, or in 32 bits with ``single``; either
        way a 32-bit number"""
        name  = "secants32" if single else "secants"
        found = self._lazy.get(name)
        if found is None:
            found = np.zeros(len(self.when))
            if len(found) > 1:
                rise    = self.value32[1:] - self.value32[:-1]
                seconds = (self.when[1:] - self.when[:-1]) / float(self.per_second)
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    if single:
                        found[:-1] = rise / seconds.astype(np.float32)
                    else:
                        found[:-1] = (rise.astype(np.float64) / seconds).astype(np.float32)
                found[self._ends()[1]]     = 0.0
                found[~np.isfinite(found)] = 0.0
            self._lazy[name] = found
        return found

    def _wide(self, keys, single) -> np.ndarray:
        """the slope from the key before each of ``keys`` to the key after
        it, none of them an end key, worked out as :meth:`_secants` works
        one out, in 32 bits where ``single`` says"""
        rise    = self.value32[keys + 1] - self.value32[keys - 1]
        seconds = (self.when[keys + 1] - self.when[keys - 1]) / float(self.per_second)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            wide = np.where(
                single,
                (rise / seconds.astype(np.float32)).astype(np.float64),
                (rise.astype(np.float64) / seconds).astype(np.float32).astype(np.float64),
            )
        wide[~np.isfinite(wide)] = 0.0
        return wide

    def _backward(self, early, slopes, step: int = 1) -> np.ndarray:
        """``slopes`` from the keys ``early`` to the keys ``step`` after as
        the SDK works one of them out as a double on a key's left side, from
        the later key back: the same number, save that the 0 of a level span
        is the rise back over the seconds back, -0"""
        zero = np.flatnonzero(slopes == 0.0)
        if not len(zero):
            return slopes
        start     = early[zero]
        back      = self.value32[start] - self.value32[start + step]
        out       = slopes.copy()
        out[zero] = np.where(back == 0.0, -back.astype(np.float64), slopes[zero])
        return out

    def _data(self, keys) -> np.ndarray:
        """the four numbers of each of ``keys``, as doubles"""
        return self._run_data[self._run[keys]].astype(np.float64)

    def _weights(self, keys) -> np.ndarray:
        """the two weights of each of ``keys`` as stored: 16-bit counts, (right, next left)"""
        bits = self._run_data.view(np.int32)[self._run[keys], 2].astype(np.int64)
        return np.stack([bits & 0xFFFF, (bits >> 16) & 0xFFFF], axis=-1)

    # ------------------------------------------------------------- slopes

    def _auto(self, keys, param, flag, clamps, side: int) -> np.ndarray:
        """the auto slope of ``keys`` on a side, 0 the right and 1 the left:
        ``param`` each one's stored parameter, signed for its side, ``flag``
        the flags its mode is read off, and ``clamps`` whether the clamp
        counts for it"""
        value = self.value32
        # a time independent key holding no parameter divides by the seconds
        # as a double, any other by the seconds in 32 bits; under the
        # progressive clamp the parameter does not count
        doubles, singles = self._secants(), self._secants(True)
        head, tail = (ends[keys] for ends in self._ends())
        out  = np.zeros(len(keys))
        held = (flag & PROGRESSIVE) == PROGRESSIVE
        free = ((flag & INDEPENDENT) != 0) & ((np.abs(param) < 0.01) | held)
        # the clamp: a key within 1e-4 of a neighbour across a cubic span,
        # on a break key the neighbour on the side asked only
        kind  = self.flags & 0xE
        prior = np.where(head, keys, keys - 1)
        later = np.where(tail, keys, keys + 1)
        split = (flag & BREAK) != 0
        flat = clamps & ((flag & CLAMP) != 0) & (
            (~head & (np.abs(value[keys] - value[prior]) <= _NEAR) & (kind[prior] == CUBIC) & ~(split & (side == 0)))
            | (~tail & (np.abs(value[later] - value[keys]) <= _NEAR) & (kind[keys] == CUBIC) & ~(split & (side == 1)))
        )
        # an end key: its one secant, flat under the progressive clamp
        pick      = np.flatnonzero((head ^ tail) & ~held)
        span      = np.where(head[pick], keys[pick], keys[pick] - 1)
        double    = self._backward(span, doubles[span]) if side else doubles[span]
        out[pick] = np.where(free[pick], double, singles[span])
        # a parameter past 500 adds (|p| - 500)**2 / 250, signed as p on an end key, as p times the secant after
        # less the one before on a key between two; worked as ((|p| - 500) / 500)**2 * 1000, it rounds as the SDK's
        far = np.abs(param) > 500.0
        if far.any():
            with np.errstate(invalid="ignore", over="ignore"):
                extra = ((np.abs(param) - 500.0) / 500.0) ** 2 * 1000.0
            out[pick] = np.where(far[pick], out[pick] + np.copysign(extra[pick], param[pick]), out[pick])
        out[flat] = 0.0
        inner     = np.flatnonzero(~(head | tail))
        if not len(inner):
            return out
        at    = keys[inner]
        given = param[inner]
        loose = free[inner]
        a     = np.where(loose, doubles[at - 1], singles[at - 1])
        b     = np.where(loose, doubles[at], singles[at])
        wide  = self._wide(at, ~loose | held[inner])
        with np.errstate(over="ignore"):
            mean = (np.float32(0.5) * (a.astype(np.float32) + b.astype(np.float32))).astype(np.float64)
        # a parameter p weighs the secant before by (100 - p) / 200 and the one after by (100 + p) / 200
        push = a * ((100.0 - given) / 200.0) + b * ((100.0 + given) / 200.0)
        if far.any():
            with np.errstate(invalid="ignore", over="ignore"):
                push = np.where(far[inner], push + np.copysign(extra[inner], given * (b - a)), push)
        level = self._backward(at - 1, wide, 2) if side else wide
        base  = np.where(loose, level, np.where(given == 0.0, mean, push))
        tight = held[inner]
        if tight.any():
            # the two secants as doubles over the seconds in 32 bits, not rounded
            rise, seconds = self._spans()
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                early = rise[at - 1] / _single(seconds[at - 1])
                late  = rise[at] / _single(seconds[at])
            early[~np.isfinite(early)] = 0.0
            late[~np.isfinite(late)]   = 0.0
            limit = 3.0 * np.minimum(np.abs(early), np.abs(late))
            kept  = np.where(early * late <= 0.0, 0.0, np.where(np.abs(wide) > limit, np.copysign(limit, early), wide))
            base  = np.where(tight, kept, base)
        base[flat[inner]] = 0.0
        out[inner]        = base
        return out

    def _spans(self) -> tuple:
        """(rise, seconds) of the span each key starts, both doubles: the
        32-bit difference of the two values and the seconds between, 0 and
        1 on a curve's last key"""
        found = self._lazy.get("spans")
        if found is None:
            rise    = np.zeros(len(self.when))
            seconds = np.ones(len(self.when))
            if len(rise) > 1:
                rise[:-1]     = self.value32[1:] - self.value32[:-1]
                seconds[:-1]  = (self.when[1:] - self.when[:-1]) / float(self.per_second)
                tail          = self._ends()[1]
                rise[tail]    = 0.0
                seconds[tail] = 1.0
            found = self._lazy["spans"] = (rise, seconds)
        return found

    def _tcb(self, keys, side: int, rows) -> np.ndarray:
        """the TCB slope of ``keys`` on a side, 0 the right and 1 the left,
        by the tension, continuity and bias the keys ``rows`` hold. Each
        secant's term is its rise times its factor over its seconds, as a
        double rounded to 32 bits; the two terms are summed in 32 bits, and
        the sum times a half and the tension rounded again"""
        rise, seconds = self._spans()
        head, tail = (ends[keys] for ends in self._ends())
        data = self._data(rows)
        tension, continuity, bias = data[:, 0], data[:, 1], data[:, 2]
        if side == 0:
            early, late = (1.0 + continuity) * (1.0 + bias), (1.0 - continuity) * (1.0 - bias)
        else:
            early, late = (1.0 - continuity) * (1.0 + bias), (1.0 + continuity) * (1.0 - bias)
        before = np.where(head, keys, keys - 1)
        first  = head & ~tail
        last   = tail & ~head
        # an end key: its one secant times its own factor, whichever side
        early = np.where(last, (1.0 - continuity) * (1.0 + bias), early)
        late  = np.where(first, (1.0 - continuity) * (1.0 - bias), late)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            a = np.where(head, 0.0, _single(rise[before] * early / seconds[before]))
            b = np.where(tail, 0.0, _single(rise[keys] * late / seconds[keys]))
        a[~np.isfinite(a)] = 0.0
        b[~np.isfinite(b)] = 0.0
        out                = 0.5 * _single(a + b) * (1.0 - tension)
        out[first | last]  = ((1.0 - tension) * (a + b))[first | last]
        out[head & tail]   = 0.0
        return out

    def _right(self, keys) -> np.ndarray:
        """the right slope of ``keys``, none of them its curve's last"""
        flags     = self.flags[keys]
        kind      = flags & 0xE
        mode      = _mode(flags)
        out       = np.zeros(len(keys))
        pick      = kind == LINEAR
        out[pick] = self._secants()[keys[pick]]
        cubic     = kind == CUBIC
        pick      = np.flatnonzero(cubic & (mode == AUTO))
        if len(pick):
            clamps    = np.ones(len(pick), dtype=bool)
            out[pick] = self._auto(keys[pick], self._data(keys[pick])[:, 0], flags[pick], clamps, 0)
        pick = np.flatnonzero(cubic & (mode == TCB))
        if len(pick):
            out[pick] = self._tcb(keys[pick], 0, keys[pick])
        pick = np.flatnonzero(cubic & (mode == USER))
        if len(pick):
            out[pick] = self._data(keys[pick])[:, 0]
        return out

    def _left(self, keys) -> np.ndarray:
        """the left slope of ``keys``, none of them its curve's first"""
        own       = self.flags[keys]
        before    = self.flags[keys - 1]
        span      = before & 0xE
        out       = np.zeros(len(keys))
        pick      = np.flatnonzero(span == LINEAR)
        prior     = keys[pick] - 1
        out[pick] = self._backward(prior, self._secants()[prior])
        cubic     = span == CUBIC
        starts    = (own & 0xE) == CUBIC
        # the mode is the key's own where it starts a cubic span, else the key before's
        ruled = np.where(starts, own, before)
        mode  = _mode(ruled)
        # a tcb key holds no slope for the key after it
        after = cubic & (_mode(before) == TCB) & ~(starts & (_mode(own) == TCB))
        plain = cubic & ~after
        pick  = np.flatnonzero(plain & (mode == AUTO))
        if len(pick):
            out[pick] = self._auto(keys[pick], -self._data(keys[pick] - 1)[:, 1], ruled[pick], starts[pick], 1)
        pick = np.flatnonzero(plain & (mode == TCB))
        if len(pick):
            out[pick] = self._tcb(keys[pick], 1, keys[pick])
        pick = np.flatnonzero(plain & (mode == USER))
        if len(pick):
            out[pick] = self._data(keys[pick] - 1)[:, 1]
        pick = np.flatnonzero(after)
        if len(pick):
            out[pick] = self._after_tcb(keys[pick])
        return out

    def _after_tcb(self, keys) -> np.ndarray:
        """the left slope of ``keys`` that end a cubic span a TCB key starts
        and are no TCB key themselves: the key's own right slope (0 on a
        curve's last user key; a last auto key's as if it held no
        parameter), or, for a user break key, the TCB slope by the numbers
        of the key before, and for an auto break key not under the
        progressive clamp, the secant before in 32 bits, flat under the
        clamp where the key is level with the key before"""
        own    = self.flags[keys]
        starts = (own & 0xE) == CUBIC
        mode   = _mode(own)
        tail   = self._ends()[1][keys]
        split  = starts & ((own & BREAK) != 0)
        broken = split & (mode == USER)
        lone   = split & (mode == AUTO) & ((own & PROGRESSIVE) != PROGRESSIVE)
        out    = np.zeros(len(keys))
        pick   = np.flatnonzero(broken)
        if len(pick):
            out[pick] = self._tcb(keys[pick], 1, keys[pick] - 1)
        pick = np.flatnonzero(lone)
        if len(pick):
            at        = keys[pick]
            level     = ((own[pick] & CLAMP) != 0) & (np.abs(self.value32[at] - self.value32[at - 1]) <= _NEAR)
            out[pick] = np.where(level, 0.0, self._secants(True)[at - 1])
        pick = np.flatnonzero(starts & ~broken & ~lone & (mode == AUTO))
        if len(pick):
            param     = np.where(tail[pick], 0.0, self._data(keys[pick])[:, 0])
            out[pick] = self._auto(keys[pick], param, own[pick], np.ones(len(pick), dtype=bool), 1)
        pick = np.flatnonzero(starts & ~broken & (mode == USER) & ~tail)
        if len(pick):
            out[pick] = self._data(keys[pick])[:, 0]
        pick = np.flatnonzero(~starts & ~tail)
        if len(pick):
            out[pick] = self._right(keys[pick])
        return out

    def right(self, keys) -> np.ndarray:
        """the right slope of each of ``keys``, value a second, as the SDK's
        ``KeyGetRightDerivative`` gives it: a curve's last key gives its
        left slope"""
        keys = np.asarray(keys, dtype=np.int64)
        head, tail = (ends[keys] for ends in self._ends())
        out  = np.zeros(len(keys))
        pick = np.flatnonzero(~tail)
        if len(pick):
            out[pick] = self._right(keys[pick])
        pick = np.flatnonzero(tail & ~head)
        if len(pick):
            out[pick] = self._left(keys[pick])
        return _single(out)

    def left(self, keys) -> np.ndarray:
        """the left slope of each of ``keys``, value a second, as the SDK's
        ``KeyGetLeftDerivative`` gives it: a curve's first key gives its
        right slope"""
        keys = np.asarray(keys, dtype=np.int64)
        head, tail = (ends[keys] for ends in self._ends())
        out  = np.zeros(len(keys))
        pick = np.flatnonzero(~head)
        if len(pick):
            out[pick] = self._left(keys[pick])
        pick = np.flatnonzero(head & ~tail)
        if len(pick):
            out[pick] = self._right(keys[pick])
        return _single(out)

    # ------------------------------------------------------------ weights

    def right_weighted(self, keys) -> np.ndarray:
        """whether each of ``keys`` weights its right handle (``KeyIsRightTangentWeighted``)"""
        keys  = np.asarray(keys, dtype=np.int64)
        flags = self.flags[keys]
        return ((flags & WEIGHTED_RIGHT) != 0) & ((flags & 0xE) == CUBIC) & ~self._ends()[1][keys]

    def left_weighted(self, keys) -> np.ndarray:
        """whether each of ``keys`` weights its left handle (``KeyIsLeftTangentWeighted``)"""
        keys = np.asarray(keys, dtype=np.int64)
        return ~self._ends()[0][keys] & ((self.flags[keys - 1] & WEIGHTED_LEFT) != 0)

    def right_weight(self, keys) -> np.ndarray:
        """the share of its span each key's right handle reaches (``KeyGetRightTangentWeight``)"""
        keys = np.asarray(keys, dtype=np.int64)
        out  = np.full(len(keys), _THIRD)
        pick = self.right_weighted(keys)
        if pick.any():
            out[pick] = (self._weights(keys[pick])[:, 0].astype(np.float32) / np.float32(9999.0)).astype(np.float64)
        return out

    def left_weight(self, keys) -> np.ndarray:
        """the share of the span before it each key's left handle reaches (``KeyGetLeftTangentWeight``)"""
        keys = np.asarray(keys, dtype=np.int64)
        out  = np.full(len(keys), _THIRD)
        pick = self.left_weighted(keys)
        if pick.any():
            out[pick] = (self._weights(keys[pick] - 1)[:, 1].astype(np.float32) / np.float32(9999.0)).astype(np.float64)
        return out


def sample(curves: Curves, ticks) -> np.ndarray:
    """the curves' values on a grid of ticks, every frame at once, as
    (curves, frames): ``cgmath.hierarchy.hierarchy._fbx_sample_curves`` on
    the file's own keys, every curve holding a key at least"""
    from cgmath.hierarchy.hierarchy import _fbx_extrapolated

    ticks = np.asarray(ticks, dtype=np.int64)
    values, extrapolated = _span(curves, ticks)

    groups = {}
    for row, (spec, ends) in extrapolated.items():
        groups.setdefault(spec, []).append((row, ends))

    for (first, last, before, after), members in groups.items():
        rows = [row for row, _ in members]
        read, periods, zeroed = _fbx_extrapolated(ticks, first, last, before, after)
        grid, back = np.unique(read, return_inverse=True)
        again   = sample(curves.take(rows), grid)[:, back]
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


def _span(curves: Curves, ticks: np.ndarray) -> tuple:
    """``cgmath.hierarchy.hierarchy._fbx_sample_span`` on the file's own
    keys: ``values`` (curves, frames) and, for each curve that repeats,
    mirrors or climbs past its keys where some tick falls, what
    :func:`sample` evaluates it again by"""
    per_second = curves.per_second
    counts     = curves.counts
    starts     = curves.starts
    owner      = curves.owner
    when       = curves.when
    value      = curves.value
    many       = len(counts)

    # the last key at or before each grid tick, for every curve at once
    width             = len(ticks) + 1
    cell              = owner * width + np.searchsorted(ticks, when, side="left")
    wins              = np.append(cell[1:] != cell[:-1], True)
    index             = np.full(many * width, -1, dtype=np.int64)
    index[cell[wins]] = np.flatnonzero(wins)
    index             = np.maximum.accumulate(index.reshape(many, width), axis=1)[:, :-1]

    first   = starts[:, None]
    last    = (starts + counts - 1)[:, None]
    before  = index < 0
    index   = np.maximum(index, first)
    on_key  = when[index] == ticks
    after   = (index == last) & ~on_key & ~before
    between = ~(before | on_key | after)

    # on a key it is that key, and either side of the keys the end key holds
    values = value[index]

    # past the keys: only a curve that does not hold its end key there is looked at
    extrapolated = {}
    loose        = (curves.pre[:, 0] != FLAT_PAST) | (curves.post[:, 0] != FLAT_PAST)
    edges        = np.flatnonzero((before.any(axis=1) | after.any(axis=1)) & loose)
    for row in edges.tolist():
        ends  = (int(starts[row]), int(starts[row] + counts[row] - 1))
        sides = []
        for past, (kind, count), end, far in (
            (before[row], curves.pre[row].tolist(), ends[0], 0),
            (after[row], curves.post[row].tolist(), ends[1], -1),
        ):
            sides.append((None, 0))
            if not past.any() or kind == FLAT_PAST:
                continue
            if kind == SLOPE_PAST:
                if count == EXTRAPOLATION_ON:
                    # the end key's slope, in single precision as the sdk carries it on
                    beyond              = np.flatnonzero(past)
                    slope               = float((curves.left if far == 0 else curves.right)([end])[0])
                    seconds             = (ticks[beyond] - when[end]) / per_second
                    values[row, beyond] = np.float32(value[end]) + (slope * seconds).astype(np.float32)
                continue
            sides[-1] = (_REPEATS.get(kind, "zero"), count) if count > 0 else (None, 0)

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

    flags = curves.flags[key]
    kind  = flags & 0xE

    # each span as a cubic in its own parameter u, 0 to 1 across the span:
    # value = ((c3 u + c2) u + c1) u + c0, which holds constant and linear
    # too; an interpolation that is none of the three gives 0
    v0           = value[key]
    v1           = value[key + 1]
    coefficients = np.zeros((len(key), 4))

    held                  = np.flatnonzero(kind == CONSTANT)
    coefficients[held, 0] = np.where((flags[held] & NEXT) != 0, v1[held], v0[held])

    blend                  = np.flatnonzero(kind == LINEAR)
    coefficients[blend, 0] = v0[blend]
    coefficients[blend, 1] = v1[blend] - v0[blend]

    # a cubic span is a bezier, its handles weight * span along the key's
    # right slope and the next key's left one. Unweighted, the weights are
    # a third and the bezier is this hermite
    bent    = np.flatnonzero(kind == CUBIC)
    seconds = (when[key + 1] - when[key]) / per_second
    out_arm = np.zeros(len(key))
    in_arm  = np.zeros(len(key))
    w_right = np.full(len(key), 1.0 / 3.0)
    w_left  = np.full(len(key), 1.0 / 3.0)
    if len(bent):
        out_arm[bent] = curves.right(key[bent]) * seconds[bent]
        in_arm[bent]  = curves.left(key[bent] + 1) * seconds[bent]
        w_right[bent] = curves.right_weight(key[bent])
        w_left[bent]  = curves.left_weight(key[bent] + 1)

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

    weighted   = (kind == CUBIC) & ((np.abs(w_right - 1.0 / 3.0) > 1e-6) | (np.abs(w_left - 1.0 / 3.0) > 1e-6))
    points     = np.flatnonzero(weighted[slot])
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


def sparse(curves: Curves, frames, fps: float) -> np.ndarray:
    """whether each curve holds keys worth keeping beside the rows read
    off it on ``frames``, the take's frame numbers, rising:
    ``cgmath.formats._fbx_keys.sparse`` for every curve at once"""
    counts = curves.counts
    out    = np.zeros(len(counts), dtype=bool)
    keyed  = np.flatnonzero(counts >= 2)
    if not len(keyed):
        return out
    scale      = float(fps) / float(curves.per_second)
    first      = curves.when[curves.starts[keyed]] * scale
    last       = curves.when[curves.starts[keyed] + counts[keyed] - 1] * scale
    rows       = np.searchsorted(frames, last + 1e-6, side="right") - np.searchsorted(frames, first - 1e-6, side="left")
    out[keyed] = 2 * counts[keyed] <= rows + 1
    return out


def read_keys(curves: Curves, row: int, fps: float) -> dict:
    """the keys of one curve as an ``AnimCurveData`` takes them, its
    keywords: ``cgmath.formats._fbx_keys.read_keys`` on the file's own keys"""
    keys   = curves.keys(row)
    count  = len(keys)
    scale  = float(fps) / float(curves.per_second)
    times  = curves.when[keys] * scale
    near   = np.round(times)
    times  = np.where(np.abs(times - near) <= 1e-9 * np.maximum(1.0, np.abs(near)), near, times)
    values = curves.value[keys].copy()
    flags  = curves.flags[keys]
    steps  = (flags & 0xE) == CONSTANT
    lines  = (flags & 0xE) == LINEAR
    # a key's mode as the SDK's KeyGetTangentMode(i, True) hands it over:
    # every mode bit, the clamps and time independent among them
    modes = flags & 0x7F00
    right = curves.right(keys) / fps
    left  = curves.left(keys) / fps

    named       = np.full(count, "fixed", dtype="<U10")
    auto        = ((modes & TANGENT_AUTO) != 0) & ((modes & (TANGENT_TCB | TANGENT_USER)) == 0)
    named[auto] = "spline"
    named[auto & ((modes & CLAMP) != 0)]                 = "clamped"
    named[auto & ((modes & PROGRESSIVE) == PROGRESSIVE)] = "auto"

    # a key's left slope is ruled by its own mode where it starts a cubic
    # span, else by the key before's (Curves.left): its in side is named so
    ins        = named.copy()
    ins[1:]    = np.where((flags[1:] & 0xE) == CUBIC, named[1:], named[:-1])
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
        outs[:-1][first]       = np.where((flags[:-1][first] & NEXT) != 0, "stepnext", "step")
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
    for side, (kind, turns) in (("pre_infinity", curves.pre[row].tolist()), ("post_infinity", curves.post[row].tolist())):
        if turns == EXTRAPOLATION_ON:
            made[side] = INFINITY_OF.get(kind, "constant")

    if count > 1:
        cubic    = ~(steps[:-1] | lines[:-1])
        weighted = cubic & curves.right_weighted(keys[:-1]), cubic & curves.left_weighted(keys[1:])
        if weighted[0].any() or weighted[1].any():
            share_out              = np.full(count - 1, HANDLE_THIRD)
            share_in               = np.full(count - 1, HANDLE_THIRD)
            share_out[weighted[0]] = curves.right_weight(keys[:-1][weighted[0]])
            share_in[weighted[1]]  = curves.left_weight(keys[1:][weighted[1]])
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


def read_keys_many(curves: Curves, rows, fps: float) -> list:
    """:func:`read_keys` of each curve of ``rows``, worked out for all of
    them at once: the same keywords, to the bit"""
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        return []
    counts = curves.counts[rows]
    offs   = np.cumsum(counts) - counts
    total  = int(counts.sum())
    keys   = np.repeat(curves.starts[rows] - offs, counts) + np.arange(total)
    scale  = float(fps) / float(curves.per_second)
    times  = curves.when[keys] * scale
    near   = np.round(times)
    times  = np.where(np.abs(times - near) <= 1e-9 * np.maximum(1.0, np.abs(near)), near, times)
    values = curves.value[keys].copy()
    flags  = curves.flags[keys]
    steps  = (flags & 0xE) == CONSTANT
    lines  = (flags & 0xE) == LINEAR
    modes  = flags & 0x7F00
    right  = curves.right(keys) / fps
    left   = curves.left(keys) / fps

    named       = np.full(total, "fixed", dtype="<U10")
    auto        = ((modes & TANGENT_AUTO) != 0) & ((modes & (TANGENT_TCB | TANGENT_USER)) == 0)
    named[auto] = "spline"
    named[auto & ((modes & CLAMP) != 0)]                 = "clamped"
    named[auto & ((modes & PROGRESSIVE) == PROGRESSIVE)] = "auto"

    ins        = named.copy()
    outs       = named.copy()
    in_slopes  = left.copy()
    out_slopes = right.copy()

    # the spans: each key but a curve's last, and the key after it
    held = np.flatnonzero(counts > 0)
    ends = np.zeros(total, dtype=bool)
    ends[offs[held] + counts[held] - 1] = True
    lead  = np.flatnonzero(~ends)
    after = lead + 1
    spans = times[after] - times[lead]
    # a key's left slope is ruled by its own mode where it starts a cubic
    # span, else by the key before's (Curves.left): its in side is named so
    ins[after] = np.where((flags[after] & 0xE) == CUBIC, named[after], named[lead])
    # no span of zero is hushed: the reader of one curve warns of it, as the SDK's twin does
    secant = (values[after] - values[lead]) / spans
    first  = steps[lead]
    line   = lines[lead] & ~first
    outs[lead[line]]        = "linear"
    ins[after[line]]        = "linear"
    out_slopes[lead[line]]  = secant[line]
    in_slopes[after[line]]  = secant[line]
    ins[after[first]]       = "flat"
    out_slopes[lead[first]] = 0.0
    in_slopes[after[first]] = 0.0
    outs[lead[first]]       = np.where((flags[lead[first]] & NEXT) != 0, "stepnext", "step")
    # an end key's far side: named as its near side, the slope the sdk's
    many        = np.flatnonzero(counts > 1)
    heads       = offs[many]
    tails       = offs[many] + counts[many] - 1
    ins[heads]  = np.where((outs[heads] == "step") | (outs[heads] == "stepnext"), "flat", outs[heads])
    outs[tails] = ins[tails]

    # the handles' reach, for the curves that weight one
    cubic     = ~(steps[lead] | lines[lead])
    out_heavy = cubic & curves.right_weighted(keys[lead])
    in_heavy  = cubic & curves.left_weighted(keys[after])
    weighted  = np.zeros(len(rows), dtype=bool)
    if out_heavy.any() or in_heavy.any():
        owner = np.repeat(np.arange(len(rows)), np.maximum(counts - 1, 0))
        weighted[owner[out_heavy | in_heavy]] = True
        share_out = np.full(len(lead), HANDLE_THIRD)
        share_in  = np.full(len(lead), HANDLE_THIRD)
        share_out[out_heavy] = curves.right_weight(keys[lead][out_heavy])
        share_in[in_heavy]   = curves.left_weight(keys[after][in_heavy])
        out_reach = np.empty(total)
        in_reach  = np.empty(total)
        out_reach[lead]  = share_out * spans
        in_reach[after]  = share_in * spans
        out_reach[tails] = in_reach[tails]
        in_reach[heads]  = out_reach[heads]

    pre  = curves.pre[rows].tolist()
    post = curves.post[rows].tolist()
    out  = []
    for at, (lo, count) in enumerate(zip(offs.tolist(), counts.tolist())):
        hi = lo + count
        made = {
            "values":        values[lo:hi].copy(),
            "times":         times[lo:hi].copy(),
            "in_tangents":   ins[lo:hi].copy(),
            "out_tangents":  outs[lo:hi].copy(),
            "in_slopes":     in_slopes[lo:hi].copy(),
            "out_slopes":    out_slopes[lo:hi].copy(),
            "pre_infinity":  "constant",
            "post_infinity": "constant",
        }
        for side, (kind, turns) in (("pre_infinity", pre[at]), ("post_infinity", post[at])):
            if turns == EXTRAPOLATION_ON:
                made[side] = INFINITY_OF.get(kind, "constant")
        if weighted[at]:
            made["in_weights"]  = in_reach[lo:hi].copy()
            made["out_weights"] = out_reach[lo:hi].copy()
        out.append(made)
    return out
