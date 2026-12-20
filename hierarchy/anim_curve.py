"""
Animation curves: the keys of one channel, as Maya's animCurve and an fbx
curve hold them.

An :class:`AnimCurveData` is a few keys and what lies between them: each key
a frame number, a value, and a tangent on either side. A ClipData holds one
beside the rows of a channel as that channel's source
(``clip["hips"].curves["rotate_z"]``): the rows are the curve baked on the
clip's frames, and the curve is what a bridge to Maya or to an fbx file
writes back as keys.

Times are frame numbers and slopes are value per frame, whatever the rate.
A tangent is named as Maya names it (:data:`TANGENTS`) and always holds its
slope as a number, so a curve evaluates the same wherever it came from:
between two keys it is the cubic Maya and the fbx sdk play, in time for
plain tangents, a 2D bezier for weighted ones, and a key whose out tangent
is ``"step"`` or ``"stepnext"`` holds a value until the next key.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Optional

import numpy as np

from cgmath.data import Array, Data
from cgmath.data import ImmutableArray as numpy_array

__all__ = ["AnimCurveData", "INFINITIES", "TANGENTS"]


# the tangent of a key side, as Maya's keyTangent names it. The first seven
# are ruled: what a key's slope is follows from the keys around it, so an
# edit of a value works the slope out again. The last five keep the slope
# they were given, and "step" and "stepnext", on a key's out side, hold a
# value until the next key: this key's, or the next key's
TANGENTS = (
    "fixed",
    "linear",
    "flat",
    "spline",
    "clamped",
    "plateau",
    "auto",
    "step",
    "stepnext",
    "fast",
    "slow",
    "autoease",
    "automix",
    "autocustom",
)
_FIXED, _LINEAR, _FLAT, _SPLINE, _CLAMPED, _PLATEAU, _AUTO, _STEP, _STEPNEXT = range(9)
_CODES   = {name: code for code, name in enumerate(TANGENTS)}
_ALIASES = {"smooth": "spline", "stepped": "step"}
_NAME    = np.dtype("<U10")
_NAMES   = np.array(TANGENTS, dtype=_NAME)  # a code to its name

# what a curve reads before its first key and after its last, as a clip's
INFINITIES      = ("constant", "linear", "cycle", "cycle_relative", "oscillate")
_INFINITY_CODES = {name: code for code, name in enumerate(INFINITIES)}
_CONSTANT, _CARRIED, _CYCLE, _CYCLE_RELATIVE, _OSCILLATE = range(5)

# two neighbours this close in value flatten a clamped tangent: Maya's own
# 0.05, in the unit a curve holds its values in, which for an angle is the
# radian: 2.86 degrees for a channel held in degrees
CLAMP_TOLERANCE         = 0.05
CLAMP_TOLERANCE_DEGREES = math.degrees(CLAMP_TOLERANCE)

# how far a slope may sit from its tangent's rule and still be that tangent
_RULE_TOLERANCE = 1e-9


# ---------------------------------- NAMES ----------------------------------- #


def _tangent_name(name) -> str:
    """a tangent as :data:`TANGENTS` names it: case, spaces, ``_`` and ``-`` aside"""
    if isinstance(name, str):
        plain = name.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
        plain = _ALIASES.get(plain, plain)
        if plain in _CODES:
            return plain
    raise ValueError(f"a tangent is one of {', '.join(TANGENTS)}, not {name!r}")


def _infinity_name(name, what: str) -> str:
    """an infinity as :data:`INFINITIES` names it, Maya's ``cycleRelative`` too"""
    if isinstance(name, str):
        plain = name.strip().lower().replace("-", "_").replace(" ", "_")
        plain = "cycle_relative" if plain in ("cyclerelative", "cycle_relative") else plain
        if plain in _INFINITY_CODES:
            return plain
    raise ValueError(f"{what} is one of {', '.join(map(repr, INFINITIES))}, not {name!r}")


def _tangent_names(value, count: int) -> np.ndarray:
    """``value`` as one tangent name a key: a name for every key, or a
    sequence of them"""
    if isinstance(value, str):
        return np.full(count, _tangent_name(value), dtype=_NAME)
    names = np.asarray(value)
    if names.ndim != 1:
        raise ValueError(f"tangents are a name, or one a key, got the shape {names.shape}")
    return np.array([_tangent_name(str(name)) for name in names.tolist()], dtype=_NAME)


def _numbers(value, what: str) -> np.ndarray:
    """``value`` as a (K,) float64 array of its own; a single number is one key's"""
    try:
        array = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"{what} are numbers, one a key, not {value!r}") from None
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError(f"{what} are one a key, (K,), got the shape {array.shape}")
    return array


def _either(keys: dict, own: str, shared: str):
    """a loader's keyword: the side's own, or the one that says both sides"""
    held = keys.get(own)
    return keys.get(shared) if held is None else held


class _Watched(np.ndarray):
    """A field of a curve as a caller holds it: the curve's own array, and
    a write to it or to a slice of it tells the curve, which then follows
    (``curve.values[1:] = 30, 60``). An array made from it, ``curve.values *
    2``, is a plain result that tells no one."""

    _curve = None
    _field = None

    def __array_finalize__(self, held) -> None:
        # a view of a watched array watches too; anything computed from one
        # is memory of its own
        if isinstance(held, _Watched) and held._curve is not None and np.may_share_memory(self, held):
            self._curve = held._curve
            self._field = held._field

    def __setitem__(self, where, value) -> None:
        if self.dtype.kind == "U":
            value = _tangent_names(value, 1)[0] if isinstance(value, str) else _tangent_names(value, 0)
        super().__setitem__(where, value)
        curve = None if self._curve is None else self._curve()
        if curve is not None:
            curve._edited(self._field)

    def __reduce__(self):
        return np.asarray(self).__reduce__()


# ---------------------------------- CURVE ----------------------------------- #


@dataclass(repr=False, eq=False, init=False)
class AnimCurveData(Data):
    """
    The keys of one channel: a frame number and a value each, a tangent on
    either side, and what lies before the first key and after the last.

        curve = AnimCurveData([0, 30, 0], [0, 8, 24], tangents="auto")
        curve.evaluate([4, 8, 12.5])         # the curve on those frames
        curve.values[1] = 45                 # a key moved: its slopes follow
        curve.out_tangents[0] = "step"       # key 0 holds until key 1

    Parameters
    ----------
    values : sequence of float
        One value a key, (K,).
    times : sequence of float, optional
        The frame number of each key, (K,), rising. Without it the keys sit
        on frames 0, 1, 2...
    tangents, in_tangents, out_tangents : str or sequence of str, optional
        The tangent of each key side, as Maya's keyTangent names it
        (:data:`TANGENTS`): one name for every key, or one a key.
        ``tangents`` sets both sides. ``"linear"`` when nothing says
        otherwise; a side given a slope and no name is ``"fixed"``.
    slopes, in_slopes, out_slopes : sequence of float, optional
        The slope of each key side, value per frame, (K,). A ruled tangent
        (linear, flat, spline, clamped, plateau, auto) works its own out
        and needs none; a slope given for one that is not its rule's makes
        that side ``"fixed"``. Any other tangent takes its slope here.
    in_weights, out_weights : sequence of float, optional
        The length of each key side's handle along time, in frames, (K,):
        a weighted curve, as Maya's and an fbx file's. None, the default,
        is a curve that is not weighted: every handle a third of the way to
        the next key.
    infinity, pre_infinity, post_infinity : str, optional
        What the curve reads before its first key and after its last
        (:data:`INFINITIES`); ``infinity`` sets both. ``"linear"`` carries
        the outer tangent of the end key on.

    Every field is read and written afterwards, whole or by slice, and
    nothing refuses a write that leaves the fields disagreeing, four values
    for three times: :attr:`valid` then reads False and :attr:`mismatch`
    says why, until they agree again. A curve a clip holds as the source of
    a channel bakes that channel's rows again on every edit that leaves it
    valid.
    """

    _times:         Array(np.float64, "K") = numpy_array(np.zeros(0))
    _values:        Array(np.float64, "K") = numpy_array(np.zeros(0))
    _in_tangents:   Array(_NAME, "K") = numpy_array(np.zeros(0, dtype=_NAME))
    _out_tangents:  Array(_NAME, "K") = numpy_array(np.zeros(0, dtype=_NAME))
    _in_slopes:     Array(np.float64, "K") = numpy_array(np.zeros(0))
    _out_slopes:    Array(np.float64, "K") = numpy_array(np.zeros(0))
    _in_weights:    Optional[Array(np.float64, "K")] = None
    _out_weights:   Optional[Array(np.float64, "K")] = None
    _pre_infinity:  str = "constant"
    _post_infinity: str = "constant"

    # --- private state --- #
    _ready     = False            # False while a load sets the fields one by one
    _link      = None             # (weak clip storage, uuid, channel) of the clip it is a source of
    _synced    = None             # the rows of its channel when the two last agreed, (F,)
    _stale     = None             # why the rows no longer follow it, or None
    _tolerance = CLAMP_TOLERANCE  # what flattens a clamped tangent, in the unit of its values

    _STATE = ("_ready", "_link", "_synced", "_stale", "_tolerance")

    def __init__(
        self,
        values        = (),
        times         = None,
        *,
        tangents      = None,
        in_tangents   = None,
        out_tangents  = None,
        slopes        = None,
        in_slopes     = None,
        out_slopes    = None,
        in_weights    = None,
        out_weights   = None,
        infinity      = None,
        pre_infinity  = None,
        post_infinity = None,
    ):
        values = _numbers(values, "values")
        count  = len(values)
        times  = np.arange(count, dtype=np.float64) if times is None else _numbers(times, "times")
        if len(times) != count:
            raise ValueError(f"{count} values take {count} times, got {len(times)}")

        sides = []
        for name, own, shared_names, own_slopes, shared_slopes in (
            ("in", in_tangents, tangents, in_slopes, slopes),
            ("out", out_tangents, tangents, out_slopes, slopes),
        ):
            given = own_slopes if own_slopes is not None else shared_slopes
            names = own if own is not None else shared_names
            if given is not None:
                given = _numbers(given, f"{name}_slopes")
                if len(given) != count:
                    raise ValueError(f"{count} keys take {count} {name}_slopes, got {len(given)}")
            if names is None:
                names = "linear" if given is None else "fixed"
            names = _tangent_names(names, count)
            if len(names) != count:
                raise ValueError(f"{count} keys take {count} {name}_tangents, got {len(names)}")
            sides.append((names, given))

        object.__setattr__(self, "_times", times)
        object.__setattr__(self, "_values", values)
        for name, (names, given) in zip(("in", "out"), sides):
            object.__setattr__(self, f"_{name}_tangents", names)
            object.__setattr__(self, f"_{name}_slopes", np.full(count, np.nan) if given is None else given)
        for name, given in (("_in_weights", in_weights), ("_out_weights", out_weights)):
            if given is not None:
                given = _numbers(given, name[1:])
                if len(given) != count:
                    raise ValueError(f"{count} keys take {count} {name[1:]}, got {len(given)}")
            object.__setattr__(self, name, given)
        if (in_weights is None) != (out_weights is None):
            raise ValueError("a weighted curve holds both in_weights and out_weights")
        pre  = pre_infinity if pre_infinity is not None else infinity
        post = post_infinity if post_infinity is not None else infinity
        object.__setattr__(self, "_pre_infinity", _infinity_name(pre or "constant", "pre_infinity"))
        object.__setattr__(self, "_post_infinity", _infinity_name(post or "constant", "post_infinity"))
        self._ready = True
        self._settle(given_in=sides[0][1] is not None, given_out=sides[1][1] is not None)

    @classmethod
    def _read(cls, keys: dict, tolerance: float = CLAMP_TOLERANCE, grain: float = _RULE_TOLERANCE) -> "AnimCurveData":
        """
        A loader's: the curve of ``keys``, this class's keywords as a file
        or a Maya curve holds them (``values``, ``times``, ``in_tangents``,
        ``out_tangents``, ``in_slopes``, ``out_slopes``, the weights and
        infinities where it has any; ``tangents``, ``slopes`` and
        ``infinity`` say both sides at once), its values in a unit a clamped
        tangent flattens at ``tolerance`` of. The names are the reader's
        word and the slopes its numbers: a ruled side whose slope is its
        rule's to within ``grain`` keeps its name and takes the rule's
        slope, any other becomes ``"fixed"`` and keeps the slope read.
        """
        new    = cls.__new__(cls)
        values = _numbers(keys["values"], "values")
        count  = len(values)
        times  = keys.get("times")
        object.__setattr__(new, "_values", values)
        object.__setattr__(new, "_times", np.arange(count, dtype=np.float64) if times is None else _numbers(times, "times"))
        for side in ("in", "out"):
            names  = _either(keys, f"{side}_tangents", "tangents")
            slopes = _either(keys, f"{side}_slopes", "slopes")
            object.__setattr__(new, f"_{side}_tangents", _tangent_names("linear" if names is None else names, count))
            object.__setattr__(
                new, f"_{side}_slopes", np.full(count, np.nan) if slopes is None else _numbers(slopes, f"{side}_slopes")
            )
            weights = keys.get(f"{side}_weights")
            object.__setattr__(new, f"_{side}_weights", None if weights is None else _numbers(weights, f"{side}_weights"))
        pre  = _either(keys, "pre_infinity", "infinity") or "constant"
        post = _either(keys, "post_infinity", "infinity") or "constant"
        object.__setattr__(new, "_pre_infinity", _infinity_name(pre, "pre_infinity"))
        object.__setattr__(new, "_post_infinity", _infinity_name(post, "post_infinity"))
        new._tolerance = tolerance
        new._ready     = True
        new._settle(slopes_written=True, grain=grain)
        return new

    @staticmethod
    def _parsed(keys: dict) -> Optional[tuple]:
        """
        A loader's: ``keys`` (:meth:`_read`'s) as the arrays one compiled
        pass over many curves takes, ``(values, times, in_codes, out_codes,
        in_slopes, out_slopes, in_weights, out_weights, pre_infinity,
        post_infinity)``: the codes one a key in a list, a field the keys
        leave out None. None for keys the pass does not take as they are,
        which :meth:`_read` then reads or refuses: fewer than two keys, a
        field that is not one entry a key, a name that is no tangent's or
        no infinity's.
        """
        try:
            values = np.asarray(keys["values"], dtype=np.float64)
            count  = len(values) if values.ndim == 1 else 0
            if count < 2:
                return None
            times = keys.get("times")
            times = np.arange(count, dtype=np.float64) if times is None else np.asarray(times, dtype=np.float64)
            if times.shape != (count,):
                return None
            sides = []
            for side in ("in", "out"):
                names = _either(keys, f"{side}_tangents", "tangents")
                if names is None:
                    codes = [_LINEAR] * count
                elif isinstance(names, str):
                    codes = [_CODES[_tangent_name(names)]] * count
                else:
                    names = names.tolist() if isinstance(names, np.ndarray) else list(names)
                    if len(names) != count:
                        return None
                    codes = [_CODES[name] if name in _CODES else _CODES[_tangent_name(str(name))] for name in names]
                sides.append(codes)
            numbers = []
            for name in ("in_slopes", "out_slopes", "in_weights", "out_weights"):
                given = _either(keys, name, "slopes") if name.endswith("slopes") else keys.get(name)
                if given is not None:
                    given = np.asarray(given, dtype=np.float64)
                    if given.shape != (count,):
                        return None
                numbers.append(given)
            if (numbers[2] is None) != (numbers[3] is None):
                return None
            pre  = _infinity_name(_either(keys, "pre_infinity", "infinity") or "constant", "pre_infinity")
            post = _infinity_name(_either(keys, "post_infinity", "infinity") or "constant", "post_infinity")
        except (KeyError, TypeError, ValueError):
            return None
        return (values, times, sides[0], sides[1], *numbers, pre, post)

    @classmethod
    def _made(
        cls,
        times:         np.ndarray,
        values:        np.ndarray,
        in_codes:      np.ndarray,
        out_codes:     np.ndarray,
        in_slopes:     np.ndarray,
        out_slopes:    np.ndarray,
        in_weights:    Optional[np.ndarray],
        out_weights:   Optional[np.ndarray],
        pre_infinity:  str,
        post_infinity: str,
        tolerance:     float,
    ) -> "AnimCurveData":
        """
        A loader's: the curve of fields that are settled already, each an
        array the curve takes as its own, the tangents by their codes.
        Nothing is checked and no slope worked out: what :meth:`_read`
        gives for the same keys, once a compiled pass has settled them.
        """
        new = cls.__new__(cls)
        put = object.__setattr__
        put(new, "_times",         times)
        put(new, "_values",        values)
        put(new, "_in_tangents",   _NAMES[in_codes])
        put(new, "_out_tangents",  _NAMES[out_codes])
        put(new, "_in_slopes",     in_slopes)
        put(new, "_out_slopes",    out_slopes)
        put(new, "_in_weights",    in_weights)
        put(new, "_out_weights",   out_weights)
        put(new, "_pre_infinity",  pre_infinity)
        put(new, "_post_infinity", post_infinity)
        new._tolerance = tolerance
        new._ready     = True
        return new

    # --- the fields --- #
    def _watched(self, name: str) -> Optional[np.ndarray]:
        held = getattr(self, name)
        if held is None:
            return None
        if isinstance(held, numpy_array):
            # the class's own default, never written: this curve's own copy
            held = np.array(held)
            object.__setattr__(self, name, held)
        view        = held.view(_Watched)
        view._curve = weakref.ref(self)
        view._field = name[1:]
        return view

    def _put(self, name: str, array: Optional[np.ndarray]) -> None:
        object.__setattr__(self, name, array)
        self._edited(name[1:])

    @property
    def times(self) -> np.ndarray:
        """the frame number of each key, (K,) float64, rising"""
        return self._watched("_times")

    @times.setter
    def times(self, value) -> None:
        self._put("_times", _numbers(value, "times"))

    @property
    def values(self) -> np.ndarray:
        """the value of each key, (K,) float64"""
        return self._watched("_values")

    @values.setter
    def values(self, value) -> None:
        self._put("_values", _numbers(value, "values"))

    @property
    def in_tangents(self) -> np.ndarray:
        """the tangent entering each key, (K,) of :data:`TANGENTS`; one name
        written here sets every key"""
        return self._watched("_in_tangents")

    @in_tangents.setter
    def in_tangents(self, value) -> None:
        self._put("_in_tangents", _tangent_names(value, len(self._times)))

    @property
    def out_tangents(self) -> np.ndarray:
        """the tangent leaving each key, (K,) of :data:`TANGENTS`; ``"step"``
        holds the key's value until the next key and ``"stepnext"`` the next
        key's; one name written here sets every key"""
        return self._watched("_out_tangents")

    @out_tangents.setter
    def out_tangents(self, value) -> None:
        self._put("_out_tangents", _tangent_names(value, len(self._times)))

    @property
    def in_slopes(self) -> np.ndarray:
        """the slope entering each key, value per frame, (K,) float64: what
        its tangent comes to. A slope written here that is not its
        tangent's own makes that side ``"fixed"``"""
        return self._watched("_in_slopes")

    @in_slopes.setter
    def in_slopes(self, value) -> None:
        self._put("_in_slopes", _numbers(value, "in_slopes"))

    @property
    def out_slopes(self) -> np.ndarray:
        """the slope leaving each key, value per frame, (K,) float64, as
        :attr:`in_slopes`"""
        return self._watched("_out_slopes")

    @out_slopes.setter
    def out_slopes(self, value) -> None:
        self._put("_out_slopes", _numbers(value, "out_slopes"))

    @property
    def in_weights(self) -> Optional[np.ndarray]:
        """the length along time, in frames, of the handle entering each
        key, (K,) float64; None for a curve that is not weighted"""
        return self._watched("_in_weights")

    @in_weights.setter
    def in_weights(self, value) -> None:
        self._put("_in_weights", None if value is None else _numbers(value, "in_weights"))

    @property
    def out_weights(self) -> Optional[np.ndarray]:
        """the length along time, in frames, of the handle leaving each
        key, (K,) float64; None for a curve that is not weighted"""
        return self._watched("_out_weights")

    @out_weights.setter
    def out_weights(self, value) -> None:
        self._put("_out_weights", None if value is None else _numbers(value, "out_weights"))

    @property
    def pre_infinity(self) -> str:
        """what the curve reads before its first key (:data:`INFINITIES`)"""
        return self._pre_infinity

    @pre_infinity.setter
    def pre_infinity(self, value: str) -> None:
        self._put("_pre_infinity", _infinity_name(value, "pre_infinity"))

    @property
    def post_infinity(self) -> str:
        """what the curve reads after its last key (:data:`INFINITIES`)"""
        return self._post_infinity

    @post_infinity.setter
    def post_infinity(self, value: str) -> None:
        self._put("_post_infinity", _infinity_name(value, "post_infinity"))

    @property
    def key_count(self) -> int:
        """how many keys, by its times"""
        return len(self._times)

    @property
    def weighted(self) -> bool:
        """whether the curve holds the length of its handles"""
        return self._in_weights is not None or self._out_weights is not None

    def __len__(self) -> int:
        return len(self._times)

    # --- validity --- #
    def _problem(self) -> Optional[str]:
        """what keeps the curve from being played, in itself; None for a
        curve whose fields agree"""
        times = np.asarray(self._times)
        count = len(times)
        for name in ("values", "in_tangents", "out_tangents", "in_slopes", "out_slopes", "in_weights", "out_weights"):
            held = getattr(self, f"_{name}")
            if held is not None and len(held) != count:
                return f"{name} holds {len(held)} keys, times {count}"
        if not count:
            return "it holds no key"
        if (self._in_weights is None) != (self._out_weights is None):
            return "a weighted curve holds both in_weights and out_weights"
        if not np.all(np.isfinite(times)):
            return f"times holds a number that is not finite, at key {int(np.flatnonzero(~np.isfinite(times))[0])}"
        if count > 1 and not np.all(np.diff(times) > 0.0):
            at = int(np.flatnonzero(~(np.diff(times) > 0.0))[0])
            return f"times do not rise: key {at + 1} on frame {times[at + 1]:g} follows key {at} on frame {times[at]:g}"
        for name in ("values", "in_slopes", "out_slopes"):
            held = np.asarray(getattr(self, f"_{name}"))
            if not np.all(np.isfinite(held)):
                at = int(np.flatnonzero(~np.isfinite(held))[0])
                if name == "values":
                    return f"values holds a number that is not finite, at key {at}"
                side = getattr(self, f"_{name[:-7]}_tangents")[at]
                return f"{name} holds no slope for key {at}, whose tangent, {str(side)!r}, takes the one it is given"
        for name in ("in_weights", "out_weights"):
            held = getattr(self, f"_{name}")
            if held is not None and not np.all(np.asarray(held) > 0.0):
                return f"{name} holds a handle that is not longer than 0, at key {int(np.flatnonzero(~(held > 0.0))[0])}"
        return None

    @property
    def valid(self) -> bool:
        """
        Whether the curve can be played and, held by a clip, is what its
        channel's rows are baked from. False while its fields disagree,
        four values for three times, times that do not rise, and False for
        the source of a channel whose rows were written since, off its
        keys: the rows are then what the clip plays, and the curve is kept
        as it was (``clip.rebake()`` bakes it again, ``clip.clear_curves()``
        drops it). :attr:`mismatch` says which.
        """
        self._looked()
        return self._stale is None and self._problem() is None

    @property
    def mismatch(self) -> Optional[str]:
        """why :attr:`valid` reads False, in words; None for a valid curve"""
        self._looked()
        return self._problem() or self._stale

    def _looked(self) -> None:
        """the clip the curve is a source of takes in any row written since"""
        link = self._link
        if link is not None:
            clip = link[0]()
            if clip is not None:
                clip._follow((link[1],))

    # --- edits --- #
    def _codes(self) -> tuple:
        ins  = np.array([_CODES[name] for name in self._in_tangents.tolist()], dtype=np.int64)
        outs = np.array([_CODES[name] for name in self._out_tangents.tolist()], dtype=np.int64)
        return ins, outs

    def _agrees(self) -> bool:
        """whether every per key field holds one entry a key, times that
        rise and values that are numbers: what the tangents' rules need"""
        times = np.asarray(self._times)
        count = len(times)
        for name in ("_values", "_in_tangents", "_out_tangents", "_in_slopes", "_out_slopes"):
            if len(getattr(self, name)) != count:
                return False
        if not count or not np.all(np.isfinite(times)) or not np.all(np.isfinite(self._values)):
            return False
        return count < 2 or bool(np.all(np.diff(times) > 0.0))

    def _settle(
        self,
        given_in:       bool         = False,
        given_out:      bool         = False,
        slopes_written: bool         = False,
        grain:          float | None = None,
    ) -> None:
        """brings the tangents and their slopes back in step: a side whose
        slope was given, and is not its ruled tangent's own, becomes
        ``"fixed"``; every other ruled side takes its rule's slope. With
        ``grain``, a loader's, a slope within that much of its rule's
        (of the larger of the two, 1 at least) is the rule's: a file
        rounds what it holds"""
        if not self._agrees():
            return
        times, values = np.asarray(self._times), np.asarray(self._values)
        ins, outs     = self._codes()
        in_slopes  = self._own("_in_slopes")
        out_slopes = self._own("_out_slopes")
        if given_in or given_out or slopes_written:
            off_in  = np.zeros(len(times), dtype=np.bool_)
            off_out = np.zeros(len(times), dtype=np.bool_)
            from cgmath.hierarchy._numba._anim_curve import _off_rule

            reach = _RULE_TOLERANCE if grain is None else grain
            _off_rule(times, values, ins, outs, in_slopes, out_slopes, self._tolerance, reach, off_in, off_out)
            for name, off, codes, given, slopes in (
                ("_in_tangents", off_in, ins, given_in, in_slopes),
                ("_out_tangents", off_out, outs, given_out, out_slopes),
            ):
                # a side with no slope given takes its rule's; a slope that
                # is its rule's own, to the last digits, is kept as given
                off &= np.isfinite(slopes)
                if not (given or slopes_written):
                    off[:] = False
                if off.any():
                    names      = self._own(name)
                    names[off] = "fixed"
                    codes[off] = _FIXED
            keep_in  = np.isfinite(in_slopes) & (given_in or slopes_written)
            keep_out = np.isfinite(out_slopes) & (given_out or slopes_written)
            if grain is not None:
                keep_in  &= ins == _FIXED
                keep_out &= outs == _FIXED
            held_in  = in_slopes.copy()
            held_out = out_slopes.copy()
            from cgmath.hierarchy._numba._anim_curve import _resolve

            _resolve(times, values, ins, outs, in_slopes, out_slopes, self._tolerance)
            in_slopes[keep_in & (ins < _STEP)]    = held_in[keep_in & (ins < _STEP)]
            out_slopes[keep_out & (outs < _STEP)] = held_out[keep_out & (outs < _STEP)]
        else:
            from cgmath.hierarchy._numba._anim_curve import _resolve

            _resolve(times, values, ins, outs, in_slopes, out_slopes, self._tolerance)

    def _fit(self) -> None:
        """times and values given another count of keys, the two agreeing:
        the tangents follow, each side keeping its keys' own in order and
        giving a key added the tangent of the last, whose slope is then its
        rule's; a key added to a side that takes the slope it is given
        holds none until it is given one"""
        count = len(self._times)
        if len(self._values) != count:
            return
        for side in ("in", "out"):
            names  = np.asarray(getattr(self, f"_{side}_tangents"))
            slopes = np.asarray(getattr(self, f"_{side}_slopes"), dtype=np.float64)
            if len(names) == count and len(slopes) == count:
                continue
            fitted                           = np.full(count, names[-1] if len(names) else "linear", dtype=_NAME)
            given                            = np.full(count, np.nan)
            fitted[: min(count, len(names))] = names[:count]
            given[: min(count, len(slopes))] = slopes[:count]
            object.__setattr__(self, f"_{side}_tangents", fitted)
            object.__setattr__(self, f"_{side}_slopes", given)

    def _own(self, name: str) -> np.ndarray:
        """a field's array, this curve's own and writable"""
        held = getattr(self, name)
        if isinstance(held, numpy_array) or not held.flags.writeable:
            held = np.array(held)
            object.__setattr__(self, name, held)
        return held

    def _edited(self, name: str) -> None:
        """a field was written: the slopes follow, and so does the clip the
        curve is a source of"""
        if not self._ready:
            return
        if name in ("times", "values"):
            self._fit()
        if name in ("in_slopes", "out_slopes"):
            self._settle(slopes_written=True)
        elif name in ("times", "values", "in_tangents", "out_tangents"):
            self._settle()
        link = self._link
        if link is not None:
            clip = link[0]()
            if clip is not None:
                clip._source_edited(self)

    # --- reading --- #
    def _packed(self) -> tuple:
        """the arrays the kernels read, of a curve that is valid in itself"""
        problem = self._problem()
        if problem is not None:
            raise ValueError(f"the curve is not valid: {problem}")
        count = len(self._times)
        outs  = self._out_tangents
        holds = np.zeros(count, dtype=np.int64)
        holds[outs == "step"]     = 1
        holds[outs == "stepnext"] = 2
        weighted = self._in_weights is not None
        empty    = np.zeros(count, dtype=np.float64)
        return (
            np.ascontiguousarray(self._times, dtype=np.float64),
            np.ascontiguousarray(self._values, dtype=np.float64),
            np.ascontiguousarray(self._in_slopes, dtype=np.float64),
            np.ascontiguousarray(self._out_slopes, dtype=np.float64),
            weighted,
            np.ascontiguousarray(self._in_weights, dtype=np.float64) if weighted else empty,
            np.ascontiguousarray(self._out_weights, dtype=np.float64) if weighted else empty,
            holds,
            _INFINITY_CODES[self._pre_infinity],
            _INFINITY_CODES[self._post_infinity],
        )

    def evaluate(self, frames) -> np.ndarray:
        """
        The curve on each frame number of ``frames``, float64 of their
        shape; one number gives one float. A frame on a key reads the key's
        value bit for bit; between two keys the curve Maya plays for the
        same keys; before the first key and after the last what
        :attr:`pre_infinity` and :attr:`post_infinity` say.

        Raises
        ------
        ValueError
            The curve's fields disagree (:attr:`mismatch`).
        """
        asked = np.asarray(frames, dtype=np.float64)
        flat  = np.ascontiguousarray(asked.reshape(-1))
        out   = np.empty(len(flat), dtype=np.float64)
        from cgmath.hierarchy._numba._anim_curve import _evaluate

        _evaluate(*self._packed(), flat, out)
        return float(out[0]) if asked.ndim == 0 else out.reshape(asked.shape)

    # --- the curve changed as a whole --- #
    def _moved(
        self, scale: float = 1.0, offset: float = 0.0, factor: float = 1.0, lift: float = 0.0
    ) -> "AnimCurveData":
        """a curve of its own, linked to no clip, that plays this one with
        each frame ``f`` at ``f * scale + offset`` and each value times
        ``factor`` plus ``lift``: a change of rate, a shift along time, a
        change of sign or unit, an offset"""
        new = self.copy()
        new._move(scale=scale, offset=offset, factor=factor, lift=lift)
        return new

    def _move(self, scale: float = 1.0, offset: float = 0.0, factor: float = 1.0, lift: float = 0.0) -> None:
        """:meth:`_moved` in place, the arrays kept: a view of a field held
        outside reads the keys where they now are; nothing is told"""
        ratio = factor / scale
        for name, by in (("_values", factor), ("_in_slopes", ratio), ("_out_slopes", ratio)):
            if by != 1.0:
                self._own(name)[...] *= by
        if lift != 0.0:
            self._own("_values")[...] += lift
        if scale != 1.0 or offset != 0.0:
            times = self._own("_times")
            times[...] *= scale
            times[...] += offset
        if scale != 1.0:
            for name in ("_in_weights", "_out_weights"):
                if getattr(self, name) is not None:
                    self._own(name)[...] *= scale

    def tangent_kinds(self) -> tuple:
        """
        ``(in_tangents, out_tangents)`` as a bridge writes them where the
        target works a tangent out by itself, Maya: each side's own name
        where its slope is what that tangent's rule gives for these keys,
        ``"fixed"`` where it is not, and a tangent with no rule here (fast,
        slow, autoease, automix, autocustom) ``"fixed"`` too, so the slope
        it holds is the one that is written. A plateau side of a key
        between two others, whose other side is another tangent, is
        ``"fixed"`` as well: Maya's rule there is not the one cgmath plays.
        Two (K,) arrays of their own.
        """
        ins  = np.array(self._in_tangents, dtype=_NAME)
        outs = np.array(self._out_tangents, dtype=_NAME)
        if not self._agrees():
            return ins, outs
        in_codes, out_codes = self._codes()
        count   = len(ins)
        off_in  = np.zeros(count, dtype=np.bool_)
        off_out = np.zeros(count, dtype=np.bool_)
        from cgmath.hierarchy._numba._anim_curve import _off_rule

        _off_rule(
            np.asarray(self._times), np.asarray(self._values), in_codes, out_codes, np.asarray(self._in_slopes),
            np.asarray(self._out_slopes), self._tolerance, _RULE_TOLERANCE, off_in, off_out,
        )
        between       = np.zeros(count, dtype=np.bool_)
        between[1:-1] = True
        mixed_in      = between & (in_codes == _PLATEAU) & (out_codes != _PLATEAU)
        mixed_out     = between & (out_codes == _PLATEAU) & (in_codes != _PLATEAU)
        ins[off_in | mixed_in | (in_codes > _STEPNEXT)]     = "fixed"
        outs[off_out | mixed_out | (out_codes > _STEPNEXT)] = "fixed"
        return ins, outs

    # --- data --- #
    def _post_load(self) -> None:
        for name in ("_times", "_values", "_in_slopes", "_out_slopes", "_in_weights", "_out_weights"):
            held = getattr(self, name)
            if held is not None:
                object.__setattr__(self, name, np.array(held, dtype=np.float64).reshape(-1))
        count = len(self._times)
        for name in ("_in_tangents", "_out_tangents"):
            held = getattr(self, name)
            if isinstance(held, numpy_array) and not len(held) and count:
                # a tree that names no tangent holds the default's: linear
                held = np.full(count, "linear", dtype=_NAME)
            object.__setattr__(self, name, _tangent_names(np.asarray(held), count))
        for name in ("_in_slopes", "_out_slopes"):
            if not len(getattr(self, name)) and count:
                object.__setattr__(self, name, np.full(count, np.nan))
        object.__setattr__(self, "_pre_infinity", _infinity_name(self._pre_infinity, "pre_infinity"))
        object.__setattr__(self, "_post_infinity", _infinity_name(self._post_infinity, "post_infinity"))
        self._ready = True
        if self._agrees():
            # a slope a tree leaves out is its tangent's own
            ins, outs  = self._codes()
            in_slopes  = self._own("_in_slopes")
            out_slopes = self._own("_out_slopes")
            held_in    = in_slopes.copy()
            held_out   = out_slopes.copy()
            from cgmath.hierarchy._numba._anim_curve import _resolve

            _resolve(np.asarray(self._times), np.asarray(self._values), ins, outs, in_slopes, out_slopes, self._tolerance)
            in_slopes[np.isfinite(held_in)]   = held_in[np.isfinite(held_in)]
            out_slopes[np.isfinite(held_out)] = held_out[np.isfinite(held_out)]

    def copy(self) -> "AnimCurveData":
        """a curve of its own holding the same keys, the source of no clip"""
        new = type(self).__new__(type(self))
        for name in ("_times", "_values", "_in_tangents", "_out_tangents", "_in_slopes", "_out_slopes"):
            object.__setattr__(new, name, np.array(getattr(self, name)))
        for name in ("_in_weights", "_out_weights"):
            held = getattr(self, name)
            object.__setattr__(new, name, None if held is None else np.array(held))
        object.__setattr__(new, "_pre_infinity", self._pre_infinity)
        object.__setattr__(new, "_post_infinity", self._post_infinity)
        new._tolerance = self._tolerance
        new._ready     = True
        return new

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        new            = self.copy()
        memo[id(self)] = new
        return new

    def __eq__(self, other) -> bool:
        """the same keys, tangents and infinities, numbers to within np.allclose"""
        if not isinstance(other, AnimCurveData):
            return False
        if self._pre_infinity != other._pre_infinity or self._post_infinity != other._post_infinity:
            return False
        for name in ("_in_tangents", "_out_tangents"):
            if not np.array_equal(getattr(self, name), getattr(other, name)):
                return False
        for name in ("_times", "_values", "_in_slopes", "_out_slopes", "_in_weights", "_out_weights"):
            mine, theirs = getattr(self, name), getattr(other, name)
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and (len(mine) != len(theirs) or not np.allclose(mine, theirs, equal_nan=True)):
                return False
        return True

    __hash__ = Data.__hash__

    def __repr__(self) -> str:
        count = len(self._times)
        if not count:
            return "AnimCurveData(no key)"
        span = f"frame {self._times[0]:g}" if count == 1 else f"frames {self._times[0]:g} to {self._times[-1]:g}"
        return f"AnimCurveData({count} key{'s' if count != 1 else ''}, {span})"
