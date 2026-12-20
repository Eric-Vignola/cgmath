"""Records what Maya 2025 makes of an animation curve into
_tests/test_assets/test_clip_curves.maya_curves.json.

Run under mayapy, by hand, when a tangent's rule is measured again; nothing
in the test suite needs Maya:

    mayapy tools/make_maya_curve_fixture.py

Each case is one animCurveTU: its keys (frames, values), the tangent set on
each key side by name, the slope Maya plays on that side (value per frame,
from ``MFnAnimCurve.getTangentXY``, which Maya holds in single precision),
a weighted curve's handles along time in frames, its infinities, and the
curve read by ``MFnAnimCurve.evaluate`` on a list of frames, between the
keys and past them. ``_tests/test_clip_curves.py`` holds an ``AnimCurveData``
to every one.
"""
import json
import os

import maya.standalone

maya.standalone.initialize(name="python")

import numpy as np  # noqa: E402
from maya import cmds  # noqa: E402
from maya.api import OpenMaya, OpenMayaAnim  # noqa: E402

FN   = OpenMayaAnim.MFnAnimCurve
UNIT = OpenMaya.MTime.uiUnit()
FPS  = OpenMaya.MTime(1.0, OpenMaya.MTime.kSeconds).asUnits(UNIT)
OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tests", "test_assets", "test_clip_curves.maya_curves.json"
)

TYPES = {
    "fixed":    FN.kTangentFixed,
    "linear":   FN.kTangentLinear,
    "flat":     FN.kTangentFlat,
    "spline":   FN.kTangentSmooth,
    "clamped":  FN.kTangentClamped,
    "plateau":  FN.kTangentPlateau,
    "auto":     FN.kTangentAuto,
    "step":     FN.kTangentStep,
    "stepnext": FN.kTangentStepNext,
    "fast":     FN.kTangentFast,
    "slow":     FN.kTangentSlow,
    "autoease": FN.kTangentAutoEase,
    "automix":  FN.kTangentAutoMix,
}
NAMES = {code: name for name, code in TYPES.items()}
RULED = ("linear", "flat", "spline", "clamped", "plateau", "auto")
INFINITY = {
    "constant":       FN.kConstant,
    "linear":         FN.kLinear,
    "cycle":          FN.kCycle,
    "cycle_relative": FN.kCycleRelative,
    "oscillate":      FN.kOscillate,
}
rng = np.random.default_rng(2026)


def some_keys(shape: int, count: int = 7):
    """keys on eighths of a frame: plain, runs of one value, values a hair
    apart (what a clamped tangent tells apart), rising all the way"""
    times  = np.unique(np.round(np.cumsum(rng.uniform(1.0, 9.0, size=count)) * 8.0) / 8.0)
    values = rng.normal(scale=4.0, size=len(times))
    if shape == 1:
        for i in range(1, len(values)):
            if rng.random() < 0.45:
                values[i] = values[i - 1]
    elif shape == 2:
        for i in range(1, len(values)):
            if rng.random() < 0.6:
                values[i] = values[i - 1] + float(rng.choice([-1.0, 1.0])) * 10.0 ** rng.uniform(-3, 0)
    elif shape == 3:
        values = np.cumsum(np.abs(values))
    return times, values


def make(times, values, weighted: bool = False):
    node = cmds.createNode("animCurveTU")
    fn   = FN(OpenMaya.MSelectionList().add(node).getDependNode(0))
    fn.setIsWeighted(weighted)
    for t, v in zip(times, values):
        fn.addKey(OpenMaya.MTime(float(t), UNIT), float(v), FN.kTangentLinear, FN.kTangentLinear)
    return fn


def inside(times) -> np.ndarray:
    return np.round(np.linspace(times[0], times[-1], 41) * 64.0) / 64.0


def outside(times) -> np.ndarray:
    run   = times[-1] - times[0]
    asked = np.round(np.concatenate([times[0] - rng.uniform(0.0, 2.6, size=10) * run, times[-1] + rng.uniform(0.0, 2.6, size=10) * run]) * 64) / 64
    turns = (asked - times[0]) / run
    return asked[np.abs(turns - np.round(turns)) > 1e-3]  # a plain cycle jumps on a turn: Maya reads either end


def record(label: str, fn, asked, pre: str = "constant", post: str = "constant") -> dict:
    count = fn.numKeys
    case  = {
        "label":         label,
        "times":         [fn.input(i).asUnits(UNIT) for i in range(count)],
        "values":        [fn.value(i) for i in range(count)],
        "in_tangents":   [NAMES[fn.inTangentType(i)] for i in range(count)],
        "out_tangents":  [NAMES[fn.outTangentType(i)] for i in range(count)],
        "in_slopes":     [],
        "out_slopes":    [],
        "pre_infinity":  pre,
        "post_infinity": post,
        "asked":         [float(t) for t in asked],
        "played":        [fn.evaluate(OpenMaya.MTime(float(t), UNIT)) for t in asked],
    }
    weighted = bool(fn.isWeighted)
    if weighted:
        case["in_weights"], case["out_weights"] = [], []
    for i in range(count):
        for side, is_in in (("in", True), ("out", False)):
            x, y   = fn.getTangentXY(i, is_in)
            frames = x * FPS
            case[f"{side}_slopes"].append(y / frames if frames else 0.0)
            if weighted:
                case[f"{side}_weights"].append(frames / 3.0 if frames else 1.0)
    return case


cases = []

# every ruled tangent on both sides of every key, by each shape of keys
for name in RULED:
    for shape in range(4):
        times, values = some_keys(shape)
        fn = make(times, values)
        for i in range(fn.numKeys):
            fn.setInTangentType(i, TYPES[name])
            fn.setOutTangentType(i, TYPES[name])
        cases.append(record(f"ruled {name} {shape}", fn, inside(times)))

# a tangent picked per key side, the holds among them
picked = [name for name in TYPES if name != "fixed"]
for at in range(10):
    times, values = some_keys(at % 4, 9)
    fn = make(times, values)
    for i in range(fn.numKeys):
        fn.setTangentsLocked(i, False)
        a = picked[rng.integers(len(picked))]
        b = picked[rng.integers(len(picked))]
        fn.setInTangentType(i, TYPES[a] if a not in ("step", "stepnext") else TYPES["auto"])
        fn.setOutTangentType(i, TYPES[b])
    cases.append(record(f"mixed {at}", fn, inside(times)))

# each side a slope of its own
for at in range(4):
    times, values = some_keys(0)
    fn = make(times, values)
    for i in range(fn.numKeys):
        fn.setTangentsLocked(i, False)
        fn.setTangent(i, 1.0, float(rng.normal(scale=2.0)), True, convertUnits=True)
        fn.setTangent(i, 1.0, float(rng.normal(scale=2.0)), False, convertUnits=True)
    cases.append(record(f"fixed {at}", fn, inside(times)))

# weighted: Maya's own handles, then handles of their own within the span
for at in range(3):
    times, values = some_keys(at)
    fn = make(times, values, weighted=True)
    for i in range(fn.numKeys):
        fn.setInTangentType(i, TYPES["auto"])
        fn.setOutTangentType(i, TYPES["auto"])
    cases.append(record(f"weighted auto {at}", fn, inside(times)))
for at in range(5):
    times, values = some_keys(0)
    fn    = make(times, values, weighted=True)
    count = fn.numKeys
    for i in range(count):
        fn.setTangentsLocked(i, False)
        fn.setWeightsLocked(i, False)
        for is_in in (True, False):
            other = times[i - 1] if is_in else times[min(i + 1, count - 1)]
            span  = abs(times[i] - other) or 4.0
            reach = float(rng.uniform(0.05, 0.9)) * span / FPS  # the handle along time, seconds
            slope = float(rng.normal(scale=1.5)) * FPS          # value per second
            fn.setTangent(i, 3.0 * reach, 3.0 * reach * slope, is_in, convertUnits=False)
    cases.append(record(f"weighted handles {at}", fn, inside(times)))

# the infinities, read past the keys
for pre in INFINITY:
    for post in INFINITY:
        times, values = some_keys(0, 5)
        times  = np.round(times)
        times  = np.unique(times)
        values = values[: len(times)]
        fn     = make(times, values)
        for i in range(fn.numKeys):
            fn.setInTangentType(i, TYPES["auto"])
            fn.setOutTangentType(i, TYPES["auto"])
        fn.setPreInfinityType(INFINITY[pre])
        fn.setPostInfinityType(INFINITY[post])
        cases.append(record(f"infinity {pre} {post}", fn, outside(times), pre, post))

held = {
    "maya":  cmds.about(version=True),
    "fps":   FPS,
    "note":  "animCurveTU; slopes value per frame as Maya holds them (single precision); weights the handle along time, frames",
    "cases": cases,
}
with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
    json.dump(held, handle, separators=(",", ":"))
    handle.write("\n")
print(len(cases), "cases ->", OUT, os.path.getsize(OUT), "bytes")
