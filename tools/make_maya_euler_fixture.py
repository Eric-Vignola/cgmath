"""Record what Maya does with euler angles, for _tests/test_euler_maya.py.

usage (Windows, from the repository root):

    set MAYA_DISABLE_CER=1
    "C:/Program Files/Autodesk/Maya2025/bin/mayapy.exe" tools/make_maya_euler_fixture.py [out.npz]

The archive goes to _tests/test_assets/maya_euler.npz unless another path is
given. Every input comes from fixed seeds and the zip entries carry a fixed
date, so a second run with the same Maya writes the same bytes. Nothing here
imports cgmath: the inputs are built with numpy and Maya's own API, so the
code under test has no hand in its own reference.

Three records:

filterCurve -filter euler, run on the rx, ry and rz curves of a transform
    One curve per kind and rotate order, 48 keys (24 for "offset"):
    decomp8, decomp25, decomp60, decomp110 (a smooth random rotation at that
    many degrees per frame, decomposed by Maya), wrapflip (a smooth curve
    with random whole turns and flips added), gimbal (the middle axis around
    90) and offset (starting far outside -180..180). Then, per rotate order,
    25 two-key pairs where summing the axes and squaring them pick a
    different solution, and 5 two-key pairs with the middle axis at 90:
    tie0 an exact tie between the two solutions, tie1 to tie4 stepping off
    it until the other solution is 10, 20, 30 and 40 degrees shorter.

    filter_name   (C,)    "<order>_<kind>"
    filter_order  (C,)    Maya's rotate order, 0..5 = xyz yzx zxy xzy yxz zyx
    filter_start  (C+1,)  curve c's keys are filter_keys[start[c]:start[c+1]]
    filter_keys   (K, 3)  rx ry rz in degrees, as keyed
    filter_maya   (K, 3)  the same keys after the filter, as Maya reads them

xform -rotateOrder <order> -preserve on a joint with a joint orient
    40 rotations (the first 4 picked by hand, 36 random in -500..500) with
    joint orient (20, -30, 45), then 45 edge rotations with a random joint
    orient each: zero; one axis at +-180, +-90 or 720 and the others at zero;
    one axis at +-90, +-90 +- 1e-7 or +-180 and the others at 25, -40, 65;
    every axis at 180, every axis at -180, (180, -180, 90), and two
    whole-turn spins, (720, 30, -45) and (-720, 720, 15). Every rotation
    goes through all 30 pairs of rotate orders, on a new joint each time.

    reorder_rotate             (N, 3)     rotate before, degrees, as set
    reorder_from, reorder_to   (N,)       rotate order before and after
    reorder_joint_orient       (N, 3)     joint orient before, as Maya reads it
    reorder_maya               (N, 3)     rotate after, as Maya reads it
    reorder_joint_orient_after (N, 3)     joint orient after
    reorder_world_before       (N, 4, 4)  worldMatrix before
    reorder_world_change       (N, 4, 4)  worldMatrix after minus before;
                                          before + change is the after matrix
                                          exactly (checked on writing)

filterCurve -filter euler at a half turn and at the gimbal
    Keyed in radians through MFnAnimCurve.addKeys, so a key is the double
    given, and read back in radians. Per rotate order: half, two keys with
    one axis an odd number of half turns from the key before (-3.5 to 2.5
    turns), exactly and one ulp either side; share, two keys with the middle
    axis at the same pole (90, -90, 270 or -270 degrees) and random outer
    axes; near, the key before within 2.5e-7, 9e-7, 1.1e-6 or 1e-5 radians
    of 90 and the key at 90 exactly; turned, the key before at the pole or
    5e-7 radians from it and the key 1, 5 or 20 degrees off it; hold and
    slide, 40 keys that come to the gimbal, stay at it 15 keys and leave it,
    their outer axes trading there without turning the rotation (hold) or
    moving freely (slide). Then, from a seed of their own: hair, 13 keys at
    90 or -90 degrees, the first at it or 1.3e-7 radians off it, the others
    1e-9 to 9e-7 off it, their outer axes jumping back and forth 10 to 40
    degrees against each other; beyond, the key before at 90 or -90 or 5e-7
    radians off it and the key 3e-6 to 1e-4 off it, its outer axes moved
    against each other so that filterCurve's share turns it by 2.7e-6
    radians or more (large) or by 3e-7 to 1e-6 (small). filterCurve turns
    no key by between 1.5e-6 and 2.5e-6 radians. Per rotate order 135
    curves: 63 half, 20 share, 8 near, 6 turned, hold, slide, 4 hair and 32
    beyond; 810 curves and 2340 keys in all.

    edge_name   (E,)    "<order>_<kind>"
    edge_order  (E,)    Maya's rotate order
    edge_start  (E+1,)  curve e's keys are edge_keys[start[e]:start[e+1]]
    edge_keys   (L, 3)  rx ry rz in radians, as keyed
    edge_maya   (L, 3)  the same keys after the filter, in radians

maya_version and maya_api_version say which Maya wrote it.

The keys and the edge rotations' joint orients are authored on a 1/256
degree grid, which compresses well; whatever Maya returns is stored as
returned.
"""
import math
import os
import random
import sys
import zipfile

import numpy as np

import maya.standalone

maya.standalone.initialize(name="python")

import maya.api.OpenMaya as om  # noqa: E402
import maya.api.OpenMayaAnim as oma  # noqa: E402
import maya.cmds as cmds  # noqa: E402

HERE   = os.path.dirname(os.path.abspath(__file__))
OUT    = os.path.join(HERE, "..", "_tests", "test_assets", "maya_euler.npz")

ORDERS = ["xyz", "yzx", "zxy", "xzy", "yxz", "zyx"]

# the axes a rotate order applies, first to last; the middle one is the
# axis the other solution reflects rather than turns
APPLIED = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0]])

GRID = 2.0**8

# a zip entry's date is the time of writing unless given
DATE = (1980, 1, 1, 0, 0, 0)


def on_grid(values):
    return np.round(np.asarray(values, dtype=float) * GRID) / GRID


def other_solution(euler, order):
    """The second euler triple of the same rotation: the first and last
    applied axes turned by 180, the middle one reflected."""
    out = np.array(euler, dtype=float)
    first, middle, last = APPLIED[order]
    out[..., first] += 180.0
    out[..., last]  += 180.0
    out[..., middle] = 180.0 - out[..., middle]
    return out


def smooth_rotations(rng, frames, step):
    """Quaternions (x, y, z, w) of a rotation turning ``step`` degrees a
    frame about a slowly drifting axis."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    out = []
    for _ in range(frames):
        axis += rng.normal(size=3) * 0.15
        axis /= np.linalg.norm(axis)
        h = math.radians(step) / 2.0
        x1, y1, z1, w1 = (*(axis * math.sin(h)), math.cos(h))
        x2, y2, z2, w2 = q
        q = np.array(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ]
        )
        out.append(q)
    return out


def maya_euler(q, order):
    """Maya's own decomposition of a quaternion, in degrees."""
    euler = om.MQuaternion(*q).asEulerRotation().reorder(order)
    return [math.degrees(a) for a in (euler.x, euler.y, euler.z)]


def filter_cost_disagrees(keys, order):
    """True when summing the axes and squaring them would pick a different
    solution for the second of two keys."""
    previous, current = np.asarray(keys, dtype=float)
    candidates = np.stack((current, other_solution(current, order)))
    candidates += 360.0 * np.round((previous - candidates) / 360.0)
    step = np.abs(candidates - previous)
    l1, l2 = candidates[step.sum(-1).argmin()], candidates[(step**2).sum(-1).argmin()]
    return np.abs(l1 - l2).max() > 1e-3


def filter_curves():
    """name -> (rotate order, keys)"""
    curves = {}

    def add(kind, order, keys):
        curves[f"{ORDERS[order]}_{kind}"] = (order, on_grid(keys))

    for order in range(6):
        rng = np.random.default_rng(100 * order)
        mid = APPLIED[order][1]
        for speed in (8, 25, 60, 110):
            rotations = smooth_rotations(rng, 48, speed)
            add(f"decomp{speed}", order, [maya_euler(q, order) for q in rotations])

        keys = np.cumsum(rng.normal(size=(48, 3)) * 12.0, axis=0)
        keys += 360.0 * rng.integers(-2, 3, size=(48, 3))
        flip       = rng.random(48) < 0.3
        keys[flip] = other_solution(keys[flip], order)
        add("wrapflip", order, keys)

        keys         = np.cumsum(rng.normal(size=(48, 3)) * 15.0, axis=0)
        keys[:, mid] = 90.0 + rng.normal(size=48) * 3.0
        flip         = rng.random(48) < 0.3
        keys[flip]   = other_solution(keys[flip], order)
        add("gimbal", order, keys)

        keys = np.cumsum(rng.normal(size=(24, 3)) * 10.0, axis=0)
        add("offset", order, keys + [400.0, -530.0, 725.0])

    rng = np.random.default_rng(7)
    for order in range(6):
        found = 0
        while found < 25:
            previous = rng.uniform(-180.0, 180.0, 3)
            keys     = on_grid([previous, previous + rng.uniform(-170.0, 170.0, 3)])
            if filter_cost_disagrees(keys, order):
                add(f"pair{found}", order, keys)
                found += 1

        # tie0: the key and its other solution exactly as far from the one
        # before, 270 degrees summed either way. each k after it turns the
        # first axis 10 more and the last 5 more, which leaves the other
        # solution 10 * k degrees shorter: only tie0 is a tie
        first, middle, last = APPLIED[order]
        for k in range(5):
            keys            = np.zeros((2, 3))
            keys[1, first]  = 90.0 + 10.0 * k
            keys[1, last]   = -90.0 + 5.0 * k
            keys[1, middle] = 90.0
            add(f"tie{k}", order, keys)
    return curves


def record_filter():
    names, orders, start, keys, maya = [], [], [0], [], []
    for name, (order, values) in filter_curves().items():
        node = cmds.createNode("transform", name=name)
        cmds.setAttr(node + ".rotateOrder", order)
        for frame, row in enumerate(values):
            for attr, value in zip(("rx", "ry", "rz"), row):
                cmds.setKeyframe(node, attribute=attr, time=frame + 1, value=float(value))

        curves = [
            cmds.listConnections(f"{node}.{a}", type="animCurve")[0] for a in ("rx", "ry", "rz")
        ]
        cmds.filterCurve(*curves, filter="euler")
        filtered = np.array([cmds.keyframe(c, query=True, valueChange=True) for c in curves]).T
        assert filtered.shape == values.shape, name
        cmds.delete(curves + [node])

        names.append(name)
        orders.append(order)
        start.append(start[-1] + len(values))
        keys.append(values)
        maya.append(filtered)

    return {
        "filter_name":  np.array(names),
        "filter_order": np.array(orders, dtype=np.int8),
        "filter_start": np.array(start, dtype=np.int32),
        "filter_keys":  np.concatenate(keys),
        "filter_maya":  np.concatenate(maya),
    }


def edge_curves():
    """name -> (rotate order, keys in radians)"""
    curves = {}
    turn   = 2.0 * math.pi

    def add(kind, order, keys):
        curves[f"{ORDERS[order]}_{kind}"] = (order, np.array(keys, dtype=float))

    rng = np.random.default_rng(17)
    for order in range(6):
        first, middle, last = APPLIED[order]

        # an axis whose distance from the key before, over a turn, is a half
        # exactly in doubles; the other axes at zero, so the key's own
        # representation wins and only the turn is chosen
        for half in (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5):
            while True:
                previous = rng.uniform(-0.35, 0.35)
                current  = previous - half * turn
                if (previous - current) / turn == half:
                    break
            for ulp, value in ((0, current), (1, np.nextafter(current, np.inf)), (-1, np.nextafter(current, -np.inf))):
                for axis in range(3):
                    keys          = np.zeros((2, 3))
                    keys[0, axis] = previous
                    keys[1, axis] = value
                    add(f"half{half:+}_{'xyz'[axis]}_ulp{ulp:+d}", order, keys)

        for pole in (90.0, -90.0, 270.0, -270.0):
            for k in range(5):
                keys            = np.zeros((2, 3))
                keys[:, first]  = rng.uniform(-math.pi, math.pi, 2)
                keys[:, last]   = rng.uniform(-math.pi, math.pi, 2)
                keys[:, middle] = math.radians(pole)
                add(f"share{pole:+.0f}_{k}", order, keys)

        for delta in (2.5e-7, -2.5e-7, 9e-7, -9e-7, 1.1e-6, -1.1e-6, 1e-5, -1e-5):
            keys            = np.zeros((2, 3))
            keys[:, first]  = rng.uniform(-math.pi, math.pi, 2)
            keys[:, last]   = rng.uniform(-math.pi, math.pi, 2)
            keys[0, middle] = 0.5 * math.pi + delta
            keys[1, middle] = 0.5 * math.pi
            add(f"near{delta:+.2g}", order, keys)

        for delta in (0.0, 5e-7):
            for off in (1.0, 5.0, 20.0):
                keys            = np.zeros((2, 3))
                keys[:, first]  = rng.uniform(-math.pi, math.pi, 2)
                keys[:, last]   = rng.uniform(-math.pi, math.pi, 2)
                keys[0, middle] = 0.5 * math.pi + delta
                keys[1, middle] = 0.5 * math.pi + math.radians(off)
                add(f"turned{delta:+.0e}_{off:.0f}", order, keys)

        # 40 keys that reach 90 at key 10, stay there to key 24 and leave.
        # at 90 the rotation holds only the first angle minus the last in
        # xyz, yzx and zxy, their sum in the others: hold trades the two
        # that way, keeping the rotation, and slide moves them freely
        same = 1.0 if order < 3 else -1.0
        for kind in ("hold", "slide"):
            keys                = np.zeros((40, 3))
            keys[:10, middle]   = math.radians(40.0) + np.arange(10) * math.radians(5.0)
            keys[10:25, middle] = 0.5 * math.pi
            keys[25:, middle]   = 0.5 * math.pi - np.arange(1, 16) * math.radians(4.0)
            keys[:, first]      = np.cumsum(rng.normal(size=40) * 0.12)
            keys[:, last]       = np.cumsum(rng.normal(size=40) * 0.12)
            if kind == "hold":
                trade              = np.cumsum(rng.normal(size=15) * 0.3)
                keys[10:25, first] = keys[10, first] + trade
                keys[10:25, last]  = keys[10, last] + same * trade
            add(kind, order, keys)

    # keys a hair off the pole and keys further off, drawn from a seed of
    # their own so that every curve above keeps its keys. at a pole the
    # outer axes hold first + lock * last between them: moving the first by
    # u and the last by -lock * u keeps the rotation of a key at the pole
    # and turns a key d radians off it by 4 asin(|sin(u / 2)| sin(d / 2)),
    # which is what filterCurve's share does to a key after one at the pole
    hairs = np.array([1e-9, 1e-8, 1.3e-7, 2.6e-7, 5e-7, 9e-7])
    rng   = np.random.default_rng(29)
    for order in range(6):
        first, middle, last = APPLIED[order]
        for pole in (90.0, -90.0):
            lock = (-1.0 if order < 3 else 1.0) * math.copysign(1.0, pole)

            # hair: 13 keys, the first at the pole or 1.3e-7 off it, the others
            # 1e-9 to 9e-7 off it on either side, each distance on both. the
            # outer axes drift with the rotation and jump back and forth 10 to
            # 40 degrees against each other, which the share takes back
            for start in (0.0, 1.3e-7):
                drift          = np.cumsum(rng.normal(size=12) * math.radians(3.0))
                jump           = np.radians(rng.uniform(10.0, 40.0, 12)) * (-1.0) ** np.arange(12)
                keys           = np.zeros((13, 3))
                keys[:, first] = rng.uniform(-math.pi, math.pi)
                keys[:, last]  = rng.uniform(-math.pi, math.pi)
                keys[1:, first] += drift + jump
                keys[1:, last]  += lock * (drift - jump)
                keys[0, middle]  = math.radians(pole) + start
                keys[1:, middle] = math.radians(pole) + rng.permutation(np.concatenate((hairs, -hairs)))
                add(f"hair{pole:+.0f}_{start:.2g}", order, keys)

            # beyond: the key before at the pole or 5e-7 off it, the key 3e-6
            # to 1e-4 off it, on either side, its outer axes moved by v - u
            # and lock * (v + u). the share turns it by 2.7e-6 radians or
            # more (large) or by 3e-7 to 1e-6 (small)
            for before in (0.0, 5e-7):
                for off in (3e-6, 1e-5, 3e-5, 1e-4):
                    for move in ("large", "small"):
                        if move == "large":
                            u = math.radians(rng.uniform(55.0, 75.0))
                        else:
                            u = 2.0 * math.asin(math.sin(rng.uniform(3e-7, 1e-6) / 4.0) / math.sin(off / 2.0))
                        u *= rng.choice((-1.0, 1.0))
                        v              = math.radians(rng.uniform(-10.0, 10.0))
                        keys           = np.zeros((2, 3))
                        keys[:, first] = rng.uniform(-math.pi, math.pi)
                        keys[:, last]  = rng.uniform(-math.pi, math.pi)
                        keys[1, first] += v - u
                        keys[1, last]  += lock * (v + u)
                        keys[0, middle] = math.radians(pole) + before * rng.choice((-1.0, 1.0))
                        keys[1, middle] = math.radians(pole) + off * rng.choice((-1.0, 1.0))
                        add(f"beyond{pole:+.0f}_{before:.0e}_{off:.0e}_{move}", order, keys)
    return curves


def key_radians(node, values):
    """rx, ry and rz curves of ``node`` keyed at frames 1, 2, ... to the
    rows of ``values``, in radians as given"""
    names = []
    times = om.MTimeArray([om.MTime(float(t + 1), om.MTime.uiUnit()) for t in range(len(values))])
    for axis, attr in enumerate(("rx", "ry", "rz")):
        plug  = om.MSelectionList().add(f"{node}.{attr}").getPlug(0)
        curve = oma.MFnAnimCurve()
        curve.create(plug, oma.MFnAnimCurve.kAnimCurveTA)
        curve.addKeys(times, om.MDoubleArray([float(v) for v in values[:, axis]]),
                      oma.MFnAnimCurve.kTangentLinear, oma.MFnAnimCurve.kTangentLinear)
        names.append(curve.name())
    return names


def read_radians(curves):
    rows = []
    for name in curves:
        curve = oma.MFnAnimCurve(om.MSelectionList().add(name).getDependNode(0))
        rows.append([curve.value(i) for i in range(curve.numKeys)])
    return np.array(rows).T


def record_edges():
    names, orders, start, keys, maya = [], [], [0], [], []
    for name, (order, values) in edge_curves().items():
        node = cmds.createNode("transform", name=name.replace("+", "p").replace("-", "m").replace(".", "_"))
        cmds.setAttr(node + ".rotateOrder", order)
        curves = key_radians(node, values)
        assert np.array_equal(read_radians(curves), values), name
        cmds.filterCurve(*curves, filter="euler")
        filtered = read_radians(curves)
        assert filtered.shape == values.shape, name
        cmds.delete(curves + [node])

        names.append(name)
        orders.append(order)
        start.append(start[-1] + len(values))
        keys.append(values)
        maya.append(filtered)

    return {
        "edge_name":  np.array(names),
        "edge_order": np.array(orders, dtype=np.int8),
        "edge_start": np.array(start, dtype=np.int32),
        "edge_keys":  np.concatenate(keys),
        "edge_maya":  np.concatenate(maya),
    }


def reorder_rotations():
    """(rotate, joint orient) pairs"""
    # 40 rotations, 4 picked and 36 random, each with one joint orient
    random.seed(3)
    picked = [[400, 30, -200], [10, 95, 20], [0, 179, 0], [170, -60, 250]]
    out    = []
    for k in range(40):
        rotate = picked[k] if k < 4 else [random.uniform(-500, 500) for _ in range(3)]
        out.append((rotate, [20.0, -30.0, 45.0]))

    edges = [[0.0, 0.0, 0.0]]
    for axis in range(3):
        for value in (180.0, -180.0, 90.0, -90.0, 720.0):
            rotate       = [0.0, 0.0, 0.0]
            rotate[axis] = value
            edges.append(rotate)
    for axis in range(3):
        for value in (90.0, -90.0, 90.0 + 1e-7, 90.0 - 1e-7, -90.0 + 1e-7, -90.0 - 1e-7,
                      180.0, -180.0):
            rotate       = [25.0, -40.0, 65.0]
            rotate[axis] = value
            edges.append(rotate)
    edges += [
        [180.0, 180.0, 180.0],
        [-180.0, -180.0, -180.0],
        [180.0, -180.0, 90.0],
        [720.0, 30.0, -45.0],
        [-720.0, 720.0, 15.0],
    ]
    rng = np.random.default_rng(11)
    for rotate in edges:
        out.append((rotate, on_grid(rng.uniform(-90.0, 90.0, 3)).tolist()))
    return out


def record_reorder():
    rows = {k: [] for k in ("rotate", "from", "to", "jo", "maya", "jo_after", "before", "after")}
    for rotate, orient in reorder_rotations():
        for a in range(6):
            for b in range(6):
                if a == b:
                    continue
                node = cmds.createNode("joint")
                cmds.setAttr(node + ".rotateOrder", a)
                cmds.setAttr(node + ".rotate",      *rotate)
                cmds.setAttr(node + ".jointOrient", *orient)
                rows["jo"].append(cmds.getAttr(node + ".jointOrient")[0])
                rows["before"].append(cmds.getAttr(node + ".worldMatrix"))

                cmds.xform(node, rotateOrder=ORDERS[b], preserve=True)
                assert cmds.getAttr(node + ".rotateOrder") == b
                rows["maya"].append(cmds.getAttr(node + ".rotate")[0])
                rows["jo_after"].append(cmds.getAttr(node + ".jointOrient")[0])
                rows["after"].append(cmds.getAttr(node + ".worldMatrix"))
                rows["rotate"].append(rotate)
                rows["from"].append(a)
                rows["to"].append(b)
                cmds.delete(node)

    before = np.array(rows["before"]).reshape(-1, 4, 4)
    after  = np.array(rows["after"]).reshape(-1, 4, 4)
    change = after - before
    assert np.array_equal(before + change, after), "after - before does not give after back"

    return {
        "reorder_rotate": np.array(rows["rotate"], dtype=float),
        "reorder_from": np.array(rows["from"], dtype=np.int8),
        "reorder_to": np.array(rows["to"], dtype=np.int8),
        "reorder_joint_orient": np.array(rows["jo"]),
        "reorder_maya": np.array(rows["maya"]),
        "reorder_joint_orient_after": np.array(rows["jo_after"]),
        "reorder_world_before": before,
        "reorder_world_change": change,
    }


def save(path, arrays):
    """np.savez_compressed with a fixed date on every entry."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key, value in arrays.items():
            info               = zipfile.ZipInfo(key + ".npy", date_time=DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(info, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(value), allow_pickle=False)


def main():
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else OUT)
    cmds.file(new=True, force=True)
    cmds.currentUnit(angle="degree", time="film")

    arrays = {
        "maya_version":     np.array(cmds.about(installedVersion=True)),
        "maya_api_version": np.array(cmds.about(apiVersion=True), dtype=np.int64),
    }
    arrays.update(record_filter())
    arrays.update(record_reorder())
    arrays.update(record_edges())
    save(out, arrays)
    print(f"{out}: {os.path.getsize(out)} bytes")
    for key, value in arrays.items():
        print(f"    {key:28} {str(value.dtype):8} {value.shape}")


if __name__ == "__main__":
    main()
    maya.standalone.uninitialize()
