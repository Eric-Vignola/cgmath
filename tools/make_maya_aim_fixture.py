"""Record what Maya does when it aims a node and orients joints, for
_tests/test_maya_aim.py.

usage (Windows, from the repository root):

    set MAYA_DISABLE_CER=1
    "C:/Program Files/Autodesk/Maya2025/bin/mayapy.exe" tools/make_maya_aim_fixture.py [out.npz]

The archive goes to _tests/test_assets/maya_aim.npz unless another path is
given. Every input comes from fixed seeds and the zip entries carry a fixed
date, so a second run with the same Maya writes the same bytes. Nothing here
imports cgmath: the nodes are built with Maya's own commands, so the code
under test has no hand in its own reference.

Every node is made with createNode and its channels set one by one; a joint
under a joint has its inverseScale wired from the parent's scale, as
cmds.joint wires it. Rotate axes stay at zero: Maya's aimConstraint does not
read them.

Two records:

aimConstraint, on a node under a parent
    168 cases. The parent is a transform or a joint, at a random translate,
    rotate, rotate order, uniform scale and (a joint) joint orient. The node
    under it is a transform or a joint with a random translate, rotate
    order, scale and (a joint) joint orient; a joint under a joint has its
    segment scale compensate on or off at random. The aim and up vectors
    are signed axes or random vectors at least 20 degrees apart; the world
    up is a vector or an up object's position. Cases 144..167 are the
    degenerate ones, a world up vector along the line to the target, which
    leaves Maya the shortest turn from the parent's axes; in 160..167 the
    target sits straight back down the aim vector as the parent's axes
    carry it, a half turn with no shortest way.

    aim_parent_joint      (N,)       1 for a joint parent, 0 for a transform
    aim_parent_translate  (N, 3)
    aim_parent_rotate     (N, 3)     degrees
    aim_parent_order      (N,)       rotate order, 0..5 = xyz yzx zxy xzy yxz zyx
    aim_parent_scale      (N, 3)
    aim_parent_orient     (N, 3)     joint orient, zero on a transform
    aim_node_joint        (N,)
    aim_node_translate    (N, 3)
    aim_node_order        (N,)
    aim_node_scale        (N, 3)
    aim_node_orient       (N, 3)
    aim_node_ssc          (N,)       segment scale compensate
    aim_target            (N, 3)     the target's world position
    aim_vector            (N, 3)     aimVector
    aim_up_vector         (N, 3)     upVector
    aim_up_object         (N,)       1 for worldUpType object, 0 for vector
    aim_world_up          (N, 3)     worldUpVector, or the up object's position
    aim_maya_rotate       (N, 3)     the node's rotate, as Maya reads it
    aim_maya_world        (N, 4, 4)  the node's worldMatrix

joint -edit -orientJoint <oj> -secondaryAxisOrient <sao> -zeroScaleOrient
    One case for each of the 6 orders times the 6 secondary orientations: a
    chain of four selected joints at random positions, the last one with an
    unselected child (a hand), and an unselected twist joint under the
    second; every joint starts with a random joint orient, rotate zero, a
    random uniform scale. Then the special cases: "childless", a chain of
    three whose last joint has no child; "parallel", a bone along the
    secondary world axis, up or down, on a root (one of them running back
    down the primary axis as well) or under a turned parent left alone;
    "behind", under a parent at right angles, a bone along the secondary
    world axis that runs straight back down the primary axis as the
    parent's axes carry it.

    orient_kind       (C,)       "matrix", "childless", "parallel" or "behind"
    orient_order      (C,)       the -orientJoint argument, eg "xyz"
    orient_secondary  (C,)       the -secondaryAxisOrient argument, eg "yup"
    orient_start      (C + 1,)   case c's joints are [start[c], start[c + 1])
    orient_parent     (J,)       the parent's place within the case, -1 a root
    orient_selected   (J,)       1 for a joint the command was given
    orient_translate  (J, 3)     translate before
    orient_orient     (J, 3)     joint orient before
    orient_scale      (J, 3)
    orient_ssc        (J,)
    orient_world_before    (J, 4, 4)
    orient_world_after     (J, 4, 4)
    orient_translate_after (J, 3)
    orient_orient_after    (J, 3)
    orient_rotate_after    (J, 3)

maya_version and maya_api_version say which Maya wrote it.
"""
import os
import sys
import zipfile

import numpy as np

import maya.standalone

maya.standalone.initialize(name="python")

import maya.cmds as cmds  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "..", "_tests", "test_assets", "maya_aim.npz")
DATE = (1980, 1, 1, 0, 0, 0)

AXES = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
UP   = {"xup": (1, 0, 0), "xdown": (-1, 0, 0), "yup": (0, 1, 0), "ydown": (0, -1, 0), "zup": (0, 0, 1), "zdown": (0, 0, -1)}

AIM_CASES      = 168
AIM_DEGENERATE = 24
AIM_BEHIND     = 8
ORIENT_ORDERS  = ["xyz", "yzx", "zxy", "zyx", "yxz", "xzy"]
ORIENT_UPS     = ["xup", "xdown", "yup", "ydown", "zup", "zdown"]


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def angle(a, b):
    return np.degrees(np.arccos(np.clip(abs(np.dot(unit(a), unit(b))), -1.0, 1.0)))


def world(node):
    return np.array(cmds.xform(node, query=True, worldSpace=True, matrix=True), dtype=float).reshape(4, 4)


def make(joint, parent, translate, rotate, order, scale, orient=(0, 0, 0), ssc=False):
    """a transform or a joint with these channels; a joint under a joint has
    its inverseScale wired from the parent's scale"""
    kind = "joint" if joint else "transform"
    node = cmds.createNode(kind, parent=parent) if parent else cmds.createNode(kind)
    cmds.setAttr(node + ".rotateOrder", int(order))
    cmds.setAttr(node + ".translate",   *map(float, translate))
    cmds.setAttr(node + ".rotate",      *map(float, rotate))
    cmds.setAttr(node + ".scale",       *map(float, scale))
    if joint:
        cmds.setAttr(node + ".jointOrient", *map(float, orient))
        cmds.setAttr(node + ".segmentScaleCompensate", bool(ssc))
        if parent and cmds.nodeType(parent) == "joint":
            cmds.connectAttr(parent + ".scale", node + ".inverseScale")
    return node


def locator(position):
    node = cmds.spaceLocator()[0]
    cmds.xform(node, worldSpace=True, translation=list(map(float, position)))
    return node


def axis_or_vector(rng):
    """a signed axis half the time, a random unit vector otherwise"""
    if rng.random() < 0.5:
        return AXES[rng.integers(6)].copy()
    return unit(rng.normal(size=3))


def record_aim():
    rng = np.random.default_rng(20261208)
    rows = {key: [] for key in (
        "parent_joint", "parent_translate", "parent_rotate", "parent_order", "parent_scale", "parent_orient",
        "node_joint", "node_translate", "node_order", "node_scale", "node_orient", "node_ssc",
        "target", "vector", "up_vector", "up_object", "world_up", "maya_rotate", "maya_world",
    )}

    for case in range(AIM_CASES):
        cmds.file(new=True, force=True)
        degenerate   = case >= AIM_CASES - AIM_DEGENERATE

        parent_joint = int(rng.random() < 0.5)
        node_joint   = int(rng.random() < 0.5)
        p_translate  = rng.uniform(-10, 10, 3)
        p_rotate     = rng.uniform(-180, 180, 3)
        p_order      = int(rng.integers(6))
        p_scale      = np.full(3, rng.uniform(0.5, 2.0))
        p_orient     = rng.uniform(-90, 90, 3) if parent_joint else np.zeros(3)
        n_translate  = rng.uniform(-5, 5, 3)
        n_order      = int(rng.integers(6))
        n_scale      = rng.uniform(0.5, 2.0, 3)
        n_orient     = rng.uniform(-90, 90, 3) if node_joint else np.zeros(3)
        n_ssc        = int(node_joint and parent_joint and rng.random() < 0.5)

        parent = make(parent_joint, None, p_translate, p_rotate, p_order, p_scale, p_orient)
        node   = make(node_joint, parent, n_translate, (0, 0, 0), n_order, n_scale, n_orient, n_ssc)
        here   = world(node)[3, :3]

        while True:
            aim_vector = axis_or_vector(rng)
            up_vector  = axis_or_vector(rng)
            if angle(aim_vector, up_vector) > 20.0:
                break

        if degenerate:
            # a world up along the line to the target: Maya falls back to
            # the shortest turn from the parent's axes. The last ones aim
            # straight back down the aim vector as the parent's axes carry
            # it, a half turn with no shortest way
            direction = unit(rng.normal(size=3))
            if case >= AIM_CASES - AIM_BEHIND:
                block     = world(parent)[:3, :3]
                axes      = block / np.linalg.norm(block, axis=1)[:, None]
                direction = -unit(unit(aim_vector) @ axes)
            elif case % 2:
                direction = -unit(aim_vector)
            target    = here + direction * rng.uniform(2, 8)
            world_up  = direction * (1.0 if rng.random() < 0.5 else -1.0)
            up_object = 0
        else:
            while True:
                target = rng.uniform(-15, 15, 3)
                if np.linalg.norm(target - here) > 1.0:
                    break
            up_object = int(rng.random() < 0.4)
            while True:
                world_up = rng.uniform(-15, 15, 3) if up_object else unit(rng.normal(size=3))
                towards  = world_up - here if up_object else world_up
                if np.linalg.norm(towards) > 1.0 - 1e-9 and angle(towards, target - here) > 10.0:
                    break

        aimed = locator(target)
        flags = dict(aimVector=list(map(float, aim_vector)), upVector=list(map(float, up_vector)))
        if up_object:
            flags.update(worldUpType="object", worldUpObject=locator(world_up))
        else:
            flags.update(worldUpType="vector", worldUpVector=list(map(float, world_up)))
        cmds.aimConstraint(aimed, node, **flags)

        for key, value in (
            ("parent_joint", parent_joint), ("parent_translate", p_translate), ("parent_rotate", p_rotate),
            ("parent_order", p_order), ("parent_scale", p_scale), ("parent_orient", p_orient),
            ("node_joint", node_joint), ("node_translate", n_translate), ("node_order", n_order),
            ("node_scale", n_scale), ("node_orient", n_orient), ("node_ssc", n_ssc),
            ("target", target), ("vector", aim_vector), ("up_vector", up_vector),
            ("up_object", up_object), ("world_up", world_up),
            ("maya_rotate", cmds.getAttr(node + ".rotate")[0]), ("maya_world", world(node)),
        ):
            rows[key].append(value)

    out = {}
    for key, values in rows.items():
        dtype             = np.int64 if key in ("parent_joint", "parent_order", "node_joint", "node_order", "node_ssc", "up_object") else float
        out["aim_" + key] = np.array(values, dtype=dtype)
    return out


def random_chain(rng, count, length=(2.0, 6.0), avoid=None):
    """``count`` positions, each bone 20 degrees or more off ``avoid``"""
    points = [rng.uniform(-5, 5, 3)]
    while len(points) < count:
        step = unit(rng.normal(size=3))
        if avoid is not None and angle(step, avoid) < 20.0:
            continue
        points.append(points[-1] + step * rng.uniform(*length))
    return points


def build_case(rng, positions, parents, selected, order, secondary, kind, rows, orients=None):
    """joints at world ``positions`` under ``parents`` (-1 a root), random
    joint orients (or ``orients``, where one is given) and uniform scales,
    rotate zero; orients the selected ones and records the case"""
    cmds.file(new=True, force=True)
    nodes, translate, orient, scale, ssc = [], [], [], [], []
    for i, (position, parent) in enumerate(zip(positions, parents)):
        o    = rng.uniform(-60, 60, 3) if orients is None or orients[i] is None else np.asarray(orients[i], dtype=float)
        s    = np.full(3, rng.uniform(0.6, 1.6))
        c    = int(parent >= 0 and rng.random() < 0.7)
        node = make(1, nodes[parent] if parent >= 0 else None, (0, 0, 0), (0, 0, 0), 0, s, o, c)
        # placed by its world position: the parent's scale and the inverse
        # scale sit between a translate and the world
        cmds.xform(node, worldSpace=True, translation=list(map(float, position)))
        nodes.append(node)
        translate.append(cmds.getAttr(node + ".translate")[0])
        orient.append(cmds.getAttr(node + ".jointOrient")[0])
        scale.append(s)
        ssc.append(c)

    before = [world(n) for n in nodes]
    picked = [nodes[i] for i in range(len(nodes)) if selected[i]]
    cmds.joint(*picked, edit=True, orientJoint=order, secondaryAxisOrient=secondary, zeroScaleOrient=True)

    rows["kind"].append(kind)
    rows["order"].append(order)
    rows["secondary"].append(secondary)
    rows["count"].append(len(nodes))
    rows["parent"].extend(parents)
    rows["selected"].extend(int(s) for s in selected)
    rows["translate"].extend(translate)
    rows["orient"].extend(orient)
    rows["scale"].extend(scale)
    rows["ssc"].extend(ssc)
    rows["world_before"].extend(before)
    rows["world_after"].extend(world(n) for n in nodes)
    rows["translate_after"].extend(cmds.getAttr(n + ".translate")[0] for n in nodes)
    rows["orient_after"].extend(cmds.getAttr(n + ".jointOrient")[0] for n in nodes)
    rows["rotate_after"].extend(cmds.getAttr(n + ".rotate")[0] for n in nodes)


def record_orient():
    rng = np.random.default_rng(81202026)
    rows = {key: [] for key in (
        "kind", "order", "secondary", "count", "parent", "selected", "translate", "orient", "scale", "ssc",
        "world_before", "world_after", "translate_after", "orient_after", "rotate_after",
    )}

    # each order and secondary orientation: four selected joints, a hand
    # under the last and a twist under the second, neither selected
    for order in ORIENT_ORDERS:
        for secondary in ORIENT_UPS:
            chain = random_chain(rng, 5, avoid=UP[secondary])
            twist = (chain[1] + chain[2]) * 0.5 + rng.normal(scale=0.2, size=3)
            build_case(
                rng,
                positions = chain + [twist],
                parents   = [-1, 0, 1, 2, 3, 1],
                selected  = [1, 1, 1, 1, 0, 0],
                order     = order,
                secondary = secondary,
                kind      = "matrix",
                rows      = rows,
            )

    # a last joint with no child keeps its world
    for order, secondary in (("xyz", "yup"), ("yzx", "zdown"), ("zxy", "xup")):
        build_case(rng, random_chain(rng, 3, avoid=UP[secondary]), [-1, 0, 1], [1, 1, 1],
                   order, secondary, "childless", rows)

    # a bone along the secondary world axis, up or down, and one straight
    # back down the primary axis as well
    for order, secondary, direction in (
        ("xyz", "yup", (0, 1, 0)),
        ("xyz", "yup", (0, -1, 0)),
        ("yzx", "zup", (0, 0, 1)),
        ("zxy", "xdown", (1, 0, 0)),
        ("xzy", "zdown", (0, 0, 1)),
        ("xyz", "xup", (-1, 0, 0)),
        ("yxz", "ydown", (0, -1, 0)),
    ):
        root = rng.uniform(-5, 5, 3)
        tip  = root + np.asarray(direction, dtype=float) * rng.uniform(2, 6)
        build_case(rng, [root, tip], [-1, 0], [1, 0], order, secondary, "parallel", rows)

    # the same under a turned parent that is not oriented: the bone along
    # the secondary world axis, and then straight back down the primary
    # axis as the parent's axes carry it, the parent at right angles
    for order, secondary, direction in (
        ("xyz", "yup", (0, 1, 0)),
        ("yzx", "zdown", (0, 0, -1)),
        ("zyx", "xup", (1, 0, 0)),
    ):
        root = rng.uniform(-5, 5, 3)
        mid  = root + unit(rng.normal(size=3)) * rng.uniform(2, 5)
        tip  = mid + np.asarray(direction, dtype=float) * rng.uniform(2, 6)
        build_case(rng, [root, mid, tip], [-1, 0, 1], [0, 1, 0], order, secondary, "parallel", rows)

    for order, turn in (("xyz", (90, 0, 180)), ("yzx", (0, 90, 90)), ("zxy", (180, 90, 0)), ("xzy", (0, 0, 0)), ("yxz", (270, 180, 90))):
        cmds.file(new=True, force=True)
        probe = make(1, None, (0, 0, 0), (0, 0, 0), 0, (1, 1, 1), turn)
        block = world(probe)[:3, :3]
        aimed = np.round(np.eye(3)["xyz".index(order[0])] @ (block / np.linalg.norm(block, axis=1)[:, None]))
        side  = int(np.argmax(np.abs(aimed)))
        up    = "xyz"[side] + ("up" if rng.random() < 0.5 else "down")
        root  = rng.uniform(-5, 5, 3)
        mid   = root + unit(rng.normal(size=3)) * rng.uniform(2, 5)
        tip   = mid - aimed * rng.uniform(2, 6)
        build_case(rng, [root, mid, tip], [-1, 0, 1], [0, 1, 0], order, up, "behind", rows,
                   orients=[turn, (0, 0, 0), None])

    counts = rows.pop("count")
    out = {
        "orient_kind":      np.array(rows.pop("kind")),
        "orient_order":     np.array(rows.pop("order")),
        "orient_secondary": np.array(rows.pop("secondary")),
        "orient_start":     np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
    }
    for key, values in rows.items():
        dtype                = np.int64 if key in ("parent", "selected", "ssc") else float
        out["orient_" + key] = np.array(values, dtype=dtype)
    return out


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
    cmds.currentUnit(angle="degree", linear="centimeter")

    arrays = {
        "maya_version":     np.array(cmds.about(installedVersion=True)),
        "maya_api_version": np.array(cmds.about(apiVersion=True), dtype=np.int64),
    }
    arrays.update(record_aim())
    arrays.update(record_orient())
    save(out, arrays)
    print(f"{out}: {os.path.getsize(out)} bytes")
    for key, value in arrays.items():
        print(f"    {key:24} {str(value.dtype):8} {value.shape}")


if __name__ == "__main__":
    main()
    maya.standalone.uninitialize()
