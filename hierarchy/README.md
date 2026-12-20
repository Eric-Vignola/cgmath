# `cgmath.hierarchy` — the scene graph

Transform nodes that follow Maya's SRT conventions, the containers that
hold them, and the animation clip that holds them on every frame. Four
public types, no DCC, numpy all the way down.

```python
from cgmath.hierarchy import (
    ClipData,
    HierarchyData,
    TransformData,
    TransformList,
)
```

| Type | Role |
|---|---|
| `TransformData` | one node: name, uuid, parent, SRT, shear, joint channels, matrices |
| `TransformList` | a plain, **non-owning** list of any nodes, built by hand — vectorized reads and writes |
| `HierarchyData` | the **owning** container — a rig; a selection of one is a `HierarchyData` that is a view (`is_view`, `owner`) |
| `ClipData` | a rig over `F` frames: one table of values, nodes by frames, with no current frame; a selection of its nodes or a slice of its frames is a `ClipData` that is a view (`is_view`, `owner`) |
| `ClipList` | a file's takes, one `ClipData` each, read and written per take |

A `HierarchyData` is a `TransformList`, so a rig answers every selection
question. A `ClipData` is not a `HierarchyData`: a clip is not a pose. A
member read on it answers for every frame, and `clip.frames[i]` is the
pose of frame `i`, a `HierarchyData` that is a live view of the clip.

---

## Concepts you need before using it

**Identity is the uuid, not the name.** `parent_uuid` holds the
**parent's uuid**, or `None` for a root, and nothing else: parent by name
with `set_parent("hip")`, which keeps the uuid, and read the name back as
`parent_name`. `HierarchyData.append` mints a uuid for any node that
arrives without one. Names are for humans, `match()` and lookup — they
may repeat, and `unique_name` tells you when they do. A node joining a
hierarchy without its parent becomes a root there. `parent_node`, the
name before 2.0.0, went in 3.0.0; a file that names it still loads.

**Ownership is exclusive.** A node's `_hierarchy` back-pointer names the
one `HierarchyData` that holds it. `append` / `insert` claim it (pulling
it out of any previous owner), `pop` releases it. A selection —
a slice, a mask, a `match()` — is a view of the class it is taken from
and claims nothing, which is exactly why a node reached through a
selection still answers `get_parent()`, `world_matrix` and `index`
about the whole rig. A pick of a clip is a view the same way: a selection
of its nodes or a slice of its frames is a `ClipData`, and a write through
it lands in the clip.

**Row vectors, Maya composition.** Translation lives at `M[3, :3]`, and

```
matrix = S · Sh · RO · R · JO · IS · T     # local
world  = matrix · parent_world             # accumulated down the chain
```

`Sh` is Maya's shear, `RO` is `rotate_axis`, `JO` is `joint_orient`, `IS`
is the parent's inverse scale (identity unless
`segment_scale_compensate` is on).
`rotate_order` picks which of the six euler orders builds `R`.

**`world_matrix` is a property on every type** — `node.world_matrix`,
`rig.world_matrix`. It is cached per node, and any channel write clears
the cache of that node and its whole branch. Maya's parent and inverse
matrices are properties too, read only and worked out at each read:
`parent_matrix`, `inverse_matrix`, `world_inverse_matrix` and
`parent_inverse_matrix`.

**Maya's short names work too.** `node.tx` is `node.translate_x`,
`rig.wm` is `rig.world_matrix`, `clip.frames.r` is `clip.frames.rotate`:
each short name reads and writes its long name itself, its conversions,
errors and clip frames included, and a file keeps the long names. They
are the names Maya 2025 gives a joint's attributes:

| Short | Long |
|---|---|
| `t` `tx` `ty` `tz` | `translate` `translate_x` `translate_y` `translate_z` |
| `r` `rx` `ry` `rz` | `rotate` `rotate_x` `rotate_y` `rotate_z` |
| `s` `sx` `sy` `sz` | `scale` `scale_x` `scale_y` `scale_z` |
| `sh` `shxy` `shxz` `shyz` | `shear` `shear_xy` `shear_xz` `shear_yz` |
| `jo` `jox` `joy` `joz` | `joint_orient` `joint_orient_x` `joint_orient_y` `joint_orient_z` |
| `ra` `rax` `ray` `raz` | `rotate_axis` `rotate_axis_x` `rotate_axis_y` `rotate_axis_z` |
| `ro` `ssc` `v` `radi` `ds` | `rotate_order` `segment_scale_compensate` `visibility` `radius` `draw_style` |
| `m` `wm` | `matrix` `world_matrix` |
| `pm` `im` `wim` `pim` | `parent_matrix` `inverse_matrix` `world_inverse_matrix` `parent_inverse_matrix`, read only |

Maya's `is`, `inverseScale`, is a Python keyword and has none.
`parent_scale_inverse` is the parent's scale, whatever the parent: what
Maya's `inverseScale` holds where Maya wires it from the parent joint.
`cmds.joint` wires it under a joint, and so does an absolute
`cmds.parent` that leaves the joint right under one; under a joint, one
that does not puts a transform between them, unwired. Under a joint, a
joint made with `cmds.createNode` and `parent=` is unwired, holding
(1, 1, 1), and one moved there with `cmds.parent` and `relative=True`
holds what it held, unwired or still wired from the joint it left. Under
a transform Maya never wires it from that transform: a joint drawn there
holds (1, 1, 1), and one moved there with `cmds.parent` holds the scale
of the parent joint it left, unwired, under that transform or under one
Maya inserts below it, or with `relative=True` still wired from that
joint. So a joint with `segment_scale_compensate` on that Maya did not
wire from its parent joint can divide by a scale Maya's does not.
`add_user_attribute` refuses a short name; a file's user attribute that
carries one loads, hidden, with one warning a name.

**A clip is nodes by frames, with no current frame.** Each framed
channel is one dense `(F, N, 3)` block. `clip[...]` picks nodes and
`clip.frames[...]` picks frames, an index or a slice, and the two combine
in either order. Picking several keeps the class; picking one drops that
axis:

| You hold | It is | `translate` reads |
|---|---|---|
| `clip` | `ClipData` | `(F, N, 3)` |
| `clip[1:3]`, `clip[["hip", "knee"]]`, `clip.match("L_*")` | `ClipData`, a view: those nodes, every frame | `(F, n, 3)` |
| `clip["hip"]`, `clip[0]` | one node on every frame, not a `TransformData` | `(F, 3)` |
| `clip.frames[2:5]` | `ClipData`, a view: every node, those frames | `(f, N, 3)` |
| `clip.frames[2]` | `HierarchyData`, a view: the pose of frame 2, live | `(N, 3)` |
| `clip.at(1003)` | the same, by frame number; between two rows, `clip.at(1003.5)`, a `HierarchyData` of its own | `(N, 3)` |
| `clip.frames[2]["hip"]`, `clip["hip"].frames[2]` | `TransformData`: one node on one frame, live | `(3,)` |

Every pick is a view: it holds no value of its own, and a write through
it lands in the clip. A write on the clip, on a pick of its nodes or on
one node covers every frame it holds. A write through the pose of a frame
lands on that frame alone, and two frames can be held at once. `copy()`
gives a `ClipData`, or a `HierarchyData` for the pose of a frame, that
owns what it holds. `scale`, `rotate`, `translate`, `rotate_axis`,
`joint_orient` and `shear` are held frame by frame, with `visibility` and
a numeric user attribute, keyable or not (`clip.user_channels` lists the
ones the clip animates) — names, parenting, `rotate_order`, `node_type`
and the display flags are structural and shared by every frame: they are
set on the clip, a pick of its nodes or one node, and refused through the
pose of one frame.

**A row sits on a frame number.** A clip built from a count holds a row
on every whole frame; `ClipData(rig, frames=[0, 8, 24])` holds one on
each frame given (`clip.frame_numbers`). Between its rows a clip is
read, never stored: `clip.sample()` gives a clip with a row on every
whole frame, `clip.at(12.4)` the pose at a frame, `clip.resample(30)`
the clip at another rate, along straight lines unless
`clip.interpolation` is `"step"`. `clip.pre_infinity` and
`clip.post_infinity` say what lies past the ends, as Maya names a
curve's infinity, a cycle among them.

**A channel may keep the keys behind its rows.** Beside the rows of a
channel a clip can hold the curve they are baked from, an
`AnimCurveData`: keys, a tangent on each side by Maya's name, weighted
handles, infinities, as Maya's animation curve and an fbx file's hold
them (`clip["hip"].curves["rotate_z"]`). The table stays dense,
`clip.rotate` is still `(F, N, 3)`; the curve is what a read between
two rows follows, and what the bridges write back as keys. Edit the
curve and the rows follow; write rows on its keys and the keys follow;
write a row between two keys and the rows stand, the curve stepping
back (`curve.valid`) until `clip.rebake()`. A clip that holds none
loads, saves and plays as it always did.

**Rig edits cover every frame.** `swapaxes`, the orient helpers,
`set_parent` in world space, a joint becoming another type and
`set_rotate_order` rebuild channels out of matrices. On a clip they solve
every frame at once, and every euler curve they rebuild goes through
`euler_filter`, frame 0 kept, so the curves come out smooth rather than
stepping by 180 and 360 degrees.

**Aiming turns a node; orienting turns its axes.** `node.aim_at(target)`
turns a node so one of its axes points at a point or a node and another
leans toward an up, as Maya's aimConstraint turns it: it writes `rotate`,
and the children turn with it. A list aims every node, each one after the
nodes whose turn moves it or its target, and a clip aims every frame.
`nodes.orient_chain()` is Maya's Orient Joint for a list of joints or
transforms: each one's axes turn to point at the next node of the list
below it, the up axis on a bend plane, a best-fit plane, a pole's plane or
a world vector; positions and children stay, and the orientation lands in
a joint's `joint_orient`, a transform's `rotate`.
Both are held to what Maya 2025 does, recorded once.

```python
arm = HierarchyData([TransformData(n, node_type="joint") for n in ("shoulder", "elbow", "wrist")])
arm["elbow"].set_parent("shoulder", world_space=False)
arm["wrist"].set_parent("elbow", world_space=False)
arm["elbow"].translate = (5.0, 0.0, -1.0)
arm["wrist"].translate = (5.0, 0.5, 1.0)

arm.orient_chain(aim_axis="x", up_axis="z", up_method="plane")  # +X down each bone
arm["wrist"].aim_at((20.0, 10.0, 0.0))                          # turn one joint at a point
```

**`a - b` is a retargeting operator.** The delta holds a per-joint frame
offset fixed to the bone, not a local rotation difference, so it re-poses
`b` at *any* pose — that is what lets a delta carry animation between
rigs whose joint axes or proportions differ. `(a - b) + b == a`.

**A shape sits under a transform.** `ShapeData` is the base of what a
transform carries: a `MeshData`, a `NurbsCurveData`, a `NurbsSurfaceData`.
A shape holds a `uuid` of its own and the `parent_uuid` of the
`TransformData` it sits under — nothing of the transform itself — and
`shape.world_matrix(hierarchy)` is that transform's world matrix: `(4, 4)`
in a rig or in the pose of one frame, `clip.frames[i]`, and one a frame,
`(F, 4, 4)`, in a clip; a shape naming no transform, or one the hierarchy
does not hold, sits at identity. A hierarchy holds transforms only.

---

## When to reach for it

- You have joints, parents and world matrices, and you do not want a DCC
  running to evaluate them.
- You need to read a rig out of an fbx or glb, retime or retarget it,
  and write it back.
- You need a whole animation as one `(F, N, 3)` array to feed numpy,
  a solver, or a training set — without giving up node semantics.
- You need to hand a DCC a dict of Maya-named attributes
  (`to_attributes()`).

Reach elsewhere when: you want the free functions on raw arrays rather
than nodes (`transforms` — `euler_to_matrix`,
`quaternion_slerp`, `matrix_local`, …), or you want geometry rather than
a skeleton (`cgmath.geometry`).

---

## Files

```
hierarchy/
├── __init__.py     re-exports the public surface
├── hierarchy.py    the nodes, hierarchies and clips, plus the fbx / glb
│                   readers and the batched clip evaluator
└── shape.py        ShapeData, the base of what sits under a transform
```

`hierarchy.py` also exposes `generate_uuid()` / `validate_uuid()` and the
`MAYA_ATTRIBUTE_MAP` used by `to_attributes()`. The matrix and quaternion
math it is built on comes from `transforms` and is not re-exported: import
`euler_to_matrix`, `quaternion_slerp` and friends from there.

Optional dependencies are lazy: `pygltflib` for glb, the Autodesk `fbx`
sdk for fbx. Without them only those loaders raise `ImportError`; the
rest of the module works.

---

## Quick taste

### Build a rig and read world space

```python
import numpy as np
from cgmath.hierarchy import HierarchyData, TransformData

rig = HierarchyData()
for name in ("root", "hip", "knee"):
    rig.append(TransformData(name, node_type="joint"))
rig["hip"].set_parent("root", world_space=False)
rig["knee"].set_parent("hip", world_space=False)
rig["hip"].translate  = (0.0, 10.0, 0.0)
rig["knee"].translate = (0.0, 10.0, 0.0)

rig.world_matrix[:, 3, :3]        # (3, 3) positions
# [[0, 0, 0], [0, 10, 0], [0, 20, 0]]

rig["hip"].rotate_z = 90.0        # the branch follows
np.round(rig["knee"].world_matrix[3, :3], 6)
# [-10., 10., 0.]
```

### Animate it, then read every frame at once

```python
from cgmath.hierarchy import ClipData

clip                  = ClipData(rig, frames=24, start_frame=1001, fps=24.0)
clip["knee"].rotate_z = np.linspace(0.0, 90.0, 24)

clip.world_matrix.shape           # (24, 3, 4, 4) -- batched, all frames
clip["knee"].rotate_z.shape       # (24,) -- one node, every frame
pose = clip.frames[12]            # the pose of frame 12, a live HierarchyData
pose["knee"].rotate_z             # 46.9565...
```

### Retarget a pose onto a different skeleton

```python
tall           = HierarchyData([node.copy() for node in rig])
tall.translate = tall.translate * 1.3       # longer bones, same topology

posed                 = HierarchyData([node.copy() for node in rig])
posed["hip"].rotate_x = 25.0

result = posed.add_delta(tall.get_delta(rig, translate=False), translate=False)
result.name                                 # ['root', 'hip', 'knee']
```

### Changing rotate order

Assigning `rotate_order` changes the order alone, as Maya's `setAttr`
does, so the joint turns. `set_rotate_order` keeps the pose, as Maya's
`xform -rotateOrder <order> -preserve` does, and picks the euler solution
Maya picks; on a clip every frame, the curves filtered.

```python
before = rig.world_matrix
rig.set_rotate_order("zyx")            # or one order per node
np.allclose(rig.world_matrix, before)  # True

clip.set_rotate_order([0, 1, 2])       # every frame of the clip
```

---

## Where to go next

| You want to... | Read |
|---|---|
| Every class, property and method, with runnable examples | [`CHEATSHEET.md`](CHEATSHEET.md) |
| The rest of the library | [`../README.md`](../README.md) |
| The free transform functions these types are built on | [`cgmath.transforms`](../transforms/CHEATSHEET.md) |
