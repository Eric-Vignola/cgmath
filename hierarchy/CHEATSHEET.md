# `cgmath.hierarchy` Cheatsheet

Copy-paste recipes for the scene-graph types: `TransformData`,
`TransformList`, `HierarchyData`, `ClipData`.

Every `python` block below runs in order, sharing one namespace. For the
overview see [`README.md`](README.md); for the rest of the library see
[`../../CHEATSHEET.md`](../CHEATSHEET.md).

---

## Contents

| Topic | |
|---|---|
| [Setup](#setup) | imports, the fixtures every block reuses |
| [`TransformData` — construction](#transformdata--construction) | the constructor arguments |
| [SRT channels](#srt-channels) | `scale` / `rotate` / `translate` and per-axis accessors |
| [Joint channels](#joint-channels) | `rotate_order`, `rotate_axis`, `joint_orient`, `segment_scale_compensate` |
| [Changing rotate order](#changing-rotate-order) | `set_rotate_order` keeps the pose; the raw `rotate_order` setter does not |
| [Display + user channels](#display--user-channels) | `visibility`, `radius`, `draw_style`, `user_defined_attributes` |
| [Matrices](#matrices) | `matrix`, `world_matrix`, the seven factor matrices, `quaternion`, the parent and inverse matrices |
| [Maya's short names](#mayas-short-names) | `t` `tx` … `wm` `pm` `im` `wim` `pim`, read and written as their long names |
| [Cache invalidation](#cache-invalidation) | when `world_matrix` is recomputed |
| [Parenting: `parent_uuid`](#parenting-parent_uuid) | the parent's uuid, `parent_name`, `set_parent` by name, joining a rig, older files |
| [Node queries](#node-queries) | parent / children / branch / root / index |
| [Node edits](#node-edits) | `set_parent`, `match_*`, `aim_at`, `orient_chain`, `swapaxes`, orient helpers, node type, prefix / suffix, namespaces, user attributes |
| [Views and `TransformList`](#views-and-transformlist) | slicing, fancy indexing, `match`: a pick is a view, of a hierarchy, of a clip's nodes or frames, of one frame's pose |
| [Vectorized channels](#vectorized-channels) | read / write a whole selection |
| [Vectorized queries and edits](#vectorized-queries-and-edits) | the list forms of every node method |
| [`HierarchyData` — ownership](#hierarchydata--ownership) | `append` / `insert` / `pop` / `extend` |
| [Pose algebra](#pose-algebra) | `get_delta` / `add_delta`, `-` / `+` |
| [`ClipData` — construction](#clipdata--construction) | frames, timebase |
| [Frames as poses](#frames-as-poses) | `clip.frames[i]`, the live pose of one frame; two frames held at once |
| [The frame axis](#the-frame-axis) | nodes by frames: blocks, components, scoping, cuts, pastes |
| [Frame numbers and the time between](#frame-numbers-and-the-time-between) | `frames=[0, 8, 24]`, `frame_numbers`, `sample()`, `at()`, `resample()`, `interpolation`, the infinities |
| [Curves: the keys behind the rows](#curves-the-keys-behind-the-rows) | `AnimCurveData`, `clip[node].curves`, `clip.curves`, `rebake()`, `clear_curves()`: Maya's and an fbx file's keys beside the rows |
| [Batched evaluation](#batched-evaluation) | `clip.matrix`, `clip.world_matrix`, the factor matrices, `parent_matrix`, `to_attributes()` |
| [Solving every frame](#solving-every-frame) | `clip.world_matrix =`, `clip.matrix =`, `clip.quaternion`, `clip.match_*`, `clip.aim_at` |
| [Clip deltas](#clip-deltas) | retargeting a whole clip |
| [`ClipList` — takes](#cliplist--takes) | a file's takes, one clip each, over one skeleton, one of them active |
| [Rig edits on a clip](#rig-edits-on-a-clip) | every frame at once, the curves filtered |
| [Importers and exporters](#importers-and-exporters) | fbx, glb, auto-detect |
| [Serialization](#serialization) | json / npz / pkl, dict, bytes |
| [Gotchas](#gotchas) | the traps, in one table |

---

## Setup

No rig assets ship with this package, so build one inline. `set_parent`
takes the parent by name and stores its **uuid** in `parent_uuid`, the one
link a node keeps, which no rename moves (see
[Parenting](#parenting-parent_uuid)).

```python
import os
import tempfile

import numpy as np
from cgmath.hierarchy import (
    ClipData,
    HierarchyData,
    TransformData,
    TransformList,
)

WORKDIR = tempfile.mkdtemp(prefix="hierarchy_cheatsheet_")


def make_chain(names=("root", "hip", "knee"), step=(0.0, 10.0, 0.0)):
    """a parent -> child joint chain, each joint `step` from its parent"""
    rig = HierarchyData()
    for i, name in enumerate(names):
        rig.append(TransformData(name, node_type="joint"))
        if i:
            rig[name].set_parent(names[i - 1], world_space=False)
            rig[name].translate = step
    return rig


rig = make_chain()
assert rig.name == ["root", "hip", "knee"]
assert np.allclose(rig.world_matrix[:, 3, :3], [[0, 0, 0], [0, 10, 0], [0, 20, 0]])
```

---

## `TransformData` — construction

One Maya-style transform node. `name` is the only required argument.

```python
node = TransformData(
    "hero",
    node_type    = "joint",
    translate    = (0.0, 1.0, 0.0),
    rotate       = (0.0, 45.0, 0.0),
    scale        = (1.0, 1.0, 1.0),
    rotate_order = 0,
)
node.name           # 'hero'
node.node_type      # 'joint'
node.uuid           # None until a HierarchyData claims it
str(node)           # 'hero'
```

| Argument | Default | Meaning |
|---|---|---|
| `name` | *required* | node name; drives `match()` and name lookup |
| `node_type` | `"transform"` | `"transform"`, `"joint"`, `"locator"`; the orient helpers only act on `"joint"` |
| `uuid` | `None` | identity; `HierarchyData.append` assigns one when missing |
| `parent_uuid` | `None` | the **parent's uuid**, `None` for a root; a name raises `ValueError` (see [Parenting](#parenting-parent_uuid)) |
| `scale` | `(1, 1, 1)` | |
| `rotate` | `(0, 0, 0)` | degrees |
| `translate` | `(0, 0, 0)` | |
| `rotate_order` | `0` | `0=xyz 1=yzx 2=zxy 3=xzy 4=yxz 5=zyx` |
| `rotate_axis` | `(0, 0, 0)` | degrees; Maya `rotateAxis` |
| `joint_orient` | `(0, 0, 0)` | degrees; Maya `jointOrient` |
| `shear` | `(0, 0, 0)` | Maya `shearXY`, `shearXZ`, `shearYZ`; the constructor's last parameter |
| `visibility` | `True` | |
| `segment_scale_compensate` | `False` | divide out the parent's scale |
| `radius` | `1.0` | joint display radius |
| `draw_style` | `0` | Maya `drawStyle` |
| `user_defined_attributes` | `{}` | extra attributes carried through `save_fbx` and back by `load_fbx`, but for arrays, matrices, multis and other compounds; each node gets its own dict |

---

## SRT channels

Every vector channel is a read/write property returning a fresh float64
`(3,)` array, plus three scalar per-axis accessors. One number sets all
three, and a `(1, 3)` row, what a transforms function returns for one
matrix, writes its row; any other value that is not three long raises
`ValueError` naming the channel.

```python
node.translate                    # array([0., 1., 0.])
node.translate   = (1.0, 2.0, 3.0)
node.translate_y = 5.0
node.translate                    # array([1., 5., 3.])

node.rotate  = (0.0, 90.0, 0.0)    # degrees
node.scale_z = 2.0
node.scale                        # array([1., 1., 2.])
node.scale = [[1.0, 1.0, 2.0]]  # one (1, 3) row writes its row
node.scale                        # array([1., 1., 2.])

try:
    node.translate = (1.0, 2.0)
except ValueError as error:
    print(error)                  # TransformData.translate must have shape (3,), got (2,)
```

| Channel | Vector | Per-axis |
|---|---|---|
| scale | `scale` | `scale_x` `scale_y` `scale_z` |
| rotate | `rotate` | `rotate_x` `rotate_y` `rotate_z` |
| translate | `translate` | `translate_x` `translate_y` `translate_z` |
| rotate axis | `rotate_axis` | `rotate_axis_x` `rotate_axis_y` `rotate_axis_z` |
| joint orient | `joint_orient` | `joint_orient_x` `joint_orient_y` `joint_orient_z` |
| shear | `shear` | `shear_xy` `shear_xz` `shear_yz` |

Shear's components are xy, xz and yz, Maya's `shearXY`, `shearXZ` and
`shearYZ`, not x, y and z.

The getter hands back a copy, so mutating it changes nothing — assign
the channel back.

```python
r    = node.rotate
r[0] = 15.0
assert np.allclose(node.rotate, [0.0, 90.0, 0.0])   # unchanged
node.rotate = r                                     # now it lands
assert np.allclose(node.rotate, [15.0, 90.0, 0.0])
```

---

## Joint channels

```python
joint = TransformData("elbow", node_type="joint")

joint.rotate_order = 5             # zyx
joint.rotate_axes                  # 'zyx' -- the order as a string

joint.rotate_axis              = (0.0, 0.0, 10.0)
joint.joint_orient             = (0.0, 30.0, 0.0)
joint.segment_scale_compensate = False
```

| Property | Type | Notes |
|---|---|---|
| `rotate_order` | `int` 0..5 | read / write |
| `rotate_axes` | `str` | read only; `"xyz"` … `"zyx"` |
| `rotate_axis` | `(3,)` degrees | read / write; applied **before** `rotate` |
| `joint_orient` | `(3,)` degrees | read / write; applied **after** `rotate` |
| `segment_scale_compensate` | `bool` | read / write; when `True`, the parent's scale is divided out |
| `parent_scale_inverse` | `(3,)` | read only; the parent's scale, `(1, 1, 1)` at a root |

### Changing rotate order

Setting `rotate_order` changes the order alone, as Maya's `setAttr` does:
`rotate` keeps its angles, which now read in the new order, so the joint
turns and its children move with it. `set_rotate_order` keeps the pose, as
`xform -rotateOrder <order> -preserve` does: only `rotate` changes,
re-expressed in the new order, and no world matrix moves. `joint_orient`
and `rotate_axis` are built in xyz whatever the order, so they stay. The
order is `0..5` or its axes, `"zyx"`; the order a node already has changes
nothing.

```python
wrist = TransformData("wrist", node_type="joint", rotate=(400.0, 30.0, -200.0))
HierarchyData([wrist])
before = wrist.world_matrix

wrist.set_rotate_order("yzx")
np.round(wrist.rotate, 4).tolist()          # [137.6136, -170.2335, 34.3339], as Maya
assert wrist.rotate_order == 1
assert np.allclose(wrist.world_matrix, before)

wrist.rotate_order = 0                      # raw: the angles stay, the joint turns
assert not np.allclose(wrist.world_matrix, before)
```

A rotation has two euler solutions in any order, plus whole turns on any
axis. The one picked is Maya's: the new order's solution with every angle
in [-180, 180), or the other one -- the first and last axes the new order
applies turned by 180, the middle one 180 minus itself, not wrapped --
when its angles sum to fewer degrees; the first on a tie. That matches
Maya 2025 on all 2550 joints of `_tests/test_assets/maya_euler.npz`, but
for an angle of exactly 180, which Maya writes as +180 or -180 as its own
arithmetic falls: the same angle.

A list, a rig or a clip takes one order for every node or one per node,
and solves them all at once. On a clip the order is structural, shared by
every frame, so every frame is re-expressed: frame 0 picks as above, and
the curves then go through `euler_filter` in the new order, frame 0 kept,
so they come out smooth.

```python
pair        = make_chain(("a", "b"))
pair.rotate = [(10.0, 95.0, 0.0), (-170.0, 20.0, 45.0)]
before      = pair.world_matrix
pair.set_rotate_order(["zyx", 4])           # one per node: zyx, yxz
pair.rotate_axes                            # ['zyx', 'yxz']
assert np.allclose(pair.world_matrix, before)

turn          = ClipData(make_chain(("a",)), frames=36)
turn.rotate_x = np.linspace(0.0, 350.0, 36).reshape(36, 1)
turn.set_rotate_order("yzx")
turn.rotate[[17, 18, 35], 0, 0].tolist()
# [170.0, 180.0, 350.0] -- frame by frame, 180 and 350 would read -180 and -10
```

---

## Display + user channels

```python
joint.visibility              = False
joint.radius                  = 2.5
joint.draw_style              = 2
joint.user_defined_attributes = {"stretch": {"value": 1.0, "keyable": True}}

# Maya-named attribute dump, ready to push at a DCC
joint.to_attributes()
# {'scale': [...], 'rotate': [...], 'translate': [...], 'rotateOrder': 5,
#  'rotateAxis': [...], 'shear': [...], 'jointOrient': [...],
#  'segmentScaleCompensate': False, 'radius': 2.5, 'visibility': False,
#  'drawStyle': 2}
assert joint.to_attributes()["jointOrient"] == [0.0, 30.0, 0.0]
```

Pass your own mapping to rename the keys. It names a channel as a saved
file does, by its property, `"translate"`; the private field's own name,
`"_translate"`, works too, and a mapping holding both raises `ValueError`.
On an `SDFSphere` or `SDFCylinder` the two spellings of a radius differ:
`"radius"` is the primitive's radius, as its file saves it, and only
`"_radius"` names the joint radius. On a rig that mixes them with other
nodes, where `"radius"` is the joint radius too, name the primitive's radius
`"_sdf_radius"`.

```python
joint.to_attributes({"translate": "t", "rotate": "r"})
# {'r': [0.0, 0.0, 0.0], 't': [0.0, 0.0, 0.0]}
assert joint.to_attributes({"_translate": "t"}) == joint.to_attributes({"translate": "t"})
```

---

## Matrices

Row-vector convention: translation lives at `M[3, :3]`, and a local
matrix composes as

```
matrix = S · Sh · RO · R · JO · IS · T
world  = matrix · parent_world
```

```python
n = make_chain()["hip"]
n.matrix                     # (4, 4) local
n.world_matrix               # (4, 4) local · parent's world
n.get_parent_matrix()        # (4, 4) the parent's world, eye(4) at a root
```

| Property | Read | Write | Contents |
|---|---|---|---|
| `scale_matrix` | yes | — | `S` |
| `shear_matrix` | yes | — | `Sh` |
| `rotate_axis_matrix` | yes | — | `RO` |
| `rotate_matrix` | yes | — | `R`, built with `rotate_order` |
| `joint_orient_matrix` | yes | — | `JO` |
| `parent_scale_inverse_matrix` | yes | — | `IS`, identity when compensation is off |
| `translate_matrix` | yes | — | `T` |
| `matrix` | yes | yes | the local product above |
| `world_matrix` | yes | yes | `matrix · parent_world` |
| `quaternion` | yes | yes | `RO · R · JO` as `(i, j, k, w)` |
| `parent_matrix` | yes | — | `parent_world`, identity at a root: `get_parent_matrix()`, Maya's `parentMatrix` |
| `inverse_matrix` | yes | — | the inverse of `matrix`, Maya's `inverseMatrix` |
| `world_inverse_matrix` | yes | — | the inverse of `world_matrix`, Maya's `worldInverseMatrix` |
| `parent_inverse_matrix` | yes | — | the inverse of `parent_matrix`, Maya's `parentInverseMatrix` |

`Sh` is the identity with `shear_xy` in row y, column x, and `shear_xz` and
`shear_yz` in row z, columns x and y: one matrix, no term crossing them. It
sits between scale and rotate on every node, joints included, as Maya
evaluates them, and `IS` divides by the parent's scale alone, so a parent's
shear passes into a compensated child's world. A node holding no shear
skips the product.

```python
sheared = TransformData("sheared", scale=(1, 2, 3), shear=(0.5, -0.25, 0.75), translate=(4, 5, 6))
assert np.array_equal(sheared.shear_matrix[:3, :3], [[1, 0, 0], [0.5, 1, 0], [-0.25, 0.75, 1]])

# what Maya 2025's node.matrix reads with these channels
assert np.array_equal(
    sheared.matrix,
    [[1, 0, 0, 0], [1, 2, 0, 0], [-0.75, 2.25, 3, 0], [4, 5, 6, 1]],
)
```

The four last are true inverses, `np.linalg.inv`, as Maya's are: a
non-uniform scale under a rotation shears a matrix, which
`transforms.matrix_inverse`, an inverse for a scale times a rotation, gets
wrong. A list or a rig reads them for every node at once, each owning rig
evaluated once and every node inverted in one call, and a clip for
every frame in one call. A zero scale leaves no inverse:
`numpy.linalg.LinAlgError` names the node, and on a clip the frame.
Maya holds a zero scale at 1e-12 and inverts that, into numbers of 1e12.

```python
leg  = make_chain(("hip", "knee"))
shin = leg["knee"]
assert np.array_equal(shin.parent_matrix, leg["hip"].world_matrix)
assert np.array_equal(leg["hip"].parent_matrix, np.eye(4))      # a root
assert np.allclose(shin.world_inverse_matrix @ shin.world_matrix, np.eye(4))
leg.inverse_matrix.shape                    # (2, 4, 4)

leg["hip"].scale_y = 0.0
try:
    leg.world_inverse_matrix
except np.linalg.LinAlgError as error:
    print(error)                            # the world_matrix of 'hip' has no inverse: a zero scale flattens it
```

`world_matrix` and `matrix` are **properties**, not calls — on both
`TransformData` and `TransformList`.

```python
rig           = make_chain()
target        = np.eye(4)
target[3, :3] = (5.0, 5.0, 5.0)

rig["knee"].world_matrix = target                  # solves the local for you
assert np.allclose(rig["knee"].world_matrix[3, :3], [5.0, 5.0, 5.0])
```

Writing `matrix` / `world_matrix` decomposes into scale, shear, rotate
and translate, as Maya's `xform -matrix` does: Gram-Schmidt on the rows of
`S · Sh · RO · R`, solving `rotate` around the `rotate_axis`, `joint_orient`
and `segment_scale_compensate` the node already has. On a node that is no
joint the matrix reads back as written. A joint takes the same scale and
rotate and keeps the shear it holds, as `xform -matrix` leaves it, so a
target holding another shear lands off, by `xform`'s own numbers. So can
a target with the 3x3 it already has, where it holds shear and mirrors x
or y: the mirror moves to z and the shear stays, `match_translate` and a
child put back included. A mirror goes on `scale_z`, the way Maya splits a
matrix, the shear signed by it, and what a zero scale leaves of the
rotation is kept from the current one, of the shear from the shear the
node holds. A matrix with no shear in it splits by row length, to the bit.
On a compensated joint under an uneven parent `IS` comes off the right,
exact where it can be, which is not Maya's.
Writing `quaternion` solves only `rotate`, keeping `rotate_axis` and
`joint_orient`. `set_parent()` and `match_matrix()` write through them
too, so a reparented transform or locator keeps its `rotate_axis`, which
`save_fbx` writes (see
[Importers and exporters](#importers-and-exporters)), and takes the shear an
uneven turned parent asks of it, so its file needs cgmath 3.1.0. `get_delta`
and `match_rotate` read a world that shears by Maya's split too.

```python
knee              = rig["knee"]
knee.rotate_axis  = (0.0, 0.0, 10.0)
knee.joint_orient = (0.0, 30.0, 0.0)
target            = TransformData("pose", rotate=(20.0, 0.0, 45.0), translate=(1.0, 2.0, 3.0)).matrix

knee.world_matrix = target
assert np.allclose(knee.world_matrix, target)
assert np.allclose(knee.rotate_axis, [0.0, 0.0, 10.0])   # kept; rotate is solved
assert np.allclose(knee.joint_orient, [0.0, 30.0, 0.0])

mirror            = TransformData("mirror", rotate=(-45.0, -90.0, 0.0), scale=(-1.0, 1.0, 1.0)).matrix
knee.world_matrix = mirror
assert np.allclose(knee.world_matrix, mirror)
assert np.allclose(knee.scale, [1.0, 1.0, -1.0])         # the mirror lands on z

rig["hip"].quaternion = [0.0, 0.0, 0.0, 1.0]       # identity orientation
assert np.allclose(rig["hip"].rotate, 0.0, atol=1e-9)

# a sheared target through Maya 2025's xform -m, the channels it wrote
target = TransformData("target", scale=(1, 2, 3), shear=(0.5, -0.25, 0.75), rotate=(0, 0, 90), translate=(4, 5, 6)).matrix

group        = TransformData("group")
group.matrix = target
assert np.allclose(group.matrix, target)                 # reads back as written
assert np.allclose(group.scale, [1, 2, 3])
assert np.allclose(group.shear, [0.5, -0.25, 0.75])
assert np.allclose(group.rotate, [0, 0, 90])

bone        = TransformData("bone", node_type="joint", shear=(0.1, 0.2, 0.3))
bone.matrix = target
assert np.allclose(bone.scale, [1, 2, 3])
assert np.allclose(bone.rotate, [0, 0, 90])
assert np.allclose(bone.shear, [0.1, 0.2, 0.3])          # a joint keeps its own
assert not np.allclose(bone.matrix, target)
```

---

## Maya's short names

Each channel and matrix also answers to the short name Maya gives it:
`node.tx` is `node.translate_x`, `rig.wm` is `rig.world_matrix`. A short
name is a property that reads and writes its long name itself, so it
converts and raises as the long name does, takes one value or one per node
on a list, and reads and writes every frame on a clip. They are Maya
2025's, as
`cmds.attributeQuery(<long>, node=<joint>, shortName=True)` gives them;
`inverseScale`'s, `is`, is a Python keyword, so it has none. A file keeps
the long names: a short name is never saved.

```python
leg     = make_chain(("hip", "knee"))
shin    = leg["knee"]
shin.ry = 30.0              # shin.rotate_y
shin.jo = (0.0, 0.0, 90.0)  # shin.joint_orient
assert shin.r.tolist() == [0.0, 30.0, 0.0]
assert np.array_equal(shin.wm, shin.world_matrix)

leg.tx = [1.0, 2.0]                         # one per node, as leg.translate_x
assert leg.translate_x.tolist() == [1.0, 2.0]
assert "tx" in dir(shin)                    # and tab completion

try:
    shin.t = (1.0, 2.0)
except ValueError as error:
    print(error)                            # TransformData.translate must have shape (3,), got (2,)

steps    = ClipData(leg, frames=3)
steps.rz = np.linspace(0.0, 90.0, 3).reshape(3, 1)   # every frame, as steps.rotate_z
steps.wim.shape                             # (3, 2, 4, 4)
steps.frames[1]["knee"].rz                  # 45.0 -- one node on one frame
```

| Short | Long | Maya's long name | Writes |
|---|---|---|---|
| `t` `tx` `ty` `tz` | `translate` `translate_x` `translate_y` `translate_z` | `translate` `translateX` … | yes |
| `r` `rx` `ry` `rz` | `rotate` `rotate_x` `rotate_y` `rotate_z` | `rotate` `rotateX` … | yes |
| `s` `sx` `sy` `sz` | `scale` `scale_x` `scale_y` `scale_z` | `scale` `scaleX` … | yes |
| `sh` `shxy` `shxz` `shyz` | `shear` `shear_xy` `shear_xz` `shear_yz` | `shear` `shearXY` `shearXZ` `shearYZ` | yes |
| `jo` `jox` `joy` `joz` | `joint_orient` `joint_orient_x` … | `jointOrient` `jointOrientX` … | yes |
| `ra` `rax` `ray` `raz` | `rotate_axis` `rotate_axis_x` … | `rotateAxis` `rotateAxisX` … | yes |
| `ro` | `rotate_order` | `rotateOrder` | yes |
| `ssc` | `segment_scale_compensate` | `segmentScaleCompensate` | yes |
| `v` | `visibility` | `visibility` | yes |
| `radi` | `radius` | `radius` | yes |
| `ds` | `draw_style` | `drawStyle` | yes |
| `m` | `matrix` | `matrix` | yes |
| `wm` | `world_matrix` | `worldMatrix` | yes |
| `pm` | `parent_matrix` | `parentMatrix` | read only |
| `im` | `inverse_matrix` | `inverseMatrix` | read only |
| `wim` | `world_inverse_matrix` | `worldInverseMatrix` | read only |
| `pim` | `parent_inverse_matrix` | `parentInverseMatrix` | read only |

Every one is on a node, a list, a rig and a clip. On a clip the framed
channels, the matrices and `v` read one value a frame, and `ro`, `ssc`,
`radi` and `ds` what every frame shares, one value a node: written through
the pose of one frame, `clip.frames[i]`, each of those four raises as its
long name does. On an `SDFSphere` or `SDFCylinder`,
`radi` is the primitive's `radius`, as it is the class's.

`add_user_attribute` refuses every short name, and the four new matrices'
long names, as it refuses a long name. A file whose user attribute carries
one anyway -- an fbx from another tool, a tree written by hand -- loads it
into `user_defined_attributes` with one warning a name, however many nodes
carry it, and `node.tx` stays `translate_x`; a save keeps the attribute.

```python
import warnings

try:
    shin.add_user_attribute("tx", 1.0)
except ValueError as error:
    print(error)                            # 'tx' is a built-in attribute of TransformData, Maya's short name for translate_x

spec = {"attributeType": "double", "value": 7.0, "keyable": True}
tree = HierarchyData([TransformData("a", user_defined_attributes={"tx": spec})]).to_dict()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    found = HierarchyData.from_dict(tree)
print(caught[0].message)
# user attribute 'tx' of 'a' loaded into user_defined_attributes['tx']: node.tx is
# Maya's short name for translate_x, which hides it
assert found[0].tx == found[0].translate_x == 0.0
assert found[0].user_defined_attributes["tx"]["value"] == 7.0
```

---

## Cache invalidation

`world_matrix` is cached per node. Any channel write clears the cache of
that node **and its whole branch**, so reads downstream stay correct.

```python
rig = make_chain()
assert np.allclose(rig["knee"].world_matrix[3, :3], [0.0, 20.0, 0.0])

rig["hip"].translate = (0.0, 4.0, 0.0)             # a parent moves
assert np.allclose(rig["knee"].world_matrix[3, :3], [0.0, 14.0, 0.0])
```

The branch walk is `get_children`: the nodes whose `parent_uuid` is the
node's uuid. The hierarchy keeps an index of every node's children for the
walk, so a write costs the size of its branch, not of the rig. While the
index is current, a node appended or a new `parent_uuid` patches it in
place; a new `uuid`, or an edit that takes nodes out of the list or
reorders it through the hierarchy's own methods, retires it. A node
inserted ahead of the end moves every later entry, a pass over the whole
index: it is made when something read the index since the last such pass,
and otherwise the insert retires it, so inserts with nothing read between
cost what they did before there was an index to patch; the build an
append makes is no such read. A rig built one node at a time, a world
matrix read or written on the way, builds the index at the first read,
and so does an append to a rig of 64 nodes or more that keeps none: from
there each node costs the same, whatever the size of the rig. An
assignment, sort or reverse made on the raw `rig.list` is not seen, so
go through `rig[i] = node` or `rig.sort()`.

A name links no node to another, so a rename moves nothing: the index
and every cached world matrix stand, and the name table a lookup by name
builds (`set_parent("hip")`) follows the rename. While the index is
current, a node added that no node names leaves every cached world matrix
standing too, and a new `parent_uuid` on a node with nothing below it
drops that node's cache alone. Any other edit of the rig can give any
node another parent, so a world matrix cached before it is not trusted
after it: the next read computes it again, down from the nearest parent
still cached, though the edit cleared no branch. An edit in another rig,
or on a node no rig holds, leaves every cache of this one standing.

The exception is a node put in with `rig[i] = node` while another rig
owns it, or none does: listed here but not held, it is moved by what
clears no branch and moves no count of this rig -- a channel written on
it or above it, an edit of the rig holding it. So a world matrix cached
below it holds that node's cached one too, and stands only while the node
keeps it.

```python
rig    = HierarchyData([TransformData("slot"), TransformData("hand")])
other  = make_chain(("base", "post"))  # post 10 above base
rig[0] = other["post"]                 # listed here, held there
rig["hand"].set_parent(other["post"], world_space=False)
assert np.allclose(rig["hand"].world_matrix[3, :3], [0.0, 10.0, 0.0])
other["base"].translate = (5.0, 0.0, 0.0)  # an edit of the other rig
assert np.allclose(rig["hand"].world_matrix[3, :3], [5.0, 10.0, 0.0])
```

```python
rig = make_chain()
rig["knee"].world_matrix                          # cached under hip
rig["knee"].parent_uuid = rig["root"].uuid        # a raw write, no branch cleared
assert np.allclose(rig["knee"].world_matrix[3, :3], [0.0, 10.0, 0.0])
```

```python
rig = make_chain()
rig["knee"].world_matrix
rig["hip"].name = "thigh"                         # moves nothing
assert rig["knee"].parent_name == "thigh"
rig["thigh"].translate = (5.0, 10.0, 0.0)         # its branch cleared, as ever
assert np.allclose(rig["knee"].world_matrix[3, :3], [5.0, 20.0, 0.0])
```

---

## Parenting: `parent_uuid`

A node's parent is the node of its hierarchy carrying its `parent_uuid`,
and `None` makes it a root. `parent_uuid` takes a uuid or `None` and
nothing else: a name raises `ValueError`, which names `set_parent`, the
way to parent by name. A `uuid.UUID` is kept as its text, as the `uuid`
keyword keeps one. `parent_name` reads the parent's name, `None` at a
root; it is read only, and no file saves it.

```python
rig = make_chain()
assert rig["knee"].parent_uuid == rig["hip"].uuid
rig["knee"].parent_name                          # 'hip'
rig["root"].parent_name                          # None

try:
    rig["knee"].parent_uuid = "hip"
except ValueError as error:
    print(error)    # TransformData.parent_uuid takes a uuid or None, not 'hip'; set_parent('hip') parents by name
```

Fresh uuids on every node, the parent links rewired, in place: a rig built a
second time in Maya beside an earlier build needs ids of its own (the nodes
made there take the data's uuids). The nodes stay the same objects, and a
clip over the rig renews alike when handed the same mapping.

```python
knee    = rig["knee"]
mapping = rig.renew_uuids()                      # {old: new}, one entry a node
assert rig["knee"] is knee and knee.parent_uuid == rig["hip"].uuid
print(len(mapping) == len(rig), knee.uuid == mapping[next(old for old, new in mapping.items() if new == knee.uuid)])
```

`set_parent` takes the parent as a node, its uuid, or a name, the first
node of the hierarchy carrying it. Whichever way it is given, the node
keeps the uuid: a rename after moves nothing.

```python
rig["knee"].set_parent("root", world_space=False)            # by name
rig["knee"].set_parent(rig["hip"].uuid, world_space=False)   # by uuid
rig["knee"].set_parent(rig["hip"], world_space=False)        # by node
rig["hip"].name = "thigh"
assert rig["knee"].parent_name == "thigh"
```

A node joining a hierarchy keeps its parent only when the hierarchy holds
it. Appended, inserted, or put in place with `rig[i] = node` while no rig
owns it, a node whose `parent_uuid` no node of the hierarchy carries
becomes a root. The constructor, `extend` and a load check once every
node is in, so a child may come before its parent: a rig's `copy()` and
`copy.deepcopy` keep every parent whatever the order. A parent added later
does not take a root back. A node's `copy()` keeps its `parent_uuid` until
it joins a rig without that parent; a view's `copy()` and a clip of part
of a rig make each node whose parent was left out a root.

```python
import copy
from cgmath.hierarchy import generate_uuid

ids = {name: generate_uuid() for name in ("root", "hip")}
kids = HierarchyData([
    TransformData("hip", uuid=ids["hip"], parent_uuid=ids["root"]),   # ahead of its parent
    TransformData("root", uuid=ids["root"]),
])
assert kids["hip"].parent_name == "root"
assert copy.deepcopy(kids)["hip"].parent_name == "root"

lone = rig["knee"].copy()                        # holds the uuid of thigh
assert lone.parent_uuid == rig["thigh"].uuid
HierarchyData([lone])                            # a rig with no thigh
assert lone.parent_uuid is None
```

`parent_node`, `parent_uuid`'s name before cgmath 2.0.0, went in 3.0.0.
A node has no such attribute: a read or a write raises `AttributeError`,
as any name the class does not declare does, the constructor keyword
raises `TypeError`, and a `to_attributes` mapping naming it maps nothing,
as a public name that is no field does. A file saved before 2.0.0 names its
parents under `"parent_node"` and still loads, a uuid as it is and a name
as the first node of that name in the loaded rig (a name no node carries
leaves a root); it saves back as `"parent_uuid"`.

```python
try:
    rig["knee"].parent_node
except AttributeError as error:
    print(error)    # 'TransformData' object has no attribute 'parent_node'
assert rig["knee"].to_attributes({"parent_node": "parent"}) == {}

old = HierarchyData.from_dict({
    "a": {"name": "root", "uuid": ids["root"]},
    "b": {"name": "hip", "parent_node": "root"},  # by name, as an older file may
})
assert old["hip"].parent_uuid == ids["root"]
assert "parent_uuid" in old.to_dict()["__items__"][1]
```

---

## Node queries

```python
rig = make_chain(("root", "hip", "knee", "ankle"))

rig["knee"].get_parent()            # TransformData(hip)
rig["knee"].get_parent().name       # 'hip'
rig["hip"].get_children().name      # ['knee']
rig["hip"].get_branch().name        # ['hip', 'knee', 'ankle']  (self + descendants)
rig["knee"].get_root().name         # ['root', 'hip', 'knee']   (path down to self)
rig["knee"].index                   # 2   -- position in the owning hierarchy
rig["knee"].unique_name             # True
rig["root"].get_parent()            # None
```

| Call | Returns |
|---|---|
| `get_parent()` | the parent `TransformData`, `None` at a root, or the `parent_uuid` itself when no node of the hierarchy carries it (the parent taken out with `del` or `remove()`) |
| `parent_name` | the parent's name, `None` at a root; read only |
| `get_parent_matrix()` | `(4, 4)`; `eye(4)` when the parent is absent or unresolved |
| `get_children()` | a view of the direct children |
| `get_branch()` | a view of self + every descendant |
| `get_root()` | a view of the path root → self |
| `index` | `int` position in the owning hierarchy; raises when unowned |
| `unique_name` | `bool`; raises when unowned |

`match` is fnmatch on the name.

```python
rig["knee"].match("kn*")                       # True
rig["knee"].match("hip", "knee")               # True  -- any of them
rig["knee"].match("KNEE", exact=False)         # True  -- case insensitive
```

---

## Node edits

### Reparent

```python
rig = make_chain()
rig["knee"].set_parent("root")                 # keeps the world position
assert np.allclose(rig["knee"].world_matrix[3, :3], [0.0, 20.0, 0.0])

rig = make_chain()
rig["knee"].set_parent("root", world_space=False)   # keeps the local values
assert np.allclose(rig["knee"].world_matrix[3, :3], [0.0, 10.0, 0.0])

rig["knee"].set_parent(None)                   # to the world
assert rig["knee"].get_parent() is None
```

The parent is a node, its uuid or a name (the first node carrying it);
the node keeps its uuid. `set_parent` also moves the node and its branch
to the end of the list, so a parent always precedes its children. A
parent that hangs below the node would close a loop: it raises before
anything moves.

In world space a transform or locator takes the shear an uneven turned
parent asks of it, as Maya's `parent` does, and keeps its world. A joint
takes the split's scale and rotate and keeps the shear it holds, so under
such a parent it lands off: Maya keeps that world by inserting a transform
above the joint, and `set_parent` adds no node. A joint holding shear with
a mirror of its own on x or y can land off under any parent, as above. So
can a joint holding `xz` or `yz` moved to a parent world of the other
handedness, a mirror on one or three axes against none or two, an even
parent included: the mirror of its block moves, the split signs those two
entries and the joint keeps them, as `xform -ws -m` leaves it.

```python
rig = make_chain()
try:
    rig["hip"].set_parent("knee")
except ValueError as error:
    message = str(error)    # 'hip' can not go under 'knee', which hangs below it
assert "hangs below it" in message
```

### Match another node in world space

```python
rig   = make_chain()
other = make_chain(("a", "b"), step=(3.0, 0.0, 0.0))

other["b"].match_translate(rig["knee"])                    # position only
other["b"].match_translate(rig["knee"], x=False, z=False)  # one axis at a time
other["b"].match_translate([1.0, 2.0, 3.0])                # or a raw xyz
other["b"].match_rotate(rig["knee"])                       # orientation only
other["b"].match_rotate([0.0, 45.0, 0.0])                  # euler, degrees
other["b"].match_rotate([0.0, 0.0, 0.0, 1.0])              # or a quaternion
other["b"].match_matrix(rig["knee"])                       # the whole frame
assert np.allclose(other["b"].world_matrix, rig["knee"].world_matrix)
```

`match_rotate` writes `rotate` alone, solved around the `rotate_axis`,
`joint_orient` and compensated parent scale the node already has, so the
node lands on the orientation whatever those hold.

### Aim at a point or a node

`aim_at` turns a node so one of its axes points at a target and another
leans toward an up, as Maya's `aimConstraint` turns it. It writes `rotate`
alone, as `match_rotate` does, so the node's children turn with it, and it
returns the node.

```python
rig = make_chain()
rig.append(TransformData("goal", translate=(8.0, 25.0, 3.0)))

rig["hip"].aim_at("goal")                             # +X at it, +Y toward world up
rig["hip"].aim_at(rig["goal"], aim_axis="y", up_axis="z", up=(0.0, 0.0, 1.0))
rig["hip"].aim_at((8.0, 25.0, 3.0), aim_axis="-z")    # a camera: -Z at a point
rig["hip"].aim_at("goal", aim_axis=(1.0, 1.0, 0.0))   # any vector of the node's own
rig["hip"].aim_at("goal", up="root")                  # +Y leans toward a node
rig["hip"].aim_at("goal", up=None)                    # the shortest turn, its roll kept

x  = rig["hip"].world_matrix[0, :3]
to = rig["goal"].world_matrix[3, :3] - rig["hip"].world_matrix[3, :3]
assert np.isclose(x @ to, np.linalg.norm(x) * np.linalg.norm(to))   # +X lies on the goal
```

| Argument | Takes |
|---|---|
| `target` | a world position, a node, or the name or uuid of a node of the same hierarchy |
| `aim_axis`, `up_axis` | `X` `Y` `Z` (0, 1, 2), `"x"` … `"-z"`, or any `(3,)` vector of the node's own |
| `up` | a world vector, `(0, 1, 0)` by default; a node, its name or uuid, which the up axis leans toward; `None`, the shortest turn from where the node points |

The axes are Maya's: the aim exact, the up square to it by Gram-Schmidt,
held to Maya 2025's aimConstraint on 168 nodes to 1e-13. A target on the
node leaves it as it is. An up along the line to the target gives no
direction across it, and the node turns the shortest way from its parent's
axes, the world's for a root, as Maya's does; from straight behind, half a
turn about the axis Maya picks. Two differences, on purpose: Maya's
aimConstraint reads no `rotate_axis`, where `aim_at`'s axes land on the
target whatever it holds; and `up=None` turns from where the node points,
where Maya's worldUpType none turns from the parent's axes.

```python
try:
    rig["hip"].aim_at("knee")              # the knee hangs below the hip
except ValueError as error:
    print(error)                           # target 'knee' is below 'hip' and would move as it turns
```

### Consolidate rotation (joints only)

```python
j        = make_chain(("j0", "j1"))
j.rotate = np.array([[10.0, 20.0, 30.0]] * 2)

j.set_rotate_to_joint_orient()      # rotate -> joint_orient, rotate zeroed
assert np.allclose(j.rotate, 0.0, atol=1e-9)

j.set_joint_orient_to_rotate()      # and back
assert np.allclose(j.joint_orient, 0.0, atol=1e-9)
```

Both zero `rotate_axis` too, because a joint's orientation is
`RO · R · JO` and leaving `RO` in would double-count it.

### Change node type

```python
typed              = make_chain()
typed.joint_orient = [[0.0, 30.0, 0.0]] * 3
world              = typed.world_matrix.copy()

typed.node_type = "transform"  # every node; a list sets one per node
assert np.allclose(typed.world_matrix, world, atol=1e-9)
assert np.allclose(typed.joint_orient, 0.0)

typed[1:].node_type = "joint"           # a view sets a subset
typed["root"].set_node_type("locator")  # one node
print(typed.node_type)                  # ['locator', 'joint', 'joint']
```

A joint that becomes another type folds `joint_orient` into `rotate` (the
pose holds and `rotate_axis` stays), turns `segment_scale_compensate` off
and resets `radius` / `draw_style` to 1.0 / 0. Under a scaled parent it
moves, since it no longer cancels that scale. Assigning `node.node_type`
directly only sets the type.

### Swap local axes

`swapaxes(a, b)` puts axis `a` where axis `b` was and vice versa, without
moving the node or its children. One axis must flip sign to keep the
frame right handed: with `negate=True` that is `axis0` (a 90° roll,
third axis untouched), otherwise it is the third axis (which makes the
swap its own inverse).

```python
j = make_chain(("j0", "j1"))
j[0].swapaxes(0, 1)                             # +X now aims where +Y did
j[0].swapaxes(0, 1)                             # undoes itself

j[0].swapaxes(0, 1, negate=True)
np.round(j[0].world_matrix[:3, :3], 6).tolist()
# [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
j[0].swapaxes(1, 0, negate=True)                # the negated inverse
```

The default leaves the skeleton's rotate orders alone and solves
`rotate` again in the order kept. `swap_rotate_order=True` lets the
rotate order follow the swap, so nothing is solved: the three angles
change place, one of them its sign, and read in the order renamed the
same way they are the same rotation exactly. A rotate curve keeps its
shape that way, each key its value ([Curves](#curves-the-keys-behind-the-rows)).

```python
k           = make_chain(("k0", "k1"))
k[0].rotate = [10.0, 20.0, 30.0]
k[0].swapaxes(0, 1)                             # the default: solved again, the order kept
print(np.round(k[0].rotate, 2).tolist(), k[0].rotate_order)   # [20.28, 9.39, -26.55] 0

k           = make_chain(("k0", "k1"))
k[0].rotate = [10.0, 20.0, 30.0]
k[0].swapaxes(0, 1, swap_rotate_order=True)     # the angles change place, xyz is read as yxz
print(np.round(k[0].rotate, 2).tolist(), k[0].rotate_order)   # [20.0, 10.0, -30.0] 4
```

The swap lands in `joint_orient`, so an unposed joint stays unposed. A
node holding shear, a joint too, is split again, `P` on both sides of
`S · Sh · RO · R`: its scale, shear and rotate change, its world is `P · W`
and its children keep theirs, but for a joint child holding shear with a
mirror of its own on x or y, which can move, and a compensated joint
child: the new scale asks of it a shear a joint does not take, up to 1.66
off on 3200 rigs. A compensated transform child takes that shear and keeps
its world, but its own scale moves, so a compensated child of it moves, up
to 0.52 off on 1600 rigs. Maya has no such command.

### Orient nodes down their chain

`orient_chain`, on a list, a view or a whole rig, turns each node's own
axes so its aim axis points at the next node of the list below it, as
Maya's Orient Joint does, on joints and transforms alike. Unlike
`aim_at`, the children stay where they are. A joint's
orientation lands in `joint_orient`, its `rotate` and `rotate_axis`
zeroed; a transform's lands in `rotate`. Three switches pick the rules:
`aim_method`, `up_method` and `end_method`.

```python
def make_arm():
    """three joints, a twist under the first, a hand under the last"""
    arm = HierarchyData([
        TransformData(name, node_type="joint", translate=place)
        for name, place in (
            ("arm0", (0.0, 10.0, 0.0)),
            ("twist", (2.5, 9.6, -0.4)),
            ("arm1", (5.0, 9.0, -1.0)),
            ("arm2", (10.0, 9.5, 0.5)),
            ("hand", (12.0, 9.0, 1.0)),
        )
    ])
    for child, parent in (("twist", "arm0"), ("arm1", "arm0"), ("arm2", "arm1"), ("hand", "arm2")):
        arm[child].set_parent(parent)      # keeps the world position
    return arm


arm  = make_arm()
hand = arm["hand"].world_matrix
arm.match("arm*").orient_chain(aim_axis="x", up_axis="z", up_method="plane")

assert np.allclose(arm["hand"].world_matrix, hand)          # left out, it stays put
assert np.allclose(arm[["arm0", "arm1", "arm2"]].rotate, 0.0)
```

| `aim_method=` | Where a node with several listed branches aims |
|---|---|
| `"first"`, the default | at the first in hierarchy order, as Maya's Orient Joint aims a joint at its first child |
| `"mean"` | at the mean of each branch's nearest listed node, as a hand aims between its fingers; its chain ends there and each branch starts its own. A mean sitting on the node, as a pelvis's spine and legs can give, falls back to `"first"` |

| `up_method=` | The up axis | `up_vector=` |
|---|---|---|
| `"fit"`, the default | on the normal of one plane for each chain, the best fit through its nodes | — |
| `"plane"` | on the normal of the bend at each node, the bone out crossed with the bone in, flips undone down the chain; a node bending under 0.1° takes its neighbour's | — |
| `"vector"` | leaning toward a world vector at each node: Maya's `-secondaryAxisOrient` | a `(3,)` vector |
| `"pole"` | on the normal of the plane through the chain's first node, its last and the pole | the pole: a node, its name or uuid |

`up_vector` is read by `"vector"` and `"pole"` only. Given to another
rule, missing from these two or of the wrong kind, it raises `ValueError`:
the rule is never guessed from it.

| `end_method=` | The last node of a chain |
|---|---|
| `"parent"`, the default | takes the axes of the node above it in the list |
| `"child"` | aims at its children, listed or not, as `aim_method` picks, as Maya's Orient Joint aims a joint; with no child it keeps its world |
| `"world"` | takes the world's axes |
| `"keep"` | keeps its world |

A child left out of the list keeps its world, as Maya keeps it: a joint's
`translate` and `joint_orient` take the turn and its `rotate` stays, a
transform's `translate` and `rotate` take it. With `world_space=False`
it keeps its channels instead and moves with the node it hangs from, as
`set_parent(world_space=False)` keeps them.

```python
arm = make_arm()
arm.match("arm*").orient_chain(                            # -oj xyz -sao yup
    up_axis    = "y",
    up_method  = "vector",
    up_vector  = (0.0, 1.0, 0.0),
    end_method = "child",
)
x  = arm["arm2"].world_matrix[0, :3]                       # arm2 aims at the hand
to = arm["hand"].world_matrix[3, :3] - arm["arm2"].world_matrix[3, :3]
assert np.isclose(x @ to, np.linalg.norm(x) * np.linalg.norm(to))

arm     = make_arm()
twisted = arm["twist"].translate
arm.match("arm*").orient_chain(world_space=False)         # the twist keeps its channels
assert np.allclose(arm["twist"].translate, twisted)
```

A wrist aims between its five fingers with `aim_method="mean"`, the
thumb counting as one branch among five:

```python
wrist = HierarchyData([
    TransformData(name, node_type="joint", translate=place)
    for name, place in (
        ("wrist", (0.0, 0.0, 0.0)),
        ("thumb", (2.0, -1.0, 2.5)),
        ("index", (8.0, 0.0, 1.5)),
        ("middle", (8.5, 0.0, 0.5)),
        ("ring", (8.2, 0.0, -0.5)),
        ("pinky", (7.5, 0.0, -1.5)),
    )
])
fingers = ["thumb", "index", "middle", "ring", "pinky"]
for finger in fingers:
    wrist[finger].set_parent("wrist")
wrist.orient_chain(aim_method="mean", up_axis="z")

between = wrist[fingers].world_matrix[:, 3, :3].mean(axis=0)   # the wrist sits at the origin
x       = wrist["wrist"].world_matrix[0, :3]
assert np.isclose(x @ between, np.linalg.norm(x) * np.linalg.norm(between))
```

Each node aims at its nearest descendant in the list, so the twist under
`arm0` is passed over; at a branch, as `aim_method` picks; past a node
sitting on it. A node bending less than 0.1°, about 1 mm over a 50 cm
bone, counts as straight: the noise of joints placed in a line by hand,
where a pre-bend is a degree or more. Where the rule gives no direction
across a bone, a straight chain, a pole on its line, a vector along the
bone or a mean-aimed node with nothing listed above it, the node turns
the shortest way from its parent's axes, as Maya's does. Held
to Maya 2025's Orient Joint on 54 chains to 2e-13, every order and
secondary orientation, joints left out included. A joint posed with a
`rotate` is oriented all the same, its pose folded into `joint_orient`,
where Maya's Orient Joint skips it. A node turned with an uneven scale
raises `ValueError`, a transform as much as a joint, since its children
would shear, and the nodes of a clip raise `TypeError`: orient the rig
before making the clip. Nothing moves before it raises.

A mirror stays on the axes the swap puts it on, whether or not the node
holds shear: the split's signs go back, `S · Sh · Q` being `S D`, `D Sh D`,
`D Q` for any `D` of ±1. So a frame holding a noise shear reads as the
frames around it, one holding a keyed shear keeps their mirror, and a list
reads as one node at a time on every channel, not only on its worlds. The
matrix setters still put a mirror on `scale_z`, as Maya's split does.

```python
m          = make_chain(("m0", "m1"))
m[0].scale = (1.0, 2.0, -3.0)
m[0].shear = (0.5, -0.25, 0.75)
m[0].swapaxes(1, 2)
assert m[0].scale[1] < 0.0 < m[0].scale[2]      # the mirror went to y with z
```

### Rename

```python
j.add_prefix("L_")
j.add_suffix("_JNT")
assert j.name == ["L_j0_JNT", "L_j1_JNT"]
```

Both leave a namespace in front: `add_prefix("L_")` turns `ABC_RIG:SK:root`
into `ABC_RIG:SK:L_root`.

### Namespaces

A skeleton serialized out of Maya keeps its namespaces in every name.
`strip_namespace()` removes them all. Given a namespace path it removes just
that one, and what was inside it moves up one level, as when Maya deletes a
namespace.

```python
ns = make_chain(("ABC_RIG:SK:root", "ABC_RIG:SK:spine"))
ns.append(TransformData("ABC_RIG:ctrl"))
assert ns.namespace == ["ABC_RIG:SK", "ABC_RIG:SK", "ABC_RIG"]

ns.strip_namespace("ABC_RIG:SK")
assert ns.name == ["ABC_RIG:root", "ABC_RIG:spine", "ABC_RIG:ctrl"]
ns.strip_namespace()
assert ns.name == ["root", "spine", "ctrl"]
```

A rename that would give two nodes the same name raises `ValueError` and
renames nothing. Every named data type and list has the same method: a skin
strips its influences with its name, so strip the rig first, then the skins
and meshes read from the same file.

`cgmath.hierarchy.load` / `load_fbx` / `load_glb` read a file's hierarchy
(names as in the file), like the other modules' loaders. An fbx or glb
gives a `HierarchyData`, and so does a cgmath file, whatever class saved
it: a saved clip is loaded with `ClipData.load`.

### User attributes

User defined attributes read and set like the built-in ones. A value is
converted to the attribute's type, and one that does not fit raises.

```python
hero = make_chain(("root", "hip"))
hero["root"].add_user_attribute("heroHeight", 1.8)
hero["root"].heroHeight = 3.1416
assert hero["root"].user_defined_attributes["heroHeight"]["value"] == 3.1416

assert hero.heroHeight == [3.1416, None]
hero.heroHeight = 2
assert hero.heroHeight == [2.0, None]
```

A name the class has -- a method such as `copy`, a read-only property such
as `parent_name` -- is never a user attribute: assigning to it raises, on a
node and on a list, as assigning a private name the class does not declare
does.

A list gives one value per node, `None` where a node has none, and a write
goes to every node that has the attribute. A compound attribute reads as an
array when its children are all numbers, and an enum takes a field name or
its number. Assigning to a name no node has raises; `add_user_attribute`
creates one. It refuses a name a built-in has, Maya's short names
included, `tx` or `wm`: see [Maya's short names](#mayas-short-names) for a
file that carries one.

---

## Views and `TransformList`

A selection is a **view**: it holds no value of its own, and a write to
it reaches its owner. Slicing, fancy indexing, `match()` and the query
methods all return one. `view.is_view` is True and `view.owner` is the
hierarchy or clip it is taken from.

| Pick | It is |
|---|---|
| `rig[1:]`, `rig[[0, 2]]`, a mask, `rig.match("*n*")` | a `HierarchyData` view: those nodes |
| `rig[0]`, `rig["hip"]` | the `TransformData` itself |
| `clip[1:]`, `clip[["hip", "knee"]]`, `clip.match("k*")` | a `ClipData` view: those nodes, every frame |
| `clip.frames[2:5]` | a `ClipData` view: every node, those frames |
| `clip.frames[2]`, `clip.at(n)` on a row | a `HierarchyData` view: the pose of one frame, live |
| `clip["hip"]`, `clip[0]` | that node on every frame, a view too, not a `TransformData` |
| `clip.frames[2]["hip"]`, `clip["hip"].frames[2]` | a `TransformData`: one node on one frame, live |

A view of a hierarchy holds the very nodes its owner holds, and they
still point at their real hierarchy, so `get_parent`, `world_matrix` and
`index` keep answering about the whole rig. A view of a view views the
owner.

```python
rig = make_chain(("root", "hip", "knee", "ankle"))

rig[0]                       # TransformData -- a plain int gives the node
rig["hip"]                   # TransformData -- by name
rig[1:]                      # a view: a HierarchyData whose owner is rig
rig[[0, 2]]                  # a view (fancy index)
rig[np.array([True, False, True, False])]   # a view (boolean mask)
rig.match("*n*")                # a view (fnmatch)
rig.match("hip", exclude=True)  # everything but hip
rig.match("HIP", exact=False)   # case insensitive

view = rig[1:]
assert isinstance(view, HierarchyData) and view.is_view and view.owner is rig   # a view, of its owner's class
assert view.name == ["hip", "knee", "ankle"]
assert view[0].get_parent().name == "root"   # still resolves against the rig
```

A clip is picked along two axes: `clip[...]` picks nodes and
`clip.frames[...]` picks frames. A pick of several nodes, or of several
frames, is a `ClipData` view. One frame is its pose, a `HierarchyData`
view that stays live: a channel read through it is that frame's value,
and a write through it lands in the clip, on that frame alone. One node
is that node on every frame: a view of the clip, not a `TransformData`.
A pick of the nodes of a frame's pose is a view of that pose.

```python
clip = ClipData(rig, frames=5)

legs = clip[1:]                              # a ClipData view: three nodes, every frame
assert isinstance(legs, ClipData) and legs.is_view and legs.owner is clip
legs.translate.shape                         # (5, 3, 3)
span = clip.frames[0:2]                      # a ClipData view: every node, two frames
assert isinstance(span, ClipData) and span.is_view and span.owner is clip
span.translate.shape                         # (2, 4, 3)
pose = clip.frames[2]                        # a HierarchyData view: the pose of frame 2, live
assert isinstance(pose, HierarchyData) and pose.is_view and pose.owner is clip
pose.translate.shape                         # (4, 3)
hip = clip["hip"]                            # one node on every frame
assert hip.is_view and hip.owner is clip and not isinstance(hip, TransformData)
hip.translate.shape                          # (5, 3)

pose["hip"].translate_x = 5.0                # a write through a view lands in the clip, on frame 2
assert hip.translate_x.tolist() == [0.0, 0.0, 5.0, 0.0, 0.0]
```

A `TransformList` is the list you build by hand, of any nodes: of one
rig, of two, or of none. It claims nothing and is a view of nothing
(`is_view` False, `owner` None); a selection of one is a `TransformList`.
It holds `TransformData` nodes, a rig's or those of a frame's pose. One
node of a clip, `clip["hip"]`, is not one: several are picked on the
clip, `clip[["hip", "ankle"]]`.

```python
picked = TransformList([rig["hip"], rig["ankle"]])
assert picked.name == ["hip", "ankle"]
assert picked[0].index == 1                  # index is still the rig's
assert type(picked[0:1]) is TransformList and not picked.is_view
```

`copy()` detaches. On a view it returns an object that owns what it
holds: a `HierarchyData` of a hierarchy's view or of a frame's pose, a
`ClipData` of a clip's view, with every frame the view covers. Parent
references that pointed outside the selection are cleared. Saving,
pickling or deep-copying a view gives the same. A view of nodes holds
them as a list built by hand does: appending a node to it, or popping
one, changes the selection and never the owner; the pose of a frame
refuses both. An object two of its nodes hold, a mesh two Objects
instance, stays one object.

```python
detached = rig[1:].copy()
assert isinstance(detached, HierarchyData)
assert detached[0].get_parent() is None      # 'root' was left behind

saved = HierarchyData.load(rig[1:].save(os.path.join(WORKDIR, "view.json")))
assert type(saved) is HierarchyData and saved[0].get_parent() is None

own = clip.frames[2].copy()                  # a HierarchyData of its own
assert type(own) is HierarchyData and not own.is_view and own.owner is None
own["hip"].translate_x = 9.0                 # the clip is left alone
assert clip.frames[2]["hip"].translate_x == 5.0
cut = clip[1:].copy()                        # a ClipData of its own: three nodes, five frames
assert type(cut) is ClipData and not cut.is_view and cut.frame_count == 5
assert cut["hip"].get_parent() is None       # 'root' was left behind
```

---

## Vectorized channels

Every channel settable on a node is settable on a list, and every getter
comes back stacked.

```python
rig = make_chain(("root", "hip", "knee", "ankle"))

rig.translate                # (4, 3)
rig.rotate                   # (4, 3)
rig.scale                    # (4, 3)
rig.matrix                   # (4, 4, 4)
rig.world_matrix             # (4, 4, 4)
rig.quaternion               # (4, 4)
rig.name                     # list[str]
rig.uuid                     # list[str]
rig.node_type                # list[str]
rig.indices                  # (4,) position of each node in its owner
rig.rotate_axes              # list[str]
rig.unique_name              # (4,) bool
```

Writes either broadcast one value or take one row per node.

```python
rig.rotate_y = 15.0                              # broadcast
assert np.allclose(rig.rotate_y, 15.0)

rig[1:].rotate_y = [10.0, 20.0, 30.0]            # one per node in the view
assert np.allclose(rig.rotate_y, [15.0, 10.0, 20.0, 30.0])

rig.scale                    = 2.0
rig.translate                = np.zeros((4, 3))
rig.rotate_order             = 2
rig.visibility               = False
rig.radius                   = 0.5
rig.draw_style               = 1
rig.segment_scale_compensate = False
rig.joint_orient             = np.zeros((4, 3))
rig.rotate_axis              = np.zeros((4, 3))
```

Matrix writes are applied parent-first, so the result does not depend on
the order the view happens to be in.

```python
rig    = make_chain()
target = rig.world_matrix.copy()
target[:, 3, 1] += 4.0

shuffled              = rig[[2, 0, 1]]
shuffled.world_matrix = target[[2, 0, 1]]
assert np.allclose(rig.world_matrix, target)
```

Read-only list properties: `name`, `uuid`, `indices`,
`rotate_axes`, `unique_name`, `parent_scale_inverse`, and the seven factor
matrices (`scale_matrix`, `shear_matrix`, `rotate_axis_matrix`,
`rotate_matrix`, `joint_orient_matrix`, `parent_scale_inverse_matrix`,
`translate_matrix`).

```python
rig.scale_matrix.shape                 # (3, 4, 4)
rig.parent_scale_inverse.shape         # (3, 3)
```

---

## Vectorized queries and edits

```python
rig = make_chain(("root", "hip", "knee", "ankle"))

rig.get_roots().name                   # ['root']
rig.get_parents()                      # array([-1,  0,  1,  2]) parent indices, -1 at a root
                                       # or for a parent the hierarchy does not hold
rig.get_parent_matrix().shape          # (4, 4, 4)
rig[:2].get_children().name            # ['hip', 'knee']  (deduplicated)
rig[:2].get_branch().name              # ['root', 'hip', 'knee', 'ankle']
len(rig.to_attributes())               # 4 dicts
```

The node edits all have a list form.

A selection is reparented the way one node at a time would do it --
every node to the world, then each under the parent, a name resolved once
the first pass has moved them -- in one pass over the rig, however many
nodes it holds.

```python
rig.match("knee", "ankle").set_parent("root")     # reparent a selection
rig.add_prefix("c_")
rig.add_suffix("_jnt")
rig.set_rotate_to_joint_orient()
rig.set_joint_orient_to_rotate()
rig.swapaxes(0, 2)           # every node solved at once
rig.set_rotate_order("zyx")  # one order for all, or one per node

other = make_chain(("a", "b", "c", "d"), step=(0.0, 7.0, 0.0))
rig.match_translate(other)         # pairs positionally, 1:1
rig.match_rotate([0.0, 0.0, 0.0])  # or broadcasts one value
rig.match_matrix(other[0])         # or one node onto all of them
```

`aim_at` on a list takes one target and one up for every node, or one
each. A node turns after every listed node whose turn moves it, its target
or its up node, so a chain aimed at one goal lands every joint on it,
whatever order the list holds them in; a loop of targets raises.

```python
rig = make_chain(("root", "hip", "knee", "ankle"))
rig.append(TransformData("goal", translate=(9.0, 20.0, 4.0)))
rig[["ankle", "knee", "hip"]].aim_at("goal")                # the hip turns first
rig[["hip", "knee"]].aim_at([(0.0, 0.0, 9.0), "goal"], up=[None, (0.0, 0.0, 1.0)])
```

`match_*` on a list solves parent-first too, and raises when a
per-node operand is the wrong length.

```python
try:
    rig[1:].match_translate(other)     # 3 nodes, 4 operands
except ValueError as error:
    print(error)                       # expected 3 nodes to match against, got 4
```

---

## `HierarchyData` — ownership

`HierarchyData` is the owning container. `append` / `insert` claim a
node (detaching it from any previous owner), `pop` releases it.

```python
rig  = HierarchyData()
node = TransformData("solo", node_type="joint")
assert node.uuid is None

rig.append(node)
assert node.uuid is not None           # append assigns one
assert node in rig and "solo" in rig
assert rig.index("solo") == 0

rig.insert(0, TransformData("first"))
assert rig.name == ["first", "solo"]
```

A node lives in exactly one hierarchy at a time.

```python
other = HierarchyData()
other.append(node)                     # moves it out of `rig`
assert node not in rig and node in other
assert len(rig) == 1
```

`pop` clears the back-pointer and re-roots the orphans it leaves behind.

```python
rig = make_chain()
hip = rig.pop(1)
assert rig.name == ["root", "knee"]
assert rig["knee"].get_parent() is None        # its parent left
rig.insert(1, hip)                             # take it back
```

Whole-list ops come from the sequence protocol: `extend`, `remove`,
`clear`, `count`, `reverse`, `sort` (by name by default), `len`,
iteration, `in`.

```python
built = HierarchyData()
built.extend([TransformData("b"), TransformData("a")])
built.sort()
assert built.name == ["a", "b"]
built.reverse()
built.remove(built["a"])
built.clear()
assert len(built) == 0
```

Construct from an iterable, or with `from_dict` from a dict of node dicts
keyed by uuid (what the fbx and glb readers build). A `parent_uuid` must be
a real uuid — `generate_uuid()` mints them, `validate_uuid()` checks them,
and anything that fails that check raises.

```python
from cgmath.hierarchy import generate_uuid, validate_uuid

root_id, hip_id = generate_uuid(), generate_uuid()
assert validate_uuid(root_id) and not validate_uuid("R")

rig = HierarchyData([
    TransformData("root", uuid=root_id, node_type="joint"),
    TransformData("hip", uuid=hip_id, parent_uuid=root_id, node_type="joint",
                  translate=(0.0, 10.0, 0.0)),
])
assert rig["hip"].get_parent().name == "root"
assert rig["root"].get_children().name == ["hip"]

rig = HierarchyData.from_dict({
    root_id: {"name": "root", "uuid": root_id},
    hip_id: {"name": "hip", "uuid": hip_id, "parent_uuid": root_id,
             "translate": [0.0, 10.0, 0.0]},
})
assert np.allclose(rig["hip"].world_matrix[3, :3], [0.0, 10.0, 0.0])
```

---

## Pose algebra

`a - b` is the per-joint **frame offset** that turns `b` into `a`, and
`(a - b) + b == a`. Because the delta is fixed to the bone rather than
to a pose, it re-poses `b` at *any* pose — which is what makes it a
retargeting operator, not just a subtraction.

```python
a         = make_chain()
b         = make_chain()
b.rotate  = np.array([[5.0, 0.0, 0.0]] * 3)

delta     = a - b                                   # HierarchyData
recovered = delta + b
assert np.allclose(recovered.world_matrix, a.world_matrix, atol=1e-6)
```

The methods are the full form, and the receiver flips: `delta + rig` is
spelled `rig.add_delta(delta)`.

```python
delta     = a.get_delta(b)      # a - b
recovered = b.add_delta(delta)  # delta + b
assert np.allclose(recovered.world_matrix, a.world_matrix, atol=1e-6)
```

| Argument | Values | Meaning |
|---|---|---|
| `by` | `"index"` (default) | pair on position; names ignored; same count, order and parenting required |
| | `"name"` | pair on the intersection of the two name sets; allows a partial delta |
| `translate` | `True` (default) | the delta carries a world-space position difference |
| | `False` | orientation only; the result keeps its own bone offsets, so proportions survive |

Shear is additive, as scale is: a delta holds `self - other`, on every
node, joints included, and `add_delta` gives it back. A world that shears
gives its orientation by Maya's split, so the round trip lands on `a` on a
rig holding no shear whose worlds shear too. It stays off on a compensated
node under an uneven parent, and with a mirror on a node or above it.

`get_delta` always returns an owning container, even off a view.

```python
delta = a[1:].get_delta(b[1:])
assert isinstance(delta, HierarchyData) and len(delta) == 2
```

Orientation-only retargeting between rigs of different proportions:

```python
source       = make_chain(("a", "b", "c"), step=(0.0, 10.0, 0.0))
other        = make_chain(("a", "b", "c"), step=(0.0, 11.0, 0.0))
posed        = make_chain(("a", "b", "c"), step=(0.0, 11.0, 0.0))
posed.rotate = np.array([[0.0, 0.0, 20.0], [0.0, 0.0, -35.0], [0.0, 0.0, 0.0]])

delta  = source.get_delta(other, translate=False)
result = posed.add_delta(delta, translate=False)

positions = np.array([n.world_matrix[3, :3] for n in result])
assert np.allclose(np.linalg.norm(np.diff(positions, axis=0), axis=1), 10.0)
```

Let the root keep the animation's world position:

```python
result[0].match_translate(posed[0])
```

Pairing by name lets the delta cover only part of a skeleton.

```python
whole       = make_chain(("root", "hip", "knee"))
part        = HierarchyData([n.copy() for n in whole[1:]])
part.rotate = np.array([[3.0, 0.0, 0.0]] * 2)

delta = whole.get_delta(part, by="name")
assert delta.name == ["root", "hip", "knee"]    # unpaired nodes pass through
```

Pairing errors are loud rather than silent.

```python
for args, kwargs in (((make_chain(("x",)),), {}),                  # length
                     ((make_chain(("p", "q", "r")),), {"by": "name"}),  # names
                     ((make_chain(),), {"by": "uuid"})):           # bad mode
    try:
        whole.get_delta(*args, **kwargs)
    except ValueError as error:
        print(type(error).__name__, str(error)[:40])
```

---

## `ClipData` — construction

A `ClipData` is a rig over `F` frames: one table of values, nodes by
frames. It is not a `HierarchyData`: a clip is not a pose, and it has no
current frame. A member read on it covers every frame. It **copies** the
rig it is built from, so the caller's rig is left alone.

```python
rig  = make_chain()
clip = ClipData(rig, frames=5, start_frame=1001, fps=30.0)

clip.frame_count            # 5
clip.start_frame            # 1001
clip.end_frame              # 1005  (start_frame + frame_count - 1)
clip.fps                    # 30.0
len(clip)         # 3     -- nodes
len(clip.frames)  # 5     -- frames
clip.translate.shape        # (5, 3, 3) -- every frame
assert len(rig) == 3        # the source rig is untouched
assert not isinstance(clip, HierarchyData)
```

Every frame starts on the rest pose. Without `frames=` the clip holds no
frame (`frame_count == 0`): its names and parenting read, and a channel
read raises `ValueError`. `frames=` also takes the frame numbers
themselves, `frames=[0, 8, 24]`, a row on each: see
[Frame numbers and the time between](#frame-numbers-and-the-time-between).

```python
empty = ClipData(rig)
assert empty.frame_count == 0 and empty.name == ["root", "hip", "knee"]
```

From a sequence of poses:

```python
poses = []
for i in range(3):
    pose        = rig.copy()
    pose.rotate = np.full((3, 3), float(i) * 10.0)
    poses.append(pose)

built = ClipData.from_poses(poses, start_frame=0, fps=24.0)
assert built.frame_count == 3
assert np.allclose(built.rotate[:, 0, 0], [0.0, 10.0, 20.0])
```

A clip is built from one pose. One frame of another clip is a pose,
`ClipData(other.frames[i], frames=n)`; a clip given whole raises
`TypeError`, and `other.copy()` copies one.

`start_frame` and `fps` are writable; `end_frame` and `frame_count`
follow the blocks. `fps` relabels the frames and moves no row:
`resample(fps)` reads the clip again at another rate.

```python
built.start_frame = 100
built.fps         = 25.0
assert built.end_frame == 102
```

---

## Frames as poses

`clip.frames[i]` is the pose of frame `i`: a `HierarchyData` that is a
view of the clip, live. Each framed channel is one dense `(F, N, 3)`
block and the pose reads and writes row `i` of it, so a channel read
through the pose is that frame's value and a write lands on that frame
alone — no copy, nothing to flush. Two frames can be held at once.

```python
clip = ClipData(make_chain(), frames=4)

pose = clip.frames[2]                          # the pose of frame 2
assert isinstance(pose, HierarchyData) and pose.is_view and pose.owner is clip
pose.translate.shape                           # (3, 3)
pose.translate = np.full((3, 3), 7.0)          # writes frame 2 only
assert np.allclose(clip.translate[2], 7.0)
assert not np.allclose(clip.translate[0], 7.0)

last                  = clip.frames[-1]  # negative indexes from the end
last["knee"].rotate_z = 45.0             # per-node write, frame 3
assert clip["knee"].rotate_z.tolist() == [0.0, 0.0, 0.0, 45.0]
assert np.allclose(pose.translate, 7.0)        # frame 2, still held
```

`clip.at(n)` is the pose at frame number `n`: on a row that same live
pose, past either end the end row, and between two rows a pose of its
own, read between them (see
[Frame numbers and the time between](#frame-numbers-and-the-time-between)).
Iterating `clip.frames` gives each pose in turn. `copy()` gives a
`HierarchyData` that owns its nodes.

```python
clip.start_frame = 1001
assert np.allclose(clip.at(1003).translate, 7.0)       # frame number 1003 is frame 2
assert clip.at(5000)["knee"].rotate_z == 45.0          # past the end: the last frame

for pose in clip.frames:                       # each pose in turn
    pose["root"].translate_x = 1.0
assert clip["root"].translate_x.tolist() == [1.0, 1.0, 1.0, 1.0]
```

Framed channels: `scale`, `rotate`, `translate`, `rotate_axis`,
`joint_orient`, `shear` (`ClipData.FRAMED_CHANNELS`); `visibility` is
held frame by frame too. Everything else — names, uuids, parenting,
`rotate_order`, `segment_scale_compensate`, `radius`, `draw_style` — is
structural and shared by every frame. It is read and set on the clip, a
pick of its nodes or one node, and a pose held follows. Set through the
pose of one frame it raises, naming the clip.

```python
pose                      = clip.frames[0]
clip["knee"].rotate_order = 3
assert pose["knee"].rotate_order == 3          # structural, not keyed: the pose held follows

try:
    pose["knee"].rotate_order = 2
except AttributeError as error:
    print(error)                               # rotate_order changes what every frame of a clip shares: ...
```

Out-of-range frames raise, and so does `clip.frame`: a clip has no
current frame.

```python
try:
    clip.frames[99]
except IndexError as error:
    print(error)                               # frame 99 out of range for 4 frames
```

---

## The frame axis

A clip has two axes. `clip[...]` picks nodes and `clip.frames[...]` picks
frames, an index or a slice, and the two combine in either order. Picking
several keeps the class; picking one drops that axis. A member read on
the clip, or on a pick of it, covers every frame it holds.

| You hold | It is | `translate` reads |
|---|---|---|
| `clip` | `ClipData` | `(F, N, 3)` |
| `clip[1:3]`, `clip[[0, 2]]`, `clip[["a", "b"]]`, `clip.match("L_*")` | `ClipData`, a view: those nodes, every frame | `(F, n, 3)` |
| `clip["hips"]`, `clip[0]` | one node on every frame, not a `TransformData` | `(F, 3)` |
| `clip.frames[10:20]` | `ClipData`, a view: every node, those 10 frames | `(10, N, 3)` |
| `clip.frames[12]` | `HierarchyData`, a view: the pose of frame 12, live | `(N, 3)` |
| `clip.at(1013)` | the same, by frame number; between two rows, `clip.at(1013.5)`, a `HierarchyData` of its own | `(N, 3)` |
| `clip.frames[12]["hips"]`, `clip["hips"].frames[12]` | `TransformData`: one node on one frame, live | `(3,)` |

| Expression | Result |
|---|---|
| `clip.translate` | `(F, N, 3)` block, **read only** |
| `clip.translate = values` | write the whole block |
| `clip.translate_y` | `(F, N)` one component, a copy |
| `clip.rotate_order`, `clip.name` | what every frame shares, one value a node |
| `clip.frames[12] = pose` | writes one pose |
| `clip.frames[10:20] = other` | pastes a clip or a pose into the range |
| `clip.frames[10:20].copy()` | a 10-frame clip of its own, cut out of the range |
| `clip.frame_numbers` | `(F,)` the frame each row sits on, **read only**: `start_frame + i` unless set |
| `clip.times` | `(F,)` seconds, `frame_numbers / fps` |
| `len(clip)`, `len(clip.frames)` | `N`, `F` |
| `iter(clip)` | each node on every frame |
| `iter(clip.frames)` | each frame's pose in turn |
| `clip.frames.translate` | `clip.translate`: a member read or written on `clip.frames` is the clip's own |
| `clip.frames["hips"]`, `clip.frames[["a", "b"]]`, `clip.frames.match("L_*")` | raise `TypeError`: nodes are picked on the clip, `clip["hips"]`, `clip[["a", "b"]]`, `clip.match("L_*")` |
| `clip.frame` | raises `AttributeError`: a clip has no current frame |

### Whole blocks

```python
clip = ClipData(make_chain(), frames=6, start_frame=0, fps=24.0)

clip.translate.shape                            # (6, 3, 3)
clip.scale     = 2.0                            # broadcast
clip.translate = np.arange(6 * 3 * 3, dtype=float).reshape(6, 3, 3)
assert np.allclose(clip.translate[5, 2], [51.0, 52.0, 53.0])
assert np.allclose(clip.times, np.arange(6) / 24.0)
assert np.array_equal(clip.frames.translate, clip.translate)   # clip.frames reads the clip's own
```

Block reads are read-only views, so `+=` on one raises. Take a copy, or
go through a component accessor (which returns a copy).

```python
block = np.array(clip.rotate)                   # copy
block[:, 0, 1] += 5.0
clip.rotate = block                             # write it back

clip.rotate_y += 5.0                            # components work in place
```

### Components

Each framed channel has `_x`, `_y`, `_z`, shear `_xy`, `_xz`, `_yz`,
shaped `(F, N)`. A read is a copy, a new array every time: `+=` works on
it whatever the clip and the pick, one frame of one node included, and
writing into it changes nothing until it is assigned back.

```python
clip.translate_y.shape                          # (6, 3)
clip.translate_y = np.zeros((6, 3))
assert np.allclose(clip.translate[..., 1], 0.0)

one = ClipData(make_chain(), frames=1)
one["knee"].rotate_y += 5.0                     # one frame of one node
assert one["knee"].rotate_y.tolist() == [5.0]   # (1,): one value a frame
```

### Scoping to nodes

A node is picked on the clip, and the pick covers **every** frame at
once. One node has no node axis: a channel reads one row a frame,
`(F, 3)`, whether or not a key moves it, a component `(F,)`; the
evaluated values read one a frame, `world_matrix`, `matrix` and
`parent_matrix` `(F, 4, 4)`, `quaternion` `(F, 4)`, `visibility` `(F,)`.
A write takes one value for every frame or one a frame. A pick of
several nodes keeps the node axis. `clip["knee"].keyed` tells an
animated node from a constant one, and `clip.keyed` reads one bool a
node.

```python
clip["knee"].translate.shape                    # (6, 3): one row a frame
clip["knee"].translate = np.zeros((6, 3))       # one a frame; (3,) is one value for every frame
clip["knee"].translate_y.shape                  # (6,)
clip["knee"].translate_y = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
assert np.allclose(clip.translate[:, 2, 1], np.arange(6.0))
clip["knee"].world_matrix.shape                 # (6, 4, 4)
clip["knee"].world_matrix = clip["knee"].world_matrix   # (F, 4, 4) writes frame for frame
clip[["root", "knee"]].rotate.shape             # (6, 2, 3)
clip[["root", "knee"]].world_matrix.shape       # (6, 2, 4, 4)
clip[[0, 2]].rotate.shape                       # (6, 2, 3) -- indices too
clip[["root", "knee"]][[1]].rotate.shape        # (6, 1, 3): a pick narrows among its own nodes, place 1 is the knee

before = np.array(clip.rotate_y)
clip.match("k*").rotate_y += 5.0                # every frame of every match
assert np.allclose(clip.rotate_y[:, 2], before[:, 2] + 5.0)
assert np.allclose(clip.rotate_y[:, 0], before[:, 0])   # others untouched
```

One node of a clip is that node on every frame, not a `TransformData`.
One node on one frame is a `TransformData`: `clip.frames[i]["knee"]`, or
`clip["knee"].frames[i]`, live as the pose of that frame is.

```python
knee = clip.frames[3]["knee"]                   # one node on one frame
assert isinstance(knee, TransformData) and not isinstance(clip["knee"], TransformData)
knee.translate.shape                            # (3,)
knee.rotate_x = 30.0                            # frame 3 alone
assert clip["knee"].rotate_x.tolist() == [0.0, 0.0, 0.0, 30.0, 0.0, 0.0]
assert clip["knee"].frames[3].rotate_x == 30.0
```

A pick of a clip's nodes is a `ClipData` that is a view, and keeps the
clip's frames: `frame_count`, `start_frame`, `end_frame`,
`frame_numbers`, `fps` and `take` are the clip's, and so is the way it
reads between its rows; `keyed` reads the clip's for its nodes, and
`copy()`, a save and a pickle give a `ClipData` of those nodes with
every frame, which owns what it holds. `view - pose` and
`view.add_delta(delta)` cover every frame too, and return a new clip.

A name or a place given to a view is one of the view's: `view[[0]]` is
its first node, and a node it leaves out raises. `view.frames[i]` is the
pose of frame `i` over the view's nodes, and `view.frames[a:b]` a view
of those nodes over those frames, its owner the clip. `fps`, `take`,
`start_frame`, `frame_numbers`, `interpolation`, `rotate_interpolation`
and the two infinities are set on the clip itself: a view refuses them. It also
refuses a pose written to a frame of a pick of nodes, and `-=` / `+=`
solved in place: both go through the clip itself.

```python
legs = clip.match("k*")                         # a ClipData, view of clip
assert legs.is_view and legs.owner is clip and legs.frame_count == 6
legs.translate_x = np.asarray(legs.translate_x) + 1.0   # every frame, in the clip
assert np.allclose(clip["knee"].translate_x, 1.0)
assert np.allclose(legs[[0]].translate_x[:, 0], 1.0)   # place 0 of the view: the knee, not the clip's root
cut = legs.copy()                               # a ClipData of its own: the knee, six frames
assert type(cut) is ClipData and not cut.is_view and cut.frame_count == 6
part = legs.frames[1:3]                         # frames 1 and 2 of the knee, a view of clip
assert part.is_view and part.owner is clip and part.frame_count == 2
part.translate.shape                            # (2, 1, 3)
legs.frames[2].translate.shape                  # (1, 3): the knee on frame 2
clip["knee"].translate_x = 0.0                  # the clip, as it was
clip["knee"].rotate_x    = 0.0
```

`clip.frames[...]` takes an index or a slice. A name, a list of nodes or
`match()` given there raises `TypeError`, naming the clip form, and a
pose is not written to a frame of one node.

```python
for call in (lambda: clip.frames["knee"],
             lambda: clip.frames.match("k*"),
             lambda: clip["knee"].frames.__setitem__(0, make_chain())):
    try:
        call()
    except TypeError as error:
        print(error)
```

### Cutting and pasting frames

A slice of the frames is a view: a write through it lands in the clip,
on those frames. `copy()` cuts it out, a clip of its own.

```python
span = clip.frames[2:5]
assert isinstance(span, ClipData) and span.is_view and span.owner is clip
assert span.frame_count == 3 and span.start_frame == 2    # timebase moves with it
span.scale = 3.0                                          # frames 2 to 4, in the clip
assert np.allclose(clip.scale[2:5], 3.0) and np.allclose(clip.scale[:2], 2.0)

cut           = clip.frames[2:5].copy()
cut.translate = np.zeros((3, 3, 3))
assert not np.allclose(clip.translate[2], 0.0)            # a copy is detached

source           = ClipData(make_chain(), frames=2)
source.translate = np.full((2, 3, 3), -1.0)
clip.frames[0:2] = source                                 # paste a clip
assert np.allclose(clip.translate[1], -1.0)

pose             = make_chain()
pose.translate   = np.full((3, 3), 9.0)
clip.frames[4:6] = pose                                   # or fill with one pose
assert np.allclose(clip.translate[5], 9.0)
```

A paste copies the source's frames across whole, nodes paired by
position, and leaves the source as it was; a clip pasted into itself
reads every frame first, so `clip.frames[::-1] = clip` plays it
backwards. A pose is read once and repeated down the range. One frame
takes one pose, `clip.frames[2] = other.frames[i]`: a clip given there
raises `TypeError`.

Pasting a clip of the wrong length raises.

```python
try:
    clip.frames[0:4] = source                             # 4 selected, 2 supplied
except ValueError as error:
    print(error)                                          # 4 frames selected, 2 supplied
```

---

## Frame numbers and the time between

Every row of a clip sits on a frame number. A clip built from a count
holds a row on every whole frame from `start_frame`: that stays the
default, and nothing below costs it anything. `frames=` also takes the
numbers themselves, rising, whole or not, and the clip then holds a row
on each of them alone.

```python
rig  = make_chain()
keys = ClipData(rig, frames=[0, 8, 24], fps=24.0)      # three rows over one second

keys.frame_count            # 3
keys.frame_numbers          # array([ 0.,  8., 24.]) -- read only
keys.start_frame            # 0
keys.end_frame              # 24
keys.times                  # array([0., 0.33333333, 1.]) -- frame_numbers / fps
keys.translate.shape        # (3, 3, 3): rows by nodes, as on any clip

keys["knee"].rotate_z = [0.0, 80.0, 0.0]               # written row by row, as on any clip
```

`clip.frame_numbers = [...]` puts the rows on other frames, one number a
row, and `None` puts them back on whole frames from `start_frame`;
`start_frame = n` moves every row with the first.
`ClipData.from_poses(poses, frames=[...])` takes a number a pose. A pick
of frames keeps each row's number: `clip.frames[::2]` of a row a frame
sits on frames 0, 2, 4.

Between two rows a clip is read, never stored. Four calls read it, and
none of them changes the clip:

| Call | Gives |
|---|---|
| `clip.sample()` | a `ClipData` with a row on every whole frame, from the one at or before the first row to the one at or after the last |
| `clip.sample([10, 10.5, 12])` | a `ClipData` with a row on each of those frames, rising |
| `clip.at(12.4)` | the pose at that frame, a `HierarchyData` of its own; on a row, `clip.at(8)`, the live pose of that row |
| `clip.resample(30.0)` | a `ClipData` at another rate over the same seconds: a row on every whole frame of the new rate, and the two ends where they fall |

```python
whole = keys.sample()                                   # frames 0 to 24, a row on each
assert whole.frame_count == 25 and whole.frame_numbers[4] == 4.0
assert np.allclose(whole["knee"].rotate_z[:9], np.arange(9) * 10.0)   # a straight line from row to row

pose = keys.at(4)                                       # between two rows: a pose of its own
assert not pose.is_view and np.isclose(pose["knee"].rotate[2], 40.0)
assert keys.at(8).is_view and keys.at(8).owner is keys  # on a row: that row, live

film = keys.resample(30.0)                              # the same second at 30 frames a second
assert film.fps == 30.0 and film.end_frame == 30
```

A frame on a row reads that row bit for bit, so the `sample()` of a clip
with a row a frame is the clip. `clip.fps = x` relabels the frames and
moves no row; `resample` is the one that keeps the seconds.

How a clip reads between its rows and past them is the clip's own, five
settings saved with it:

| Setting | Values | Says |
|---|---|---|
| `clip.interpolation` | `"linear"` (default), `"step"` | a straight line from row to row, or the row before held up to the next |
| `clip.rotate_interpolation` | `"euler"` (default), `"quaternion"` | `rotate` axis by axis, as Maya's curves do, or along the shorter arc |
| `clip.pre_infinity`, `clip.post_infinity` | `"constant"` (default), `"linear"`, `"cycle"`, `"cycle_relative"`, `"oscillate"` | what lies before the first row and after the last, as Maya names a curve's infinity |

```python
keys.post_infinity = "cycle"                            # the second plays again and again
assert np.isclose(keys.at(24 + 4)["knee"].rotate[2], 40.0)

keys.interpolation = "step"
assert keys.at(4)["knee"].rotate[2] == 0.0              # the row before, held
keys.interpolation = "linear"
keys.post_infinity = "constant"
```

`visibility` and a user attribute that holds whole numbers, a bool or an
enum hold the row before whatever `interpolation` says, as Maya steps
them. A `"cycle_relative"` adds the rise from the first row to the last
at each turn, and leaves `visibility`, a bool and an enum as they are.
`"linear"` carries the slope of the end rows on, and a step clip has
none to carry. A clip of one row holds it everywhere.

`"euler"` reads each rotate axis along its own straight line, so a row
at 0 and a row at 350 degrees pass through 175. `"quaternion"` turns the
shorter way, through 355: the rows keep their own angles and the frames
between are filtered onto them, in each node's rotate order.

The settings are set on the clip itself: a pick of it reads them and
refuses to set them. A copy, a cut, a delta and a saved file keep them.
A file names only what differs from a row a frame read along straight
lines, so a clip that sets none of this saves as it always did; a cgmath
from before them warns that it skips the names, and reads the rows as
one frame after the other.

`Scene.animate` plays a row a frame: a clip whose rows are set apart is
played through its `sample()`, read once. The fbx writers key each row
on its own frame, with the clip's interpolation and infinity
([formats](../formats/CHEATSHEET.md)). A channel may hold the keys its
rows are baked from as well, tangents and all: the next section.

---

## Curves: the keys behind the rows

A clip holds a row a frame, and that is all it needs. Beside the rows of
a channel it can also hold the keys they are baked from, an
`AnimCurveData`: what Maya holds as an animation curve and an fbx file as
a curve's keys. The rows stay the dense table they always were, so
`clip.rotate` still reads X, Y and Z of every node on every frame at one
glance. The curve is what a read between two rows follows, and what a
bridge to Maya or to an fbx file writes back as keys.

```python
from cgmath.hierarchy import AnimCurveData

rig   = make_chain()
clip  = ClipData(rig, frames=25, fps=24.0)
curve = AnimCurveData([0, 80, 0], [0, 12, 24], tangents="auto")   # values, their frames, Maya's tangent names

clip["knee"].curves["rotate_z"] = curve                 # the channel's rows are baked from it
assert clip.rotate.shape == (25, 3, 3)                  # the table is as dense as ever
assert clip["knee"].rotate_z[12] == 80.0
assert np.isclose(clip.at(5.5)["knee"].rotate_z, curve.evaluate(5.5))   # between two rows: the curve
```

A curve holds, one entry a key, each read and written whole or by slice:

| Field | Holds |
|---|---|
| `values`, `times` | the value and the frame number of each key |
| `in_tangents`, `out_tangents` | each key side's tangent, as Maya names it: `"linear"` (the default), `"flat"`, `"spline"`, `"clamped"`, `"plateau"`, `"auto"`, `"fixed"`, `"step"`, `"stepnext"`, and `"fast"`, `"slow"`, `"autoease"`, `"automix"`, `"autocustom"`, which keep the slope they are given |
| `in_slopes`, `out_slopes` | each side's slope, value per frame: worked out by the tangent's rule, or the one given for a `"fixed"` side |
| `in_weights`, `out_weights` | a weighted curve's handles, their length along time in frames; `None` on a curve that is not weighted |
| `pre_infinity`, `post_infinity` | `"constant"` (the default), `"linear"`, `"cycle"`, `"cycle_relative"`, `"oscillate"` |

`curve.evaluate(frames)` reads it anywhere. The rules are Maya 2025's,
measured: over 71 recorded curves (every tangent, weighted handles, held
keys, the 25 pairs of infinities) a curve plays what Maya plays to
2e-14 of its range.

A channel is named as its property (`rotate_z`, `translate_x`,
`scale_y`, `rotate_axis_x`, `joint_orient_x`, `shear_xy`, `visibility`),
by Maya's short name (`rz`), or, for a user attribute, by its own name
(a child of a double3 by the child's name). `clip.curves` lists them all,
`{uuid: {channel: AnimCurveData}}`, a node found by its uuid, its name
or itself.

The curve and the rows are one thing seen twice, and either may be
written:

| You do | What happens |
|---|---|
| edit the curve: `curve.values[1] = 45`, `curve.times = [...]`, a tangent, an infinity | the channel's rows are baked again |
| write rows that all sit on keys of the channel: `clip.at(12)["knee"].rotate_z = 60` | those keys take the values, the rows between follow, the curve stays valid |
| write a row between two keys | the rows stand as written and the curve steps back: `curve.valid` is False, `curve.mismatch` says why, and every read and bridge takes the rows |
| `clip.rebake()` | every curve bakes its channel's rows again, the curve winning over rows written since; returns how many |
| `clip.clear_curves()` | the curves go, the rows stay |

```python
curve.values[1] = 45.0                                  # the curve edited: the rows follow
assert clip["knee"].rotate_z[12] == 45.0

clip.at(12)["knee"].rotate_z = 60.0                     # a row on a key: the key takes it
assert curve.values[1] == 60.0 and curve.valid

clip.at(5)["knee"].rotate_z = 99.0                      # a row between two keys: the rows stand
assert not curve.valid and "rows play" in curve.mismatch
assert not clip.curves.valid and "rotate_z" in clip.curves.mismatches[clip["knee"].uuid]
assert clip.rebake() == 1 and curve.valid               # the curve wins again
```

No write is refused, on either side. A curve whose own fields disagree,
four values for three times, is not valid either, and bakes again once
they agree.

Between two rows a channel with a valid curve reads the curve
(`sample()`, `at()`, `resample()`); on a row it reads the row, and past
the rows the clip's own `pre_infinity` and `post_infinity`. A curve's
infinities are what a bridge writes with its keys. `visibility` and a
user attribute that holds a whole number take a curve too, and hold of
its value what a Maya plug holds: a bool and a visibility True from a
half up, an enum and an integer the nearest whole number.

```python
rig["root"].add_user_attribute("lit", False, attribute_type="bool")
clip                              = ClipData(rig, frames=25, fps=24.0)
clip["root"].curves["lit"]        = AnimCurveData([0, 1, 0], [0, 10, 20], tangents="step")
clip["knee"].curves["visibility"] = AnimCurveData([1, 0], [0, 12], tangents="step")
assert clip["root"].lit[:, 0].tolist() == [False] * 10 + [True] * 10 + [False] * 5
assert clip.at(11.5)["knee"].visibility is True and clip.at(12)["knee"].visibility is False
```

What an edit of the clip does to its curves:

| Edit | The curves |
|---|---|
| `copy()`, a pick of nodes, a forward cut (`clip.frames[4:20].copy()`), `sample()` | kept, each copy its own |
| `resample(fps)`, `start_frame = n` | kept, their keys moved with the rows |
| a file: `to_dict`, json, npz, pkl, bytes | saved under `"curves"`, a curve that stepped back as one; a clip with none saves as it always did |
| `swapaxes(a, b)` | `scale` and a child's `translate` turn with the axes; the target's `rotate` is solved again, so its curves step back |
| `swapaxes(a, b, swap_rotate_order=True)` | the target's `rotate` curves turn with the axes too and its rotate order follows: nothing is solved, so they stay valid (a child that is no joint still has its `rotate` solved again) |
| any other solve (`world_matrix =`, `set_parent(world_space=True)`, `set_rotate_order`) | a channel whose rows it changed steps back; one it left alone stays valid |
| a backward cut (`clip.frames[::-1]`), pose algebra (`-`, `+`, a delta) | none carried |

```python
half = clip.frames[0:13].copy()
assert half["root"].curves["lit"].valid                 # a cut keeps its curves
film = clip.resample(48.0)
assert film["root"].curves["lit"].times.tolist() == [0.0, 20.0, 40.0]

clip.clear_curves()
assert len(clip.curves) == 0 and clip["root"].lit[10, 0]    # the rows stay
```

The bridges ([formats](../formats/CHEATSHEET.md)): `load_fbx` reads a
file's own keys beside the rows, `save_fbx` writes a valid curve's keys
in place of a key a row, and a bridge to Maya does the same with Maya's
curves. A clip that holds no curve loads, saves and plays as it always
did.

A bridge of your own has two calls. On the way in,
`clip.curves.attach({node: {channel: keys}})` holds the keys the rows
were read off, each `keys` an `AnimCurveData`'s keywords as the host
holds the curve. It never writes a row: a curve is kept only where the
rows already are what it plays, and the answer says which
(`clip[node].curves.attach(channel, keys)` does it for one curve; the
call for many reads them all in one compiled pass, a tenth of the time
for the 660 curves of a 220 joint skeleton). On the way out,
`clip.curves.to_keys()` lists the curves that say all their channel
plays, to write as keys in place of a key a row.

```python
clip["knee"].rotate_z = curve.evaluate(np.arange(25.0))     # rows read off a host, and the keys they came from
keys                  = {"values": curve.values, "times": curve.times, "tangents": "auto"}
kept                  = clip.curves.attach({"knee": {"rotate_z": keys}})
assert kept == {clip["knee"].uuid: {"rotate_z": True}}
assert list(clip.curves.to_keys()) == [clip["knee"].uuid]   # and back out, as keys
```

---

## Batched evaluation

`clip.matrix` and `clip.world_matrix` evaluate every frame at once and
agree exactly with each frame's pose.

```python
clip        = ClipData(make_chain(("root", "hip", "knee", "ankle")), frames=5)
clip.rotate = np.random.default_rng(0).normal(size=(5, 4, 3)) * 20.0

clip.matrix.shape                               # (5, 4, 4, 4) local
clip.world_matrix.shape                         # (5, 4, 4, 4) world

batched = clip.world_matrix
for frame, pose in enumerate(clip.frames):
    assert np.array_equal(batched[frame], pose.world_matrix)
```

A pick of nodes evaluates the same way, narrowed to its columns, and one
node drops the node axis.

```python
clip.match("hip").world_matrix.shape            # (5, 1, 4, 4)
clip["hip"].world_matrix.shape                  # (5, 4, 4)
```

What a node builds from its channels reads the same way, every frame at
once, each equal bit for bit to the node's own read on every frame:

| Read | Every frame |
|---|---|
| `scale_matrix`, `shear_matrix`, `rotate_axis_matrix`, `rotate_matrix`, `joint_orient_matrix`, `translate_matrix` | `(F, N, 4, 4)`, `rotate_matrix` in each node's rotate order |
| `parent_scale_inverse` | `(F, N, 3)`: the parent's scale, ones for a root, whatever `segment_scale_compensate` says |
| `parent_scale_inverse_matrix` | `(F, N, 4, 4)`: identity for a node that does not compensate |
| `parent_matrix`, `get_parent_matrix()` | `(F, N, 4, 4)`: identity for a root, or a parent the clip does not hold |
| `inverse_matrix`, `world_inverse_matrix`, `parent_inverse_matrix` | `(F, N, 4, 4)`: every frame inverted in one call |
| `to_attributes()` | one dict per node, one node its dict: a framed channel as one `[x, y, z]` per frame, anything else as its one value |

```python
parents = clip.parent_matrix
rotates = clip.rotate_matrix
inverse = clip.world_inverse_matrix
for frame, pose in enumerate(clip.frames):
    assert np.array_equal(parents[frame], pose.get_parent_matrix())
    assert np.array_equal(rotates[frame], pose.rotate_matrix)
    assert np.array_equal(inverse[frame], [node.world_inverse_matrix for node in pose])

knee = clip["knee"].to_attributes()
len(knee["rotate"])                             # 5 -- one [x, y, z] per frame
knee["rotateOrder"]                             # 0 -- shared by every frame
assert knee == clip.to_attributes()[2]          # the clip: one dict a node
```

They are reads: assigning one raises `AttributeError`, and so does a
name the clip does not define and no node holds as a user attribute.

```python
try:
    clip.parent_matrix = parents
except AttributeError as error:
    print(type(error).__name__)                 # AttributeError: a read has no setter

try:
    clip.bogus = 1.0
except AttributeError as error:
    print(error)                                # 'ClipData' has no attribute 'bogus' and no node has a user attribute of that name; ...
```

A numeric user attribute is held frame by frame too: a number, a bool, an
enum, a double3 or a float3, whether its spec says `keyable` or not. In
Maya a key or a connection drives either; `keyable` says only what the
channel box shows and what Set Key picks up, and the spec keeps the flag
it has. A row a frame animates the attribute when the rows differ; one
value, or rows all equal, holds it still. Text, arrays and multis are
shared by every frame. `clip.user_channels` lists what the clip animates,
`{uuid: {name: rows}}`, read only, cut to a pick of nodes or of frames:

```python
gauge = ClipData(make_chain(("root", "hip")), frames=3)
gauge["hip"].add_user_attribute("fov", 70.0, attribute_type="float", keyable=False)
gauge["hip"].add_user_attribute("gain", 1.0, attribute_type="float", keyable=False)
gauge["hip"].fov  = [70.0, 72.5, 75.0]  # a row a frame
gauge["hip"].gain = 2.0                 # one value: every frame, held still
gauge["hip"].fov.shape                          # (3, 1)
gauge.frames[1]["hip"].fov                      # 72.5
gauge.at(2)["hip"].fov = 80.0                   # through the pose of one frame: that frame alone
assert gauge["hip"].fov[:, 0].tolist() == [70.0, 72.5, 80.0]
assert gauge.list[1].user_defined_attributes["fov"]["keyable"] is False

animated = gauge.user_channels[gauge["hip"].uuid]
list(animated)                                  # ['fov'] -- gain is held still, so it is left out
assert animated["fov"].shape == (3, 1) and not animated["fov"].flags.writeable
assert gauge.frames[1:].user_channels[gauge["hip"].uuid]["fov"][:, 0].tolist() == [72.5, 80.0]
assert gauge[[0]].user_channels == {}           # root animates none
```

---

## Solving every frame

The pose setters of a clip are solved for every frame at once, on the
clip, a pick of its nodes or one node. Each equals the node setters run
frame by frame on a copy of each pose (world matrices within 1e-9), and
a rotate rebuilt from a matrix then goes through `euler_filter` in each
node's rotate order, frame 0 kept, so the curves carry no 180 or 360
degree steps. Within about 1e-4 degrees of gimbal lock, where
`matrix_to_euler` snaps the angles a rotation reads back as, neither
route holds a world matrix to better than a few 1e-9. The filter keeps
the rotation of each curve to rounding, except on a frame after one
within 1e-6 radians of gimbal lock, which it may turn by up to 2e-6
radians (0.000115 degree): there it shares the outer axes the way
Maya's Euler filter does.

| Write | Takes |
|---|---|
| `clip.world_matrix = W` | `(4, 4)` for every node and frame, `(n, 4, 4)` per node, `(F, n, 4, 4)` frame for frame |
| `clip.matrix = L` | the same, local matrices |
| `clip.quaternion = Q` | `(4,)`, `(n, 4)` or `(F, n, 4)`; reading it gives `(F, n, 4)` |
| `clip.match_matrix(other)` | a clip, frame for frame; a node, a list of nodes or a pose, on every frame |
| `clip.match_translate(other, x=, y=, z=)` | the same, or positions `(3,)`, `(n, 3)`, `(F, n, 3)` |
| `clip.match_rotate(other)` | the same, or eulers in degrees `(..., 3)` in each node's rotate order, or quaternions `(..., 4)` |
| `clip.aim_at(target, aim_axis=, up_axis=, up=)` | a node of the clip, its name or uuid, read frame by frame; a node of no clip; positions `(3,)`, `(n, 3)`, `(F, n, 3)`; `up` the same, or world vectors |

```python
take        = ClipData(make_chain(("root", "hip", "knee", "ankle")), frames=5)
take.rotate = np.random.default_rng(1).normal(size=(5, 4, 3)) * 30.0

clip.world_matrix = take.world_matrix                  # every frame, one solve
assert np.allclose(clip.world_matrix, take.world_matrix, atol=1e-9)

clip["knee"].match_rotate([0.0, 0.0, 45.0])            # held on every frame
clip.match_translate(take, y=False)                    # paired frame for frame
clip.quaternion.shape                                  # (5, 4, 4)

take["ankle"].aim_at("root")                           # every frame, wherever it is
take[["hip", "knee"]].aim_at((0.0, 0.0, 30.0), up=None)
```

`aim_at` on a clip turns each frame as the node's own `aim_at` turns that
frame's pose, a node after the nodes whose turn moves it or its target,
every frame of them at once; `orient_chain` raises on a clip, whose rest
pose it would edit.

The pose of one frame takes the same setters, `pose.world_matrix = W`,
`pose.match_rotate(...)` and `pose["hip"].quaternion = q` among them,
and each writes that frame alone. A pose is matched to one frame of a
clip, `pose.match_matrix(clip.frames[i])`: given the clip it raises
`TypeError`. A loop over the frames picks each frame's euler branch on
its own; the clip's setter filters the curve.

```python
spin                 = ClipData(make_chain(), frames=7)
spin["hip"].rotate_x = np.linspace(0.0, 540.0, 7)   # 90 degrees a frame
W                    = np.array(spin.world_matrix)

looped = ClipData(make_chain(), frames=7)
for pose, world in zip(looped.frames, W):
    pose.world_matrix = world                        # this frame alone
looped["hip"].rotate_x                               # [0, 90, 180, -90, 0, 90, 180]

solved              = ClipData(make_chain(), frames=7)
solved.world_matrix = W
assert np.allclose(solved["hip"].rotate_x, np.linspace(0.0, 540.0, 7))
```

---

## Clip deltas

`get_delta` / `add_delta` cover every frame of the clip and return a
`ClipData` carrying the timebase forward. Shear is additive on every
frame, as on a rig.

```python
rest        = make_chain()
clip        = ClipData(rest, frames=4, start_frame=1001, fps=30.0)
clip.rotate = np.random.default_rng(1).normal(size=(4, 3, 3)) * 15.0

delta = clip.get_delta(rest)                    # one pose, against every frame
assert isinstance(delta, ClipData)
assert delta.frame_count == 4 and delta.start_frame == 1001

recovered = ClipData(rest, frames=4).add_delta(delta)
for mine, theirs in zip(recovered.frames, clip.frames):
    assert np.allclose(mine.world_matrix, theirs.world_matrix, atol=1e-6)
```

Every clip delta, taken or applied, against one pose or another clip, is
solved for all its frames at once, with no copy of the rig per frame:
1000 frames of a 271-joint rig take 0.5 to 1.4 s, the every-frame
in-place forms included.

The retarget case — one fixed offset applied to every frame:

```python
target     = make_chain(("root", "hip", "knee"), step=(0.0, 12.0, 0.0))
retargeted = clip.add_delta(target.get_delta(rest))
assert retargeted.frame_count == clip.frame_count
```

Two clips of equal length pair frame for frame; unequal lengths raise.

```python
pair = clip.get_delta(clip.copy())
assert pair.frame_count == 4

try:
    clip.get_delta(ClipData(rest, frames=3))
except ValueError as error:
    print(error)                                # clips hold 4 and 3 frames
```

As everywhere else on a clip, the clip stands for every frame, and the
operators follow that: `clip - pose` and `deltas + pose` return a new
`ClipData`, and `clip -= pose` and `deltas += pose` solve every frame at
once, in place. A single pose against a clip covers every frame too:
`pose.get_delta(clip)`, `pose - clip`, `rig.add_delta(deltas)` and
`deltas + rig` return a `ClipData` on the clip's timebase. One frame is
its pose: `pose.get_delta(clip.frames[i])` and `clip.frames[i] - pose`
return a `HierarchyData`, and `-=` on the pose of a frame solves that
frame alone, in the clip. A view of a clip, some of its nodes or some of
its frames, takes the forms that return a clip, `view - pose` and
`view.add_delta(delta)`, and refuses `-=` and `+=` with `TypeError`. A
clip of one frame given where a pose is taken reads as that pose:
`pose.get_delta(one)` returns a `HierarchyData`. Each rotate the algebra
rebuilds from matrices goes through `euler_filter` per node in its
rotate order, frame 0 kept as solved, so a curve turning through 180
degrees comes back continuous rather than stepping by 360; a node the
pairing leaves out keeps its curves as they were.

```python
per_frame = rest.get_delta(clip)                # one pose against each frame
assert isinstance(per_frame, ClipData) and per_frame.frame_count == 4

delta = clip.copy()
delta -= rest                                   # in place, every frame
assert np.allclose(delta.rotate, clip.get_delta(rest).rotate)

delta += rest                                   # rest + (clip - rest): the clip
assert np.allclose(delta.world_matrix, clip.world_matrix, atol=1e-6)

posed = rest.add_delta(clip.get_delta(rest))    # a clip of deltas poses one rig
assert isinstance(posed, ClipData) and posed.frame_count == 4

single = rest.get_delta(clip.frames[2])         # one pose against one frame
assert type(single) is HierarchyData

edited = clip.copy()
pose   = edited.frames[2]
pose -= rest                                    # frame 2 alone, in the clip
assert np.allclose(edited.rotate[0], clip.rotate[0])
assert np.allclose(edited.rotate[2], clip.get_delta(rest).rotate[2])
```

---

## `ClipList` — takes

A file can hold several takes. A `ClipList` holds them, one `ClipData`
each, in file order, every take over one skeleton, one of them active;
`clip.take` names each (a clip built by hand holds `""`). A take is found
by its name or its position, and every member the takes share is a line
of `ClipList`'s own: a value reads as a `PerTake`, one per take, and a
write reaches every take, one value for all or a `PerTake` of one each,
or none: a value one take cannot hold changes no take. A misspelt name
raises.

A list has no current frame, as a clip has none. A member read on it is
every frame of every take: `clips.translate` is a `PerTake` of one
`(F, N, 3)` block a take. `clips.frames[k]` is a `PerTake` of each
take's pose of frame `k`, live, and `clips.frames[a:b]` a `ClipList` of
each take's cut of those frames, copies. Nodes are picked with
`clips.match("hip")`, each take's view of them, or on one take,
`clips[0]["hip"]`; `clips.frames["hip"]` raises `TypeError`.

```python
from cgmath.hierarchy import ClipList, PerTake

idle  = ClipData(make_chain(), frames=6, take="idle")
walk  = ClipData(make_chain(), frames=4, take="walk")
clips = ClipList([idle, walk])

assert clips.take == ["idle", "walk"]
assert clips["walk"] is walk and "idle" in clips and clips.index("walk") == 1
assert clips.get("run") is None
assert clips.frame_count == [6, 4]                  # a PerTake, one per take

clips.fps = 30.0                   # one value, every take
clips.fps = PerTake([24.0, 25.0])  # one per take
assert clips.fps == [24.0, 25.0]

[block.shape for block in clips.translate]          # [(6, 3, 3), (4, 3, 3)]: every frame of every take
clips.match("hip").rotate_y += 5                    # every frame of every take
assert np.allclose(walk["hip"].rotate_y, 5.0)
clips[0]["hip"].rotate_y.shape                      # (6,): one node of one take

poses = clips.frames[2]                             # a PerTake: each take's pose of frame 2, live
assert isinstance(poses, PerTake) and poses[1].owner is walk
for pose in poses:
    pose["knee"].rotate_x += 10                     # frame 2 of every take
assert np.allclose(idle["knee"].rotate_x, [0, 0, 10, 0, 0, 0])

cuts = clips.frames[1:3]                            # each take's frames 1 and 2, copies
assert cuts.take == ["idle", "walk"] and cuts.frame_count == [2, 2]

try:
    clips.frames[5]                                 # walk holds 4 frames
except IndexError as error:
    assert "take 1 ('walk')" in str(error)
```

The skeleton is the first take's: every take appended, inserted, assigned
or loaded holds the same nodes, by position, in name, parent, node type,
rotate order and segment scale compensate, or is refused, `ValueError`
naming the first difference, the list as it was. A take that joins takes
the skeleton's uuids, node by node, its parent links, block columns and
user keys with them, so one uuid names one joint in every take; two loads
of one rig, or two rigs built by hand, come with their own, and their
frames and names are as they were. A take keys the nodes it moves and
holds the others at one value, as an fbx take leaves a node it has no
curve for: `clip.keyed`, an `(N,)` bool, says which, `False` on every
node of a clip of one frame.

```python
assert clips.uuid[0] == clips.uuid[1]               # walk took idle's uuids when it joined

other = make_chain()
other["knee"].set_parent("root")                    # the knee off the hip: another rig
try:
    clips.append(ClipData(other, frames=2, take="odd"))
except ValueError as error:
    assert "every take of a ClipList is over one skeleton" in str(error)
assert clips.take == ["idle", "walk"]

still                  = ClipData(make_chain(), frames=4)
still["knee"].rotate_x = [0.0, 5.0, 10.0, 15.0]
assert still.keyed.tolist() == [False, False, True]
```

One take is active, `clips.active`, the `ClipData` itself: the first take
until set, by a take's name, its position or the take itself (`None` makes
the first active again), and the first again once the active take is
removed. `cgmath.render.Scene.animate(path, clip=clips)` plays it, and a
save keeps its position as `active`.

```python
assert clips.active is idle
clips.active = "walk"
assert clips.active is walk and clips.frames[1:3].active.take == "walk"
path = clips.save(os.path.join(WORKDIR, "takes.npz"))
assert ClipList.load(path).active.take == "walk"
```

`ClipList.load_fbx(path)` reads every take of a file from one open: one
`ClipData` per animation stack, in file order, each over every node of
the file, named as the stack is (a blank name "Take 001", "Take 002" ...
by position, a name two stacks share told apart as `idle_1`, with one
warning), the stack the file marks active the active take, else the
first. `ClipData.load_fbx(path)` is that active take alone, and
`cgmath.formats.load_fbx(path)` gives the same list as its `clip`, the
meshes, skins, UV sets, cameras and lights beside it, each shape on its
node, the materials on their meshes' faces, a colour map's pixels with
each, and the blend shape targets on their meshes. A file holding no
take gives an
empty list (`ClipData.load_fbx` raises). `ClipList.load_glb(path)` reads
every glTF animation from one parse. Neither takes a take argument: pick
a take from the list. `ClipList.load(path)` routes by extension.

<!-- notest -->
```python
clips        = ClipList.load_fbx("anim.fbx")         # every take, in file order, the file's active one active
idle         = clips["idle"]                         # one of them, by its name
clips.active = "run"                                 # another one active
run          = ClipList.load_glb("anim.glb")["run"]  # every animation, then one by its name
```

The rig edits, `clips.set_rotate_order("zyx")` say, run on every take or
none, as `strip_namespace` renames every take or none: when a take
refuses, every take is put back as it was and the error raised. So does
an item assignment, `clips.frames[1:3] = other` or
`clips.frames[2] = pose`, one value for every take or a `PerTake` of one
each. `sort` orders by take. `get_delta` and `add_delta` pair another
`ClipList` by take name, and send anything else to every take. `save`
keeps every take's tree, its name and the active take included, and
`animate` plays a `ClipList`'s active take. `clips.sample()` and
`clips.resample(fps)` give a `ClipList` of every take read that way,
the active take the same one, and `frame_numbers`, `interpolation`,
`rotate_interpolation`, `pre_infinity` and `post_infinity` read and set
take by take as any other line does (see
[Frame numbers and the time between](#frame-numbers-and-the-time-between)).

`ClipList.save_fbx(path)`, and `cgmath.formats.save_fbx(path, clip=clips)`,
which takes one `ClipData` as a list of one, write the nodes once, at the
active take's first frame, then one animation stack per take, in the
list's order, named after it (a blank name by position), the active
take's stack the file's current one: every node's translate, rotate and
scale keyed on every frame of the take, linear, as float32 (an ASCII
file holds about 7 significant digits), a constant channel one key, and
a node's visibility, where the take changes it, one stepped key a frame,
as Maya keys one (a locator, a transform drawn as a cross, is written as
Maya writes one and read back as a locator). It refuses, before anything
is written, a list of no take, a take of no frame, takes at two frame
rates or at one no fbx time mode carries, two takes written under one
name, a joint orient or rotate axis a take changes over its frames or
holds other than the active take's (a file holds one a node), and, as
every save, a shear, a scale that is not uniform on a node with children
and a node that is no joint, transform or locator. Maya's FBXImport
picks a take by position (`FBXImport -f file -t 2`) and gives that
take's curves alone, every node's world and visibility on every frame as
the take's (worlds within 1e-6).

```python
path         = os.path.join(WORKDIR, "takes.fbx")
clips.fps    = 24.0                                 # one file, one frame rate
clips.active = "walk"
clips.save_fbx(path)                                # also clips.save(path)
back = ClipList.load_fbx(path)
assert back.take == ["idle", "walk"] and back.frame_count == [6, 4]
assert back.active.take == "walk"
assert np.allclose(back["walk"].rotate, walk.rotate, atol=1e-5)
assert HierarchyData.load_fbx(path).name == idle.name  # the nodes, at walk's first frame

rest  = ClipList([ClipData(make_chain(), frames=4, take="walk"), ClipData(make_chain(), frames=6, take="idle")])
delta = clips.get_delta(rest)                       # idle against idle, walk against walk
assert delta.take == ["idle", "walk"]

path = clips.save(os.path.join(WORKDIR, "takes.npz"))
assert ClipList.load(path) == clips
```

Maya 2025's `FBXImport` has no 72 or 96 fps time unit: a take saved at
72, 96 or 119.88 fps imports into a 24 fps scene, each key at its own
second, so on a fractional frame (the take's frame 1 at 0.333, 0.25 or
0.2002), where every node's world is the take's to float32; read on the
scene frame of the take's frame number, the take stands that many 24ths
of a second in (up to 8.29 and 67.2 off on the takes measured).

---

## Rig edits on a clip

The rig-level edits rebuild channels out of matrices: `swapaxes`,
`set_rotate_to_joint_orient`, `set_joint_orient_to_rotate`,
`set_parent(world_space=True)`, a joint becoming another type
(`node_type`, `set_node_type`) and `set_rotate_order`. On a clip every
frame is solved at once, with the result the single-pose method gives
frame by frame, on the whole clip, a pick of its nodes or one node.

Each changes what every frame shares -- the parenting, the rotate order,
the node type, a joint's axes -- so it covers every frame whether it is
called on the clip, a pick of its nodes or one node, a view of some of
its frames included, and through the pose of one frame it is refused. A
channel write or a solve is the other kind: on the clip or its nodes
(`clip["hip"].world_matrix = M`, `match_*`) it covers every frame they
hold, and through the pose of a frame, `clip.frames[i]`, that frame
alone.

Solved a frame at a time, each frame would pick its own euler branch:
the poses stay exact while the curves step by 180° and 360°. So every
rebuilt euler curve -- `rotate` in the node's rotate order,
`rotate_axis` and `joint_orient` in xyz -- goes through `euler_filter`,
frame 0 kept as computed, the way Maya's Euler Filter keeps the first
key. The filter keeps the rotation of each curve to rounding, and
within 0.000115 degree on a frame after one at gimbal lock.

```python
spin                 = ClipData(make_chain(), frames=60)
spin["hip"].rotate_x = np.linspace(3.0, 357.0, 60)  # one turn, crossing 180
spin["knee"].set_parent("root")                 # every frame keeps its world
spin["knee"].rotate_x[[0, 30, 59]].round(1).tolist()
# [3.0, 183.0, 357.0] -- one smooth curve, no 360 degree step

spin.set_rotate_order("zyx")
assert np.abs(np.diff(spin.rotate, axis=0)).max() < 10.0
```

A swap keeps every child where it was on every frame:

```python
spin                 = ClipData(make_chain(), frames=60)
spin["hip"].rotate_x = np.linspace(3.0, 357.0, 60)
before               = spin.world_matrix.copy()
spin["hip"].swapaxes(0, 1, negate=True)
assert np.allclose(spin.world_matrix[:, 2], before[:, 2])   # knee
```

`set_parent(world_space=False)` writes no pose, so it moves nothing but
the parenting.

The pose of one frame has no rig edits: `clip.frames[2].swapaxes`,
`clip.frames[2]["hip"].set_parent` and the rest raise, pointing at the
clip form, which covers every frame. A loop of one-node edits costs the
nodes it edits, not the clip each time.

```python
spin.set_parent(None, world_space=False)

try:
    spin.frames[2].swapaxes(0, 1)
except TypeError as error:
    print(error)                                # swapaxes() changes what every frame of a clip shares: call it on the clip, ...
```

Node reordering keeps each block column with its node, so a
`set_parent` that sorts a parent ahead of its children does not shuffle
the animation.

---

## Importers and exporters

`save_fbx` writes the pose a rig holds; `load_fbx` / `load_glb` read a rig
back. `load` sniffs the file header. Every fbx reader in cgmath is one read,
`cgmath.formats.load_fbx`: the hierarchy routes here take its nodes, the
mesh, UV and skin routes in `cgmath.geometry` its shapes, and
`cgmath.render.Scene.load_fbx` all of it at once.

```python
rig  = make_chain()
path = os.path.join(WORKDIR, "rig.fbx")

rig.save_fbx(path)                              # needs the fbx sdk

back = HierarchyData.load_fbx(path)
assert back.name == ["root", "hip", "knee"]
assert np.allclose(back.world_matrix[:, 3, :3], rig.world_matrix[:, 3, :3])

auto = HierarchyData.load(path)                 # header sniffing: fbx / glb / else
assert auto.name == back.name
```

Each node is written after its parent, whatever order the list holds them
in: a rig sorted, or built child first, writes the same tree. A node whose
parent the list leaves out is a root of the file, and siblings, the roots
among them, keep the list's order.

```python
by_name = make_chain()
by_name.sort()                                  # hip, knee, root: children first
by_name.save_fbx(path)
assert HierarchyData.load_fbx(path).name == ["hip", "knee", "root"]

by_name.match("knee", "root").save_fbx(path)    # knee's parent left out: a root
assert HierarchyData.load_fbx(path).name == ["knee", "root"]
```

User attributes make the trip too: numbers, bools, enums, strings,
stringArrays and `double3` or `float3` vectors come back as the specs they
were, binary or `as_ascii=True`. Arrays such as `doubleArray`, matrices,
multis and other compounds are skipped with a logged warning. Only a
string's value must be plain ASCII, the only text the fbx sdk takes: one
that is not raises `ValueError` before anything is written.

```python
rig["hip"].add_user_attribute("twist", 0.5, attribute_type="float")
rig["hip"].add_user_attribute("tags", ["deform", "L"])
rig["hip"].add_user_attribute("side", "gauche")
rig.save_fbx(path)

hip = HierarchyData.load_fbx(path)["hip"]
assert (hip.twist, hip.tags, hip.side) == (0.5, ["deform", "L"], "gauche")
assert hip.user_defined_attributes == rig["hip"].user_defined_attributes

rig["hip"].side = "gauche \u00e9"
try:
    rig.save_fbx(path)                          # path keeps the file it had
except ValueError as error:
    print(str(error)[:43])                      # user defined attr hip.side can't be written
rig["hip"].side = "gauche"

arrays = make_chain()
arrays["hip"].add_user_attribute("weights", [0.5, 0.25])   # a doubleArray
arrays.save_fbx(os.path.join(WORKDIR, "arrays.fbx"))       # logs: skipped ... 1 doubleArray
back = HierarchyData.load_fbx(os.path.join(WORKDIR, "arrays.fbx"))
assert "weights" not in back["hip"].user_defined_attributes
```

The same file holds no take, so reading it as an animation is refused:
`ClipData.load_fbx` reads a take, the one `clip.save_fbx` or
`cgmath.formats.save_fbx(path, clip=clip)` writes.

```python
try:
    ClipData.load_fbx(path)                     # nodes alone, no take
except ValueError as error:
    print(str(error)[-13:])                     # holds no take
```

`ClipData.load_fbx` reads the file's active take, `ClipList.load_fbx`
every take, each a `ClipData` over the same nodes. A take is sampled on
every whole frame of its stored span widened to its keys, at the file's
frame rate: each translate, rotate, scale and visibility curve is
evaluated by the SDK itself on each frame, so a frame on a key is the
file's value bit for bit and a frame between keys is the SDK's own
interpolation; a channel with no curve holds the node's own value on
every frame (`clip[name].translate` reads `(F, 3)` either way, and
`clip[name].keyed` says whether a curve moves the node). Nothing is
filtered or re-solved on the way in:
fbx stores euler curves, and the read keeps their branches; the only
rotations solved again are the ones the axis turn below rewrites, a root
of an X- or Z-up file that is no joint, and a camera or light node
turned to Maya's view axis, each through `euler_filter` along the frames.
A take's animation layers holding no curve are passed over (an Unreal
export carries empty ones); curves on two layers, or on a muted layer,
blend, which the read does not do: `NotImplementedError`. A camera's or
a light's own keyed properties read at the take's first frame, with one
warning naming them: shapes are read static.

| Loader | Signature |
|---|---|
| `TransformList.load` | `(filename, mode=None, **kwargs)` — `mode` in `"gltf" / "glb" / "fbx" / "json" / "npz" / "pkl" / "pickle"`; `kwargs` go to `load_fbx` / `load_glb` by keyword |
| `TransformList.load_fbx` | `(filename, verbose=True)` — every node of the file at its own values, in Maya's Y-up and cm, a take left unread; `verbose=False` silences the read's warnings |
| `TransformList.load_glb` | `(filename, scale_factor=100.0, pose_frame=None)` |
| `ClipData.load_fbx` | `(filename, verbose=True)` — the active take over every node, in Maya's Y-up and cm; `ValueError` for a file holding none. `ClipList.load_fbx` reads every take |
| `ClipData.load_glb` | `(filename, scale_factor=100.0, animation=0, fps=24.0, start_frame=0)` |
| `TransformList.save_fbx` | `(filename, as_ascii=False)` — binary unless `as_ascii`; FBX has no shear, so the save refuses it |

`FbxExporter.export(path, zero_root=True)` writes the root joint with an
identity transform, so the file carries the skeleton at the origin. The
root joint is the first joint the file writes as a root: one at the world,
or the top joint of a view, whose parent the view leaves out, as its
`copy()` roots it. Meshes and locators at the world are left as they are; a
skeleton with no root joint raises `ValueError`.

```python
from cgmath.formats.fbx import FbxExporter

with FbxExporter() as exporter:
    exporter.add_skeleton(make_chain())
    exporter.export(os.path.join(WORKDIR, "flat.fbx"), zero_root=True)

with FbxExporter() as exporter:
    exporter.add_skeleton(make_chain().match("hip", "knee"))
    exporter.export(os.path.join(WORKDIR, "legs.fbx"), zero_root=True)
legs = HierarchyData.load_fbx(os.path.join(WORKDIR, "legs.fbx"))
assert legs.name == ["hip", "knee"] and np.allclose(legs["hip"].translate, 0.0)
```

`save_fbx` writes `rotate_axis` for every node: a transform or a locator
holding one reloads with it. A `joint_orient` is a joint's: on a
transform or a locator `save_fbx` raises ValueError naming the node, as
Maya holds it on joints only. A matrix write, `set_parent()`,
`match_translate()` and `match_matrix()` all keep a node's
`rotate_axis` and `joint_orient`. To save a transform holding a
`joint_orient`, fold it into `rotate` first: read `matrix`, zero
`joint_orient`, write `matrix` back.
Every node is written with rotation active, as Maya's exporter writes
it: FBX turns a node without it in xyz, whatever its rotate order. A
file an earlier `save_fbx` wrote holds a group or a locator with its
rotation inactive, so one in another order than xyz now loads where the
SDK puts it, in xyz, `rotate_order` 0, not where it was saved (a zxy
group 0.49 off, a joint under it 1.26): load it with the version that
wrote it, `save()` it, then load that and `save_fbx` it with this one.

```python
held = HierarchyData([
    TransformData("arm", node_type="joint", rotate=(30.0, 0.0, 0.0)),
    TransformData("prop", rotate_axis=(0.0, 0.0, 20.0), rotate=(10.0, 20.0, 30.0)),
])
held["prop"].set_parent("arm")                  # keeps rotate_axis
world = held["prop"].world_matrix

local                    = held["prop"].matrix
held["prop"].rotate_axis = (0.0, 0.0, 0.0)      # fold it into rotate
held["prop"].matrix      = local
held.save_fbx(os.path.join(WORKDIR, "prop.fbx"))

back = HierarchyData.load_fbx(os.path.join(WORKDIR, "prop.fbx"))
assert np.allclose(back["prop"].world_matrix, world)
```

Every node is written with the inherit type its `segment_scale_compensate`
says, `eInheritRrs` when on and `eInheritRSrs` when off, groups and
locators too, as Maya's exporter writes a group or a locator. An earlier
`save_fbx` wrote a group or a locator `eInheritRrSs`, which scales it
along its own axes by its parent's world scale: under an unevenly scaled
parent the SDK and Maya's importer put it, and the nodes under it,
elsewhere than the rig had them (a group at (1, 1, 0) turned
(40, 10, -20) under a group turned 30 about z and scaled (1, 3, 0.5)
1.58 off in its 3x3, a locator at (0, 2, 1) under it 3.17 in position),
and `load_fbx` reads such a file where they do, not where it was saved.
A rig's own values are in a `save()` file.

A group or a locator with `segment_scale_compensate` on, which a rig
built or edited by hand can hold and no reader sets, `save_fbx` refuses:
Maya holds the flag on joints only. An earlier `save_fbx` wrote it
`eInheritRrs`. In a save the SDK places it and the nodes under it where the rig has them, its scale or
its parent's mirrored or not (a scale mirrors with an odd number of
negative axes), and Maya's importer does too. Three cases part, Maya's
importer in each and the SDK in the last. Their numbers are one rig's,
the largest over five turns, and grow with its scales and offsets: a
group at (2, 0.5, -0.5) scaled (1, 1.5, 0.75), turned (20, 40, 60),
(35, -10, 80), (-25, 50, 10), (60, 20, -40) and (5, -70, 30), under a
group at (0, 1, 0) turned (0, 30, 0), with a locator at (0.5, 1, -2)
under it and, for the second case, a joint at (0, 0, 1) under it over a
joint at (0, 1, 0) over a second locator at (0.25, 1, 0), both joints
compensating their scale.

- Where exactly one of its own scale and its parent's own scale mirrors,
  Maya's importer can part from the SDK and the rig on it and every node
  under it: 2.70 in the group's axes and 4.27 in the locator's position
  under a parent scaled (-1, 2, 3) or (-2, -2, -2), 8.03 and 8.38 under
  one scaled (-1, 1, 1) under a group turned (10, 0, 20) and scaled
  (1, 2, 3). The group scaled (-1, 1.5, 0.75) is 2.70 and 4.27 off under
  a parent scaled (2, 2, 2) or (1, 2, 3), and also where an earlier
  `save_fbx`, which wrote it `eInheritRrSs`, had it and the locator
  where the rig has them: 2.70 and 4.27 under a parent scaled 1, 2.51
  and 4.29 with no parent. With both mirrored Maya's importer puts it
  where the rig has it.
- A joint compensating its scale directly under it, and every node under
  that joint, Maya's importer can put elsewhere than the SDK and the
  rig, unless the group's scale is positive and its parent's scale 1, or
  1 in size with two negative axes, or it has no parent: 1.33 off in
  their axes under a parent scaled (1, 2, 3), the lower joint 1.07 in
  position and the second locator 2.18; 0.98, 0.901 and 1.88 under
  (2, 2, 2). The group scaled (-1, -1.5, 0.75), which does not mirror,
  stays where the rig has it, but its joints are 1.94, 1.67 and 3.40 off
  with no parent and 1.96, 1.80 and 3.75 under a parent scaled 1, where
  an earlier `save_fbx`, which wrote it `eInheritRrSs`, had them where
  the rig has them.
- Under a parent whose scale is near 0, a scale written as 1e-12 among
  them, or far apart on its axes, or whose world is. Where the product of
  that parent's own scale is under 2.22e-16 in size the SDK and Maya's
  importer part from the rig: 1.35 in the group's axes and 2.13 in the
  locator's position under a parent scaled (s, s, s), s 6e-06 or less
  (within 9e-16 at 6.1e-06). Above it Maya's importer alone can: in the
  group's axes 3.9e-10 under a parent scaled (1.32, 1.8, z) at z 1e-03,
  2.3e-08 at 1e-04, 0.171 at 3e-06 and 2.16 at 1e-06; in the group's axes
  and the locator's position 3.85 and 3.23 under (1e4, 1, 1e-4), 3.32 and
  7.34 under (1, 1e8, 1), 5.42 and 21.2 under a parent scaled 1 under a
  group at (0, 0.5, 0) turned (10, 0, 20) and scaled (1e6, 1, 1e-6), and
  3.96e+04 and 7.27e+04 under (1e-12, 1, 3e-4). Near 0 it can bring a
  node in not finite, where the SDK and `load_fbx` stay finite.

`load_fbx` refuses such a file where the group's parent is scaled other
than 1, a placement no joint or transform holds; under a parent scaled 1,
or with none, it reads the group with the flag off, where it was saved.
`save()` keeps the flag.

```python
flagged = HierarchyData([
    TransformData("top", rotate=(0.0, 30.0, 0.0), scale=(1.0, 2.0, 3.0)),
    TransformData("grp", translate=(2.0, 0.5, -0.5), rotate=(20.0, 40.0, 60.0), segment_scale_compensate=True),
])
flagged["grp"].set_parent("top", world_space=False)
try:
    flagged.save_fbx(os.path.join(WORKDIR, "flagged.fbx"))
except ValueError as error:
    print(str(error)[-31:])                     # which Maya holds on joints only
```

A scale under 1e-12 in size, 0 and -0 among them, is written as 1e-12,
positive, as Maya's own FBX export writes a static one and as Maya's
evaluation holds it: it loads back as 1e-12, and the nodes under it
where Maya's FBXImport of the save puts them. A scale of 1e-12
or more in size is written as it is.

```python
squashed = HierarchyData([TransformData("flat", scale=(0.0, -1e-13, -1e-12))])
squashed.save_fbx(os.path.join(WORKDIR, "squashed.fbx"))
back = HierarchyData.load_fbx(os.path.join(WORKDIR, "squashed.fbx"))
assert back["flat"].scale.tolist() == [1e-12, 1e-12, -1e-12]
```

`ClipData.save_fbx` writes a clip of two frames or more as one take,
as `ClipList([clip]).save_fbx` writes it (see [`ClipList` —
takes](#cliplist--takes)); a clip of one frame, a cut of one frame among
them, is a take of one frame, and a clip of no frame is its nodes alone,
with no animation stack.

```python
animated = ClipData(make_chain(), frames=10, start_frame=1001)
animated.save_fbx(os.path.join(WORKDIR, "take.fbx"))
back = ClipList.load_fbx(os.path.join(WORKDIR, "take.fbx"))
assert back.take == ["Take 001"] and back.frame_count == [10] and back.start_frame == [1001]

animated.frames[3:4].save_fbx(os.path.join(WORKDIR, "frame3.fbx"))  # a take of one frame
```

Every value cgmath holds is in Maya's axes and unit: Y up, right handed,
cm. No field says so, and nothing converts a rig or a clip once it is in:
the FBX boundary does the converting, both ways.

`load_fbx` reads a file whose up axis is X or Z the way Maya's importer
reads it (measured): the turn from the file's axes to Maya's Y-up goes on
the file's roots, a joint root taking it in its joint orient and
translate and keeping its rotate curves, any other root's rotate solved
again, frame by frame through `euler_filter` on a clip, and the bind
matrices turning with them; a node under a root is relative to it and
keeps its values, and so does a mesh, in its node's space. An Unreal
file, Z-up, turns (x, y, z) to (x, z, -y). A file whose up axis is Y, up
or down, whatever its front, is left in its own axes, as Maya's importer
leaves it: which way the character faces stays as the file has it. A
left handed file raises `ValueError`, since no rotation turns it into
Maya's axes. The file's unit is converted: every length (translations
static and keyed, points, bind matrices) is multiplied by the centimetres
one of the file's units holds, 100 for metres, 2.54 for inches. Maya's
importer holds that unit as a scale of s on the file's roots and its
compensating joints instead, the numbers under them as the file has them
(measured): the positions are the same, and every world's 3x3 is s times
`load_fbx`'s. A scale a unit converting export left on a root (the SDK's
`ConvertScene`, Maya's `FBXExportConvertUnitString`) is read as the file
holds it.

`save_fbx` labels every file Maya's Y-up and cm and writes the values as
they are, so a save loads as it was and imports into Maya where cgmath
has it. A file saved by an earlier cgmath holds `axis_system` and `unit`
beside its nodes: `"maya_y_up"` and `1.0` load in silence, another label
warns once and the values load as they are.

<!-- notest -->
```python
rig = HierarchyData.load_fbx(os.path.join(WORKDIR, "unreal_zup.fbx"))   # Y up, cm, whatever the file was in
rig.save_fbx(os.path.join(WORKDIR, "maya.fbx"))                         # labelled Maya's Y-up and cm
```

`HierarchyData.load_fbx` reads every node of the file at its own values,
a transform, a joint (an `eSkeleton` node, whatever else it holds) or a
locator (a null drawn as a cross, as Maya's export writes one); a node
holding a mesh, a camera or a light is a transform, the shape left to
`cgmath.formats.load_fbx`, which hands it back beside the nodes, naming
its node by `parent_uuid`. No node is dropped and nothing is folded
across nodes: a group over joints is a group over joints, and a node a
file places under a camera or a light is refused, since the view turn
would move it (a camera or light sits on a leaf node). A rotation that
is not active reads in xyz, `rotate_order` 0, as the SDK turns it. A
node's rotate pivot, scale pivot, rotate offset and scale offset fold
into its translate, on its own values and on every frame of every take
where translate, rotate or scale is keyed, the 3x3 untouched (measured
against Maya's own evaluation); pivots on a joint, which Maya holds
before its segment scale compensate, and keyed pivots are refused. A pre
rotation on a joint is its joint orient and a post rotation its rotate
axis, as `save_fbx` writes them; a pre rotation on a transform, which
Maya folds into the rotate, is refused. The inherit type reads as segment
scale compensate on a joint (`eInheritRrs`); `eInheritRrSs` under a
parent of uniform world scale is the standard product and reads as it
is; the two placements no joint or transform can hold, `eInheritRrSs`
under a parent whose world scale is not uniform and `eInheritRrs` on a
transform under a parent whose own scale is not 1, raise `ValueError`
naming the node, the frame and the parent's scale, and so does a node
scaled unevenly over children, on any frame: cgmath holds a non-uniform
scale on a leaf alone and never a shear. A node's visibility reads with
it, keyed on a take too.

A skinned file comes back at its bind pose through
`cgmath.formats.load_fbx`: its `hierarchy` is the bind pose, each node's
channels solved from the bind matrix where its own values do not place it
there, parents first, the skinned mesh's node placed by its skin's
cluster transform (Maya's geomMatrix); a file holding a skin and a take
gives both, the bind pose and the takes over the same nodes.
`HierarchyData.load_fbx`, the takes, and `load_fbx(path, skins=False)`
keep the nodes' own values, whatever pose the scene was exported in.
Skins whose clusters and bind poses disagree, two skins or two bind poses
on one mesh, are refused.

A group over joints reads back as it was written, a transform over
joints, every node kept:

```python
grouped = HierarchyData([
    TransformData("grp", translate=(10.0, 20.0, 30.0), rotate=(0.0, 0.0, 45.0)),
    TransformData("hip", node_type="joint", translate=(0.0, 5.0, 0.0)),
    TransformData("knee", node_type="joint", translate=(0.0, -4.0, 0.0)),
])
grouped["hip"].set_parent("grp", world_space=False)
grouped["knee"].set_parent("hip", world_space=False)
grouped.save_fbx(os.path.join(WORKDIR, "grouped.fbx"))

back = HierarchyData.load_fbx(os.path.join(WORKDIR, "grouped.fbx"))
assert sorted(back.name) == ["grp", "hip", "knee"]
assert back["grp"].node_type == "transform" and back["hip"].parent_uuid == back["grp"].uuid
assert np.allclose(back["knee"].world_matrix, grouped["knee"].world_matrix)
```

For `load_glb`, `scale_factor` converts units (glTF is metres, so `100.0`
gives centimetres); `pose_frame` reads one frame of the file's animation
onto the rest pose. A node's quaternion goes on `joint_orient`, in xyz;
a node that gives its transform as a matrix instead is split as
`TransformData.matrix` splits one, a mirror on scale z, and its turn then
goes on `joint_orient` in xyz, `rotate` 0, so the same node read from
either form holds the same channels and world matrix, but for a mirror:
the matrix's goes on scale z, so a TRS node mirrored on x or y holds
other channels than its matrix twin, the same world matrix (a scale of
(-1, 1, 1) reads (1, 1, -1) from the matrix, with another
`joint_orient`). A shear in such a matrix stays as `shear` on a node
that is no joint, within 1.5e-15 of the file's matrix on the matrices
measured; a joint holds none and reads the matrix without it: given an
xy shear of 0.5 on a scale of (1, 2, 1), 0.123 to 1.0 off the file's
matrix on the six matrices measured. A node holding a mesh is not read
as a joint, whatever its name, so a namespaced `ns:body` mesh neither
loads as a joint nor hides a joint named `ns`. Nor does a mesh named
like a joint lend that joint its animation: `pose_frame` and
`ClipData.load_glb` read the joint's own channels, and a skin bound to
the joint loads.

glTF keys every property on its own timeline, so `load_glb` resamples
the samplers onto a uniform grid at `fps` and runs the result through
`euler_filter`. `load_fbx` does neither for the curves a file holds:
fbx already stores euler curves, and rewriting their branches would
change the animation. The read filters only the rotations it solves
again, the rotate of a root that is no joint turned to Maya's axes and
of a camera or light node turned to Maya's view axis, in the node's
rotate order along the frames. A file with no take raises `ValueError`
from `ClipData.load_fbx` and gives `ClipList.load_fbx` an empty list.

`ClipData.load_glb`'s grid starts on the earliest key. Keys on whole
frames give exactly that many frames, both ends included — keys at frames
0 and 24 give 25 — although glTF stores key times as float32 seconds, a
hair off the frames. When the last key of a clip of two frames or more
sits a hair after the last frame, the frame is sampled on the key itself,
so a held (STEP) last key still shows, unless a held channel's own key
sits exactly on that frame, which then keeps it. A last key further
between frames, more than one float32 spacing off, adds the frame after
it. Either way such a clip's tail is inside the grid, save a held key a
hair after a key of its channel exactly on the last frame: that key shows
on no frame. Keys all within one float32 spacing of each other give one
frame, on the earliest key.

A held (STEP) key shows from the frame it was keyed for: a key time up to
one float32 spacing after a frame's time, the spacing taken at the key's
own time, counts as on that frame, and of two keys on one frame that way
the later shows. A key exactly on a frame keeps it, the last frame too,
though a second key sits a spacing after it, so a one-frame clip of two
such keys shows the first. Exactly on a frame means on the grid's time
rounded to float32, whichever side of that time float32 put the key:
float32 stores a third of the frame times at 24 fps a hair early, frame 5
as 0.2083333284 s for 0.2083333333 s, and such a key keeps its frame too.
The grid starts on the earliest key's float32 time; when that time rounded
up and a key's own time rounded down, the key can sit half a spacing or
more before the grid's frame, off its float32 value, and a second key a
spacing after it, on that value, then shows there: 14 of 1,621 generated
test files hold such a pair, the key 0.5 to 0.93 of its spacings before
the frame. The grid's first key is float32 too, so a key truly between
frames is taken in up to about two spacings after a frame: in clips up to
40 minutes in, 0.01 frame after one at 60 fps from 17 minutes in and at
any rate from 34, never 0.03 frame or more. An exporter that computes key
times in float32 arithmetic can store a key more than a spacing after its
frame, so such a held key can still show a frame late, as such a span can
still count a frame long. A key further off, such as half a frame, shows
from the next frame on. LINEAR and CUBICSPLINE channels are read at the
frames' times as they are, with no snap, their last frame on the last key
as above.

`ClipList.load_fbx` reads every animation stack of the file, in the
file's order, each named by its stack: a blank name (empty or whitespace
only, as `str.strip()` counts it: spaces, tabs, line breaks, a no-break
space) is named by its position, `Take 001`, `Take 002` ..., and a name
an earlier take holds gets the first `_k` no take holds, stacks `idle`,
`idle`, `idle_1` reading as `idle`, `idle_2`, `idle_1`, with one warning
naming the takes renamed. The list's active take is the one the file's
`ActiveAnimStackName` names, else the first, and `ClipData.load_fbx` is
that take; `clip.take` holds the name. An empty take reads as the nodes'
own values on every frame of its span. A clip built by hand holds `""`,
and a save leaves an empty take out.

Maya 2025's `FBXImport`, with its default settings, picks otherwise
(measured): it loads its curves from the file's last take, keyed or not,
so an empty last take imports no curve, while its playback range is the
span of the active take, the one `ClipData.load_fbx` reads. The two
agree wherever the active take is the last, as the SDK and Maya write a
file; on a file whose active take is not the last, Maya animates the
scene with another take's curves than the clip holds.

Each take's frames are its stored span widened to its keys, out to whole
frames: an Unreal take, whose span stops a frame short of its last key,
keeps that key, and a span wider than its keys keeps its frames.
`clip.start_frame`, `clip.frame_count` and `clip.fps` say where it sits;
a clip holds no pose outside its take, and the nodes' own values are
`HierarchyData.load_fbx`'s read of the same file.

---

## Serialization

`save` / `load` pick the writer from the extension (or `mode=`), and
round-trip a rig or a whole clip.

```python
rig = make_chain()
for ext in ("json", "npz", "pkl"):
    path = rig.save(os.path.join(WORKDIR, f"rig.{ext}"))
    assert HierarchyData.load(path) == rig

clip           = ClipData(rig, frames=4, start_frame=1001, fps=30.0)
clip.translate = np.arange(4 * 3 * 3, dtype=float).reshape(4, 3, 3)
path           = clip.save(os.path.join(WORKDIR, "clip.json"))
loaded         = ClipData.load(path)
assert loaded == clip and loaded.frame_count == 4 and loaded.fps == 30.0
```

A file names no class, and the class you load it with builds it: a clip is
loaded with `ClipData.load`, a rig with `HierarchyData.load` or
`cgmath.hierarchy.load`; `Data.load` itself builds nothing and raises
`TypeError`. A file saved up to cgmath 3.2 names its class under
`"__class__"`, a key a load skips.

An fbx or a glb goes the same way to the class's own `load_fbx` /
`load_glb` / `save_fbx`, the arguments after `mode` with it, by keyword:
one it does not take raises `TypeError` before the file is read or
written. An fbx keeps what `save_fbx` writes: a rig's pose, a clip's
frames as a take, a `ClipList`'s takes, each keyed on every frame as
float32.

<!-- notest -->
```python
rig.save("rig.fbx", as_ascii=True)               # rig.save_fbx("rig.fbx", as_ascii=True)
HierarchyData.load("rig.fbx", verbose=False)     # HierarchyData.load_fbx(..., verbose=False)
cgmath.hierarchy.load("rig.fbx", verbose=False)  # the same rig
ClipData.load("walk.fbx")                        # ClipData.load_fbx(...): the file's active take
```

```python
from cgmath import hierarchy
from cgmath.geometry import Data

assert type(ClipData.load(path)) is ClipData
assert type(hierarchy.load(os.path.join(WORKDIR, "rig.json"))) is HierarchyData

try:
    Data.load(path)
except TypeError as error:
    print(error)                                # Data.load() builds nothing: a file names no class; load it with the class you expect, ...
```

The explicit pairs work too, on both the node and the list.

```python
rig.save_json(os.path.join(WORKDIR, "a.json"))
rig.save_npz(os.path.join(WORKDIR, "a.npz"))
rig.save_pickle(os.path.join(WORKDIR, "a.pkl"))
HierarchyData.load_json(os.path.join(WORKDIR, "a.json"))
HierarchyData.load_npz(os.path.join(WORKDIR, "a.npz"))
HierarchyData.load_pickle(os.path.join(WORKDIR, "a.pkl"))

node_path = rig["hip"].save(os.path.join(WORKDIR, "hip.json"))
assert TransformData.load(node_path).name == "hip"
```

In memory: `to_dict` / `from_dict`, `to_json` / `from_json`, `to_bytes` /
`from_bytes`.

```python
assert HierarchyData.from_dict(rig.to_dict()) == rig
assert HierarchyData.from_bytes(rig.to_bytes()) == rig
rig.to_json()[:1]                               # '{'
assert HierarchyData.from_json(rig.to_json()) == rig

assert TransformData.from_dict(rig["hip"].to_dict()).name == "hip"
```

pkl, npz and json all save the one tree `to_dict` returns. A list's tree
is `{"__items__": [...]}` and its settings, its nodes' trees in order (so
duplicate names are safe). A node's tree holds only the fields that differ
from their default, and no class; a field left out loads back as the default. A
channel is saved under its property's name, `translate`, though the node
keeps it in the private field `_translate`. A load takes either name, so a
file that names `_translate` still loads; one naming both raises
`ValueError`.

```python
tree = rig.to_dict()
sorted(tree["__items__"][0])                    # root: everything else is default
# ['name', 'node_type', 'uuid']
sorted(tree["__items__"][1])
# ['name', 'node_type', 'parent_uuid', 'translate', 'uuid']
```

A `HierarchyData` saves its items alone. A `ClipData` saves its timebase
beside them, named as its properties, `start_frame` and `fps`, and
`blocks`, one `(F, N, 3)` array per framed channel, each keyed by the
channel's property, but for a `shear` block all zero, which is left out,
as a node leaves out a zero `shear`, and which a load fills with zeros.
`animated` holds one `(N,)` bool array per channel, the nodes a key
moves on it, and `user_keys` the keyed user attributes. A file saved by
an earlier cgmath names a `frame` beside them, a key a load skips. A
view saves as its `copy()`. `frame_numbers`, `interpolation`,
`rotate_interpolation`, `pre_infinity` and `post_infinity` are saved
too, each only where it differs from a row a frame read along straight
lines, so the keys below are those of every clip that sets none.

```python
sorted(clip.to_dict())
# ['__items__', 'animated', 'blocks', 'fps', 'start_frame', 'user_keys']
clip.to_dict()["blocks"]["translate"].shape     # (4, 3, 3)
clip.to_dict()["animated"]["translate"]         # array([ True,  True,  True])
```

`copy()` is deep and owning, and its nodes keep their uuids. `==` on a
hierarchy compares its nodes by uuid, not their channels. On a clip it
also compares the timebase and every block by value.

```python
moved               = rig.copy()
moved["hip"].rotate = (0.0, 90.0, 0.0)
assert moved == rig                             # the same nodes, by uuid

twin = clip.copy()
assert twin == clip
twin.fps = 24.0
assert twin != clip                             # another timebase
twin.fps    = clip.fps
twin.rotate = np.full((4, 3, 3), 45.0)
assert twin != clip                             # other values
```

Two more helpers from the base class:

```python
TransformData.info()[:14]                       # 'TransformData(' -- the docstring
rig["hip"].match("hip")                         # True
```

---

## Gotchas

| Trap | What happens | Do this |
|---|---|---|
| `parent_uuid = "hip"` | a name raises `ValueError`: `parent_uuid` holds a uuid or `None` | `set_parent("hip")`, which keeps the uuid |
| a node appended with a `parent_uuid` the rig does not hold | it joins as a root (`parent_uuid = None`), and the parent appended after does not take it back | add the nodes together (`extend`, the constructor), or `set_parent` once both are in |
| `node.parent_node`, `TransformData(parent_node=...)` | `parent_uuid`'s name before 2.0.0 went in 3.0.0: `AttributeError`, `TypeError` | `parent_uuid`, or `set_parent` by name |
| `world_matrix` as a call | it is a **property** on every type here | `node.world_matrix`, not `node.world_matrix()` |
| `aim_at` down a chain to orient it | `aim_at` turns `rotate`, and the children turn with it | `orient_chain`: the axes turn, the children stay, a joint's `joint_orient` holds it |
| a node's own descendant as its `aim_at` target | it would move as the node turns: `ValueError` | aim at a node outside its branch, or `orient_chain` toward a child |
| mutating a channel getter | `node.rotate[0] = 5` writes to a throwaway copy | read, edit, assign back |
| `clip.rotate += 5` | the block getter is read-only, so `+=` raises | `np.array(...)` then assign, or use `rotate_y += 5` |
| `rig + delta` | `+` only reads the delta from its **left** operand | `delta + rig`, or `rig.add_delta(delta)` |
| mixing `translate=` between calls | `get_delta` and `add_delta` store different things in the one channel | pass the same value to both |
| `by="name"` with a partial overlap | accepted silently; only a completely empty intersection raises | check `len(delta)` when it matters |
| `by="index"` on mirrored limbs | both arms share a parent index, so left can pair to right | use `by="name"` when sibling order is not guaranteed |
| `reset_cached_data()` | clears every non-annotated attribute — including the `_hierarchy` back-pointer, which detaches the nodes | re-append the nodes, or just write a channel to drop the world-matrix cache |
| `ClipData(rig)` with no `frames=` | `frame_count == 0`; names and parenting read, a channel read raises `ValueError` | pass `frames=N`, or build with `from_poses` |
| `rotate_order = n` on a posed joint | the angles stay and read in the new order, so the joint turns, as Maya's `setAttr` does | `set_rotate_order(n)` keeps the pose |
| a file's user attribute named `tx` (or any short name) | it loads, with one warning a name, but `node.tx` is `translate_x`, which hides it | read it as `node.user_defined_attributes["tx"]["value"]` |
| `node.is` | Maya's short name for `inverseScale` is a Python keyword: a `SyntaxError` | `node.parent_scale_inverse`, the parent's scale: what Maya's `inverseScale` holds where Maya wires it from the parent joint |
| a compensating joint Maya did not wire from its parent joint: under a transform, or under a joint after `cmds.createNode` with `parent=` or `cmds.parent` with `relative=True` | `parent_scale_inverse` is the parent's scale, and `matrix` divides by it; Maya wires `inverseScale` from a joint's scale alone, as `cmds.joint` does under a joint and an absolute `cmds.parent` that leaves the joint right under one: a joint made with `cmds.createNode`, or drawn under a transform, holds `(1, 1, 1)`, one moved with `cmds.parent` the scale of the parent joint it left, unwired, under that transform or under one Maya inserts below it, or with `relative=True` still wired from that joint, and Maya's `m` and `wm` divide by what it holds | `segment_scale_compensate = False` on that joint gives Maya's matrices where Maya's `getAttr <joint>.is` reads `(1, 1, 1)` |
| `clip.frame` | `AttributeError`: a clip has no current frame | `clip.frames[i]` for the pose of frame `i`, `clip.at(n)` by frame number |
| `clip.translate` where one pose is meant | every frame, `(F, N, 3)`; `clip["hip"]` is the node on every frame, not a `TransformData` | `clip.frames[i].translate`, `clip.frames[i]["hip"]` |
| `clip.frames["hip"]`, `clip.frames.match("L_*")` | `TypeError`: `clip.frames[...]` picks frames, an index or a slice | `clip["hip"]`, `clip.match("L_*")` |
| `clip.frames[12]`, `clip.frames[a:b]`, `clip.at(n)` on a row | a live view, not a copy: a write through it lands in the clip | `copy()` for a pose or a clip of its own |
| `clip.at(12.4)` | between two rows: a blend of them, a pose of its own, and a write to it stays out of the clip (it read frame 12, live, up to 4.1.0) | `clip.frames[i]`, or `clip.at(n)` on a row, to write a row |
| `clip.frames[::2].start_frame`, `.end_frame`, `.times` | each row keeps its own frame: 0, 2, 4 (they read 0, 1, 2 up to 4.1.0) | `part.frame_numbers = None` on a copy for one frame after the other |
| `clip.fps = 30` to convert a clip | relabels the frames: the rows stay, the seconds change | `clip.resample(30)` keeps the seconds |
| `isinstance(clip, HierarchyData)` | False: a clip is not a pose | `isinstance(x, (HierarchyData, ClipData))`, or hand over `clip.frames[i]` |
| `clip.frames[a:b] -= pose` (or `+=`) | `TypeError`: `-=` solves every frame of a clip in place, and a view refuses it | `clip -= pose` for every frame; for a range, `clip.frames[a:b] = clip.frames[a:b] - pose` |
