# `cgmath` Reference

Generated from the live code by `gen_reference.py` (kept in the `tools/` folder beside the packages, not in this repository) on 2026-12-20. Do not edit by hand; re-run the script after any API change.

Every public class, property, method, function and constant of the modules below, with the real signature (`inspect.signature`) and the first line of its docstring. To *learn* a subpackage read its `README.md` and `CHEATSHEET.md`; this page is for looking things up.

Conventions: matrices are row-major with translation at `M[3, :3]`; quaternions are `(i, j, k, w)`; the free functions of `cgmath.transforms` take radians while node channels are degrees; rotate orders `XYZ=0 YZX=1 ZXY=2 XZY=3 YXZ=4 ZYX=5`.

---

## Index

- [`cgmath.transforms`](#cgmathtransforms)
- [`cgmath.utils`](#cgmathutils)
- [`cgmath.hierarchy`](#cgmathhierarchy)
- [`cgmath.geometry`](#cgmathgeometry)
- [`cgmath.data`](#cgmathdata)
- [`cgmath.geometry.mesh`](#cgmathgeometrymesh)
- [`cgmath.geometry.map`](#cgmathgeometrymap)
- [`cgmath.geometry.morph_target`](#cgmathgeometrymorph_target)
- [`cgmath.geometry.material`](#cgmathgeometrymaterial)
- [`cgmath.geometry.camera`](#cgmathgeometrycamera)
- [`cgmath.geometry.light`](#cgmathgeometrylight)
- [`cgmath.geometry.skin_weights`](#cgmathgeometryskin_weights)
- [`cgmath.geometry.bspline`](#cgmathgeometrybspline)
- [`cgmath.geometry.bspline_patch`](#cgmathgeometrybspline_patch)
- [`cgmath.geometry._bilinear_surface`](#cgmathgeometry_bilinear_surface)
- [`cgmath.geometry._cdt`](#cgmathgeometry_cdt)
- [`cgmath.geometry.sdf`](#cgmathgeometrysdf)
- [`cgmath.geometry.pack`](#cgmathgeometrypack)
- [`cgmath.geometry.resample`](#cgmathgeometryresample)
- [`cgmath.geometry.robust_skinweights_transfer_bilinear`](#cgmathgeometryrobust_skinweights_transfer_bilinear)
- [`cgmath.geometry.deform`](#cgmathgeometrydeform)
- [`cgmath.geometry.utils`](#cgmathgeometryutils)
- [`cgmath.render`](#cgmathrender)
- [`cgmath.render.scene`](#cgmathrenderscene)
- [`cgmath.render.frame`](#cgmathrenderframe)
- [`cgmath.render.camera`](#cgmathrendercamera)
- [`cgmath.render.raytracer`](#cgmathrenderraytracer)
- [`cgmath.render.texture`](#cgmathrendertexture)
- [`cgmath.formats`](#cgmathformats)
- [`cgmath.formats.glb`](#cgmathformatsglb)
- [`cgmath.formats.fbx`](#cgmathformatsfbx)
- [`cgmath.formats.usd.stage`](#cgmathformatsusdstage)
- [`cgmath.formats.usd.prim`](#cgmathformatsusdprim)
- [`cgmath.rbf._kernels`](#cgmathrbf_kernels)
- [`cgmath.constraints`](#cgmathconstraints)

---

## `cgmath.transforms`

batched matrix, quaternion, euler, axis-angle and vector math (implemented in `transforms/main.py`, re-exported at the package root).

> Unified transforms math module.

Functions:

```text
axis_angle_to_euler(axis, angle=0.0, axes=0)
    Convert axis-angle pairs to euler angles.
axis_angle_to_matrix(axis, angle=0.0)
    Convert axis-angle pairs to 4x4 rotation matrices.
axis_angle_to_quaternion(axis, angle=0.0)
    Convert axis-angle pairs to quaternions.  Backed by ``_axis_angle_to_quaternion``.
euler_filter(euler, axes)
    Remove branch jumps from euler angles sampled over time.
euler_random(n, seed=None)
    Generate ``n`` random euler angles in radians.
euler_reorder(euler, from_axes, to_axes)
    Convert euler angles from one rotate order to another.
euler_slerp(euler0, euler1, weight=0.5, axes0=0, axes1=0, axes=0, shortest=True)
    Spherical interpolation between two lists of euler angles.
euler_to_matrix(euler, axes=0)
    Convert euler angles to 4x4 transform matrices.
euler_to_quaternion(euler, axes=0)
    Convert euler angles to quaternions.
matrix_decompose(matrix: 'np.ndarray') -> 'typing.Tuple[np.ndarray, np.ndarray, np.ndarray]'
    Decompose a 4x4 matrix into ``(translation, rotation, scale)`` 4x4s.
matrix_delta(parent_matrix: 'typing.List[float]', child_matrix: 'typing.List[float]') -> 'typing.List[float]'
    Offset transform between a parent and child matrix.
matrix_flatten(matrix: 'typing.List[typing.List[float]]') -> 'typing.List[float]'
    Flatten a 4x4 matrix to a Maya-style flat 16-element list.
matrix_identity(count)
    Build a stack of identity 4x4 matrices.  Backed by ``_matrix_identity``.
matrix_interpolate(matrix0, matrix1, weight=0.5, shortest=True)
    Decomposed SRT interpolation between two lists of transform matrices.
matrix_inverse(matrix)
    Invert a list of 4x4 transform matrices.  Backed by ``_matrix_inverse``.
matrix_local(matrix, parent_matrix)
    Return matrix expressed in the local space of ``parent_matrix``.
matrix_multiply(matrix0, matrix1)
    Multiply pairs of 4x4 transform matrices.
matrix_normalize(matrix)
    Re-orthonormalise the rotation block of transform matrices.
matrix_point_multiply(point, matrix)
    Transform points by 4x4 matrices.  ``P * M`` row-vector convention.
matrix_random(n, seed=None, random_position=False)
    Generate ``n`` random 4x4 rotation matrices.
matrix_slerp(matrix0, matrix1, weight=0.5, shortest=True)
    Spherical interpolation of rotation between two lists of matrices.
matrix_to_euler(matrix, axes=0)
    Convert 4x4 transform matrices to euler angles.
matrix_to_quaternion(matrix)
    Convert 4x4 transform matrices to quaternions.
matrix_transpose(matrix)
    Transpose a list of 4x4 transform matrices.  Backed by ``_matrix_transpose``.
matrix_weighted_rotational(matrices: 'typing.List[np.ndarray]', weights: 'typing.List[float]') -> 'np.ndarray'
    Weighted average of 3x3 rotation matrices via scipy ``Rotation``.
matrix_weighted_transformation(transformation_matrices: 'typing.List[np.ndarray]', weights: 'typing.List[float]', flatten: 'bool' = False) -> 'np.ndarray'
    Compute a weighted average of 4x4 transformation matrices.
quaternion_add(quat0, quat1)
    Component-wise quaternion addition.  Backed by ``_quaternion_add``.
quaternion_conjugate(quat)
    Per-quaternion conjugate.  Backed by ``_quaternion_conjugate``.
quaternion_dot(quat0, quat1)
    Dot product between two lists of quaternions.
quaternion_exp(rotation_vector)
    Exponential of ``(N, 3)`` rotation vectors -> ``(N, 4)`` unit quaternions.
quaternion_intermediate(quat_prev, quat_cur, quat_next)
    Squad inner-quadrangle control quaternions ``s_i`` from three keys.
quaternion_inverse(quat)
    Per-quaternion inverse.  Backed by ``_quaternion_inverse``.
quaternion_log(quat)
    Logarithm of unit quaternions -> ``(N, 3)`` rotation vectors.
quaternion_multiply(quat0, quat1)
    Hamilton product of two lists of quaternions.
quaternion_negate(quat)
    Per-quaternion negation.  Backed by ``_quaternion_negate``.
quaternion_nlerp(quat0, quat1, weight=0.5, shortest=True)
    Normalised linear interpolation between two lists of quaternions.
quaternion_normalize(quat)
    Normalise quaternions to unit length.
quaternion_random(n, seed=None)
    Generate ``n`` random unit quaternions.
quaternion_slerp(quat0, quat1, weight=0.5, shortest=True)
    Spherical linear interpolation between two lists of quaternions.
quaternion_squad(quat0, control0, control1, quat1, weight=0.5)
    Cubic (C1-continuous) quaternion spline segment (spherical-and-quadrangle).
quaternion_sub(quat0, quat1)
    Component-wise quaternion subtraction.  Backed by ``_quaternion_sub``.
quaternion_to_euler(quat, axes=0)
    Convert quaternions to euler angles for a given rotate order.
quaternion_to_matrix(quat)
    Convert quaternions to 4x4 rotation matrices.
vector_angle(vector0, vector1)
    Arc angle (radians) between two lists of vectors.
vector_arc_to_euler(vector0, vector1, axes=0)
    Shortest-arc rotation between two lists of vectors as euler angles.
vector_arc_to_matrix(vector0, vector1)
    Shortest-arc rotation between two lists of vectors as 4x4 matrices.
vector_arc_to_quaternion(vector0, vector1)
    Shortest-arc rotation between two lists of vectors as quaternions.
vector_cross(vector0, vector1)
    Cross product of two lists of vectors.  Backed by ``_vector_cross``.
vector_dot(vector0, vector1)
    Dot product of two lists of vectors.  Backed by ``_vector_dot``.
vector_lerp(vector0, vector1, weight=0.5)
    Linear interpolation between two lists of vectors.
vector_magnitude(vector)
    Magnitude (L2 norm) of vectors.  Backed by ``_vector_magnitude``.
vector_normalize(vector)
    Normalise vectors to unit length.  Backed by ``_vector_normalize``.
vector_random(n, seed=None, normalize=False)
    Generate ``n`` random vectors in ``[-1, 1]^3``.
vector_slerp(vector0, vector1, weight=0.5)
    Spherical interpolation between two lists of vectors.
vector_to_euler(vector0, vector1, aim_axis=0, up_axis=1, axes=0)
    Build euler angles from aim + up vector pairs.
vector_to_matrix(vector0, vector1, aim_axis=0, up_axis=1)
    Build 4x4 rotation matrices from aim + up vector pairs.
vector_to_quaternion(vector0, vector1, aim_axis=0, up_axis=1)
    Build quaternions from aim + up vector pairs.
```

Constants:

```text
X = 0
XYZ = 0
XZY = 3
Y = 1
YXZ = 4
YZX = 1
Z = 2
ZXY = 2
ZYX = 5
```

## `cgmath.utils`

docstring access, timing, pretty JSON, the test runner.

#### `json`

Provides a json module-like interface to read/write pretty_json

```text
json()
```

Methods:

```text
staticmethod dump(obj: 'list | dict | tuple | np.ndarray', fp: 'IO[str]', indent: 'int' = 4, max_line_width: 'int' = 80) -> 'None'
staticmethod dumps(obj: 'list | dict | tuple | np.ndarray', indent: 'int' = 4, max_line_width: 'int' = 80) -> 'str'
staticmethod load(*args, **kwargs)
staticmethod loads(*args, **kwargs)
```

Functions:

```text
docstring(obj: 'Any') -> 'str'
    Return the docstring of any Python object as a plain string.
info(obj: 'Any') -> 'str'
    Return the docstring of any Python object as a plain string.
pretty_json(data: 'dict | list | tuple', indent: 'int' = 4, max_line_width: 'int' = 80) -> 'str'
    Serialize data to human-readable JSON with columnar array formatting.
profile(cmd: 'str', n: 'int' = 1) -> 'float'
    simple speed profiler
run_tests(target: 'str | Sequence[str] | None' = None, verbosity: 'int' = 2, failfast: 'bool' = False) -> 'unittest.TestResult'
    runs the package's unit tests: every ``_tests`` suite in the library
```

## `cgmath.hierarchy`

transform nodes, hierarchies and clips (implemented in `hierarchy/hierarchy.py`).

> Transform nodes, hierarchies and animation clips.

Re-exported classes:

```text
AnimCurveData
ClipData
ClipList
HierarchyData
PerTake
ShapeData
TransformData
TransformList
```

#### `AnimCurveData(Data)`

The keys of one channel: a frame number and a value each, a tangent on

```text
AnimCurveData(values=(), times=None, *, tangents=None, in_tangents=None, out_tangents=None, slopes=None, in_slopes=None, out_slopes=None, in_weights=None, out_weights=None, infinity=None, pre_infinity=None, post_infinity=None)
```

Properties:

```text
in_slopes                          the slope entering each key, value per frame, (K,) float64: what
in_tangents                        the tangent entering each key, (K,) of :data:`TANGENTS`; one name
in_weights                         the length along time, in frames, of the handle entering each
key_count                          how many keys, by its times
mismatch                           why :attr:`valid` reads False, in words; None for a valid curve
out_slopes                         the slope leaving each key, value per frame, (K,) float64, as
out_tangents                       the tangent leaving each key, (K,) of :data:`TANGENTS`; ``"step"``
out_weights                        the length along time, in frames, of the handle leaving each
post_infinity                      what the curve reads after its last key (:data:`INFINITIES`)
pre_infinity                       what the curve reads before its first key (:data:`INFINITIES`)
times                              the frame number of each key, (K,) float64, rising
valid                              Whether the curve can be played and, held by a clip, is what its
values                             the value of each key, (K,) float64
weighted                           whether the curve holds the length of its handles
```

Methods:

```text
copy(self) -> "'AnimCurveData'"
    a curve of its own holding the same keys, the source of no clip
evaluate(self, frames) -> 'np.ndarray'
    The curve on each frame number of ``frames``, float64 of their
tangent_kinds(self) -> 'tuple'
    ``(in_tangents, out_tangents)`` as a bridge writes them where the
```

#### `ClipData`

A skeleton over F frames: one table of values, nodes by frames.

```text
ClipData(iterable=None, frames=None, start_frame: 'int' = 0, fps: 'float' = 24.0, take: 'str' = '')
```

Properties:

```text
curves                             The curves the rows are baked from, by channel: ``clip["tip"].curves``
draw_style                         what every frame shares: each node's ``draw_style``
ds                                 Maya's short name for draw_style
end_frame                          the frame number of its last frame, an int where it is whole
fps                                
frame_count                        how many frames it covers
frame_numbers                      The frame number each frame covered sits on, (F,) float64, each
frames                             The frames: ``clip.frames[i]`` is the pose of frame ``i``, live, a
im                                 Maya's short name for inverse_matrix
indices                            returns each node's index in its owning hierarchy
interpolation                      What the clip reads between two rows (:meth:`ClipData.sample`,
inverse_matrix                     every frame's inverse local matrices, (F, N, 4, 4), in one call;
is_view                            whether this is a part of a clip, holding no value of its own
jo                                 Maya's short name for joint_orient
joint_orient                       ``joint_orient`` on every frame, one value a frame of each node covered
joint_orient_matrix                every frame's joint orient matrices, (F, N, 4, 4)
joint_orient_x                     ``joint_orient_x`` on every frame, one value a frame of each node covered
joint_orient_y                     ``joint_orient_y`` on every frame, one value a frame of each node covered
joint_orient_z                     ``joint_orient_z`` on every frame, one value a frame of each node covered
jox                                Maya's short name for joint_orient_x
joy                                Maya's short name for joint_orient_y
joz                                Maya's short name for joint_orient_z
keyed                              (N,) bool, one a node: True where a channel of it is animated
list                               the nodes as the clip stores them, for the code that reads what
m                                  Maya's short name for matrix
matrix                             every frame's local matrices, (F, N, 4, 4); (F, 4, 4) on the axis
name                               every item's name, in order
namespace                          every item's namespace path, ``""`` where it has none
node_type                          what every frame shares: each node's ``node_type``
owner                              the clip this is a part of, None for a clip itself
parent_inverse_matrix              every frame's inverse parent world matrices, (F, N, 4, 4):
parent_matrix                      every frame's parent world matrices, (F, N, 4, 4); (F, 4, 4) on
parent_scale_inverse               every frame's parent scale, (F, N, 3), ones for a root
parent_scale_inverse_matrix        every frame's parent scale inverse matrices, (F, N, 4, 4)
pim                                Maya's short name for parent_inverse_matrix
pm                                 Maya's short name for parent_matrix
post_infinity                      what the clip reads after its last row, as :attr:`pre_infinity`
pre_infinity                       What the clip reads before its first row, as Maya names a curve's
quaternion                         every frame's orientation RO * R * JO as quaternions, (F, n, 4);
r                                  Maya's short name for rotate
ra                                 Maya's short name for rotate_axis
radi                               Maya's short name for radius
radius                             what every frame shares: each node's ``radius``
rax                                Maya's short name for rotate_axis_x
ray                                Maya's short name for rotate_axis_y
raz                                Maya's short name for rotate_axis_z
ro                                 Maya's short name for rotate_order
rotate                             ``rotate`` on every frame, one value a frame of each node covered
rotate_axes                        returns each node's rotate order as a string
rotate_axis                        ``rotate_axis`` on every frame, one value a frame of each node covered
rotate_axis_matrix                 every frame's rotate axis matrices, (F, N, 4, 4)
rotate_axis_x                      ``rotate_axis_x`` on every frame, one value a frame of each node covered
rotate_axis_y                      ``rotate_axis_y`` on every frame, one value a frame of each node covered
rotate_axis_z                      ``rotate_axis_z`` on every frame, one value a frame of each node covered
rotate_interpolation               How ``rotate`` reads between two rows of a linear clip:
rotate_matrix                      every frame's rotate matrices, (F, N, 4, 4), in each node's order
rotate_order                       every node's rotate order, 0..5
rotate_x                           ``rotate_x`` on every frame, one value a frame of each node covered
rotate_y                           ``rotate_y`` on every frame, one value a frame of each node covered
rotate_z                           ``rotate_z`` on every frame, one value a frame of each node covered
rx                                 Maya's short name for rotate_x
ry                                 Maya's short name for rotate_y
rz                                 Maya's short name for rotate_z
s                                  Maya's short name for scale
scale                              ``scale`` on every frame, one value a frame of each node covered
scale_matrix                       every frame's scale matrices, (F, N, 4, 4); (F, 4, 4) on the axis
scale_x                            ``scale_x`` on every frame, one value a frame of each node covered
scale_y                            ``scale_y`` on every frame, one value a frame of each node covered
scale_z                            ``scale_z`` on every frame, one value a frame of each node covered
segment_scale_compensate           what every frame shares: each node's ``segment_scale_compensate``
sh                                 Maya's short name for shear
shear                              ``shear`` on every frame, one value a frame of each node covered
shear_matrix                       every frame's shear matrices, (F, N, 4, 4)
shear_xy                           ``shear_xy`` on every frame, one value a frame of each node covered
shear_xz                           ``shear_xz`` on every frame, one value a frame of each node covered
shear_yz                           ``shear_yz`` on every frame, one value a frame of each node covered
shxy                               Maya's short name for shear_xy
shxz                               Maya's short name for shear_xz
shyz                               Maya's short name for shear_yz
ssc                                Maya's short name for segment_scale_compensate
start_frame                        the frame number of its first frame, an int where it is whole
sx                                 Maya's short name for scale_x
sy                                 Maya's short name for scale_y
sz                                 Maya's short name for scale_z
t                                  Maya's short name for translate
take                               the name of the take the clip holds (:attr:`_Clip.take`)
times                              the time of each frame in seconds: its frame number over the rate
translate                          ``translate`` on every frame, one value a frame of each node covered
translate_matrix                   every frame's translate matrices, (F, N, 4, 4)
translate_x                        ``translate_x`` on every frame, one value a frame of each node covered
translate_y                        ``translate_y`` on every frame, one value a frame of each node covered
translate_z                        ``translate_z`` on every frame, one value a frame of each node covered
tx                                 Maya's short name for translate_x
ty                                 Maya's short name for translate_y
tz                                 Maya's short name for translate_z
unique_name                        whether each node's name is its own in its owning hierarchy
user_channels                      The user attributes the clip animates, ``{uuid: {name: rows}}``: each
uuid                               returns a list of all node uuids
v                                  Maya's short name for visibility
visibility                         every frame's visibility, (F, N) bool, a copy; (F,) on the axis of
wim                                Maya's short name for world_inverse_matrix
wm                                 Maya's short name for world_matrix
world_inverse_matrix               every frame's inverse world matrices, (F, N, 4, 4), in one call;
world_matrix                       every frame's world matrices, (F, N, 4, 4); (F, 4, 4) on the axis
```

Methods:

```text
add_delta(self, delta, by: 'str' = 'index', translate: 'bool' = True) -> "'ClipData'"
    Every frame with ``delta`` applied, a new ClipData
add_prefix(self, prefix: 'str') -> 'None'
    adds a prefix to the node's name
add_suffix(self, suffix: 'str') -> 'None'
    adds a suffix to the node's name
add_user_attribute(self, name: 'str', value: 'Any', attribute_type: 'Optional[str]' = None, keyable: 'bool' = True, enum_names: 'Optional[str]' = None) -> 'None'
    add_user_attribute() on every node of the view, all or nothing
aim_at(self, target, aim_axis=0, up_axis=1, up=(0.0, 1.0, 0.0))
    turns the nodes on every frame at once, each frame as
append(self, node: "'TransformData'") -> 'None'
at(self, frame) -> 'HierarchyData'
    The pose at frame number ``frame``.
clear(self)
    S.clear() -> None -- remove all items from S
clear_curves(self) -> 'None'
    Drops the curves the rows are baked from (:attr:`curves`), of the
copy(self) -> "'ClipData'"
    a ClipData that owns what it holds: this clip, or this part of one
count(self, value)
    S.count(value) -> integer -- return number of occurrences of value
extend(self, iterable) -> 'None'
    appends every node in turn, as append() would, joining them together
classmethod from_bytes(cls, data: bytes) -> Any
    the list npz bytes hold, read as :meth:`from_dict` reads a tree
classmethod from_dict(cls, data: 'dict') -> "'TransformList'"
    The list a tree describes. A view is not a file: a saved tree, one
classmethod from_json(cls, text: str) -> Any
    the list json text holds, :meth:`to_json`'s, read as :meth:`from_dict` reads a tree
classmethod from_poses(cls, poses, start_frame: 'int' = 0, fps: 'float' = 24.0, frames=None) -> "'ClipData'"
    builds a clip from a sequence of HierarchyData poses
get(self, name: str, default: Any = None) -> Any
    the first item named ``name``, or ``default``
get_branch(self) -> "'TransformList'"
    returns every node in the view and all of their decendents
get_children(self) -> "'TransformList'"
    returns the children of every node in the view, without duplicates
get_delta(self, other, by: 'str' = 'index', translate: 'bool' = True) -> "'ClipData'"
    The delta of every frame against ``other``, a new ClipData
get_parent_matrix(self) -> 'np.ndarray'
    every frame's parent matrix (:attr:`parent_matrix`)
get_parents(self) -> 'np.ndarray'
    returns each node's parent index in its owning hierarchy, -1 for none
get_roots(self) -> "'TransformList'"
    returns all contained nodes parented to the world
index(self, obj, start=0, stop=None) -> 'int'
    The position of a node, given as the node, its uuid or its name,
insert(self, index: 'int', node: "'TransformData'") -> 'None'
classmethod load(cls, filename: str, mode: Optional[str] = None, **kwargs) -> Any
    Loads the data from a file: ``mode``, or the type the file reads as
classmethod load_fbx(cls, filename, verbose: 'bool' = True) -> "'ClipData'"
    the active take of an fbx file over every node, as
classmethod load_glb(cls, filename: 'str', scale_factor: 'float' = 100.0, animation: 'int' = 0, fps: 'float' = 24.0, start_frame: 'int' = 0) -> "'ClipData'"
    builds a clip from a glb's animation
classmethod load_json(cls, filename: str) -> Any
    the list a json file holds, read as :meth:`load` reads one
classmethod load_npz(cls, filename: str) -> Any
    the list an npz file holds, read as :meth:`load` reads one
classmethod load_pickle(cls, filename: str) -> Any
    the list a pickle holds, read as :meth:`load` reads one
match(self, *args, exclude: 'bool' = False, exact: 'bool' = True) -> "'TransformList'"
    returns a TransformList object with matching names
match_matrix(self, other) -> 'None'
    matches world matrices on every frame at once (:meth:`_FrameAxis.match_matrix`)
match_rotate(self, other) -> 'None'
    matches world orientations on every frame at once (:meth:`_FrameAxis.match_rotate`)
match_translate(self, other, x: 'bool' = True, y: 'bool' = True, z: 'bool' = True) -> 'None'
    matches world positions on every frame at once (:meth:`_FrameAxis.match_translate`)
orient_chain(self, *args, **kwargs) -> 'None'
    refused: orient_chain edits the rest pose a clip is made from
pop(self, index=-1) -> 'TransformData'
rebake(self) -> 'int'
    Bakes the rows again from the curves they have (:attr:`curves`),
remove(self, value)
    S.remove(value) -- remove first occurrence of value.
renew_uuids(self, mapping: 'Optional[dict]' = None) -> 'dict'
    Fresh uuids on every node, in place, the parent links rewired: the
resample(self, fps: 'float') -> "'ClipData'"
    A clip of its own at ``fps`` frames a second that plays as this one
reset_cached_data(self)
    resets cached data
reverse(self)
    S.reverse() -- reverse *IN PLACE*
sample(self, frames=None) -> "'ClipData'"
    A clip of its own with a row on each frame number of ``frames``,
save(self, filename: str, mode: Optional[str] = None, **kwargs) -> str
    Saves the list as ``mode``, or as the file's extension says, through
save_fbx(self, filename, as_ascii=False)
    the clip written as one take, as ``cgmath.formats.save_fbx(filename,
save_json(self, filename: str) -> str
save_npz(self, filename: str, compression=8) -> str
save_pickle(self, filename: str) -> str
set_joint_orient_to_rotate(self) -> 'None'
    sets joint_orient to 0 and applies all rotation to rotate
set_parent(self, parent: "Union['TransformData', str, None]", world_space: 'bool' = True) -> 'None'
    sets all the nodes under a given parent
set_rotate_order(self, order) -> 'None'
    Changes every node's rotate order and keeps the pose.
set_rotate_to_joint_orient(self) -> 'None'
    sets rotate to 0 and applies all rotation to joint_orient
sort(self, key=None, reverse=False) -> 'None'
    sorts the nodes in place, by name unless ``key`` says otherwise
strip_namespace(self, namespace: Optional[str] = None) -> None
    ``strip_namespace()`` on every item, all or nothing.
swapaxes(self, axis0: 'int', axis1: 'int', negate: 'bool' = False, swap_rotate_order: 'bool' = False) -> 'None'
    swaps two local axes on every node in the view
to_attributes(self, mapping: 'dict' = {'_scale': 'scale', '_shear': 'shear', '_rotate': 'rotate', '_translate': 'translate', '_rotate_order': 'rotateOrder', '_rotate_axis': 'rotateAxis', '_joint_orient': 'jointOrient', '_segment_scale_compensate': 'segmentScaleCompensate', '_radius': 'radius', '_visibility': 'visibility', '_draw_style': 'drawStyle'}) -> 'List[dict]'
    every node's attributes over the frames covered, a list of dicts:
to_bytes(self) -> bytes
    returns a bytes object from the zipped data
to_dict(self) -> 'dict'
to_json(self) -> str
    formats the data as human readable json
```

#### `ClipList(DataList)`

Every take of a file, one :class:`ClipData` each, over one skeleton.

```text
ClipList(iterable=None)
```

Properties:

```text
active                             the active take, a ClipData: the one set, while it is in the list,
curves                             ``curves`` of every take, a PerTake
draw_style                         ``draw_style`` of every take, a PerTake; a write reaches every take or none
ds                                 ``draw_style`` of every take, a PerTake; a write reaches every take or none
end_frame                          ``end_frame`` of every take, a PerTake
fps                                ``fps`` of every take, a PerTake; a write reaches every take or none
frame                              
frame_count                        ``frame_count`` of every take, a PerTake
frame_numbers                      ``frame_numbers`` of every take, a PerTake; a write reaches every take or none
frames                             every take's frame axis, as a _Takes
im                                 ``inverse_matrix`` of every take, a PerTake
interpolation                      ``interpolation`` of every take, a PerTake; a write reaches every take or none
inverse_matrix                     ``inverse_matrix`` of every take, a PerTake
jo                                 ``joint_orient`` of every take, a PerTake; a write reaches every take or none
joint_orient                       ``joint_orient`` of every take, a PerTake; a write reaches every take or none
joint_orient_x                     ``joint_orient_x`` of every take, a PerTake; a write reaches every take or none
joint_orient_y                     ``joint_orient_y`` of every take, a PerTake; a write reaches every take or none
joint_orient_z                     ``joint_orient_z`` of every take, a PerTake; a write reaches every take or none
jox                                ``joint_orient_x`` of every take, a PerTake; a write reaches every take or none
joy                                ``joint_orient_y`` of every take, a PerTake; a write reaches every take or none
joz                                ``joint_orient_z`` of every take, a PerTake; a write reaches every take or none
keyed                              ``keyed`` of every take, a PerTake
m                                  ``matrix`` of every take, a PerTake; a write reaches every take or none
matrix                             ``matrix`` of every take, a PerTake; a write reaches every take or none
node_type                          ``node_type`` of every take, a PerTake; a write reaches every take or none
parent_inverse_matrix              ``parent_inverse_matrix`` of every take, a PerTake
parent_matrix                      ``parent_matrix`` of every take, a PerTake
pim                                ``parent_inverse_matrix`` of every take, a PerTake
pm                                 ``parent_matrix`` of every take, a PerTake
post_infinity                      ``post_infinity`` of every take, a PerTake; a write reaches every take or none
pre_infinity                       ``pre_infinity`` of every take, a PerTake; a write reaches every take or none
quaternion                         ``quaternion`` of every take, a PerTake; a write reaches every take or none
r                                  ``rotate`` of every take, a PerTake; a write reaches every take or none
ra                                 ``rotate_axis`` of every take, a PerTake; a write reaches every take or none
radi                               ``radius`` of every take, a PerTake; a write reaches every take or none
radius                             ``radius`` of every take, a PerTake; a write reaches every take or none
rax                                ``rotate_axis_x`` of every take, a PerTake; a write reaches every take or none
ray                                ``rotate_axis_y`` of every take, a PerTake; a write reaches every take or none
raz                                ``rotate_axis_z`` of every take, a PerTake; a write reaches every take or none
ro                                 ``rotate_order`` of every take, a PerTake; a write reaches every take or none
rotate                             ``rotate`` of every take, a PerTake; a write reaches every take or none
rotate_axis                        ``rotate_axis`` of every take, a PerTake; a write reaches every take or none
rotate_axis_x                      ``rotate_axis_x`` of every take, a PerTake; a write reaches every take or none
rotate_axis_y                      ``rotate_axis_y`` of every take, a PerTake; a write reaches every take or none
rotate_axis_z                      ``rotate_axis_z`` of every take, a PerTake; a write reaches every take or none
rotate_interpolation               ``rotate_interpolation`` of every take, a PerTake; a write reaches every take or none
rotate_order                       ``rotate_order`` of every take, a PerTake; a write reaches every take or none
rotate_x                           ``rotate_x`` of every take, a PerTake; a write reaches every take or none
rotate_y                           ``rotate_y`` of every take, a PerTake; a write reaches every take or none
rotate_z                           ``rotate_z`` of every take, a PerTake; a write reaches every take or none
rx                                 ``rotate_x`` of every take, a PerTake; a write reaches every take or none
ry                                 ``rotate_y`` of every take, a PerTake; a write reaches every take or none
rz                                 ``rotate_z`` of every take, a PerTake; a write reaches every take or none
s                                  ``scale`` of every take, a PerTake; a write reaches every take or none
scale                              ``scale`` of every take, a PerTake; a write reaches every take or none
scale_x                            ``scale_x`` of every take, a PerTake; a write reaches every take or none
scale_y                            ``scale_y`` of every take, a PerTake; a write reaches every take or none
scale_z                            ``scale_z`` of every take, a PerTake; a write reaches every take or none
segment_scale_compensate           ``segment_scale_compensate`` of every take, a PerTake; a write reaches every take or none
sh                                 ``shear`` of every take, a PerTake; a write reaches every take or none
shear                              ``shear`` of every take, a PerTake; a write reaches every take or none
shear_xy                           ``shear_xy`` of every take, a PerTake; a write reaches every take or none
shear_xz                           ``shear_xz`` of every take, a PerTake; a write reaches every take or none
shear_yz                           ``shear_yz`` of every take, a PerTake; a write reaches every take or none
shxy                               ``shear_xy`` of every take, a PerTake; a write reaches every take or none
shxz                               ``shear_xz`` of every take, a PerTake; a write reaches every take or none
shyz                               ``shear_yz`` of every take, a PerTake; a write reaches every take or none
ssc                                ``segment_scale_compensate`` of every take, a PerTake; a write reaches every take or none
start_frame                        ``start_frame`` of every take, a PerTake; a write reaches every take or none
sx                                 ``scale_x`` of every take, a PerTake; a write reaches every take or none
sy                                 ``scale_y`` of every take, a PerTake; a write reaches every take or none
sz                                 ``scale_z`` of every take, a PerTake; a write reaches every take or none
t                                  ``translate`` of every take, a PerTake; a write reaches every take or none
take                               every take's name, in order; written, one name for every take or
translate                          ``translate`` of every take, a PerTake; a write reaches every take or none
translate_x                        ``translate_x`` of every take, a PerTake; a write reaches every take or none
translate_y                        ``translate_y`` of every take, a PerTake; a write reaches every take or none
translate_z                        ``translate_z`` of every take, a PerTake; a write reaches every take or none
tx                                 ``translate_x`` of every take, a PerTake; a write reaches every take or none
ty                                 ``translate_y`` of every take, a PerTake; a write reaches every take or none
tz                                 ``translate_z`` of every take, a PerTake; a write reaches every take or none
uuid                               ``uuid`` of every take, a PerTake
v                                  ``visibility`` of every take, a PerTake; a write reaches every take or none
visibility                         ``visibility`` of every take, a PerTake; a write reaches every take or none
wim                                ``world_inverse_matrix`` of every take, a PerTake
wm                                 ``world_matrix`` of every take, a PerTake; a write reaches every take or none
world_inverse_matrix               ``world_inverse_matrix`` of every take, a PerTake
world_matrix                       ``world_matrix`` of every take, a PerTake; a write reaches every take or none
```

Methods:

```text
add_delta(self, delta, by: 'str' = 'index', translate: 'bool' = True) -> "'ClipList'"
    every take's :meth:`ClipData.add_delta`, with another ClipList's
append(self, clip) -> 'None'
    appends a take over the list's skeleton, the first take's, its
clear_curves(self) -> 'None'
    every take's :meth:`ClipData.clear_curves`
get(self, take: 'str', default=None)
    the first take named ``take``, or ``default``
get_delta(self, other, by: 'str' = 'index', translate: 'bool' = True) -> "'ClipList'"
    every take's :meth:`ClipData.get_delta`, against another
index(self, value, start=0, stop=None) -> 'int'
    the position of the first take named ``value``, or of that clip,
insert(self, index, clip) -> 'None'
    inserts a take, as :meth:`append` admits one
classmethod load_fbx(cls, filename, verbose: 'bool' = True) -> "'ClipList'"
    every take of an fbx file over every node, as
classmethod load_glb(cls, filename: 'str', scale_factor: 'float' = 100.0, fps: 'float' = 24.0) -> "'ClipList'"
    every animation of a glb file, one :class:`ClipData` each
match(self, *args, exclude: 'bool' = False, exact: 'bool' = True) -> '_Takes'
    every take's ``match``, the nodes it selects on every frame, as a
rebake(self) -> 'int'
    every take's :meth:`ClipData.rebake`; returns how many channels
renew_uuids(self, mapping: 'Optional[dict]' = None) -> 'dict'
    ``renew_uuids(mapping)`` on every take with one mapping: the takes
resample(self, fps: 'float') -> "'ClipList'"
    every take's :meth:`ClipData.resample`, a ClipList of its own;
sample(self, frames=None) -> "'ClipList'"
    every take's :meth:`ClipData.sample`, a ClipList of its own: with
save_fbx(self, filename, as_ascii=False) -> 'None'
    every take written to one file, as ``cgmath.formats.save_fbx(filename,
set_joint_orient_to_rotate(self) -> None
    ClipData.set_joint_orient_to_rotate() on every take, every take or none
set_parent(self, parent: "Union['TransformData', str, None]", world_space: 'bool' = True) -> None
    ClipData.set_parent() on every take, every take or none
set_rotate_order(self, order) -> None
    ClipData.set_rotate_order() on every take, every take or none
set_rotate_to_joint_orient(self) -> None
    ClipData.set_rotate_to_joint_orient() on every take, every take or none
sort(self, key=None, reverse: 'bool' = False) -> 'None'
    orders the takes, by their names unless ``key`` says otherwise
strip_namespace(self, namespace: 'Optional[str]' = None) -> 'None'
    ``strip_namespace()`` on every take, every take or none: a take
swapaxes(self, axis0: 'int', axis1: 'int', negate: 'bool' = False, swap_rotate_order: 'bool' = False) -> None
    ClipData.swapaxes() on every take, every take or none
```

#### `HierarchyData(TransformList)`

Owning container for a hierarchy of ``TransformData`` nodes.

```text
HierarchyData(iterable=None)
```

Methods:

```text
append(self, node: "'TransformData'") -> 'None'
    S.append(value) -- append value to the end of the sequence
extend(self, iterable) -> 'None'
    appends every node in turn, as append() would, joining them together
insert(self, index: 'int', node: "'TransformData'") -> 'None'
    S.insert(index, value) -- insert value before index
pop(self, index=-1) -> 'TransformData'
    S.pop([index]) -> item -- remove and return item at index (default last).
renew_uuids(self, mapping: 'Optional[dict]' = None) -> 'dict'
    Fresh uuids on every node, in place, the parent links rewired: the
sort(self, key=None, reverse=False) -> 'None'
    sorts the nodes in place, by name unless ``key`` says otherwise
```

#### `PerTake(list)`

One value per take of a :class:`ClipList`, in take order.

```text
PerTake(iterable=(), /)
```

#### `ShapeData(Data)`

The base of every shape: a ``uuid`` of its own, made when none is given,

```text
ShapeData(*, uuid: Optional[str] = None, parent_uuid: Optional[str] = None) -> None
```

Fields:

```text
uuid: Optional = None
parent_uuid: Optional = None
```

Methods:

```text
transform(self, hierarchy) -> Optional[cgmath.hierarchy.hierarchy.TransformData]
    The transform of ``hierarchy`` this shape sits under: the node whose
world_matrix(self, hierarchy) -> numpy.ndarray
    Where the shape sits: the world matrix of its transform in
```

#### `TransformData(Data)`

TransformData(name: 'str', node_type: 'Optional[str]' = 'transform', uuid: 'Optional[str]' = None, parent_uuid: 'Optional[str]' = None, scale: 'Optional[np.ndarray]' = None, rotate: 'Optional[np.ndarray]' = None, translate: 'Optional[np.ndarray]' = None, rotate_order: 'Optional[int]' = None, rotate_axis: 'Optional[np.ndarray]' = None, joint_orient: 'Optional[np.ndarray]' = None, visibility: 'Optional[bool]' = None, segment_scale_compensate: 'Optional[bool]' = None, radius: 'Optional[float]' = None, draw_style: 'Optional[int]' = None, user_defined_attributes: 'Optional[dict]' = None, shear: 'Optional[np.ndarray]' = None)

```text
TransformData(name: 'str', node_type: 'Optional[str]' = 'transform', uuid: 'Optional[str]' = None, parent_uuid: 'Optional[str]' = None, scale: 'Optional[np.ndarray]' = None, rotate: 'Optional[np.ndarray]' = None, translate: 'Optional[np.ndarray]' = None, rotate_order: 'Optional[int]' = None, rotate_axis: 'Optional[np.ndarray]' = None, joint_orient: 'Optional[np.ndarray]' = None, visibility: 'Optional[bool]' = None, segment_scale_compensate: 'Optional[bool]' = None, radius: 'Optional[float]' = None, draw_style: 'Optional[int]' = None, user_defined_attributes: 'Optional[dict]' = None, shear: 'Optional[np.ndarray]' = None)
```

Fields:

```text
name: str = None
node_type: Optional[str] = 'transform'
uuid: Optional[str] = None
parent_uuid: Optional[str] = None
user_defined_attributes: dict
```

Properties:

```text
draw_style                         
ds                                 Maya's short name for draw_style
im                                 Maya's short name for inverse_matrix
index                              return's the node's index in the assigned hierarchy
inverse_matrix                     the inverse of matrix, Maya's inverseMatrix; read only
jo                                 Maya's short name for joint_orient
joint_orient                       
joint_orient_matrix                
joint_orient_x                     
joint_orient_y                     
joint_orient_z                     
jox                                Maya's short name for joint_orient_x
joy                                Maya's short name for joint_orient_y
joz                                Maya's short name for joint_orient_z
m                                  Maya's short name for matrix
matrix                             computes the local transform matrix
parent_inverse_matrix              the inverse of parent_matrix, Maya's parentInverseMatrix; read only
parent_matrix                      the parent's world matrix, Maya's parentMatrix; read only
parent_name                        the name of the node's parent, None for a root; read only
parent_scale_inverse               
parent_scale_inverse_matrix        
pim                                Maya's short name for parent_inverse_matrix
pm                                 Maya's short name for parent_matrix
quaternion                         rotation as a quaterion
r                                  Maya's short name for rotate
ra                                 Maya's short name for rotate_axis
radi                               Maya's short name for radius
radius                             
rax                                Maya's short name for rotate_axis_x
ray                                Maya's short name for rotate_axis_y
raz                                Maya's short name for rotate_axis_z
ro                                 Maya's short name for rotate_order
rotate                             
rotate_axes                        returns the rotate order as a string
rotate_axis                        
rotate_axis_matrix                 
rotate_axis_x                      
rotate_axis_y                      
rotate_axis_z                      
rotate_matrix                      
rotate_order                       the rotate order, 0..5: xyz, yzx, zxy, xzy, yxz, zyx
rotate_x                           
rotate_y                           
rotate_z                           
rx                                 Maya's short name for rotate_x
ry                                 Maya's short name for rotate_y
rz                                 Maya's short name for rotate_z
s                                  Maya's short name for scale
scale                              
scale_matrix                       
scale_x                            
scale_y                            
scale_z                            
segment_scale_compensate           
sh                                 Maya's short name for shear
shear                              Maya's shearXY, shearXZ and shearYZ, the components xy, xz and yz
shear_matrix                       the shear factor alone, Sh of S * Sh * RO * ...: the identity
shear_xy                           
shear_xz                           
shear_yz                           
shxy                               Maya's short name for shear_xy
shxz                               Maya's short name for shear_xz
shyz                               Maya's short name for shear_yz
ssc                                Maya's short name for segment_scale_compensate
sx                                 Maya's short name for scale_x
sy                                 Maya's short name for scale_y
sz                                 Maya's short name for scale_z
t                                  Maya's short name for translate
translate                          
translate_matrix                   
translate_x                        
translate_y                        
translate_z                        
tx                                 Maya's short name for translate_x
ty                                 Maya's short name for translate_y
tz                                 Maya's short name for translate_z
unique_name                        returns True if no other node has this name
v                                  Maya's short name for visibility
visibility                         
wim                                Maya's short name for world_inverse_matrix
wm                                 Maya's short name for world_matrix
world_inverse_matrix               the inverse of world_matrix, Maya's worldInverseMatrix; read only
world_matrix                       compute a world matrix
```

Methods:

```text
add_prefix(self, prefix: 'str') -> 'None'
    adds a prefix to the node's name
add_suffix(self, suffix: 'str') -> 'None'
    adds a suffix to the node's name
add_user_attribute(self, name: 'str', value: 'Any', attribute_type: 'Optional[str]' = None, keyable: 'bool' = True, enum_names: 'Optional[str]' = None) -> 'None'
    creates a user defined attribute, then read and set as ``node.name``
aim_at(self, target: "Union['TransformData', str, np.ndarray]", aim_axis: 'Union[int, str, np.ndarray]' = 0, up_axis: 'Union[int, str, np.ndarray]' = 1, up: "Union['TransformData', str, np.ndarray, None]" = (0.0, 1.0, 0.0)) -> "'TransformData'"
    turns this node so its ``aim_axis`` points at ``target`` and its
copy(self) -> "'TransformData'"
    returns a deep copy of self: the object a save and load gives back
get_branch(self) -> "'TransformList'"
    returns a recursive NodeList from of all decendents
get_children(self) -> "'TransformList'"
    returns the node's children, the nodes whose parent_uuid is its uuid
get_parent(self) -> "Union['TransformData', str, None]"
    returns this TransformData's parent TransformData, by its parent_uuid
get_parent_matrix(self) -> 'np.ndarray'
    returns the parent's worldspace matrix
get_root(self) -> "'TransformList'"
    returns a NodeList of the branch from root to self
match_matrix(self, other: "'TransformData'")
    matches the world matrix of a TransformData object
match_rotate(self, other: "'TransformData' | np.ndarray")
    matches the world rotation of a TransformData object
match_translate(self, other: "'TransformData' | np.ndarray", x: 'bool' = True, y: 'bool' = True, z: 'bool' = True)
    matches the world position of a TransformData object
set_joint_orient_to_rotate(self) -> 'None'
    sets joint_orient and rotate_axis to 0 and applies all rotation to rotate
set_node_type(self, node_type: 'str') -> 'None'
    Sets the node type.
set_parent(self, parent: "Union['TransformData', str, None]", world_space: 'bool' = True) -> 'None'
    reparents node to a given parent and resets internal SRTs
set_rotate_order(self, order: 'Union[int, str]') -> 'None'
    Changes the rotate order and keeps the pose.
set_rotate_to_joint_orient(self) -> 'None'
    sets rotate and rotate_axis to 0 and applies all rotation to joint_orient
swapaxes(self, axis0: 'int', axis1: 'int', negate: 'bool' = False, swap_rotate_order: 'bool' = False) -> 'None'
    swaps two of this node's local axes without moving its children
to_attributes(self, mapping: 'dict' = {'_scale': 'scale', '_shear': 'shear', '_rotate': 'rotate', '_translate': 'translate', '_rotate_order': 'rotateOrder', '_rotate_axis': 'rotateAxis', '_joint_orient': 'jointOrient', '_segment_scale_compensate': 'segmentScaleCompensate', '_radius': 'radius', '_visibility': 'visibility', '_draw_style': 'drawStyle'}) -> 'dict'
    returns a dict mapped against expected DCC node attributes
```

#### `TransformList(DataList)`

A plain, non-owning list of ``TransformData`` nodes.

```text
TransformList(iterable=None)
```

Properties:

```text
draw_style                         
ds                                 Maya's short name for draw_style
im                                 Maya's short name for inverse_matrix
indices                            returns each node's index in its owning hierarchy
inverse_matrix                     every node's inverse local matrix, Maya's inverseMatrix; read only
is_view                            whether this is a selection of a hierarchy's or a clip's nodes: a
jo                                 Maya's short name for joint_orient
joint_orient                       
joint_orient_matrix                
joint_orient_x                     
joint_orient_y                     
joint_orient_z                     
jox                                Maya's short name for joint_orient_x
joy                                Maya's short name for joint_orient_y
joz                                Maya's short name for joint_orient_z
m                                  Maya's short name for matrix
matrix                             
node_type                          
owner                              the hierarchy or clip this is a view of: None for one that owns
parent_inverse_matrix              every node's inverse parent matrix, Maya's parentInverseMatrix; read only
parent_matrix                      every node's parent world matrix, Maya's parentMatrix; read only
parent_scale_inverse               
parent_scale_inverse_matrix        
pim                                Maya's short name for parent_inverse_matrix
pm                                 Maya's short name for parent_matrix
quaternion                         
r                                  Maya's short name for rotate
ra                                 Maya's short name for rotate_axis
radi                               Maya's short name for radius
radius                             
rax                                Maya's short name for rotate_axis_x
ray                                Maya's short name for rotate_axis_y
raz                                Maya's short name for rotate_axis_z
ro                                 Maya's short name for rotate_order
rotate                             
rotate_axes                        returns each node's rotate order as a string
rotate_axis                        
rotate_axis_matrix                 
rotate_axis_x                      
rotate_axis_y                      
rotate_axis_z                      
rotate_matrix                      
rotate_order                       every node's rotate order, 0..5
rotate_x                           
rotate_y                           
rotate_z                           
rx                                 Maya's short name for rotate_x
ry                                 Maya's short name for rotate_y
rz                                 Maya's short name for rotate_z
s                                  Maya's short name for scale
scale                              
scale_matrix                       
scale_x                            
scale_y                            
scale_z                            
segment_scale_compensate           
sh                                 Maya's short name for shear
shear                              
shear_matrix                       
shear_xy                           
shear_xz                           
shear_yz                           
shxy                               Maya's short name for shear_xy
shxz                               Maya's short name for shear_xz
shyz                               Maya's short name for shear_yz
ssc                                Maya's short name for segment_scale_compensate
sx                                 Maya's short name for scale_x
sy                                 Maya's short name for scale_y
sz                                 Maya's short name for scale_z
t                                  Maya's short name for translate
translate                          
translate_matrix                   
translate_x                        
translate_y                        
translate_z                        
tx                                 Maya's short name for translate_x
ty                                 Maya's short name for translate_y
tz                                 Maya's short name for translate_z
unique_name                        whether each node's name is its own in its owning hierarchy
uuid                               returns a list of all node uuids
v                                  Maya's short name for visibility
visibility                         
wim                                Maya's short name for world_inverse_matrix
wm                                 Maya's short name for world_matrix
world_inverse_matrix               every node's inverse world matrix, Maya's worldInverseMatrix; read only
world_matrix                       
```

Methods:

```text
add_delta(self, delta: "'HierarchyData'", by: 'str' = 'index', translate: 'bool' = True) -> "'HierarchyData'"
    Return ``self`` with ``delta`` applied, as a new hierarchy.
add_prefix(self, prefix: 'str') -> 'None'
    adds a prefix to the node's name
add_suffix(self, suffix: 'str') -> 'None'
    adds a suffix to the node's name
add_user_attribute(self, name: 'str', value: 'Any', attribute_type: 'Optional[str]' = None, keyable: 'bool' = True, enum_names: 'Optional[str]' = None) -> 'None'
    add_user_attribute() on every node of the view, all or nothing
aim_at(self, target, aim_axis=0, up_axis=1, up=(0.0, 1.0, 0.0)) -> "'TransformList'"
    turns every node so its ``aim_axis`` points at its target and its
append(self, node: "'TransformData'") -> 'None'
    S.append(value) -- append value to the end of the sequence
copy(self) -> "'TransformList'"
    returns a deep copy, owning the nodes it holds.
extend(self, iterable) -> 'None'
    appends every node in turn, exactly as append() would
classmethod from_dict(cls, data: 'dict') -> "'TransformList'"
    The list a tree describes. A view is not a file: a saved tree, one
get_branch(self) -> "'TransformList'"
    returns every node in the view and all of their decendents
get_children(self) -> "'TransformList'"
    returns the children of every node in the view, without duplicates
get_delta(self, other, by: 'str' = 'index', translate: 'bool' = True) -> "'HierarchyData'"
    Return the delta ``self - other``, ie: what ``other`` must gain to
get_parent_matrix(self) -> 'np.ndarray'
    returns every node's parent worldspace matrix
get_parents(self) -> 'np.ndarray'
    returns each node's parent index in its owning hierarchy, -1 for none
get_roots(self) -> "'TransformList'"
    returns all contained nodes parented to the world
index(self, obj, start=0, stop=None) -> 'int'
    The position of a node, given as the node, its uuid or its name,
insert(self, index: 'int', node: "'TransformData'") -> 'None'
    S.insert(index, value) -- insert value before index
classmethod load_fbx(cls, filename, verbose: 'bool' = True)
    the nodes of an fbx file at their own values, whether it holds a
classmethod load_glb(cls, filename: 'str', scale_factor: 'float' = 100.0, pose_frame: 'None | int' = None)
    primitive glb joint loader that supports style2 and momentum glbs
match(self, *args, exclude: 'bool' = False, exact: 'bool' = True) -> "'TransformList'"
    returns a TransformList object with matching names
match_matrix(self, other) -> 'None'
    matches the world matrix of a node or a list of nodes
match_rotate(self, other) -> 'None'
    matches the world rotation of a node, a list of nodes or a rotation
match_translate(self, other, x: 'bool' = True, y: 'bool' = True, z: 'bool' = True) -> 'None'
    matches the world position of a node, a list of nodes or a translation
orient_chain(self, aim_axis: 'Union[int, str, np.ndarray]' = 'x', up_axis: 'Union[int, str, np.ndarray]' = 'y', aim_method: 'str' = 'first', up_method: 'str' = 'fit', up_vector: "Union[np.ndarray, tuple, 'TransformData', str, None]" = None, end_method: 'str' = 'parent', world_space: 'bool' = True) -> 'None'
    orients every node down its chain, as Maya's orient joint does:
save_fbx(self, filename, as_ascii=False)
    the nodes written as a skeleton, as ``cgmath.formats.save_fbx``
set_joint_orient_to_rotate(self) -> 'None'
    sets joint_orient to 0 and applies all rotation to rotate
set_parent(self, parent: "Union['TransformData', str, None]", world_space: 'bool' = True) -> 'None'
    sets all the nodes under a given parent
set_rotate_order(self, order) -> 'None'
    Changes every node's rotate order and keeps the pose.
set_rotate_to_joint_orient(self) -> 'None'
    sets rotate to 0 and applies all rotation to joint_orient
swapaxes(self, axis0: 'int', axis1: 'int', negate: 'bool' = False, swap_rotate_order: 'bool' = False) -> 'None'
    swaps two local axes on every node in the view
to_attributes(self, mapping: 'dict' = {'_scale': 'scale', '_shear': 'shear', '_rotate': 'rotate', '_translate': 'translate', '_rotate_order': 'rotateOrder', '_rotate_axis': 'rotateAxis', '_joint_orient': 'jointOrient', '_segment_scale_compensate': 'segmentScaleCompensate', '_radius': 'radius', '_visibility': 'visibility', '_draw_style': 'drawStyle'}) -> 'List[dict]'
    returns every node's attributes as a list of dicts
to_dict(self) -> 'dict'
    The list as a tree. A view saves as the hierarchy :meth:`copy`
```

Functions:

```text
generate_uuid() -> 'str'
    generates a new unique uuid
load(filename: 'str', mode: 'Optional[str]' = None, **kwargs) -> "'HierarchyData'"
    The hierarchy the file holds, read as ``mode`` says or as the file
load_fbx(filename: 'str', verbose: 'bool' = True) -> "'HierarchyData'"
    The fbx's skeleton: ``HierarchyData.load_fbx()``.
load_glb(filename: 'str', scale_factor: 'float' = 100.0, pose_frame: 'Optional[int]' = None) -> "'HierarchyData'"
    The glb's joint hierarchy, names as in the file: ``HierarchyData.load_glb()``.
validate_uuid(uuid_string: 'str') -> 'bool'
    validates a uuid string
```

Constants:

```text
MAYA_ATTRIBUTE_MAP = {'_scale': 'scale', '_shear': 'shear', '_rotate': 'rotate...
SUPPORTED_NODE_TYPES = ('transform', 'joint', 'locator')
```

## `cgmath.geometry`

the re-exported public surface of the geometry package.

> Move all data types into the same namespace

Re-exported classes:

```text
CameraData
CameraList
CompactSkinData
Data
DataList
DeltaMushData
GeomSubsetData
ImmutableArray
LightData
LightList
MapData
MaterialData
MaterialList
MeshData
MeshList
MorphData
MorphList
NurbsCurveData
NurbsCurveList
NurbsSurfaceData
NurbsSurfaceList
PatchRelaxData
PatchSampleData
RaycastData
SkinData
SkinList
SubdivisionMethod
TriangulateMethod
TriangulateRules
UVData
UVList
```

## `cgmath.data`

the `Data` / `DataList` contract every type is built on.

> The base every cgmath data type is built on, and the files they save as.

#### `ArraySpec`

What an array field holds: one dtype, or a few that are kept as given,

```text
ArraySpec(dtypes, shape)
```

Methods:

```text
coerce(self, value, where: str) -> numpy.ndarray
    ``value`` as this field's array; ``where`` names it in errors
describe(self) -> str
    the shape as written in an error: ``(N, 3)``
```

#### `Data`

Base class with managed serialization.

```text
Data() -> None
```

Properties:

```text
namespace                          the namespace path of the name: ``"A:B"`` for ``A:B:node``, ``""`` for none
```

Methods:

```text
copy(self)
    returns a deep copy of self: the object a save and load gives back
classmethod from_bytes(cls, data: bytes) -> Any
    the object npz bytes hold, read as :meth:`from_dict` reads a tree
classmethod from_dict(cls, data: dict) -> Any
    The object a tree describes, built as this class, whatever class
classmethod from_json(cls, text: str) -> Any
    the object json text holds, :meth:`to_json`'s, read as :meth:`from_dict` reads a tree
classmethod info(cls) -> str
    Returns this class's docstring as a string.
classmethod load(cls, filename: str, mode: Optional[str] = None, **kwargs) -> Any
    Loads the data from a file: ``mode``, or the type the file reads as
classmethod load_json(cls, filename: str) -> Any
    the object a json file holds, read as :meth:`load` reads one
classmethod load_npz(cls, filename: str) -> Any
    the object an npz file holds, read as :meth:`load` reads one
classmethod load_pickle(cls, filename: str) -> Any
    the object a pickle holds, read as :meth:`load` reads one
match(self, *args, exact: bool = True) -> bool
    returns True if name matches any arguments; False without a name (None or no field)
reset_cached_data(self)
    resets cached data: every attribute that is not an annotated field
save(self, filename: str, mode: Optional[str] = None, **kwargs) -> str
    Saves the data as ``mode``, or as the file's extension says, through
save_json(self, filename: str) -> str
save_npz(self, filename: str, compression=8) -> str
save_pickle(self, filename: str) -> str
strip_namespace(self, namespace: Optional[str] = None) -> None
    Removes every namespace from the name, or the one path given.
to_bytes(self) -> bytes
    returns a bytes object from the zipped data
to_dict(self) -> dict
    The data as a tree: every field that differs from its default (one
to_json(self) -> str
    formats the data as human readable json
```

#### `DataList(Generic, MutableSequence)`

A list of Data objects of one class.

```text
DataList(iterable=None)
```

Properties:

```text
name                               every item's name, in order
namespace                          every item's namespace path, ``""`` where it has none
```

Methods:

```text
append(self, value)
    S.append(value) -- append value to the end of the sequence
copy(self)
    returns a deep copy of self: the list a save and load gives back
extend(self, iterable)
    S.extend(iterable) -- extend sequence by appending elements from the iterable
classmethod from_bytes(cls, data: bytes) -> Any
    the list npz bytes hold, read as :meth:`from_dict` reads a tree
classmethod from_dict(cls, data: dict) -> Any
    The list a tree describes, built as this class, whatever class saved
classmethod from_json(cls, text: str) -> Any
    the list json text holds, :meth:`to_json`'s, read as :meth:`from_dict` reads a tree
get(self, name: str, default: Any = None) -> Any
    the first item named ``name``, or ``default``
index(self, value, start=0, stop=None)
    The position of the first item named ``value``, searched from
insert(self, index, value)
    S.insert(index, value) -- insert value before index
classmethod load(cls, filename: str, mode: Optional[str] = None, **kwargs) -> Any
    Loads the data from a file: ``mode``, or the type the file reads as
classmethod load_json(cls, filename: str) -> Any
    the list a json file holds, read as :meth:`load` reads one
classmethod load_npz(cls, filename: str) -> Any
    the list an npz file holds, read as :meth:`load` reads one
classmethod load_pickle(cls, filename: str) -> Any
    the list a pickle holds, read as :meth:`load` reads one
match(self, *args, exclude: bool = False, exact: bool = True) -> Any
    returns a DataList object with matching names
pop(self, index=-1) -> ~_Item
    S.pop([index]) -> item -- remove and return item at index (default last).
reset_cached_data(self)
    resets cached data
save(self, filename: str, mode: Optional[str] = None, **kwargs) -> str
    Saves the list as ``mode``, or as the file's extension says, through
save_json(self, filename: str) -> str
save_npz(self, filename: str, compression=8) -> str
save_pickle(self, filename: str) -> str
sort(self, key=None, reverse=False)
strip_namespace(self, namespace: Optional[str] = None) -> None
    ``strip_namespace()`` on every item, all or nothing.
to_bytes(self) -> bytes
    returns a bytes object from the zipped data
to_dict(self) -> dict
    The list as a tree: its items' trees under ``__items__``, and its
to_json(self) -> str
    formats the data as human readable json
```

#### `ImmutableArray(ndarray)`

A hack used to bypass a python 3.10+ limitation with dataclasses fields and numpy arrays.

```text
ImmutableArray(input_array)
```

Functions:

```text
Array(dtype, *shape)
    The annotation of an array field. ``Array(np.int32, "N")`` is a list of
bytes_to_dict(data: bytes) -> dict
    the tree in npz bytes
dict_to_bytes(data: dict, compression=8) -> bytes
    the npz file of a tree, as bytes
dict_to_zip(data: dict, filename, compression=8) -> None
    writes a tree of dicts, lists, arrays and scalars as an npz file
flatten_nested_lists(xs)
forward(member, returns=None, per_item_ndim: Optional[int] = None, doc: Optional[str] = None)
    One line in a list class's body that passes a member of its items on:
get_annotations(cls)
    returns a dict of all annotations including inherited ones
get_file_type(filename: str) -> str
    The file's type: ``"npz"``, ``"json"`` or ``"pkl"`` for cgmath's own
is_ndarray_annotation(dtype) -> bool
    returns True if an annotation is np.ndarray, or a union holding it
zip_to_dict(filename) -> dict
    reads back the tree :func:`dict_to_zip` wrote
```

Constants:

```text
DTYPES_KEY = '__dtypes__'
FORWARD_MARK = '__cgmath_forward__'
ITEMS_KEY = '__items__'
MISSING = <dataclasses._MISSING_TYPE object at 0x000002DF7FB8EC50>
SHAPES_KEY = '__shapes__'
```

## `cgmath.geometry.mesh`

meshes, UVs, triangulation rules, loaders.

#### `AreaMethod(Enum)`

Create a collection of name/value pairs.

```text
AreaMethod(value, names=None, *, module=None, qualname=None, type=None, start=1, boundary=None)
```

#### `Axis(Enum)`

Create a collection of name/value pairs.

```text
Axis(value, names=None, *, module=None, qualname=None, type=None, start=1, boundary=None)
```

#### `MeshData(ShapeData)`

Polygonal descriptor representing an object with edges, faces and vertices.

```text
MeshData(indices: "Array(np.int32, 'N')", counts: "Array(np.int32, 'N')", points: "Array(np.float64, 'N', 3)", name: 'Optional[str]' = None, hole_faces: "Optional[Array(np.int32, 'N')]" = None, hole_counts: "Optional[Array(np.int32, 'N')]" = None, hole_indices: "Optional[Array(np.int32, 'N')]" = None, normals: "Optional[Array(np.float64, 'N', 3)]" = None, normal_indices: "Optional[Array(np.int32, 'N')]" = None, colors: "Optional[Array(np.float64, 'N', 4)]" = None, color_indices: "Optional[Array(np.int32, 'N')]" = None, hard_edges: "Optional[Array(np.int32, 'N', 2)]" = None, *, uuid: Optional[str] = None, parent_uuid: Optional[str] = None) -> None
```

Fields:

```text
indices: Array(np.int32, 'N')
counts: Array(np.int32, 'N')
points: Array(np.float64, 'N', 3)
name: Optional[str] = None
hole_faces: Optional[Array(np.int32, 'N')] = None
hole_counts: Optional[Array(np.int32, 'N')] = None
hole_indices: Optional[Array(np.int32, 'N')] = None
normals: Optional[Array(np.float64, 'N', 3)] = None
normal_indices: Optional[Array(np.int32, 'N')] = None
colors: Optional[Array(np.float64, 'N', 4)] = None
color_indices: Optional[Array(np.int32, 'N')] = None
hard_edges: Optional[Array(np.int32, 'N', 2)] = None
```

Properties:

```text
area                               
bvh_bezier                         Lazily-built BVH over PN-Quad bicubic Bezier control-point AABBs.
bvh_bilinear                       Lazily-built BVH over per-face vertex AABBs.
bvh_gregory                        Lazily-built BVH over the Gregory patches' control-point AABBs.
closed                             returns True if mesh has no border edges
e2f                                
e2v                                
edge_count                         returns the mesh's face count
f2e                                
f2ue                               
f2v                                
face_count                         returns the mesh's face count
geometry                           returns what you'd consider the geometric construct
has_degenerate_faces               returns True if any face cannot be a polygon
ngons                              returns the ngon count for the mesh
open                               returns True if mesh has border edges
point_count                        returns the mesh's vertex count
points4                            returns self.points as a 4d sequence for matrix math purposes
quads                              returns the quad count for the mesh
shell_count                        returns the number of shells
shell_edges                        returns the shells as edge indices
shell_faces                        returns the shells as face indices
shell_points                       returns the shells as point indices
topology_hash                      The signature of the mesh's structure: a 32-character hex digest of
triangles                          returns the triangle count for the mesh
ue                                 
ue2f                               
ue2v                               
uep                                
v2e                                
v2f                                
v2ue                               
valence                            returns the max valence for the mesh vertices
valid                              
```

Methods:

```text
apply_morph_target(self, target_data) -> 'None'
    Applies a morph target to this mesh.
contains_vertices(self, vertices, contained=True, exclude=False)
    returns the mesh's faces which contains the given vertex indices
delete_faces(self, faces, exclude=False)
    deletes faces at given face indices. The hole metadata (hole_faces)
detach_faces(self, indices=None)
    detaches faces; the colours stay on their corners, and the hard
difference(self, *args, tolerance=1e-06)
    removes overlapping faces of given Mesh objects from self (this is not
edges_to_vertex_pairs(self, edges: 'np.ndarray') -> 'np.ndarray'
    returns the vertex pairs for a given set of edges
edges_to_vertices(self, edges: 'np.ndarray') -> 'np.ndarray'
    returns the vertices for a given set of edges
faces_to_vertices(self, faces: 'np.ndarray') -> 'np.ndarray'
    returns the vertices for a given set of faces
fix_symmetry(self, pivot: 'float' = 0.0, axis: 'int' = 0, side: 'float' = 1.0, tolerance: 'Union[None, float]' = None, force: 'bool' = False) -> 'bool'
    fixes the mesh point symmetry, return True/False if the result is symmetrical
from_faces(self, faces, exclude=False)
    rebuilds a new mesh from given face indices
classmethod from_prim(cls, prim: 'Any') -> "'MeshData'"
    Construct a data object from a mesh prim.
from_vertices(self, vertices, contained=True, exclude=False)
    rebuilds a new mesh from given vertex indices
get_asymmetric_points(self, pivot: 'float' = 0.0, axis: 'int' = 0, tolerance: 'Union[None, float]' = None)
    returns the vertex indices that fail the symmetry test
get_border_edges(self, flatten=False)
    returns all border edges as int32 arrays, one per border loop, or one
get_border_faces(self, flatten=False)
    returns all border faces as int32 arrays, one per border loop, or one
get_border_vertices(self, flatten=False)
    returns all border vertices as int32 arrays, one per border loop, or
get_center_points(self, pivot: 'float' = 0.0, axis: 'int' = 0, tolerance: 'Union[None, float]' = None) -> 'np.ndarray'
    returns the indices of the center points
get_closest_points(self, points: 'np.ndarray', k: 'int' = 1) -> 'Tuple[np.ndarray, np.ndarray]'
    Returns the distances and indices of the closest points to the given points.
get_correspondence(self, mesh: "'MeshData'") -> 'None'
    computes the point correspondence between MeshData objects
get_degenerate_faces(self)
    returns the face indices that cannot be a polygon
get_edge_face_clusters(self, indices: 'np.ndarray') -> 'List[np.ndarray]'
    convert edge face indices to clusters
get_edge_face_geodesic_neighborhood(self, n: 'int | None' = None, max_distance: 'float | None' = None, indices: 'np.ndarray | None' = None, distance_format='sparse')
    Compute the topological edge face neighborhood with distances using Dijkstra's algorithm
get_edge_face_neighbors(self, n: 'int' = 0) -> 'np.ndarray'
    return a matrix of faces neighboring connected edges to faces
get_edge_lengths(self) -> 'np.ndarray'
    Returns the edge lengths.
get_edge_normals(self) -> 'np.ndarray'
get_edge_vertex_clusters(self, indices: 'np.ndarray') -> 'List[np.ndarray]'
    convert edge vertex indices to clusters
get_edge_vertex_geodesic_neighborhood(self, n: 'int | None' = None, max_distance: 'float | None' = None, indices: 'np.ndarray | None' = None, distance_format='sparse')
    Compute the topological edge vertex neighborhood with distances using Dijkstra's algorithm
get_edge_vertex_neighbors(self, n: 'int' = 0) -> 'np.ndarray'
    return a matrix of vertices neighboring connected edges to vertices
get_extent(self, per_face: 'bool' = False) -> 'Tuple[np.ndarray]'
    Returns 2 tuples that represents the extent of this mesh.
get_face_areas(self, method: 'AreaMethod | str' = <AreaMethod.GAUSS: 'gauss'>, samples: 'int' = 10, tolerance: 'float' = 0.0001)
    returns a face area approximation. Triangles and quads are measured
get_face_edge_clusters(self, indices: 'np.ndarray') -> 'List[np.ndarray]'
    convert face edge indices to clusters
get_face_edge_geodesic_neighborhood(self, n: 'int | None' = None, max_distance: 'float | None' = None, indices: 'np.ndarray | None' = None, distance_format='sparse')
    Compute the topological face edge neighborhood with distances using Dijkstra's algorithm
get_face_edge_neighbors(self, n: 'int' = 0) -> 'np.ndarray'
    return a matrix of edges neighboring connected faces to edges
get_face_normals(self, force: 'bool' = False) -> 'np.ndarray'
    Returns the face normals. Computes it if not already computed.
get_face_vertex_angles(self, force: 'bool' = False) -> 'np.ndarray'
    Compute vertex angles in radians as a per face per vertex array
get_face_vertex_clusters(self, indices: 'np.ndarray') -> 'List[np.ndarray]'
    convert face vertex indices to clusters
get_face_vertex_geodesic_neighborhood(self, n: 'int | None' = None, max_distance: 'float | None' = None, indices: 'np.ndarray | None' = None, distance_format='sparse')
    Compute the topological face vertex neighborhood with distances using Dijkstra's algorithm
get_face_vertex_neighbors(self, n: 'int' = 0) -> 'np.ndarray'
    return a matrix of vertices neighboring connected faces to vertices
get_face_vertex_normals(self, force: 'bool' = False) -> 'np.ndarray'
    The shading normal of every face corner, one row a corner of
get_lamina_faces(self)
    returns lamina faces
get_ngons(self)
    returns the face ngon count
get_non_manifold_vertices(self)
    returns non-manifold vertices
get_overlap_vertices(self, tolerance=1e-06)
    returns overlapping pairs of vertices
get_quadrangulate_rules(self, planarity_weight: 'float' = 1.0, squareness_weight: 'float' = 0.5, diagonal_weight: 'float' = 0.5, min_score: 'float' = 0.0, require_convex: 'bool' = True) -> 'np.ndarray'
    Identifies pairs of triangles to merge back into quads.  This is
get_quads(self)
    returns the face indices that are quads
get_subset_rules(self, vertices, exclude=False, min_count=3)
    returns the local vertex slots each face keeps for a vertex subset
get_symmetry_deviation(self, pivot: 'float' = 0.0, axis: 'int' = 0) -> 'np.ndarray'
    returns the min/max distance in the symmetry mapping
get_symmetry_map(self, pivot: 'float' = 0.0, axis: 'int' = 0) -> 'Tuple[np.ndarray, np.ndarray]'
    returns the symmetric mapping for each vertex
get_tangent_space(self, uvdata: "'UVData'") -> 'Tuple[np.ndarray, np.ndarray]'
    Compute MikkTSpace tangent vectors.
get_triangles(self)
    returns the face indices that are triangles
get_triangulate_rules(self, method: 'TriangulateMethod | str' = <TriangulateMethod.FAST: 'fast'>, invert: 'bool' = False, ngons_only: 'bool' = False) -> 'TriangulateRules'
    generates triangulation rules according to specified method
get_unused_points(self)
    returns indices of unused points
get_valence(self)
    returns the number of edges connected to a vertex
get_vertex_edge_clusters(self, indices: 'np.ndarray') -> 'List[np.ndarray]'
    convert vertex edge indices to clusters
get_vertex_edge_geodesic_neighborhood(self, n: 'int | None' = None, max_distance: 'float | None' = None, indices: 'np.ndarray | None' = None, distance_format='sparse')
    Compute the topological vertex edge neighborhood with distances using Dijkstra's algorithm
get_vertex_edge_neighbors(self, n: 'int' = 0) -> 'np.ndarray'
    return a matrix of edges neighboring connected vertices to edges
get_vertex_face_clusters(self, indices: 'np.ndarray') -> 'List[np.ndarray]'
    convert vertex face indices to clusters
get_vertex_face_geodesic_neighborhood(self, n: 'int | None' = None, max_distance: 'float | None' = None, indices: 'np.ndarray | None' = None, distance_format='sparse')
    Compute the topological vertex face neighborhood with distances using Dijkstra's algorithm
get_vertex_face_neighbors(self, n: 'int' = 0) -> 'np.ndarray'
    return a matrix of faces neighboring connected vertices to faces
get_vertex_normals(self, angle_weighted: 'bool' = True, area_weighted: 'bool' = True, force: 'bool' = False, _areas: 'np.ndarray | None' = None) -> 'np.ndarray'
    Computes vertex normals from face normals, on triangles, quads and
get_zero_area_faces(self, tolerance=1e-12)
    returns the face indices enclosing no area
grow_edge_face_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    grows edge face indices by n steps
grow_edge_vertex_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    grows edge vertex indices by n steps
grow_face_edge_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    grows face edge indices by n steps
grow_face_vertex_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    grows face vertex indices by n steps
grow_vertex_edge_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    grows vertex edge indices by n steps
grow_vertex_face_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    grows vertex face indices by n steps
classmethod load_fbx(cls, filename: 'str', name: 'str | None' = None, verbose: 'bool' = True) -> "'MeshData'"
    the first mesh of an fbx file, or the one named ``name``, as
classmethod load_glb(cls, filename: 'str', scale_factor: 'float' = 100.0, name: 'str | None' = None) -> "'MeshData'"
    returns a single MeshData from a glb (first mesh if name is None)
classmethod load_obj(cls, filename: 'str') -> "'MeshData'"
    a basic obj file reader to MeshData
classmethod load_usd(cls, filename: 'str', name: 'str | None' = None) -> "'MeshData'"
    returns a single MeshData from a usd file (the first mesh prim if name is None)
merge(self)
    merges overlapping points; the colours follow the points and the
quadrangulate(self, rules: 'np.ndarray | None' = None) -> 'None'
    Merges pairs of triangles into quads, in-place.
raycast(self, origins: 'MeshData | np.ndarray', directions: 'np.ndarray | None' = None, method: 'SampleMethod | str' = <SampleMethod.BILINEAR: 'bilinear'>, forward_only: 'bool' = True, twosided: 'bool' = True, hard_edges: 'bool' = True) -> "'RaycastData'"
    ray-mesh intersection on bilinear, bicubic Bezier or Gregory patches
recompute_normals(self, angle_weighted: 'bool' = True, area_weighted: 'bool' = True) -> 'None'
    Recompute shading normals from current positions.
rules_to_vertices(self, rules)
    returns the vertices a set of subset rules keeps
sample(self, obj: "Union['MeshData', np.ndarray]", method: 'SampleMethod | str' = <SampleMethod.BILINEAR: 'bilinear'>, iteration_count: 'int' = 100, iteration_tolerance: 'float' = 1e-08, hard_edges: 'bool' = True)
    a humble saddle surface sampler
save_fbx(self, filename: 'str', as_ascii: 'bool' = False) -> 'None'
    writes the mesh to an fbx file, binary unless ``as_ascii``
save_obj(self, filename: 'str') -> 'str'
    Writes the mesh as an obj file: its points, its faces and, when it
set_normals(self, hard_edge_angle: 'float | None' = None, hard_edges: 'np.ndarray | None' = None, angle_weighted: 'bool' = True, area_weighted: 'bool' = True) -> 'None'
    Compute and store face-varying shading normals, on triangles, quads
shrink_edge_face_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    shrinks vertex face indices by n steps
shrink_edge_vertex_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    shrinks edge vertex indices by n steps
shrink_face_edge_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    shrinks face edge indices by n steps
shrink_face_vertex_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    shrinks face vertex indices by n steps
shrink_vertex_edge_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    shrinks vertex edge indices by n steps
shrink_vertex_face_indices(self, indices: 'np.ndarray', n: 'int' = 1) -> 'np.ndarray'
    shrinks vertex face indices by n steps
smooth(self, neighbors: 'np.ndarray | None' = None, indices: 'np.ndarray | None' = None, iterations: 'int | np.ndarray' = 1, receptions: 'float | np.ndarray' = 0.5, contributions: 'float | np.ndarray' = 1.0)
subdivide(self, steps: 'int' = 1, method: 'SubdivisionMethod | str' = <SubdivisionMethod.CATMULL_CLARK: 'catmull-clark'>, keep_borders: 'bool' = False, keep_edges: 'bool' = False, tolerance: 'float' = 0.001, iterations: 'int' = 10000, damping: 'float' = 0.5, hard_edges: 'bool' = False) -> 'None'
    Subdivides the faces in place. The mesh's own points keep their
sum_vertex_normals(self, face_vertex_normals: 'np.ndarray') -> 'np.ndarray'
    Given a face-vertex normal array, sums the normals at of each unique
symmetrical(self, pivot: 'float' = 0.0, axis: 'int' = 0, tolerance: 'float' = 1e-06, check_topology=True, check_normals=True) -> 'bool'
to_prim(self, prim: 'Any') -> 'None'
    Streams data into a prim.
to_uvdata(self, name: 'str | None' = None, axis: 'str | Axis' = <Axis.Y: 'y'>, maintain_ratio=False, swap_uvs=False) -> 'UVData'
    creates an orthogonal projection of the mesh as a UVData object, with
triangulate(self, rules: 'Union[np.ndarray, TriangulateRules]', preserve_order: 'bool' = True) -> 'None'
    triangulates the mesh according to the given method.
union(self, *args)
    combines faces of given Mesh objects to self (this is not a boolean);
vertex_pairs_to_edges(self, verts: 'np.ndarray') -> 'np.ndarray'
    returns the edges for a given set of vertex pairs
vertices_to_edges(self, verts: 'np.ndarray') -> 'np.ndarray'
    returns the edges for a given set of vertices
vertices_to_faces(self, verts: 'np.ndarray') -> 'np.ndarray'
    returns the vertices for a given set of faces
```

#### `MeshList(DataList)`

A list of Data objects of one class.

```text
MeshList(iterable=None)
```

Methods:

```text
fix_symmetry(self, pivot: 'float' = 0.0, axis: 'int' = 0, side: 'float' = 1.0, combined: 'bool' = True, tolerance: 'Union[None, float]' = None) -> 'np.ndarray'
    attempts a symmetry fix on each element or combined.
classmethod load_fbx(cls, filename: 'str', verbose: 'bool' = True) -> "'MeshList'"
    every mesh of an fbx file, as :func:`cgmath.formats.load_fbx`
classmethod load_glb(cls, filename: 'str', scale_factor: 'float' = 100.0) -> "'MeshList'"
    loads all meshes from a glb file into a MeshList
classmethod load_obj(cls, filename: 'str') -> "'MeshList'"
    loads all meshes (groups) from an obj file into a MeshList
classmethod load_usd(cls, filename: 'str') -> "'MeshList'"
    loads all mesh prims from a usd file into a MeshList
merge(self)
    applies merge to all elements
save_fbx(self, filename: 'str', as_ascii: 'bool' = False) -> 'None'
    writes every mesh to one fbx file, binary unless ``as_ascii``: each
```

#### `SampleMethod(Enum)`

Create a collection of name/value pairs.

```text
SampleMethod(value, names=None, *, module=None, qualname=None, type=None, start=1, boundary=None)
```

#### `SubdivisionMethod(Enum)`

what :meth:`MeshData.subdivide`'s steps count, and where it places the points it makes

```text
SubdivisionMethod(value, names=None, *, module=None, qualname=None, type=None, start=1, boundary=None)
```

#### `TriangulateMethod(Enum)`

Create a collection of name/value pairs.

```text
TriangulateMethod(value, names=None, *, module=None, qualname=None, type=None, start=1, boundary=None)
```

#### `TriangulateRules`

Bundled triangulation rules for tri, quad, and n-gon faces.

```text
TriangulateRules(rules: 'np.ndarray', ngon_tris: 'dict') -> None
```

Fields:

```text
rules: np.ndarray
ngon_tris: dict
```

#### `UVData(MeshData)`

UV map topology treated as a Mesh object for resampling purposes

```text
UVData(indices: "Array(np.int32, 'N')", counts: "Array(np.int32, 'N')", points: "Array(np.float64, 'N', 2)", name: 'str' = 'map1', hole_faces: "Optional[Array(np.int32, 'N')]" = None, hole_counts: "Optional[Array(np.int32, 'N')]" = None, hole_indices: "Optional[Array(np.int32, 'N')]" = None, normals: "Optional[Array(np.float64, 'N', 3)]" = None, normal_indices: "Optional[Array(np.int32, 'N')]" = None, colors: "Optional[Array(np.float64, 'N', 4)]" = None, color_indices: "Optional[Array(np.int32, 'N')]" = None, hard_edges: "Optional[Array(np.int32, 'N', 2)]" = None, _resolution: 'Array(np.int32, 2)' = ImmutableArray([2048, 2048], dtype=int32), _antialias: 'bool' = False, mesh_uuid: 'Optional[str]' = None, *, uuid: Optional[str] = None, parent_uuid: Optional[str] = None) -> None
```

Fields:

```text
points: Array(np.float64, 'N', 2)
name: str = 'map1'
mesh_uuid: Optional[str] = None
```

Properties:

```text
antialias                          
buffer                             returns the render buffer
has_holes                          returns True if the UVData has holes
pixel_counts                       
pixel_overlaps                     
pixel_ratios                       
resolution                         
```

Methods:

```text
buffer_from_file(self, fname: 'str') -> 'None'
    loads an image to the render buffer from a file
clear_buffer(self, color: 'Tuple[int, int, int]' = (0, 0, 0)) -> 'None'
    clears the render buffer
convolve(self, steps: 'int' = 1, kernel: 'np.ndarray | int' = 1) -> 'None'
    convolves (grows) the buffer over black pixels
staticmethod decode_rgb(rgb: 'Tuple[int, int, int] | np.ndarray') -> 'int | np.ndarray'
difference(self, *args, tolerance=1e-06)
    removes overlapping faces of given Mesh objects from self (this is not a boolean)
draw_edges(self, mask: 'UVData | np.ndarray | None' = None, indices: 'None | np.ndarray' = None, invert: 'bool' = False, color: 'Tuple[int, int, int] | np.ndarray | None' = (255, 255, 255), thickness: 'int' = 1, tolerance: 'float' = 0.0, clear_buffer: 'bool' = False) -> 'np.ndarray | None'
    draws edges
draw_faces(self, mask: 'UVData | np.ndarray | None' = None, indices: 'None | np.ndarray' = None, invert: 'bool' = False, color: 'Tuple[int, int, int] | np.ndarray | None' = (255, 255, 255), tolerance: 'float' = 0.0, clear_buffer: 'bool' = False) -> 'np.ndarray | None'
    draws faces
draw_mask(self, indices: 'None | np.ndarray' = None, invert: 'bool' = False, contour: 'bool' = False) -> 'None'
    draws a white mask
draw_points(self, mask: 'UVData | np.ndarray | None' = None, indices: 'None | np.ndarray' = None, invert: 'bool' = False, color: 'Tuple[int, int, int] | np.ndarray | None' = (255, 255, 255), radius: 'int' = 1, tolerance: 'float' = 0.0, clear_buffer: 'bool' = False) -> 'np.ndarray | None'
staticmethod encode_rgb(i: 'int | np.ndarray') -> 'Tuple[int, int, int] | np.ndarray'
erode(self, steps: 'int' = 1, kernel: 'np.ndarray | int' = 1) -> 'None'
    erodes (shrinks) the buffer's bordering black pixels
fill_holes(self, counts: 'np.ndarray') -> 'bool'
    fills empty faces with the expected face counts and default uvs
classmethod from_prim(cls, prim: 'Any') -> "List['UVData']"
    Construct a list of data objects from a mesh prim.
get_holes(self) -> 'np.ndarray'
    returns the missing face indices (aka holes)
get_minimum_resolution(self, pixels: 'int' = 3) -> 'np.ndarray'
    returns the minumum resolution to fit n pixels in a given bounding box
get_overlap_faces(self, uvdata: "'UVData'", indices: 'Union[None, np.ndarray]' = None, resolution: 'int' = 2048, tolerance: 'float' = 0.0)
    returns the self overlapping face indices over the given UVData object,
imshow(self) -> 'None'
    shows the image in a window
imwrite(self, fname: 'str') -> 'str'
    writes a png file
classmethod load_fbx(cls, filename: 'str', name: 'str | None' = None, channel: 'int' = 0, verbose: 'bool' = True) -> "'UVData'"
    returns a single UV channel from an fbx file (first mesh / channel
classmethod load_glb(cls, filename: 'str', name: 'str | None' = None, channel: 'int' = 0) -> "'UVData'"
    returns a single UV channel from a glb (first mesh / channel 0 by default)
classmethod load_obj(cls, filename: 'str', name: 'str | None' = None, channel: 'int' = 0) -> "'UVData'"
    returns a single UV channel from an obj (first mesh / channel 0 by default)
classmethod load_usd(cls, filename: 'str', name: 'str | None' = None, channel: 'int' = 0) -> "'UVData'"
    returns a single UV channel from a usd file (first mesh prim / channel 0 by default)
normalize(self, bbx_min=(0.0, 0.0), bbx_max=(1.0, 1.0), tolerance=1e-06)
    brings UV maps within frame range (default 0-1)
pack(self, resolution=1024, padding=2, rotations=4)
    Pack UV islands into [0,1]^2 using rasterized bitmap skyline algorithm.
patch_holes(self, uv_data: "'UVData'") -> 'bool'
    combines the given UVData object into this one
symmetrical(self, pivot: 'float' = 0.0, axis: 'int' = 0, tolerance: 'float' = 1e-06, check_topology=True)
    uv symmetry with pivot default to 0.5 in u
to_image(self) -> 'Image'
    creates a PIL Image object
to_prim(self, uv_set_id: 'int', prim: 'Any') -> 'None'
    Writes UV data into a mesh prim.
union(self, *args)
    combines faces of given Mesh objects to self (this is not a boolean)
```

#### `UVList(OneMeshList, MeshList, DataList)`

A list of :class:`UVData`, as a file holds its UV sets, or one mesh's

```text
UVList(iterable=None, mesh_uuid: Optional[str] = None)
```

Properties:

```text
has_holes                          returns True/False for each UVData if it has holes
```

Methods:

```text
defrag(self, keep_order: 'bool' = True) -> 'None'
    recombined fragmented UVData objects into complete UVData objects
fill_holes(self, counts: 'np.ndarray') -> 'np.ndarray'
    fills empty faces with the expected face counts and default uvs
fix_symmetry(self, pivot: 'float' = 0.5, axis: 'int' = 0, side: 'float' = 1.0, combined: 'bool' = True, tolerance: 'Union[None, float]' = None) -> 'np.ndarray'
    attempts a symmetry fix on each element or combined.
from_faces(self, *args, **kwarg) -> "'UVList'"
    returns a new UVList object from the given face indices
from_vertices(self, *args, **kwarg) -> "'UVList'"
    returns a new UVList object from the given vertex indices or rules
get_minimum_resolution(self)
    computes the minimum resolution for the entire list
classmethod load_fbx(cls, filename: 'str', name: 'str | None' = None, verbose: 'bool' = True) -> "'UVList'"
    the UV sets of the first mesh of an fbx file, or of the mesh named
classmethod load_glb(cls, filename: 'str', name: 'str | None' = None) -> "'UVList'"
    loads all UV channels for one mesh from a glb file (first mesh if name is None)
classmethod load_obj(cls, filename: 'str', name: 'str | None' = None) -> "'UVList'"
    loads all UV channels for one mesh from an obj file (first mesh if name is None)
classmethod load_usd(cls, filename: 'str', name: 'str | None' = None) -> "'UVList'"
    loads all UV channels for one mesh prim from a usd file (first if name is None)
merge_seams(self)
    merges the UV seams
pack(self, resolution=1024, padding=2, rotations=4)
triangulate(self, rules: 'Union[np.ndarray, TriangulateRules]') -> 'None'
    applies the triangulation rules to all UVData in a UVList
```

Functions:

```text
load(filename: 'str', mode: 'str | None' = None, **kwargs) -> 'list'
    The file's meshes with their UVs, as ``(MeshData, UVList)`` pairs:
load_fbx(filename: 'str', verbose: 'bool' = True) -> 'list'
    the meshes of an fbx file with their UV sets, ``[(MeshData, UVList)]``
load_glb(filename: 'str', scale_factor: 'float' = 100.0) -> 'list'
    loads glb file and returns list of (MeshData, UVList) tuples
load_obj(filename: 'str') -> 'list'
    loads obj file and returns list of (MeshData, UVList) tuples
load_usd(filename: 'str') -> 'list'
    loads usd file and returns list of (MeshData, UVList) tuples
save_obj(file_path: 'str', data: 'list') -> 'None'
    writes a valid obj file from a list of (MeshData, UVList) tuples
```

Constants:

```text
EPSILON = np.float32(1.1920929e-07)
MESH_PRIM_TYPE = 'Mesh'
UV_ATTR_PREFIX = 'primvars:st'
```

## `cgmath.geometry.map`

painted maps and component subsets.

#### `GeomSubsetData(Data)`

Geometry subset data class.

```text
GeomSubsetData(name: 'str', indices: 'Array(np.int32)', component_type: 'str' = 'v', category: 'Optional[str]' = None) -> None
```

Fields:

```text
name: str
indices: Array(np.int32)
component_type: str = 'v'
category: Optional[str] = None
```

Methods:

```text
classmethod from_prim(cls, prim: 'Any') -> "'GeomSubsetData'"
    Constructs a data object from a prim.
classmethod from_skin_data(cls, skin_data: 'SkinData', mesh_data: 'MeshData | None' = None, **kwargs) -> 'GeomSubsetData'
    Converts a skin data to a GeomSubsetData object, assuming there is
split_to_array_by_clusters(self, mesh_data: 'MeshData | None' = None) -> 'list[GeomSubsetData]'
    Splits this GeomSubsetData object into a list of GeomSubsetData objects based on local vert clusters.
to_prim(self, prim: 'Any') -> 'None'
    Streams data into a prim.
to_skin_data(self, mesh_data: 'MeshData | None' = None, influence: 'str' = 'inf') -> 'SkinData'
    Converts this map object to a skin data object.
```

#### `MapData(Data)`

Maps/Painted Maps general data class.

```text
MapData(name: 'str', indices: "Array(np.int32, 'N')", values: "Array(np.float64, 'N')", default_value: 'float' = 0.0, component_type: 'str' = 'v', categories: 'Optional[List[str]]' = None) -> None
```

Fields:

```text
name: str
indices: Array(np.int32, 'N')
values: Array(np.float64, 'N')
default_value: float = 0.0
component_type: str = 'v'
categories: Optional[List[str]] = None
```

Methods:

```text
classmethod from_prim(cls, prim: 'Any') -> "'MapData'"
    Constructs a data object from a prim.
classmethod from_skin_data(cls, skin_data: 'SkinData', mesh_data: 'MeshData | None' = None, **kwargs) -> 'MapData'
    Converts this skin data to a MapData object, assuming there is
to_dense_array(self, component_count: 'int') -> 'np.ndarray'
    Convert this object to a dense value array.
to_prim(self, prim: 'Any') -> 'None'
    Streams data into a prim.
to_skin_data(self, mesh_data: 'MeshData', influence: 'str' = 'inf') -> 'SkinData'
    Converts this map object to a skin data object.
```

Constants:

```text
FACE_MAP_PRIM_TYPE = 'FaceFloatMap'
GEOM_SUBSET_PRIM_TYPE = 'GeomSubset'
VERT_MAP_PRIM_TYPE = 'VertFloatMap'
```

## `cgmath.geometry.morph_target`

sparse point offsets.

#### `MorphData(Data)`

Morph target data class: a blend shape target, as Maya's blendShape

```text
MorphData(name: 'str', offsets: 'np.ndarray', indices: 'Optional[np.ndarray]' = None, mesh_uuid: 'Optional[str]' = None, weight: 'float' = 0.0, at: 'float' = 1.0, deformer: 'Optional[str]' = None)
```

Fields:

```text
name: str
offsets: Array(np.float64, 'N', 3)
indices: Optional[Array(np.int32, 'N')] = None
mesh_uuid: Optional[str] = None
weight: float = 0.0
at: float = 1.0
deformer: Optional[str] = None
```

Properties:

```text
magnitudes                         returns the offset's magnitudes
max                                returns highest magnitude of the offsets
min                                returns lowest magnitude of the offsets
mse                                computes the mean square error of the offsets
size                               returns the count of datapoints
unit                               returns offsets as unit vectors
```

Methods:

```text
delete_faces(self, mesh, faces, exclude: 'bool' = False) -> 'None'
    The target after ``mesh.delete_faces(faces, exclude)``, in place:
detach_faces(self, mesh, indices=None) -> 'None'
    The target after ``mesh.detach_faces(indices)``, in place: each
from_faces(self, mesh, faces, exclude: 'bool' = False, mesh_uuid: 'Optional[str]' = None) -> 'MorphData'
    The target on the mesh ``mesh.from_faces(faces, exclude)`` returns:
classmethod from_mesh_data(cls, base_mesh_data, target_mesh_data, target_name: 'str' = '', tolerance: 'float | None' = None) -> 'MorphData'
    Creates a MorphData object from two mesh data objects.
classmethod from_prim(cls, prim) -> 'MorphData'
    Constructs a data object from a prim.
from_vertices(self, mesh, vertices, contained: 'bool' = True, exclude: 'bool' = False, mesh_uuid: 'Optional[str]' = None) -> 'MorphData'
    The target on the mesh ``mesh.from_vertices(vertices, contained,
is_zero(self, tolerance: 'float' = 0.0) -> 'bool'
    returns True if this morph target has no data or all offsets are zero
prune_offsets(self, tolerance: 'float | None' = None, neighbors: 'np.ndarray | None' = None) -> 'None'
    prunes offsets with magnidutes <= tolerance
smooth(self, neighbors: 'np.ndarray', indices: 'np.ndarray | None' = None, iterations: 'int | np.ndarray' = 1, receptions: 'float | np.ndarray' = 0.5, contributions: 'float | np.ndarray' = 1.0) -> 'None'
    Blurs the offsets over the mesh, in place, as ``SkinData.smooth``
sort(self)
    sorts indices.
subdivide(self, mesh, steps: 'int' = 1, method: 'SubdivisionMethod | str' = <SubdivisionMethod.CATMULL_CLARK: 'catmull-clark'>, keep_borders: 'bool' = False, keep_edges: 'bool' = False, hard_edges: 'bool' = False) -> 'None'
    The target after ``mesh.subdivide(steps, method, keep_borders,
to_prim(self, prim) -> 'None'
    Streams data into a prim.
union(self, mesh, *others) -> 'None'
    The target after ``mesh.union(*others)``, in place: a target of
```

#### `MorphList(OneMeshList, DataList)`

A list of MorphData, as a file holds its targets or one mesh's alone

```text
MorphList(iterable=None, mesh_uuid: Optional[str] = None)
```

Properties:

```text
max                                returns highest magnitude for each shape
min                                returns lowest magnitude for each shape
mse                                computes the mean square error for each shape
size                               returns the datapoint count for each shape
```

Methods:

```text
delete_faces(self, mesh, faces, exclude: 'bool' = False) -> 'None'
    the targets of ``mesh`` after ``mesh.delete_faces(faces,
detach_faces(self, mesh, indices=None) -> 'None'
    the targets of ``mesh`` after ``mesh.detach_faces(indices)``;
from_faces(self, mesh, faces, part=None, exclude: 'bool' = False) -> 'MorphList'
    the targets of ``mesh.from_faces(faces, exclude)``: a new list of
from_vertices(self, mesh, vertices, part=None, contained: 'bool' = True, exclude: 'bool' = False) -> 'MorphList'
    the targets of ``mesh.from_vertices(vertices, contained,
of(self, mesh) -> 'list'
    the targets that name ``mesh``, in the list's order
prune_offsets(self, *args, **kwargs) -> 'None'
    prunes offsets with magidutes <= tolerance for each shape
remove_unused(self, tolerance: 'float' = 0.0) -> 'None'
    removes shapes that are unused (empty or all offsets zero within tolerance)
smooth(self, *args, **kwargs) -> 'None'
    blurs the offsets of each shape over the mesh, in place
subdivide(self, mesh, steps: 'int' = 1, method: 'SubdivisionMethod | str' = <SubdivisionMethod.CATMULL_CLARK: 'catmull-clark'>, keep_borders: 'bool' = False, keep_edges: 'bool' = False, hard_edges: 'bool' = False) -> 'None'
    the targets of ``mesh`` after ``mesh.subdivide(steps, method,
union(self, mesh, *others) -> 'None'
    the targets after ``mesh.union(*others)``; call it before the
```

Constants:

```text
BLS_PRIM_TYPE = 'MorphTarget'
```

## `cgmath.geometry.material`

Maya's lambert and phong attributes, the colour map and the normal map, on the faces of one mesh.

> A material: Maya's lambert and phong attributes, on the faces of one mesh.

#### `MaterialData(Data)`

A material, as Maya's lambert and phong shaders hold one, assigned to

```text
MaterialData(name: Optional[str] = None, mesh_uuid: Optional[str] = None, faces: Optional[Annotated[numpy.ndarray, Array(int32 (N,))]] = None, kind: str = 'lambert', color: typing.Annotated[numpy.ndarray, Array(float64 (3,))] = ImmutableArray([0.5, 0.5, 0.5]), transparency: typing.Annotated[numpy.ndarray, Array(float64 (3,))] = ImmutableArray([0., 0., 0.]), ambient_color: typing.Annotated[numpy.ndarray, Array(float64 (3,))] = ImmutableArray([0., 0., 0.]), incandescence: typing.Annotated[numpy.ndarray, Array(float64 (3,))] = ImmutableArray([0., 0., 0.]), diffuse: float = 0.8, specular_color: typing.Annotated[numpy.ndarray, Array(float64 (3,))] = ImmutableArray([0.5, 0.5, 0.5]), cosine_power: float = 20.0, reflectivity: float = 0.5, texture: Optional[Annotated[numpy.ndarray, Array(uint8/uint16/float32 (H, W, C))]] = None, texture_file: Optional[str] = None, uv_set: Optional[str] = None, wrap_u: str = 'repeat', wrap_v: str = 'repeat', normal_map: Optional[Annotated[numpy.ndarray, Array(uint8/uint16/float32 (H, W, C))]] = None, normal_map_file: Optional[str] = None, normal_map_kind: str = 'tangent', bump_depth: float = 1.0, *, uuid: Optional[str] = None) -> None
```

Fields:

```text
name: Optional = None
mesh_uuid: Optional = None
uuid: Optional = None
faces: Optional = None
kind: str = 'lambert'
color: Annotated = ImmutableArray([0.5, 0.5, 0.5])
transparency: Annotated = ImmutableArray([0., 0., 0.])
ambient_color: Annotated = ImmutableArray([0., 0., 0.])
incandescence: Annotated = ImmutableArray([0., 0., 0.])
diffuse: float = 0.8
specular_color: Annotated = ImmutableArray([0.5, 0.5, 0.5])
cosine_power: float = 20.0
reflectivity: float = 0.5
texture: Optional = None
texture_file: Optional = None
uv_set: Optional = None
wrap_u: str = 'repeat'
wrap_v: str = 'repeat'
normal_map: Optional = None
normal_map_file: Optional = None
normal_map_kind: str = 'tangent'
bump_depth: float = 1.0
```

Properties:

```text
textured                           whether a texture feeds the colour
```

Methods:

```text
covers(self, mesh) -> numpy.ndarray
    (F,) bool, one a face of ``mesh``: the faces this material covers,
delete_faces(self, faces, exclude: bool = False) -> None
    The faces after ``mesh.delete_faces(faces, exclude)``, in place:
from_faces(self, faces, exclude: bool = False, mesh_uuid: Optional[str] = None) -> Optional[ForwardRef('MaterialData')]
    This material on the mesh ``mesh.from_faces(faces, exclude)``
from_vertices(self, mesh, vertices, contained: bool = True, exclude: bool = False, mesh_uuid: Optional[str] = None) -> Optional[ForwardRef('MaterialData')]
    This material on the mesh ``mesh.from_vertices(vertices, contained,
keep_borders(self, rules) -> numpy.ndarray
    ``rules``, the pairs of triangles :meth:`MeshData.get_quadrangulate_rules`
quadrangulate(self, rules) -> None
    The faces after ``mesh.quadrangulate(rules)``, in place: the two
subdivide(self, mesh, steps: int = 1, method: 'SubdivisionMethod | str' = <SubdivisionMethod.CATMULL_CLARK: 'catmull-clark'>, keep_borders: bool = False, keep_edges: bool = False, hard_edges: bool = False) -> None
    The faces after ``mesh.subdivide(steps, method, keep_borders,
triangulate(self, mesh) -> None
    The faces after ``mesh.triangulate(...)`` in its default order
union(self, mesh, *others) -> None
    This record after ``mesh.union(*others)``, in place: a record of
```

#### `MaterialList(OneMeshList, DataList)`

A list of :class:`MaterialData`, as a file holds its materials, or

```text
MaterialList(iterable=None, mesh_uuid: Optional[str] = None)
```

Methods:

```text
delete_faces(self, mesh, faces, exclude: bool = False) -> None
    the faces of ``mesh``'s materials after ``mesh.delete_faces(faces,
from_faces(self, mesh, faces, part=None, exclude: bool = False) -> 'MaterialList'
    the materials of ``mesh.from_faces(faces, exclude)``: a new list
from_vertices(self, mesh, vertices, part=None, contained: bool = True, exclude: bool = False) -> 'MaterialList'
    the materials of ``mesh.from_vertices(vertices, contained,
keep_borders(self, mesh, rules) -> numpy.ndarray
    ``rules`` without the pairs that would merge two triangles of
of(self, mesh) -> list
    the records that name ``mesh``, in the list's order
quadrangulate(self, mesh, rules) -> None
    the faces of ``mesh``'s materials after ``mesh.quadrangulate(rules)``
subdivide(self, mesh, steps: int = 1, method: 'SubdivisionMethod | str' = <SubdivisionMethod.CATMULL_CLARK: 'catmull-clark'>, keep_borders: bool = False, keep_edges: bool = False, hard_edges: bool = False) -> None
    the faces of ``mesh``'s materials after ``mesh.subdivide(steps,
triangulate(self, mesh) -> None
    the faces of ``mesh``'s materials after ``mesh.triangulate(...)``;
union(self, mesh, *others) -> None
    the materials after ``mesh.union(*others)``; call it before the
```

Constants:

```text
MATERIAL_KINDS = ('lambert', 'phong')
NORMAL_MAP_KINDS = ('tangent', 'bump')
WRAP_MODES = ('repeat', 'clamp')
```

## `cgmath.geometry.camera`

a camera shape, as Maya holds one.

> A camera: Maya's camera attributes, a shape placed by its transform.

#### `CameraData(ShapeData)`

A camera, as Maya's camera shape holds one; a shape placed by the

```text
CameraData(name: Optional[str] = None, focal_length: float = 35.0, horizontal_film_aperture: float = 1.41732, vertical_film_aperture: float = 0.94488, film_fit: str = 'horizontal', film_offset: typing.Annotated[numpy.ndarray, Array(float64 (2,))] = ImmutableArray([0., 0.]), lens_squeeze_ratio: float = 1.0, camera_scale: float = 1.0, near_clip_plane: float = 0.1, far_clip_plane: float = 10000.0, orthographic: bool = False, orthographic_width: float = 10.0, *, uuid: Optional[str] = None, parent_uuid: Optional[str] = None) -> None
```

Fields:

```text
name: Optional = None
focal_length: float = 35.0
horizontal_film_aperture: float = 1.41732
vertical_film_aperture: float = 0.94488
film_fit: str = 'horizontal'
film_offset: Annotated = ImmutableArray([0., 0.])
lens_squeeze_ratio: float = 1.0
camera_scale: float = 1.0
near_clip_plane: float = 0.1
far_clip_plane: float = 10000.0
orthographic: bool = False
orthographic_width: float = 10.0
```

Properties:

```text
angle_of_view                      Maya's angleOfView: the horizontal one
film_aspect_ratio                  the film back's width over its height
horizontal_angle_of_view           Maya's horizontal angle of view, in degrees: 2 atan(aperture / 2
vertical_angle_of_view             Maya's vertical angle of view, in degrees: 2 atan(aperture / 2
```

#### `CameraList(DataList)`

A list of :class:`CameraData`, as a file holds its cameras.

```text
CameraList(iterable=None)
```

Methods:

```text
classmethod load_fbx(cls, filename: str, verbose: bool = True) -> 'CameraList'
    every camera of an fbx file, as :func:`cgmath.formats.load_fbx`
save_fbx(self, filename: str, as_ascii: bool = False) -> None
    writes every camera to one fbx file, binary unless ``as_ascii``:
```

Constants:

```text
FILM_FITS = ('fill', 'horizontal', 'vertical', 'overscan')
INCH = 25.4
```

## `cgmath.geometry.light`

a light shape, as Maya holds one.

> A light: Maya's light attributes, a shape placed by its transform.

#### `LightData(ShapeData)`

A light, as Maya's light shapes hold one; a shape placed by the

```text
LightData(name: Optional[str] = None, kind: str = 'point', color: typing.Annotated[numpy.ndarray, Array(float64 (3,))] = ImmutableArray([1., 1., 1.]), intensity: float = 1.0, decay_rate: int = 0, cone_angle: float = 40.0, penumbra_angle: float = 0.0, dropoff: float = 0.0, *, uuid: Optional[str] = None, parent_uuid: Optional[str] = None) -> None
```

Fields:

```text
name: Optional = None
kind: str = 'point'
color: Annotated = ImmutableArray([1., 1., 1.])
intensity: float = 1.0
decay_rate: int = 0
cone_angle: float = 40.0
penumbra_angle: float = 0.0
dropoff: float = 0.0
```

Properties:

```text
decay                              the decay rate's name: none, linear, quadratic or cubic
```

#### `LightList(DataList)`

A list of :class:`LightData`, as a file holds its lights.

```text
LightList(iterable=None)
```

Methods:

```text
classmethod load_fbx(cls, filename: str, verbose: bool = True) -> 'LightList'
    every light of an fbx file, as :func:`cgmath.formats.load_fbx`
save_fbx(self, filename: str, as_ascii: bool = False) -> None
    writes every light to one fbx file, binary unless ``as_ascii``:
```

Constants:

```text
DECAY_RATES = ('none', 'linear', 'quadratic', 'cubic')
LIGHT_KINDS = ('point', 'directional', 'spot')
```

## `cgmath.geometry.skin_weights`

dense and compact skin weights.

> Optimized version of skin_weights.py with Numba-accelerated implementations.

#### `CompactSkinData(Data)`

Compact skin data class with optimized to_skin_data.

```text
CompactSkinData(max_influences: 'int', influence_indices: "Array(np.int32, 'N')", weights: "Array(np.float64, 'N')", influences: 'List[str]') -> None
```

Fields:

```text
max_influences: int
influence_indices: Array(np.int32, 'N')
weights: Array(np.float64, 'N')
influences: List[str]
```

Properties:

```text
valid                              checks whether the skin data is valid
```

Methods:

```text
classmethod from_prim(cls, prim: 'Any') -> "'CompactSkinData'"
    Constructs a data object from a prim.
round(self, n: 'int')
    round weights to n digits
to_prim(self, prim: 'Any') -> 'None'
    Streams data into a prim.
to_skin_data(self) -> "'SkinData'"
    Optimized: uses parallel Numba scatter operation.
```

#### `Patterns`

predefined positive/negative name search patterns

```text
Patterns()
```

#### `SkinData(Data)`

Skin data class with optimized operations.

```text
SkinData(weights: "Array(np.float64, 'N', 'J')", influences: 'List[str]', name: 'Optional[str]' = None, mesh_uuid: 'Optional[str]' = None, _patterns: 'dict' = <factory>) -> None
```

Fields:

```text
weights: Array(np.float64, 'N', 'J')
influences: List[str]
name: Optional[str] = None
mesh_uuid: Optional[str] = None
```

Properties:

```text
counts                             Optimized: uses parallel Numba kernel.
negative_patterns                  
patterns                           
positive_patterns                  
size                               returns the number of vertices
valid                              checks whether the skin data is valid
```

Methods:

```text
append(self, influence: 'str', weight: 'float' = 0.0)
    appends an influence to the end of the list
staticmethod conform(*objects: "'SkinData'") -> "'SkinData'"
    conforms SkinData objects so their influence lists are identical
delete_faces(self, mesh, faces, exclude: 'bool' = False) -> 'None'
    The rows after ``mesh.delete_faces(faces, exclude)``, in place: the
detach_faces(self, mesh, indices=None) -> 'None'
    The rows after ``mesh.detach_faces(indices)``, in place: each point
extend(self, influences: 'List[str]', weights: 'Optional[List[float]]' = None)
    appends multiple influences to the end of the list
fix_symmetry(self, mesh_data, positive_patterns: 'Tuple[str] | None' = None, negative_patterns: 'Tuple[str] | None' = None, pivot: 'float' = 0.0, axis: 'int' = 0, side: 'float' = 1.0, tolerance: 'Union[None, float]' = None, force: 'bool' = False, max_influences: 'int' = -1) -> 'bool'
    Optimized: uses parallel Numba kernel for weight mirroring.
from_faces(self, mesh, faces, exclude: 'bool' = False, mesh_uuid: 'Optional[str]' = None) -> "'SkinData'"
    The skin of the mesh ``mesh.from_faces(faces, exclude)`` returns: a
from_vertices(self, mesh, vertices, contained: 'bool' = True, exclude: 'bool' = False, mesh_uuid: 'Optional[str]' = None) -> "'SkinData'"
    The skin of the mesh ``mesh.from_vertices(vertices, contained,
get_asymmetric_weights(self, mesh_data, positive_patterns: 'Tuple[str] | None' = None, negative_patterns: 'Tuple[str] | None' = None, pivot: 'float' = 0.0, axis: 'int' = 0, tolerance: 'Union[None, float]' = None) -> 'bool'
    Optimized: uses parallel Numba kernel for symmetry comparisons.
get_indices_over_max(self, count: 'int') -> 'np.ndarray'
    returns the indices of vertices with more than count influences
get_influences(self, queries: 'str | list[str] | tuple[str] | None' = None, exact: 'bool' = True) -> 'list[str]'
    uses fnmatch to find any influences that match the queries
get_max_influences(self) -> 'int'
    returns the maximum number of influences on vertices
get_symmetry_map(self, positive_patterns: 'Tuple[str] | None' = None, negative_patterns: 'Tuple[str] | None' = None) -> 'Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]'
    computes the symmetric influence indices according to given patterns
index(self, influence: 'str')
    returns the index of an influence name
inpaint(self, neighbors: 'np.ndarray', indices: 'np.ndarray', iterations: 'int | np.ndarray' = 1, receptions: 'float | np.ndarray' = 0.5, contributions: 'float | np.ndarray' = 1.0, tolerance: 'float' = 1e-07)
insert(self, index: 'int', influence: 'str', weight: 'float' = 0.0)
    inserts an influence at the specified index
is_equivalent(self, other: "'SkinData'") -> 'bool'
    checks whether the skin data is equivalent to another
classmethod load_fbx(cls, filename: 'str', name: 'str | None' = None, verbose: 'bool' = True) -> "'SkinData'"
    the skin of the first skinned mesh of an fbx file, or of the mesh
classmethod load_glb(cls, filename: 'str', name: 'str | None' = None) -> "'SkinData'"
    returns a single SkinData from a glb (first skinned primitive if name is None)
normalize(self, locked_influences=None, indices=None)
    Optimized: uses parallel Numba kernel when no locked influences.
prune(self, min_value: 'float' = 0.0, normalize: 'bool' = True, optimize: 'bool' = False)
    Optimized: uses parallel Numba kernel.
rank(self, influences: 'List[str]') -> 'np.ndarray'
    takes a list of influences and returns their ranked ids
remove(self, influence: 'str', optimize: 'bool' = False)
    removes an influence from the skin data
remove_unused(self, tolerance: 'float' = 0.0, normalize: 'bool' = True)
    removes unused influences (max > tolerance)
round(self, n: 'int')
    round weights to n digits
set_max_influences(self, count: 'int', optimize: 'bool' = False, sorting_method: 'str' = 'introselect')
    Optimized: uses parallel Numba kernel.
smooth(self, neighbors: 'np.ndarray', indices: 'np.ndarray | None' = None, iterations: 'int | np.ndarray' = 1, receptions: 'float | np.ndarray' = 0.5, contributions: 'float | np.ndarray' = 1.0)
sort(self)
    sorts influences alphabetically
subdivide(self, mesh_data, steps: 'int' = 1, method: 'SubdivisionMethod | str' = <SubdivisionMethod.CATMULL_CLARK: 'catmull-clark'>, keep_borders: 'bool' = False, keep_edges: 'bool' = False, keep_size: 'bool' = False, hard_edges: 'bool' = False) -> 'None'
    The weights after ``mesh_data.subdivide(steps, method, keep_borders,
symmetrical(self, mesh_data, positive_patterns: 'Tuple[str] | None' = None, negative_patterns: 'Tuple[str] | None' = None, pivot: 'float' = 0.0, axis: 'int' = 0, tolerance: 'Union[None, float]' = None) -> 'bool'
    Optimized: uses parallel Numba kernel for symmetry comparisons.
to_compact_skin_data(self) -> 'CompactSkinData'
    Optimized: uses parallel Numba top-k gathering.
transfer_influences(self, src_influences: 'list', dst_influences: 'list', weighted: 'bool' = True) -> 'None'
    transfers weights from source influence(s) to destination influence(s)
union(self, *skins) -> 'None'
    The skin after its mesh's ``mesh.union(*others)``, in place:
```

#### `SkinList(DataList)`

A list of :class:`SkinData`, as a file holds its skins, one a mesh.

```text
SkinList(iterable=None)
```

Methods:

```text
delete_faces(self, mesh, faces, exclude: 'bool' = False) -> 'None'
    the skin of ``mesh`` after ``mesh.delete_faces(faces, exclude)``;
detach_faces(self, mesh, indices=None) -> 'None'
    the skin of ``mesh`` after ``mesh.detach_faces(indices)``; call
from_faces(self, mesh, faces, part=None, exclude: 'bool' = False) -> "'SkinList'"
    the skin of ``mesh.from_faces(faces, exclude)``: a new list of
from_vertices(self, mesh, vertices, part=None, contained: 'bool' = True, exclude: 'bool' = False) -> "'SkinList'"
    the skin of ``mesh.from_vertices(vertices, contained, exclude)``:
classmethod load_fbx(cls, filename: 'str', verbose: 'bool' = True) -> "'SkinList'"
    Every skinned mesh's skin, in file order, as
classmethod load_glb(cls, filename: 'str') -> "'SkinList'"
    Every skinned primitive of a glb, in file order, named after its
of(self, mesh) -> 'list'
    the skins that name ``mesh``, in the list's order
subdivide(self, mesh, steps: 'int' = 1, method: 'SubdivisionMethod | str' = <SubdivisionMethod.CATMULL_CLARK: 'catmull-clark'>, keep_borders: 'bool' = False, keep_edges: 'bool' = False, keep_size: 'bool' = False, hard_edges: 'bool' = False) -> 'None'
    the skin of ``mesh`` after ``mesh.subdivide(steps, method, ...)``;
transfer_influences(self, src_influences: 'list', dst_influences: 'list', weighted: 'bool' = True) -> 'None'
    transfers weights from one influence to another
union(self, mesh, *others) -> 'None'
    the skins after ``mesh.union(*others)``: the skin of ``mesh``
```

Functions:

```text
load(filename: 'str', mode: 'Optional[str]' = None, **kwargs) -> 'SkinList'
    The file's skins, read as ``mode`` says or as the file reads (fbx, glb,
load_fbx(filename: 'str', verbose: 'bool' = True) -> 'SkinList'
    Every skinned mesh of an fbx, names as in the file: ``SkinList.load_fbx()``.
load_glb(filename: 'str') -> 'SkinList'
    Every skinned primitive of a glb, names as in the file: ``SkinList.load_glb()``.
```

Constants:

```text
EPSILON = np.float32(1.1920929e-07)
JOINT_NAMES_ATTR = 'skel:jointNames'
SKIN_PRIM_TYPE = 'SkinWeights'
```

## `cgmath.geometry.bspline`

B-spline curves.

#### `CurveSampleData(Data)`

A dataclass to hold bspline sample data

```text
CurveSampleData(points: typing.Annotated[numpy.ndarray, Array(float64 (N, D))], tangents: typing.Annotated[numpy.ndarray, Array(float64 (N, D))], distances: typing.Annotated[numpy.ndarray, Array(float64 (N,))], params: typing.Annotated[numpy.ndarray, Array(float64 (N,))], basis: typing.Annotated[numpy.ndarray, Array(float64 (N, C))]) -> None
```

Fields:

```text
points: Annotated
tangents: Annotated
distances: Annotated
params: Annotated
basis: Annotated
```

Methods:

```text
compute(self, values)
    computes weighted values from given data
copy(self)
    returns a deep copy of self: the object a save and load gives back
```

#### `NurbsCurveData(ShapeData)`

NURBS curve data class: a B-spline curve, rational when it holds

```text
NurbsCurveData(points: typing.Annotated[numpy.ndarray, Array(float64 (N, D))] = ImmutableArray([], shape=(0, 3), dtype=float64), degree: int = 3, periodic: bool = False, uniform: bool = False, use_numba: bool = True, registered: bool = False, arc_length_samples: int = 1000, knots: Optional[Annotated[numpy.ndarray, Array(float64 (K,))]] = None, weights: Optional[Annotated[numpy.ndarray, Array(float64 (N,))]] = None, *, uuid: Optional[str] = None, parent_uuid: Optional[str] = None) -> None
```

Fields:

```text
points: Annotated = ImmutableArray([], shape=(0, 3), dtype=f
degree: int = 3
periodic: bool = False
uniform: bool = False
use_numba: bool = True
registered: bool = False
arc_length_samples: int = 1000
knots: Optional = None
weights: Optional = None
```

Properties:

```text
control_point_params               Parameter values for each control point, in order: each one's
count                              
cv                                 control vertices
domain                             The curve's parameter range, (min_param, max_param), like Maya's knotDomain.
geometry                           
kv                                 Unpadded knot vector.
length                             Returns the total arc length of the curve.
max_param                          End of the curve's parameter range: the end of the knots' range, or
min_param                          Start of the curve's parameter range: the start of the knots'
total_length                       Returns the total arc length of the curve.
```

Methods:

```text
basis(self, u, collapse=False, use_numba=None, _native=False)
    Return the B-spline basis functions at parameter u.
close(self)
    Closes an open curve to make it periodic.
compute(self, u)
    Computes points and tangents on curve at given u coordinate.
compute_fast(self, u)
    Compute points and tangents using the fastest available method (Numba).
fit(self, points, count: Optional[int] = None, degree: Optional[int] = None, collapse: Optional[tuple] = None) -> numpy.ndarray
    Moves the control points so the curve passes through the points,
classmethod from_edit_points(cls, points, degree: int = 3, periodic: bool = False, collapse: Optional[tuple] = None, **fields) -> 'NurbsCurveData'
    A new curve through the points, each one an edit point (where two
get_collapsed_points(self, tol: float = 1e-06) -> list
    Groups of control points stacked on each other: every run of
get_length(self, fast: bool = True, samples: int = 100) -> float
    Approximates the length of the curve.
invalidate(self) -> None
    Invalidate all cached data.
open(self)
    Opens a periodic (closed) curve.
rebuild(self, count: Optional[int] = None, degree: Optional[int] = None, collapse: Optional[tuple] = None, knots: str = 'best') -> float
    Rebuilds the curve with a new control point count, degree or
rebuild_arc_length_table(self) -> None
    Rebuild cached spline and arc-length lookup table.
sample(self, obj)
    Projects points onto the curve: each one's exact closest spot.
smooth(self, n: int, polyorder: int = 3, lock_endpoints: bool = True, pad_endpoints: bool = True)
    smoothes the curve points via a savgol_filter
```

#### `NurbsCurveList(DataList)`

A list of :class:`NurbsCurveData`, as a file holds its curves.

```text
NurbsCurveList(iterable=None)
```

Methods:

```text
classmethod load_fbx(cls, filename: str, verbose: bool = True) -> 'NurbsCurveList'
    every curve of an fbx file, as :func:`cgmath.formats.load_fbx`
save_fbx(self, filename: str, as_ascii: bool = False) -> None
    writes every curve to one fbx file, binary unless ``as_ascii``:
```

## `cgmath.geometry.bspline_patch`

tensor-product B-spline patches.

#### `NurbsSurfaceData(ShapeData)`

B-spline tensor-product surface.

```text
NurbsSurfaceData(points: typing.Annotated[numpy.ndarray, Array(float64 (Nu, Nv, D))], degree_u: int, degree_v: int, periodic_u: bool, periodic_v: bool, uniform_u: bool = False, uniform_v: bool = False, use_numba: bool = True, registered_u: bool = False, registered_v: bool = False, arc_length_samples: int = 1000, knots_u: Optional[Annotated[numpy.ndarray, Array(float64 (K,))]] = None, knots_v: Optional[Annotated[numpy.ndarray, Array(float64 (K,))]] = None, weights: Optional[Annotated[numpy.ndarray, Array(float64 (Nu, Nv))]] = None, *, uuid: Optional[str] = None, parent_uuid: Optional[str] = None) -> None
```

Fields:

```text
points: Annotated
degree_u: int
degree_v: int
periodic_u: bool
periodic_v: bool
uniform_u: bool = False
uniform_v: bool = False
use_numba: bool = True
registered_u: bool = False
registered_v: bool = False
arc_length_samples: int = 1000
knots_u: Optional = None
knots_v: Optional = None
weights: Optional = None
```

Properties:

```text
area                               
control_point_params               Per-direction parameter values for each control point row/column,
count_u                            
count_v                            
cv                                 Control vertices with periodic wrapping applied (cu, cv, dims).
domain_u                           The U parameter range, (min_param_u, max_param_u), like Maya's knotDomainInU.
domain_v                           The V parameter range, (min_param_v, max_param_v), like Maya's knotDomainInV.
geometry_u                         Parametric U index map (with periodic wrap).
geometry_v                         Parametric V index map (with periodic wrap).
kv_u                               Unpadded U knot vector.
kv_v                               Unpadded V knot vector.
length_u                           Fast approximation of total arc length along U (mid-V iso-curve).
length_v                           Fast approximation of total arc length along V (mid-U iso-curve).
max_param_u                        End of the U parameter range: the end of the knots' range, or the
max_param_v                        End of the V parameter range: the end of the knots' range, or the
min_param_u                        Start of the U parameter range: the start of the knots' range, or 0
min_param_v                        Start of the V parameter range: the start of the knots' range, or 0
total_length_u                     Total arc length along U.
total_length_v                     Total arc length along V.
```

Methods:

```text
basis(self, u, v, collapse=False, use_numba=None, _native=False)
    Tensor-product basis functions at (u, v).
close_u(self)
    Make U direction periodic.
close_v(self)
    Make V direction periodic.
compute(self, u, v, _native=False)
    Compute surface points and first partial derivatives.
compute_fast(self, u, v, _native=False)
    Always-numba positions + tangents. Mirrors ``NurbsCurveData.compute_fast``.
evaluate(self, u, v, _native=False)
    Position-only fast path using the existing surface evaluation kernel.
get_area(self, samples: int = 51) -> float
    Numerical surface area: ``||S_u x S_v||`` summed over ``samples`` by
get_length_u(self, fast: bool = True, samples: int = 100) -> float
    Approximate arc length along U using a mid-V iso-curve.
get_length_v(self, fast: bool = True, samples: int = 100) -> float
    Approximate arc length along V using a mid-U iso-curve.
invalidate(self) -> None
    Invalidate all cached data.
open_u(self)
    Make U direction non-periodic.
open_v(self)
    Make V direction non-periodic.
raycast(self, origins, directions=None, forward_only: bool = True, twosided: bool = True, initial_samples: int = 20, max_newton_iters: int = 20, tolerance: float = 1e-10, hit_eps: float = 0.0001)
    Ray-surface intersection on this B-spline patch.
rebuild(self) -> None
    Full cache rebuild.
rebuild_arc_length_table(self) -> None
    Rebuild cached spline, cv cache, and arc-length tables.
sample(self, obj, initial_samples=20, max_newton_iters=10, tolerance=1e-10)
    Project points onto the surface: each query's closest point.
smooth(self, n_u: int, n_v: int, polyorder: int = 3)
    Separable Savgol smoothing along U then V with periodic wrapping.
```

#### `NurbsSurfaceList(DataList)`

A list of :class:`NurbsSurfaceData`, as a file holds its surfaces.

```text
NurbsSurfaceList(iterable=None)
```

Methods:

```text
classmethod load_fbx(cls, filename: str, verbose: bool = True) -> 'NurbsSurfaceList'
    every surface of an fbx file, as :func:`cgmath.formats.load_fbx`
save_fbx(self, filename: str, as_ascii: bool = False) -> None
    writes every surface to one fbx file, binary unless ``as_ascii``:
```

#### `PatchRaycastData(Data)`

Ray-surface intersection data for a B-spline patch.

```text
PatchRaycastData(points: typing.Annotated[numpy.ndarray, Array(float64 (N, 3))], tangents: typing.Annotated[numpy.ndarray, Array(float64 (N, 2, 3))], distances: typing.Annotated[numpy.ndarray, Array(float64 (N,))], params: typing.Annotated[numpy.ndarray, Array(float64 (N, 2))], basis: typing.Annotated[numpy.ndarray, Array(float64 (N, C))], occluded: typing.Annotated[numpy.ndarray, Array(bool (N,))], hit: typing.Annotated[numpy.ndarray, Array(bool (N,))]) -> None
```

Fields:

```text
points: Annotated
tangents: Annotated
distances: Annotated
params: Annotated
basis: Annotated
occluded: Annotated
hit: Annotated
```

Properties:

```text
normals                            Surface normals via cross(dS/du, dS/dv), normalized; None unless the
```

Methods:

```text
compute(self, values)
    Compute weighted values from basis. values can be (nu, nv, d) or (nu*nv, d).
```

#### `PatchSampleData(CurveSampleData)`

Sample data for B-spline surface projections.

```text
PatchSampleData(points: typing.Annotated[numpy.ndarray, Array(float64 (N, D))], tangents: typing.Annotated[numpy.ndarray, Array(float64 (N, 2, D))], distances: typing.Annotated[numpy.ndarray, Array(float64 (N,))], params: typing.Annotated[numpy.ndarray, Array(float64 (N, 2))], basis: typing.Annotated[numpy.ndarray, Array(float64 (N, C))]) -> None
```

Fields:

```text
tangents: Annotated
params: Annotated
```

Properties:

```text
normals                            Surface normals via cross(dS/du, dS/dv), normalized; None unless the
```

Methods:

```text
compute(self, values)
    Compute weighted values from basis. values can be (nu, nv, d) or (nu*nv, d).
```

## `cgmath.geometry._bilinear_surface`

bilinear / PN-Quad sampling, raycast and integration.

#### `BilinearSampleData(Data)`

A dataclass to hold saddle surface sample data

```text
BilinearSampleData(projections: typing.Annotated[numpy.ndarray, Array(float64 (N, D))], distances: typing.Annotated[numpy.ndarray, Array(float64 (N,))], weights: typing.Annotated[numpy.ndarray, Array(float64 (N, 4))], indices: typing.Annotated[numpy.ndarray, Array(int32 (N,))], normals: typing.Annotated[numpy.ndarray, Array(float64 (N, D))], occluded: typing.Annotated[numpy.ndarray, Array(bool (N,))], uvs: typing.Annotated[numpy.ndarray, Array(float64 (N, 2))], geometry: typing.Annotated[numpy.ndarray, Array(int32 (N, 4))]) -> None
```

Fields:

```text
projections: Annotated
distances: Annotated
weights: Annotated
indices: Annotated
normals: Annotated
occluded: Annotated
uvs: Annotated
geometry: Annotated
```

Methods:

```text
compute(self, values)
    computes weighted values from given data
remap(self, src_mesh, dst_mesh, dst_uv)
    saddle surface sampler where closest face index is returned
```

#### `RaycastData(Data)`

A dataclass to hold ray-mesh intersection data

```text
RaycastData(projections: typing.Annotated[numpy.ndarray, Array(float64 (N, D))], distances: typing.Annotated[numpy.ndarray, Array(float64 (N,))], weights: typing.Annotated[numpy.ndarray, Array(float64 (N, 4))], indices: typing.Annotated[numpy.ndarray, Array(int32 (N,))], normals: typing.Annotated[numpy.ndarray, Array(float64 (N, D))], occluded: typing.Annotated[numpy.ndarray, Array(bool (N,))], uvs: typing.Annotated[numpy.ndarray, Array(float64 (N, 2))], geometry: typing.Annotated[numpy.ndarray, Array(int32 (N, 4))], hit: typing.Annotated[numpy.ndarray, Array(bool (N,))]) -> None
```

Fields:

```text
projections: Annotated
distances: Annotated
weights: Annotated
indices: Annotated
normals: Annotated
occluded: Annotated
uvs: Annotated
geometry: Annotated
hit: Annotated
```

Methods:

```text
compute(self, values)
    computes weighted values from given data
```

Functions:

```text
integrate(points, geometry, samples=10, method='gauss', tolerance=0.0001)
    integrates the given topology and returns the surface area approximation
raycast(points, face_points, face_geometry, origins, directions, normals=None, surface_normals=None, forward_only=True, twosided=True, bvh=None, method=None, corner_normals=None)
    Ray-mesh intersection on bilinear or bicubic Bezier patches.
sample(points, face_points, face_geometry, normals=None, surface_normals=None, iteration_count=100, iteration_tolerance=1e-08, uv_border_tolerance=1e-05, perfect_match_tolerance=1e-06, method=None, corner_normals=None)
    ``method`` "gregory" makes the patches ``surface_normals`` curve Gregory
```

## `cgmath.geometry._cdt`

constrained Delaunay triangulation.

> Constrained Delaunay Triangulation (CDT) for arbitrary n-gon faces.

#### `TriMesh`

Half-edge-style triangle mesh for CDT operations.

```text
TriMesh(pts)
```

Methods:

```text
add_tri(self, a, b, c)
edges_as_array(self)
    Return all current edges as an ``(M, 2)`` int64 numpy array.
flip_edge(self, a, b)
has_edge(self, a, b)
opposite_vertex(self, tid, edge)
remove_tri(self, tid)
```

Functions:

```text
enforce_constraints(mesh, constrained_edges)
    Insert constrained edges into the mesh via Sloan's algorithm.
flatten_3d_to_2d(points_3d)
    Project 3D n-gon vertices onto their best-fit 2D plane.
get_boundary_edges(boundary)
    Return the set of canonical edge keys for a closed vertex loop.
maya_tiebreak(mesh)
    Swap near-cocircular edges to prefer the longer diagonal.
remove_exterior_and_holes(mesh, outer_boundary, hole_boundaries, points)
    Remove triangles outside outer boundary and inside any holes.
restore_delaunay(mesh)
    Restore the Delaunay property by flipping non-constrained edges.
triangulate_ngon(points, face_vertices, hole_boundaries=None)
    Triangulate an n-gon face using Constrained Delaunay Triangulation.
```

## `cgmath.geometry.sdf`

signed distance fields and dual marching cubes.

> Dual Marching Cubes (DMC) implementation for isosurface extraction.

#### `CSGNode`

Internal node holding a primitive and its CSG operation.

```text
CSGNode(primitive: Union[cgmath.geometry.sdf.SDFSphere, cgmath.geometry.sdf.SDFBox, cgmath.geometry.sdf.SDFCylinder], operation: cgmath.geometry.sdf.CSGOp, smoothing: float = 0.0) -> None
```

#### `CSGOp(str, Enum)`

CSG operation types for combining SDF primitives.

```text
CSGOp(value, names=None, *, module=None, qualname=None, type=None, start=1, boundary=None)
```

#### `DMCField`

A field that combines SDF primitives via CSG operations.

```text
DMCField(resolution: Union[int, Tuple[int, int, int]] = (64, 64, 64), position: Union[List[float], numpy.ndarray, NoneType] = None, iso_value: float = 0.0, name: str = 'dmc_mesh') -> None
```

Properties:

```text
iso_value                          Extraction threshold for the isosurface.
mesh_data                          The extracted mesh.
name                               Mesh name.
position                           World-space offset of the field center.
primitives                         All registered primitives.
resolution                         Subdivisions per world-space unit ``(rx, ry, rz)``.
```

Methods:

```text
add(self, primitive: Union[cgmath.geometry.sdf.SDFSphere, cgmath.geometry.sdf.SDFBox, cgmath.geometry.sdf.SDFCylinder], smoothing: Optional[float] = None) -> 'DMCField'
    Add a primitive via union (or smooth union if smoothing > 0).
intersect(self, primitive: Union[cgmath.geometry.sdf.SDFSphere, cgmath.geometry.sdf.SDFBox, cgmath.geometry.sdf.SDFCylinder]) -> 'DMCField'
    Intersect with a primitive.
remove(self, primitive: Union[cgmath.geometry.sdf.SDFSphere, cgmath.geometry.sdf.SDFBox, cgmath.geometry.sdf.SDFCylinder]) -> 'DMCField'
    Remove a primitive from the field.
subtract(self, primitive: Union[cgmath.geometry.sdf.SDFSphere, cgmath.geometry.sdf.SDFBox, cgmath.geometry.sdf.SDFCylinder]) -> 'DMCField'
    Subtract a primitive via difference.
to_obj(self, filename: str) -> None
    Export the mesh to an OBJ file.
```

#### `SDFBox(TransformData)`

Axis-aligned box SDF primitive inheriting transform properties from TransformData.

```text
SDFBox(half_extents: Union[List[float], numpy.ndarray, NoneType] = None, translate: Union[List[float], numpy.ndarray, NoneType] = None, rotate: Union[List[float], numpy.ndarray, NoneType] = None, scale: Union[List[float], numpy.ndarray, NoneType] = None, name: str = 'box') -> None
```

Properties:

```text
half_extents                       Half-extents [hx, hy, hz] along each axis.
```

Methods:

```text
bounding_box(self) -> Tuple[numpy.ndarray, numpy.ndarray]
    Box AABB: abs(R) @ (half_extents * scale) offset by translate.
evaluate(self, X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray) -> numpy.ndarray
    Evaluate the SDF on pre-transformed (local) coordinates.
sample(self, X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray) -> numpy.ndarray
    Evaluate the SDF on world-space coordinates.
```

#### `SDFCylinder(TransformData)`

Capped cylinder SDF primitive inheriting transform properties from TransformData.

```text
SDFCylinder(radius: float = 0.5, height: float = 1.0, axis: int = 1, translate: Union[List[float], numpy.ndarray, NoneType] = None, rotate: Union[List[float], numpy.ndarray, NoneType] = None, scale: Union[List[float], numpy.ndarray, NoneType] = None, name: str = 'cylinder') -> None
```

Properties:

```text
axis                               Axis the cylinder is aligned with (0=X, 1=Y, 2=Z).
height                             Total height of the cylinder.
radius                             Cylinder radius.
```

Methods:

```text
bounding_box(self) -> Tuple[numpy.ndarray, numpy.ndarray]
    Cylinder AABB: compute local extent, rotate, take AABB of rotated box.
evaluate(self, X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray) -> numpy.ndarray
    Evaluate the SDF on pre-transformed (local) coordinates.
sample(self, X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray) -> numpy.ndarray
    Evaluate the SDF on world-space coordinates.
```

#### `SDFSphere(TransformData)`

Sphere SDF primitive inheriting transform properties from TransformData.

```text
SDFSphere(radius: float = 1.0, translate: Union[List[float], numpy.ndarray, NoneType] = None, rotate: Union[List[float], numpy.ndarray, NoneType] = None, scale: Union[List[float], numpy.ndarray, NoneType] = None, name: str = 'sphere') -> None
```

Properties:

```text
radius                             Sphere radius.
```

Methods:

```text
bounding_box(self) -> Tuple[numpy.ndarray, numpy.ndarray]
    Sphere AABB: abs(R) @ (radius * scale) offset by translate.
evaluate(self, X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray) -> numpy.ndarray
    Evaluate the SDF on pre-transformed (local) coordinates.
sample(self, X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray) -> numpy.ndarray
    Evaluate the SDF on world-space coordinates.
```

Functions:

```text
box_sdf(shape: Tuple[int, int, int], center: Optional[numpy.ndarray] = None, half_extents: Optional[numpy.ndarray] = None, bounds: Optional[Tuple[numpy.ndarray, numpy.ndarray]] = None) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
    Generate a box signed distance field for testing.
cylinder_sdf(shape: Tuple[int, int, int], center: Optional[numpy.ndarray] = None, radius: float = 0.5, height: float = 1.0, axis: int = 1, bounds: Optional[Tuple[numpy.ndarray, numpy.ndarray]] = None) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
    Generate a capped cylinder signed distance field for testing.
dual_marching_cubes(scalar_field: numpy.ndarray, iso_value: float = 0.0, grid_origin: Optional[numpy.ndarray] = None, grid_spacing: Optional[numpy.ndarray] = None, name: Optional[str] = None) -> cgmath.geometry.mesh.MeshData
    Generate a mesh from a scalar field using Dual Marching Cubes.
eval_box(X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray, half_extents: numpy.ndarray) -> numpy.ndarray
    Evaluate an axis-aligned box SDF centered at the origin.
eval_cylinder(X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray, radius: float = 0.5, height: float = 1.0, axis: int = 1) -> numpy.ndarray
    Evaluate a capped cylinder SDF centered at the origin.
eval_sphere(X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray, radius: float = 1.0) -> numpy.ndarray
    Evaluate a sphere SDF centered at the origin.
make_grid(shape: Tuple[int, int, int], bounds: Tuple[numpy.ndarray, numpy.ndarray]) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
    Create a regular 3D sample grid.
sdf_difference(a: numpy.ndarray, b: numpy.ndarray) -> numpy.ndarray
    Boolean difference (A \ B).  Subtracts B from A.
sdf_intersection(a: numpy.ndarray, b: numpy.ndarray) -> numpy.ndarray
    Boolean intersection (A intersect B).  Keeps only the overlap.
sdf_smooth_difference(a: numpy.ndarray, b: numpy.ndarray, k: float = 0.1) -> numpy.ndarray
    Smooth (filleted) difference -- subtracts B from A with blended edge.
sdf_smooth_intersection(a: numpy.ndarray, b: numpy.ndarray, k: float = 0.1) -> numpy.ndarray
    Smooth (filleted) intersection.
sdf_smooth_union(a: numpy.ndarray, b: numpy.ndarray, k: float = 0.1) -> numpy.ndarray
    Smooth (filleted) union.
sdf_union(a: numpy.ndarray, b: numpy.ndarray) -> numpy.ndarray
    Boolean union (A union B).  Keeps both shapes.
sphere_sdf(shape: Tuple[int, int, int], center: Optional[numpy.ndarray] = None, radius: float = 1.0, bounds: Optional[Tuple[numpy.ndarray, numpy.ndarray]] = None) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
    Generate a sphere signed distance field for testing.
transform_points(X: numpy.ndarray, Y: numpy.ndarray, Z: numpy.ndarray, *, translation: Optional[numpy.ndarray] = None, rotation: Optional[numpy.ndarray] = None, scale: Union[float, numpy.ndarray, NoneType] = None) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
    Map world-space grid points into local object space for SDF evaluation.
```

Constants:

```text
CORNER_OFFSETS = array([[0, 0, 0],
       [1, 0, 0],
       [1, 1, 0],
   ...
EDGE_AXIS = array([0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2], dtype=int32)
EDGE_TABLE = array([   0,  265,  515,  778, 1030, 1295, 1541, 1804, 20...
EDGE_VERTICES = array([[0, 1],
       [1, 2],
       [2, 3],
       [3, 0...
FACE_CUBE_OFFSETS_X = array([[ 0,  0,  0],
       [ 0, -1,  0],
       [ 0, -1,...
FACE_CUBE_OFFSETS_Y = array([[ 0,  0,  0],
       [-1,  0,  0],
       [-1,  0,...
FACE_CUBE_OFFSETS_Z = array([[ 0,  0,  0],
       [-1,  0,  0],
       [-1, -1,...
```

## `cgmath.geometry.pack`

UV island packing.

> UV island packing via rasterized bitmap skyline algorithm.

Functions:

```text
pack_islands(uv_data, resolution=1024, padding=2, rotations=4)
    Pack UV islands into [0,1]^2 using rasterized bitmap skyline algorithm.
```

## `cgmath.geometry.resample`

topology transfer of per-vertex data.

> A resampler class for mesh-dependent data: morphs, skins, meshes, maps and UVs.

#### `MeshDataResampler`

Resampler/transfer class for mesh-dependent data types.

```text
MeshDataResampler(src_mesh: 'MeshData', dst_mesh: 'MeshData', src_uv: 'UVData | None' = None, dst_uv: 'UVData | None' = None) -> 'None'
```

Properties:

```text
dst_mesh                           Returns the destination mesh data.
dst_uv                             Returns the destination uv data.
spatial_sample_data                Cache and return a sample data object in world space (bilinear).
src_mesh                           Returns the source mesh data.
src_uv                             Returns the source uv data.
uv_sample_data                     Cache and return a sample data object in UV space.
```

Methods:

```text
get_sample_data(self, mode: 'ResampleMode', method: 'SampleMethod | str' = <SampleMethod.BILINEAR: 'bilinear'>, raycast: 'bool' = False, forward_only: 'bool' = False, twosided: 'bool' = True) -> 'BilinearSampleData'
    Returns a cached sample data object based on mode and method.
resample_map(self, map_data: 'MapData | GeomSubsetData', method: 'SampleMethod | str' = <SampleMethod.BILINEAR: 'bilinear'>, mode: 'ResampleMode' = <ResampleMode.SPATIAL: <class 'cgmath.geometry.resample.SpatialSkinTransferOptions'>>, raycast: 'bool' = False, forward_only: 'bool' = False, twosided: 'bool' = True, options: 'Any' = None) -> 'MapData | GeomSubsetData'
    Resamples a painted map, or a subset, onto the destination.
resample_mesh(self, mesh_data: 'MeshData | None' = None, mode: 'ResampleMode' = <ResampleMode.SPATIAL: <class 'cgmath.geometry.resample.SpatialSkinTransferOptions'>>, method: 'SampleMethod | str' = <SampleMethod.BILINEAR: 'bilinear'>, maintain_offset: 'bool' = False, orient_offset: 'bool' = True, raycast: 'bool' = False, forward_only: 'bool' = False, twosided: 'bool' = True)
    Resamples mesh_data
resample_morph_target(self, target_data: 'MorphData | MeshData', mode: 'ResampleMode' = <ResampleMode.SPATIAL: <class 'cgmath.geometry.resample.SpatialSkinTransferOptions'>>, method: 'SampleMethod | str' = <SampleMethod.BILINEAR: 'bilinear'>, tolerance: 'float | None' = None, use_neighbors: 'bool' = True, raycast: 'bool' = False, forward_only: 'bool' = False, twosided: 'bool' = True) -> 'MorphData | MeshData'
    Resamples a morph target data.
resample_skin_weights(self, skin_data: 'SkinData | CompactSkinData', mode: 'ResampleMode' = <ResampleMode.SPATIAL: <class 'cgmath.geometry.resample.SpatialSkinTransferOptions'>>, method: 'SampleMethod | str' = <SampleMethod.BILINEAR: 'bilinear'>, options: 'Any' = None, raycast: 'bool' = False, forward_only: 'bool' = False, twosided: 'bool' = True) -> 'SkinData | CompactSkinData'
    Resamples a skin data.
resample_uv(self, uv_data: 'UVData | None' = None, method: 'SampleMethod | str' = <SampleMethod.BILINEAR: 'bilinear'>, raycast: 'bool' = False, forward_only: 'bool' = False, twosided: 'bool' = True, use_mesh_normals: 'bool' = True, angle_weighted: 'bool' = True, area_weighted: 'bool' = True, split_cuts: 'bool' = True) -> 'UVData'
    Builds a dst UV set from a src UV set, projected in world space.
```

#### `ResampleMode(Enum)`

Data resample modes.

```text
ResampleMode(value, names=None, *, module=None, qualname=None, type=None, start=1, boundary=None)
```

#### `SpatialSkinTransferOptions`

SpatialSkinTransferOptions(max_influences: 'int' = 4)

```text
SpatialSkinTransferOptions(max_influences: 'int' = 4) -> None
```

Fields:

```text
max_influences: int = 4
```

#### `UVSkinTransferOptions`

UVSkinTransferOptions(max_influences: 'int' = 4)

```text
UVSkinTransferOptions(max_influences: 'int' = 4) -> None
```

Fields:

```text
max_influences: int = 4
```

## `cgmath.geometry.robust_skinweights_transfer_bilinear`

robust weight inpainting, quad-native.

> Robust skin weights transfer via weight inpainting, on bilinear patches.

#### `RobustBilinearSkinTransferOptions`

User set parameters for controlling the behavior of the robust bilinear skin transfer algorithm.

```text
RobustBilinearSkinTransferOptions(max_influences: 'int' = 4, search_radius: 'float' = 0.05, normal_threshold: 'float' = 30, inpaint_iterations: 'int' = 10, smooth_iterations: 'int' = 10, smooth_strength: 'float' = 0.1, smooth_matched: 'bool' = False) -> None
```

Fields:

```text
max_influences: int = 4
search_radius: float = 0.05
normal_threshold: float = 30
inpaint_iterations: int = 10
smooth_iterations: int = 10
smooth_strength: float = 0.1
smooth_matched: bool = False
```

Functions:

```text
find_matches_closest_surface(sample_data: 'BilinearSampleData', dst_mesh: 'MeshData', src_skin_weights: 'np.ndarray', search_radius: 'float', normal_threshold_deg: 'float') -> 'tuple[np.ndarray, np.ndarray]'
    For each vertex on the target mesh find a match on the source mesh.
robust_skinweights_transfer_bilinear(src_mesh: 'MeshData', src_skin_data: 'SkinData', dst_mesh: 'MeshData', transfer_options: 'RobustBilinearSkinTransferOptions | None' = None, sample_data: 'BilinearSampleData | None' = None) -> 'np.ndarray'
    Transfers skin weights from a source mesh onto a target mesh.
```

## `cgmath.geometry.deform`

the five deformers.

> Move all data types into the same namespace

Re-exported classes:

```text
DeformMethod
DeltaMushData
FFDData
PatchRelaxData
SkinDeformData
WrapData
```

## `cgmath.geometry.utils`

the numba kernel floor, as re-exported from `utils/main.py`.

Functions:

```text
assign_cells(points: 'np.ndarray', lattice: 'np.ndarray', max_hops: 'int' = 4) -> 'tuple[np.ndarray, np.ndarray]'
    For each point find its containing cell and parametric (u, v, w).
average_points(points, geometry)
    Optimized: uses parallel Numba kernel for averaging.
balance_center_weights(weights: 'np.ndarray', positive: 'np.ndarray', negative: 'np.ndarray', center: 'np.ndarray', max_inf: 'int')
    balances the weights of a center vertices up to max_inf
batch_procrustes_rotations(H: 'np.ndarray', max_iter: 'int' = 20) -> 'np.ndarray'
    Per-cluster polar-decomposition rotations from covariance matrices.
bernstein_basis_1d(t: 'np.ndarray', degree: 'int') -> 'np.ndarray'
    Bernstein polynomial basis weights.
bernstein_eval(cells: 'np.ndarray', uvw: 'np.ndarray', delta: 'np.ndarray', local_influence: 'tuple[int, int, int]', divisions: 'np.ndarray') -> 'np.ndarray'
    Bernstein polynomial FFD evaluation (Sederberg & Parry formulation).
bezier_raycast(points, geometry, normals, origins, directions, twosided=True, bvh=None, method='bezier')
    Forward-only ray-mesh intersection on bicubic Bezier patches (PN Quads).
bilinear_integrate(points, geometry, samples=10, method='gauss', tolerance=0.0001)
    returns bilinear quad surface areas
bilinear_raycast(points, geometry, origins, directions, twosided=True, bvh=None)
    Forward-only ray-mesh intersection on bilinear patches.
bilinear_sample(p, points, geometry, centroids, radiuses, centroid_distance_tolerance, iteration_count=100, iteration_tolerance=1e-08, uv_border_tolerance=1e-05, normals=None, method=None)
    returns a bilinear surface sample
bilinear_vectors(points, geometry, uv)
    returns bilinear quad surface vectors at given uvs
blend_deltas(base_points: 'np.ndarray', deltamush_points: 'np.ndarray', weight: 'float') -> 'np.ndarray'
    Linear blend ``base + weight * (deltamush - base)`` per vertex.
blur(weights: 'np.ndarray', neighbors: 'np.ndarray', iterations: 'int | np.ndarray' = 9, receptions: 'float | np.ndarray' = 0.5, contributions: 'float | np.ndarray' = 1.0)
    a blur algorithm with default values tuned to match Maya's delta mush
build_lattice_topology(lx: 'int', ly: 'int', lz: 'int') -> 'tuple[np.ndarray, np.ndarray]'
    Build quad face indices/counts for a structured (lx, ly, lz) grid.
build_tri_expand_map(counts, rules)
    Map original face-vertex stream positions to triangulated positions.
build_uv_to_normal_map(uv_indices, normal_indices, num_uv_verts)
    Map each UV vertex to a normal slot via face-vertex stream alignment.
build_vertex_rings(indices: 'np.ndarray', counts: 'np.ndarray', point_count: 'int') -> 'tuple[np.ndarray, np.ndarray, np.ndarray]'
    Build winding-ordered 1-ring adjacency for every vertex.
compare_normals(normal_a, normal_b)
    Optimized: uses parallel Numba kernel for angle computation.
composite_lines(edges: 'np.ndarray', buffer: 'np.ndarray', mask: 'np.ndarray | None', colors: 'np.ndarray', indices: 'np.ndarray', counts: 'np.ndarray', overlaps: 'np.ndarray', ratios: 'np.ndarray', thickness: 'int' = 1, antialias: 'bool' = False) -> 'None'
    draws lines in one numba call: each is drawn as cv2.line draws it with
composite_polygons(points: 'np.ndarray', vertex_indices: 'np.ndarray', holes: 'tuple | None', buffer: 'np.ndarray', mask: 'np.ndarray | None', colors: 'np.ndarray', indices: 'np.ndarray', counts: 'np.ndarray', overlaps: 'np.ndarray', ratios: 'np.ndarray', antialias: 'bool' = False) -> 'None'
    draws polygons in one numba call: each is filled as cv2.fillPoly fills it
composite_sprite(sprite: 'np.ndarray', buffer: 'np.ndarray', mask: 'np.ndarray | None' = None, offset: 'np.ndarray | tuple[int, int]' = (0, 0), color: 'np.ndarray | tuple[int, int, int]' = (255, 255, 255))
    composites a sprite to a buffer with offset and computes the overlap to a mask
composite_sprite_aa(sprite: 'np.ndarray', buffer: 'np.ndarray')
    composites an antialiased sprite to anothert sprite buffer
composite_sprites(sprite: 'np.ndarray', offsets: 'np.ndarray', buffer: 'np.ndarray', mask: 'np.ndarray | None', colors: 'np.ndarray', indices: 'np.ndarray', counts: 'np.ndarray', overlaps: 'np.ndarray', ratios: 'np.ndarray') -> 'None'
    composites one sprite at each of offsets (P, 2) as composite_sprite does,
compute_basis(u, kv, c, d)
    Computes the B-spline basis matrix.
compute_centroids(points, geometry, return_radiuses=False)
    Optimized: uses parallel Numba kernel for centroid computation.
compute_decal_maps(points: 'np.ndarray', ring: 'np.ndarray', valence: 'np.ndarray', is_boundary: 'np.ndarray', out: 'np.ndarray | None' = None) -> 'np.ndarray'
    Flatten each vertex's edge stencil into geodesic polar coordinates.
compute_e2v_e2f(f2v, counts)
    builds edges_to_vertices and edges_to_faces components
compute_neighbor_distances(neighbors: 'np.ndarray', points: 'np.ndarray') -> 'np.ndarray'
    Compute Euclidean distances for each edge in the neighbor matrix.
compute_neighbors(i2x, x2i, n: 'int' = 0)
    builds vertex neighbors given v2x and x2v matrices
compute_samples(values, weights, geometry)
compute_span_weights(decals: 'np.ndarray', valence: 'np.ndarray') -> 'np.ndarray'
    Span-aware edge weights from a decal map.
compute_topological_neighborhood(connectivity, num_hops=None, indices=None, distances=None, max_distance=None, distance_format='sparse')
    Compute the topological neighborhood of vertices within num_hops. (Dijkstra's algorithm)
compute_v2x(f2v, shape)
    general purpose vertex_to_x builder
ddm_precompute(smooth_points: 'np.ndarray', neighbors: 'np.ndarray') -> 'tuple[np.ndarray, np.ndarray]'
    Precompute weighted neighbour offsets for the DDM apply step.
decode_local_deltas(smooth_points: 'np.ndarray', neighbors: 'np.ndarray', deltas: 'np.ndarray') -> 'np.ndarray'
    Reconstruct world positions by re-applying stored local deltas.
decode_local_deltas_tbn(smooth_points: 'np.ndarray', first_nbrs: 'np.ndarray', deltas: 'np.ndarray') -> 'np.ndarray'
    Reconstruct world positions using first-face TBN frames.
decode_world_deltas_ddm(smooth_def: 'np.ndarray', neighbors: 'np.ndarray', rest_offsets: 'np.ndarray', rest_weights: 'np.ndarray', world_deltas: 'np.ndarray') -> 'np.ndarray'
    Apply Direct-Delta-Mush per-vertex rotation to world-space deltas.
decode_world_deltas_procrustes(smooth_rest: 'np.ndarray', smooth_def: 'np.ndarray', neighbors: 'np.ndarray', world_deltas: 'np.ndarray') -> 'np.ndarray'
    Apply per-vertex Procrustes (SVD) rotation to world-space deltas.
encode_local_deltas(rest_points: 'np.ndarray', smooth_points: 'np.ndarray', neighbors: 'np.ndarray') -> 'np.ndarray'
    Encode each rest vertex displacement in its smoothed local tangent frame.
encode_local_deltas_tbn(rest_points: 'np.ndarray', smooth_points: 'np.ndarray', first_nbrs: 'np.ndarray') -> 'np.ndarray'
    Encode rest displacement in each vertex's first-face TBN frame.
get_cell_corners(lattice: 'np.ndarray', cells: 'np.ndarray') -> 'np.ndarray'
    Gather 8 corners of each hex cell from a structured lattice.
indices_replace(matrix, from_indices, to_indices, collapse=False)
    Optimized: uses parallel Numba kernel with binary search.
inpaint(indices: 'np.ndarray', weights: 'np.ndarray', neighbors: 'np.ndarray', iterations: 'int | np.ndarray' = 9, receptions: 'float | np.ndarray' = 0.5, contributions: 'float | np.ndarray' = 1.0)
    a blur algorithm with default values tuned to match Maya's delta mush
inverse_trilinear(points: 'np.ndarray', corners: 'np.ndarray', uvw_init: 'np.ndarray | None' = None, max_iter: 'int' = 20, tol: 'float' = 1e-10) -> 'np.ndarray'
    Newton-Raphson solve for parametric coords.
matrix_index_lookup(matrix, indices)
matrix_row_combine(matrix, from_rows, to_rows)
    creates a new resized matrix where elements of `from_rows`
matrix_row_overlaps(matrix, exact=True, sort_indices=False)
    Optimized: uses Numba hash-based row comparison.
matrix_to_stream(matrix)
    converts matrix to index stream, skips over -1 pads
minimize_neighbor_distances(neighborhood: 'np.ndarray', neighborhood_dists: 'np.ndarray', num_vertices: 'int') -> 'np.ndarray'
    Find the shortest distance to each unique vertex index across all rows.
ordered_closest_params(points, u, kv, cv, degree, periodic)
    Repairs best-fit parameters: each point's closest spot between its neighbours.
patch_relax(points: 'np.ndarray', rest_points: 'np.ndarray', ring: 'np.ndarray', valence: 'np.ndarray', is_boundary: 'np.ndarray', weights: 'np.ndarray', rest_vectors: 'np.ndarray', rest_decals: 'np.ndarray', iterations: 'int' = 30, alpha: 'float' = 1.0, step_size: 'float' = 0.5, surface_blend: 'float' = 0.0, step_scale: 'np.ndarray | None' = None, polar_iters: 'int' = 12) -> 'np.ndarray'
    Run patch-based surface relaxation on a deformed pose.
point_row_overlaps(matrix, tolerance=1e-06)
    Optimized: uses Numba for parallel pair processing.
pxr()
    Returns the pxr module (USD), its Sdf, Usd, UsdGeom and UsdSkel modules
quad_match_greedy(score, fa, fb, n_faces)
    Greedy maximum-weight matching on the triangle dual graph.
raster_circle(sprite: 'np.ndarray', center, radius: 'int', antialias: 'bool' = False) -> 'None'
    fills a circle as cv2.circle(sprite, center, radius, 255, -1, LINE_AA if
raster_line(sprite: 'np.ndarray', start, end, thickness: 'int' = 1, antialias: 'bool' = False) -> 'None'
    draws a line as cv2.line(sprite, start, end, 255, thickness, LINE_AA if
raster_polygon(sprite: 'np.ndarray', contours) -> 'None'
    fills contours (each (N, 2) integer points, every point in the sprite)
raster_polyline(sprite: 'np.ndarray', contour, antialias: 'bool' = True) -> 'None'
    outlines a closed contour ((N, 2) integer points, every point in the
rebuild_indices(new_indices, counts, cumsum, f2v, f2e, e2v, face_offset, edge_offset)
    rebuilds the topology inplace
remap_indices(vert_indices, uv_indices, distances)
    returns closest unique corresponding streams of indices
shared_edges_test(edges)
    a numba powered test to see if edges are repeated
split_at_hard_edges(indices, counts, e2v, e2f, hard_edges)
    Build face-varying normal slot indices via union-find at smooth edges.
stream_to_matrix(values, counts)
    Optimized: uses parallel Numba kernel for scatter operation.
subdivide_catmull_clark(points, indices, counts, f2v, f2e, e2v, e2f, v2f, v2e, keep_borders=False, keep_edges=False, border_verts=None, hard_edges=None)
    Perform one step of Catmull-Clark subdivision using optimized Numba kernels.
trilinear(uvw: 'np.ndarray', corners: 'np.ndarray') -> 'np.ndarray'
    Forward trilinear interpolation.
trilinear_jacobian(uvw: 'np.ndarray', corners: 'np.ndarray') -> 'np.ndarray'
    Jacobian of the trilinear mapping dP/d(uvw).
vector_angle_difference(vector_a, vector_b)
    Optimized: uses parallel Numba kernel for angle computation.
```

## `cgmath.render`

software raytracer, the `Scene` bundle, cameras, textures, frames.

> Software raytracer rendering pipeline for the scene an fbx holds.

Re-exported classes:

```text
Frame
Renderable
Scene
```

Functions:

```text
load_texture(texture: 'Union[str, np.ndarray]') -> 'np.ndarray'
    Returns a contiguous ``(H, W, 3)`` float32 array in [0, 1].
look_at(eye: 'Tuple[float, float, float]', target: 'Tuple[float, float, float]', up: 'Tuple[float, float, float]' = (0.0, 1.0, 0.0)) -> 'np.ndarray'
    OpenGL/Maya-style camera-to-world matrix pointing ``eye`` at ``target``.
render(mesh: 'Optional[MeshData]' = None, uv: 'Optional[UVData]' = None, texture: 'Optional[Union[str, np.ndarray]]' = None, camera_matrix: 'Optional[np.ndarray]' = None, angle_of_view: 'float' = 35.0, resolution: 'Tuple[int, int]' = (512, 384), point_light: 'Optional[Union[dict, List[dict]]]' = None, background: 'Tuple[float, float, float, float]' = (0.0, 0.0, 0.0, 0.0), sample_method: 'Union[SampleMethod, str]' = <SampleMethod.BILINEAR: 'bilinear'>, ambient: 'float' = 0.1, wrap: 'str' = 'repeat', twosided: 'bool' = True, autofit: 'bool' = False, fit_padding: 'Optional[float]' = None, return_depth: 'bool' = False, samples_per_pixel: 'int' = 1, base_color: 'Tuple[float, float, float]' = (0.7, 0.7, 0.7), scene: "Optional[Union[List[dict], 'Scene']]" = None, default_light: 'bool' = True, threads: 'Optional[int]' = None, frame: 'Optional[int]' = None) -> 'Frame'
    Render a textured mesh / scene to a :class:`Frame`.
```

## `cgmath.render.scene`

`Scene`, `aim`.

> A scene for the raytracer: what an fbx holds, and the render settings.

#### `RenderInputs(tuple)`

what the raytracer renders: the per-mesh entries, the camera dict or

```text
RenderInputs(entries: list, camera: Optional[dict], lights: list)
```

#### `Renderable(tuple)`

One mesh of a :class:`Scene` with what places, deforms and shades it,

```text
Renderable(mesh: cgmath.geometry.mesh.MeshData, node: Optional[cgmath.hierarchy.hierarchy.TransformData], uvs: cgmath.geometry.mesh.UVList, skin: Optional[cgmath.geometry.skin_weights.SkinData], joints: list, materials: cgmath.geometry.material.MaterialList, morphs: cgmath.geometry.morph_target.MorphList)
```

Properties:

```text
name                               the mesh's name, else its node's (Maya's export leaves the FbxMesh
```

#### `Scene(Data)`

What an fbx holds, and the render settings: nodes, meshes, UV sets,

```text
Scene(name: Optional[str] = 'scene', hierarchy: Optional[cgmath.hierarchy.hierarchy.HierarchyData] = None, clip: Optional[cgmath.hierarchy.hierarchy.ClipList] = None, meshes: Optional[cgmath.geometry.mesh.MeshList] = None, uvs: Optional[cgmath.geometry.mesh.UVList] = None, skins: Optional[cgmath.geometry.skin_weights.SkinList] = None, materials: Optional[cgmath.geometry.material.MaterialList] = None, cameras: Optional[cgmath.geometry.camera.CameraList] = None, lights: Optional[cgmath.geometry.light.LightList] = None, morphs: Optional[cgmath.geometry.morph_target.MorphList] = None, default_camera: Optional[str] = None, aspect_ratio: Optional[float] = None, resolution: Optional[Annotated[numpy.ndarray, Array(int32 (2,))]] = ImmutableArray([500, 500], dtype=int32), samples_per_pixel: Optional[int] = None, background: Optional[Annotated[numpy.ndarray, Array(float64 (4,))]] = None, autofit: Optional[bool] = None, default_light: Optional[bool] = None, return_depth: Optional[bool] = None, angle_of_view: Optional[float] = None, fit_padding: Optional[float] = None, base_color: typing.Annotated[numpy.ndarray, Array(float64 (3,))] = ImmutableArray([0.7, 0.7, 0.7]), sample_method: str = 'bilinear', ambient: float = 0.8, twosided: bool = True, cast_shadows: bool = True, wireframe: bool = False, wireframe_color: typing.Annotated[numpy.ndarray, Array(int32 (3,))] = ImmutableArray([0, 0, 0], dtype=int32), wireframe_thickness: int = 1, vertex_colors: str = 'off') -> None
```

Fields:

```text
name: Optional = 'scene'
hierarchy: Optional = None
clip: Optional = None
meshes: Optional = None
uvs: Optional = None
skins: Optional = None
materials: Optional = None
cameras: Optional = None
lights: Optional = None
morphs: Optional = None
default_camera: Optional = None
aspect_ratio: Optional = None
resolution: Optional = ImmutableArray([500, 500], dtype=int32)
samples_per_pixel: Optional = None
background: Optional = None
autofit: Optional = None
default_light: Optional = None
return_depth: Optional = None
angle_of_view: Optional = None
fit_padding: Optional = None
base_color: Annotated = ImmutableArray([0.7, 0.7, 0.7])
sample_method: str = 'bilinear'
ambient: float = 0.8
twosided: bool = True
cast_shadows: bool = True
wireframe: bool = False
wireframe_color: Annotated = ImmutableArray([0, 0, 0], dtype=int32)
wireframe_thickness: int = 1
vertex_colors: str = 'off'
```

Properties:

```text
buffer                             the kept frame's pixels, None for none
frame                              the last render, None when none is kept or a render input changed since
```

Methods:

```text
add(self, *items) -> 'Scene'
    Adds each item to the list it belongs in, by its class: a
animate(self, output_pattern: str = 'animation.{frame:04d}.png', clip=None, fit: str = 'auto', rotation_axis: str = 'y', start_angle: float = 0.0, end_angle: float = 0.0, camera_name: Optional[str] = None, fps: Optional[int] = None, background: Optional[Tuple[float, float, float]] = None, n_pose_samples: Optional[int] = None, n_fit_samples: Optional[int] = None, verbose: bool = False, **render_kwargs) -> Union[str, List[str]]
    The scene's clip rendered frame by frame: the active take of
camera(self, name: Optional[str] = None) -> Tuple[Optional[cgmath.geometry.camera.CameraData], Optional[str]]
    ``(camera, node uuid)``: the camera named ``name``, else the one
clear_render_cache(self) -> None
    drops the frames kept from the last turntable or animation, so the
configure(self, **kwargs) -> 'Scene'
    sets the render and shading settings given, None values skipped;
imshow(self, resolution: Tuple[int, int] = (500, 500)) -> None
    the frame in an OpenCV window, rendered at ``resolution`` when none is kept
classmethod load_fbx(cls, filename: str, name: Optional[str] = None, **options) -> 'Scene'
    the file's nodes or takes, meshes, UV sets, skins, materials,
classmethod load_glb(cls, filename: str, name: Optional[str] = None, scale_factor: float = 100.0, load_skin: bool = True, extract_texture: bool = True) -> 'Scene'
    Every mesh of a GLB file, with its UV sets, at identity, its points
classmethod load_obj(cls, filename: str, name: Optional[str] = None) -> 'Scene'
    every mesh of an OBJ file, with its UV sets, at identity (an OBJ
placed_meshes(self, frame: Optional[int] = None) -> List[Tuple[cgmath.geometry.mesh.MeshData, numpy.ndarray]]
    ``[(mesh, world)]`` of every shown mesh at ``frame``: a mesh on a
pose(self, frame: Optional[int] = None) -> Optional[cgmath.hierarchy.hierarchy.HierarchyData]
    The nodes a render places the shapes by: the active take at
render(self, frame: Optional[int] = None, output: Optional[str] = None, **kwargs)
    The scene rendered as a :class:`Frame`: the shapes placed by
renderable(self, name: str) -> cgmath.render.scene.Renderable
    The one renderable whose mesh, or whose node, is named ``name``
renderables(self) -> List[cgmath.render.scene.Renderable]
    One :class:`Renderable` per mesh, in the meshes' order: the mesh, the
renew_uuids(self) -> dict
    Fresh uuids on every node and shape, every link rewired, in place:
save_fbx(self, filename: str, as_ascii: bool = False) -> str
    the scene written as :func:`cgmath.formats.save_fbx` writes its
strip_namespace(self, namespace: Optional[str] = None) -> None
    ``strip_namespace()`` on the nodes, the clip and every shape list
to_image(self, resolution: Tuple[int, int] = (500, 500)) -> 'Image'
    the frame as a PIL image, rendered at ``resolution`` when none is kept
turntable(self, output_pattern: str = 'turntable.{frame:04d}.png', n_frames: int = 120, rotation_axis: str = 'y', start_angle: float = 0.0, end_angle: float = 360.0, fit: str = 'auto', camera_name: Optional[str] = None, fps: int = 30, background: Optional[Tuple[float, float, float]] = None, n_fit_samples: Optional[int] = None, verbose: bool = False, **render_kwargs) -> Union[str, List[str]]
    The camera orbiting the scene, ``n_frames`` frames from
union_aabb(self, frame: Optional[int] = None) -> Tuple[numpy.ndarray, numpy.ndarray]
    ``(min corner, max corner)`` of :meth:`union_points`, zeros for none
union_points(self, frame: Optional[int] = None) -> numpy.ndarray
    every shown mesh's points at ``frame``, in world space, as one
```

## `cgmath.render.frame`

the `Frame` result and its encoders.

> Render result wrapper.

#### `Frame`

One rendered image (plus optional depth buffer).

```text
Frame(array: 'np.ndarray', depth: 'Optional[np.ndarray]' = None, camera_matrix: 'Optional[np.ndarray]' = None, angle_of_view: 'Optional[float]' = None) -> None
```

Fields:

```text
array: np.ndarray
depth: Optional[np.ndarray] = None
camera_matrix: Optional[np.ndarray] = None
angle_of_view: Optional[float] = None
```

Properties:

```text
channels                           Number of colour channels (3 for RGB, 4 for RGBA).
dtype                              ``dtype`` of :attr:`array`.
has_depth                          Whether a depth buffer is attached.
height                             Image height in pixels.
image                              Lazily-built PIL ``Image`` view of :attr:`array`.
shape                              Shape of :attr:`array`.
width                              Image width in pixels.
```

Methods:

```text
classmethod encode(cls, frames: "Iterable['Frame.FrameLike']", output: 'str', fps: 'int' = 30, **kwargs: 'Any') -> 'str'
    Dispatch to :meth:`encode_mp4` / :meth:`encode_avi` /
classmethod encode_avi(cls, frames: "Iterable['Frame.FrameLike']", output: 'str', fps: 'int' = 30, overwrite: 'bool' = True) -> 'str'
    Encode RGBA frames to an alpha-preserving AVI via the PNG codec.
classmethod encode_gif(cls, frames: "Iterable['Frame.FrameLike']", output: 'str', fps: 'int' = 30, use_gifski: 'Optional[bool]' = None, overwrite: 'bool' = True) -> 'str'
    Encode a sequence of frames to a high-quality GIF.
classmethod encode_mp4(cls, frames: "Iterable['Frame.FrameLike']", output: 'str', fps: 'int' = 30, background: 'Tuple[float, float, float]' = (0.0, 0.0, 0.0), crf: 'int' = 18, preset: 'str' = 'slow', overwrite: 'bool' = True) -> 'str'
    Encode a sequence of frames to an H.264 mp4 (web-compatible).
save(self, path: 'str', **kwargs: 'Any') -> 'None'
    Save the frame to disk via PIL.
wireframe(self, source: 'Any', color: 'Tuple[int, int, int, int]' = (0, 0, 0, 200), width: 'int' = 1, unique_edges: 'bool' = True, cull_backfaces: 'bool' = True) -> "'Frame'"
    Draw mesh edges over this frame as a wireframe overlay.
```

## `cgmath.render.camera`

camera math.

> Camera math helpers (look-at, default 3/4 view, perspective autofit,

Functions:

```text
look_at(eye: 'Tuple[float, float, float]', target: 'Tuple[float, float, float]', up: 'Tuple[float, float, float]' = (0.0, 1.0, 0.0)) -> 'np.ndarray'
    OpenGL/Maya-style camera-to-world matrix pointing ``eye`` at ``target``.
```

## `cgmath.render.raytracer`

the render call.

> Simple textured raytracer for ``MeshData`` / ``UVData`` pairs.

Functions:

```text
render(mesh: 'Optional[MeshData]' = None, uv: 'Optional[UVData]' = None, texture: 'Optional[Union[str, np.ndarray]]' = None, camera_matrix: 'Optional[np.ndarray]' = None, angle_of_view: 'float' = 35.0, resolution: 'Tuple[int, int]' = (512, 384), point_light: 'Optional[Union[dict, List[dict]]]' = None, background: 'Tuple[float, float, float, float]' = (0.0, 0.0, 0.0, 0.0), sample_method: 'Union[SampleMethod, str]' = <SampleMethod.BILINEAR: 'bilinear'>, ambient: 'float' = 0.1, wrap: 'str' = 'repeat', twosided: 'bool' = True, autofit: 'bool' = False, fit_padding: 'Optional[float]' = None, return_depth: 'bool' = False, samples_per_pixel: 'int' = 1, base_color: 'Tuple[float, float, float]' = (0.7, 0.7, 0.7), scene: "Optional[Union[List[dict], 'Scene']]" = None, default_light: 'bool' = True, threads: 'Optional[int]' = None, frame: 'Optional[int]' = None) -> 'Frame'
    Render a textured mesh / scene to a :class:`Frame`.
```

## `cgmath.render.texture`

texture I/O and sampling.

> Texture I/O + bilinear sampling helpers.

## `cgmath.formats`

the FBX round trip: `load_fbx`, `save_fbx`, `FbxContents`, and `FbxFile`, a file held open, and `fbx_backend`; a binary file of version 7.1 to 7.7 needs nothing installed, an ASCII file and `FbxFile` need the Autodesk FBX SDK at call time.

> Readers and writers for external asset formats.

Re-exported classes:

```text
FbxContents
FbxFile
```

Functions:

```text
fbx_backend(name=None) -> str
    The backend ``load_fbx`` and ``save_fbx`` read and write a binary fbx
load_fbx(filename, *, takes: bool = True, meshes: bool = True, uvs: bool = True, skins: bool = True, materials: bool = True, textures: bool = True, morphs: bool = True, cameras: bool = True, lights: bool = True, curves: bool = True, surfaces: bool = True, verbose: bool = True) -> cgmath.formats._load.FbxContents
    ``(hierarchy, clip, meshes, skins, uvs, cameras, lights, materials,
save_fbx(filename, hierarchy=None, clip=None, meshes=None, skins=None, uvs=None, cameras=None, lights=None, materials=None, morphs=None, curves=None, surfaces=None, as_ascii: bool = False) -> None
    writes one of ``hierarchy``, a HierarchyData of joints and transforms,
```

## `cgmath.formats.glb`

glTF / GLB reading and payload blobs (needs `pygltflib`).

#### `Animation(tuple)`

Animation(samplers, channels, duration, name)

```text
Animation(samplers, channels, duration, name=None)
```

#### `AnimationChannel(tuple)`

AnimationChannel(sampler, node, path)

```text
AnimationChannel(sampler, node, path)
```

#### `AnimationSampler(tuple)`

AnimationSampler(interpolation, keyframe_times, keyframe_values)

```text
AnimationSampler(interpolation, keyframe_times, keyframe_values)
```

#### `GlbData`

A class to hold the data from a gltf file

```text
GlbData(fname: str)
```

Properties:

```text
animations                         
mesh_list                          
```

Methods:

```text
clear_animations(self)
extract_payload(self, path: str, name='runtime_rig_retargeting.zip')
    extracts the zipped payload from the glb to disk
get_binary(self, name='runtime_rig_retargeting.zip')
inject_payload(self, path: str, name='runtime_rig_retargeting.zip')
    injects the zipped payload from disk into the glb
load(self, fname: str)
    reads a gltf or glb by its first bytes, under any name
save(self, fname: str)
set_binary(self, data, name='runtime_rig_retargeting.zip')
```

#### `Mesh(tuple)`

Mesh(name, primitives)

```text
Mesh(name, primitives)
```

#### `Model(tuple)`

Model(name, nodes, ordered_node_indexes, meshes, animations, skins)

```text
Model(name, nodes, ordered_node_indexes, meshes, animations, skins)
```

#### `Primitive(tuple)`

Primitive(name, material, triangles, vertices, normals, uvs, joints, weights)

```text
Primitive(name, material, triangles, vertices, normals, uvs, joints, weights)
```

#### `Skin(tuple)`

Skin(joints, inverse_bind_matrices)

```text
Skin(joints, inverse_bind_matrices)
```

Functions:

```text
get_binary(gltf, name='runtime_rig_retargeting.zip')
    gets a binary blob from the gltf
get_dtype_cnt(accessor)
load_accessor_data(gltf, accessor)
load_gltf(fname)
    reads a gltf or glb, repairing null skin joints if that is what stops it
load_model(fname)
order_nodes_root_first(nodes)
    Returns the nodes sorted so that the parents come first. This helps make transforming bone chain hierarchies trivial.
repair_null_skin_joints(data)
    blanks out null entries in a glb's ``skins[].joints``, or None
set_binary(gltf, binary_data, name='runtime_rig_retargeting.zip')
    sets/adds a binary blob to the gltf
```

Constants:

```text
BYTE = 5120
FLOAT = 5126
SCALAR = 'SCALAR'
SHORT = 5122
UNSIGNED_BYTE = 5121
UNSIGNED_INT = 5125
UNSIGNED_SHORT = 5123
```

## `cgmath.formats.fbx`

`FbxExporter`, the writer behind `save_fbx` on the SDK backend (needs the Autodesk FBX SDK).

#### `FbxExporter`

Export fbx files from pipeline components

```text
FbxExporter()
```

Properties:

```text
manager                            fbx.FbxManager: the fbx manager that handles the memory
scene                              fbx.FbxScene: the fbx scene to export, labelled Maya's Y-up and cm,
```

Methods:

```text
add_mesh(self, mesh, node=None)
    Adds a ``MeshData`` as an ``FbxMesh`` and returns it.
add_skeleton(self, skeleton_component) -> None
    Add a skeleton component to the scene.
add_skin(self, shape, skin, links) -> None
    Adds a ``SkinData`` to an ``FbxMesh`` :meth:`add_mesh` returned:
add_takes(self, clips, names, time_mode, zero_root: bool = False, columns=None, active=None, ranges=None) -> None
    One animation stack per clip, after :meth:`add_skeleton`
add_uvs(self, shape, uvs) -> None
    Adds UV sets, ``UVData`` each, to an ``FbxMesh`` :meth:`add_mesh`
close(self) -> None
    frees the manager, and with it the scene and every node added
export(self, path: pathlib.Path, as_ascii=False, zero_root=False) -> None
    Export the scene to the given path, binary unless as_ascii is set.
```

Constants:

```text
FBX_SDK_REQUIRED = "The Autodesk FBX SDK (the `fbx` module) is not installed...
LOGGER = <Logger cgmath.formats.fbx (WARNING)>
NEGATIVE_ZERO_CHANNELS = ('translate', 'rotate', 'joint_orient')
```

## `cgmath.formats.usd.stage`

USD stages, caches, sublayers (needs `pxr`).

> UsdStage utilities.

Functions:

```text
add_sublayers(stage: 'Usd.Stage', sublayer_paths: 'str | list[str]', start_dir: 'str | None' = None, replace: 'bool' = False) -> 'None'
    Adds sublayers to a given stage.
clear_missing_sublayers(stage: 'Usd.Stage') -> 'None'
    Clear missing sublayers in the given stage.
clear_sublayers(stage: 'Usd.Stage') -> 'None'
    Clear sublayers in the given stage.
get_sublayers(stage: 'Usd.Stage', absolute: 'bool' = False) -> 'list[str]'
    Returns a list of sublayers in a given stage.
new_stage(file_path: 'str', cache: 'Usd.StageCache | None' = None, no_cache: 'bool' = False) -> 'Usd.Stage'
    Creates a new stage at a given file path. If the file already exists, opens it
new_stage_in_memory(cache: 'Usd.StageCache | None' = None, no_cache: 'bool' = False) -> 'Usd.Stage'
    Creates a new stage in memory.
no_stage_cache()
    A context where all stages created/opened within are registered to a
open_stage(file_path: 'str', cache: 'Usd.StageCache | None' = None, no_cache: 'bool' = False) -> 'Usd.Stage'
    Opens a stage.
set_sublayers(stage: 'Usd.Stage', sublayer_paths: 'str | list[str]', start_dir: 'str | None' = None) -> 'None'
    Sets the sublayers in a given stage.
write_stage(stage: 'Usd.Stage', file_path: 'os.PathLike | str | None' = None, logger: 'logging.Logger | None' = None) -> 'None'
    Writes a stage to a file.
```

## `cgmath.formats.usd.prim`

USD prim search, duplication, composition (needs `pxr`).

> UsdPrim utilities.

Functions:

```text
add_api_schema(prim: 'Usd.Prim', schema: 'str') -> 'None'
    Adds an api schema to a given prim.
add_inherits(prim: 'Usd.Prim', inherits: 'str | Usd.Prim | list[Any]', replace: 'bool' = False) -> 'None'
    Adds inherit(s) to a given prim. Existing inherits are ignored.
add_references(prim: 'Usd.Prim', ref_paths: 'Any', start_dir: 'str | None' = None, replace: 'bool' = False) -> 'None'
    Adds one or more references to a given prim. If reference paths are
clear_inherits(prim: 'Usd.Prim') -> 'None'
    Clear inheritances in the given prim.
clear_references(prim: 'Usd.Prim') -> 'None'
    Clear references in the given prim.
copy_properties(src_prim: 'Usd.Prim', dst_prim: 'Usd.Prim', src_names: 'list[str] | dict[str:str] | None' = None, exclude_names: 'list[str] | None' = None)
    Copies properties from a source prim to a destination prim.
copy_property(src_prim: 'Usd.Prim', dst_prim: 'Usd.Prim', src_name: 'str', dst_name: 'str | None' = None)
    Copies a property from a source prim to a destination prim.
create_scopes(stage: 'Usd.Stage', prim_path: 'str', as_scope: 'bool' = True) -> 'Usd.Prim'
    Recursively creates scope prims to satisfy a given prim path.
duplicate_prim(prim: 'Usd.Prim', stage: 'Usd.Stage', path: 'str', prim_type: 'str | None' = None, extra_prims: 'Usd.Prim | list[Usd.Prim] | None' = None, exclude_attrs: 'list[str] | str | None' = None, attr_rename: 'Callable[[str], str] | None' = None) -> 'Usd.Prim'
    Duplicates a prim. This does a basic copy operation on the prim type
find_prims(stage: 'Usd.Stage', prim_type: '_PRIM_TYPES | None' = None, prim_name: 'str | None' = None, first_only: 'bool' = False, skip_children_callback: 'Callable | None' = None, match_prim_path: 'str | None' = None) -> 'list[Usd.Prim] | Usd.Prim | None'
    Returns a list of prims that meet the given criteria.
get_api_schemas(prim: 'Usd.Prim') -> 'list[str]'
    Returns a list of api schemas attached to a given prim.
get_inherits(prim: 'Usd.Prim') -> 'list[str]'
    Returns a list of inheritance paths in the given prim.
get_references(prim: 'Usd.Prim', abspath: 'bool' = True) -> 'list[str]'
    Returns a list of paths to referenced USD files in the given prim.
is_descendant(stage: 'Usd.Stage', prim: 'Union[Usd.Prim, str]', ancestor: 'Union[Usd.Prim, str]') -> 'bool'
    # (TODO) Not fully tested
is_prim_type(prim, prim_types: '_PRIM_TYPES') -> 'bool'
    Checks if a prim matches the given types.
is_valid_prim(file_path: 'os.PathLike | str', prim_path: 'os.PathLike | str | None') -> 'bool'
    Checks if a prim path exists in a given usd file.
iter_prims(obj: 'Usd.Stage | Usd.Prim', prim_type: '_PRIM_TYPES | None' = None, prim_name: 'str | None' = None, first_only: 'bool' = False, skip_children_callback: 'Callable | None' = None, match_prim_path: 'str | None' = None) -> 'Iterator[Usd.Prim]'
    Iterates over prims that meet the given criteria.
set_inherits(prim: 'Usd.Prim', inherits: 'str | list[str]') -> 'None'
    Sets the inherit(s) of a given prim. Existing inherits will be replaced.
set_references(prim: 'Usd.Prim', ref_paths: 'Any', start_dir: 'str | None' = None) -> 'None'
    Sets the references of a given prim. Existing references will be replaced.
```

Constants:

```text
LOGGER = <Logger cgmath.formats.usd.prim (WARNING)>
```

## `cgmath.rbf._kernels`

the 21 radial basis function kernels; the package init exports nothing.

> Radial Basis Function (RBF) Kernels Module

Functions:

```text
bump(X, r=1.0)
    Bump function (smooth compactly supported kernel).
cauchy(X, epsilon=1.0)
    Cauchy kernel (Rational Quadratic with alpha=1).
cubic(X, epsilon=1.0)
    Cubic kernel.
gaussian(X, epsilon=1.0)
    Gaussian (RBF/Squared Exponential) kernel.
get_kernel(name)
    Get a kernel function by name.
inverse_multiquadric(X, epsilon=1.0)
    Inverse Multiquadric kernel.
inverse_quadratic(X, epsilon=1.0)
    Inverse Quadratic kernel.
linear(X, epsilon=1.0)
    Linear kernel.
list_kernels()
    List all available kernel names.
log_kernel(X, epsilon=1.0)
    Logarithmic kernel.
matern_12(X, epsilon=1.0)
    Matern kernel with nu = 1/2 (Exponential kernel).
matern_32(X, epsilon=1.0)
    Matern kernel with nu = 3/2.
matern_52(X, epsilon=1.0)
    Matern kernel with nu = 5/2.
multiquadric(X, epsilon=1.0)
    Multiquadric kernel.
polyharmonic(X, k=2, epsilon=1.0)
    Generalized Polyharmonic Spline kernel.
quintic(X, epsilon=1.0)
    Quintic kernel.
thin_plate_spline(X, epsilon=1.0)
    Thin Plate Spline kernel.
wendland_c0(X, r=1.0)
    Wendland C0 (d <= 3) compactly supported kernel.
wendland_c2(X, r=1.0)
    Wendland C2 (d <= 3) compactly supported kernel.
wendland_c4(X, r=1.0)
    Wendland C4 (d <= 3) compactly supported kernel.
wendland_c6(X, r=1.0)
    Wendland C6 (d <= 3) compactly supported kernel.
wu_c2(X, r=1.0)
    Wu C2 compactly supported kernel.
wu_c4(X, r=1.0)
    Wu C4 compactly supported kernel.
```

Constants:

```text
KERNEL_REGISTRY = {'gaussian': <function gaussian at 0x000002DF5F013CE0>, '...
```

## `cgmath.constraints`

Procrustes alignment.

> Move all data types into the same namespace

Re-exported classes:

```text
ProcrustesData
```
