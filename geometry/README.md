# `cgmath.geometry` — meshes, curves, fields and transfer

The geometry half of [`cgmath`](../README.md). Polygonal meshes you can
introspect (topology, borders, shells, normals), UV sets that stay in lockstep
with them, B-spline curves and patches, signed distance fields, skin weights,
morph targets, painted maps — plus the machinery to move any of that from one
topology onto another.

Numpy-native, numba-accelerated, no DCC required. Everything is a plain
dataclass that pickles, JSONs, zips and compares by value.

```python
from cgmath.geometry.sdf import DMCField, SDFBox, SDFSphere

blob = (
    DMCField(resolution=10)
    .add(SDFSphere(radius=1.0))
    .subtract(SDFBox(half_extents=[0.4, 0.4, 2.0]))
)
print(blob.mesh_data.point_count, blob.mesh_data.face_count)
```

A CSG stack in, a quad `MeshData` out.

---

## Where to go next

| You want to... | Read |
|---|---|
| Copy-paste an example of every class, function and property | [`CHEATSHEET.md`](CHEATSHEET.md) — runnable top to bottom |
| Deform something (FFD, Delta Mush, patch relax, skinning, wrap) | [`deform/README.md`](deform/README.md) |
| Reach a numba kernel without the object around it | [`utils/README.md`](utils/README.md) |
| See the rest of the library | [`../README.md`](../README.md) |

---

## What's inside

| File | Contents |
|---|---|
| `__init__.py` | re-exports 22 names — the package's public surface |
| `mesh.py` | `MeshData`, `MeshList`, `UVData`, `UVList`, `TriangulateMethod` / `TriangulateRules`, `AreaMethod`, `Axis`, `SampleMethod`, `SubdivisionMethod`, `load_obj` / `load_glb` / `load_fbx` / `load_usd` / `save_obj` |
| `map.py` | `MapData` (painted scalar map), `GeomSubsetData` (component selection) |
| `morph_target.py` | `MorphData`, `MorphList` — sparse point offsets |
| `skin_weights.py` | `SkinData`, `SkinList`, `CompactSkinData`, `Patterns`, FBX / GLB readers |
| `bspline.py` | `NurbsCurveData` and its `CurveSampleData` |
| `bspline_patch.py` | `NurbsSurfaceData`, `PatchSampleData`, `PatchRaycastData` |
| `_bilinear_surface.py` | `sample`, `raycast`, `integrate` over bilinear / PN-Quad patches |
| `_cdt.py` | constrained Delaunay triangulation, the n-gon path of `triangulate` |
| `sdf.py` | `make_grid`, `eval_*`, `sdf_*`, `dual_marching_cubes`, `SDFSphere` / `SDFBox` / `SDFCylinder`, `DMCField` |
| `pack.py` | `pack_islands` — the UV shell packer behind `UVData.pack` |
| `resample.py` | `MeshDataResampler`, `ResampleMode`, `SpatialSkinTransferOptions`, `UVSkinTransferOptions` |
| `robust_skinweights_transfer_bilinear.py` | robust weight inpainting, quad-native, no dependency |
| [`deform/`](deform/README.md) | `FFDData`, `DeltaMushData`, `PatchRelaxData`, `SkinDeformData`, `WrapData` |
| [`utils/`](utils/README.md) | the 59 numba kernels every one of the above stands on |

---

## Concepts

### Everything is a `Data` dataclass

`MeshData`, `UVData`, `MapData`, `GeomSubsetData`, `MorphData`, `SkinData` and
`CompactSkinData` all derive from `Data`, a `@dataclass` with managed
serialization. The declared fields *are* the object: `to_dict`, `from_dict`,
`to_json`, `from_json`, `to_bytes`, `from_bytes`, `save`, `load`, `copy`,
`__eq__` and `__reduce__` (pickle) read exactly those fields, less any
`TRANSIENT_FIELDS`, and nothing else.

- **Caches are never persisted.** A `MeshData` memoises a dozen topology
  matrices on private `_`-prefixed attributes, the ones its `_STATE` names.
  They are excluded from every format, so a reloaded object starts cold and
  recomputes lazily. `reset_cached_data()` clears them by hand.
- **`name` is excluded from equality.** Every type lists it in
  `EQUALITY_TEST_IGNORE`, so two identically shaped meshes with different names
  compare equal.
- **`save` / `load` pick the format.** The extension picks the writer:
  `.npz`, `.json`, `.pkl` / `.pickle`, and an asset's, `.obj` or `.fbx`, for a
  class that writes one. A `.gltf` and a usd name (`.usd` / `.usda` / `.usdc`
  / `.usdz`) go by their extension, to the glb and usd readers; under any
  other name, npz, json, glb and fbx files read by their first bytes, obj and
  pickle files by their extension (`.obj`, `.pkl` / `.pickle`). The glb
  readers go by the first bytes under any name, `.gltf` and `.glb` too: a glb
  under a `.gltf` name reads, and `mode="glb"` reads a gltf, which starts as
  a json does, under any other; a file that starts as neither, a web page or
  a Git LFS pointer saved under a `.glb` name, reads as a glb, so the reader
  says it is no glb, and a gltf trimesh cannot read, cut short or saved with
  utf-8's byte order mark, raises json's own error. Any other name needs
  `mode=`, which overrides both. A json in utf-16, as Windows PowerShell
  5.1's `Out-File` and `>` write one, or with utf-8's byte order mark is
  refused, saying so.
- **Attributes are strict.** An instance takes a write only to a declared
  field, a property with a setter, or private state its class declares in
  `_STATE` (each class naming its own caches, merged up the MRO).
  `Data.__setattr__` raises `AttributeError` for anything else, so
  `mesh.pointz = ...` and `mesh._scratch = ...` fail loudly instead of
  creating dead state, and so does a write over a method (`mesh.copy = ...`),
  a class setting (`EQUALITY_TEST_IGNORE`) or a read-only property, which the
  error names for what it is. A `DataList` holds the same rule: its `list`,
  `LIST_FIELDS`, annotated names, settable properties and `_STATE`.
- **`ImmutableArray`** is a hashable `ndarray` subclass that exists only so a
  numpy array can be a dataclass *default* (`NurbsCurveData.points`). `__post_init__`
  converts it back, so instances never hold one.

`DataList` is the list counterpart (`MeshList`, `UVList`, `MorphList`,
`SkinList`): a `MutableSequence` that also indexes by name (`meshes["boxA"]`),
by index array, by boolean mask and by slice, filters with `match()` (fnmatch),
sorts by `name`, type-checks `append` against the class it holds, and carries
the same save/load surface. A list class names that class in brackets,
`class MeshList(DataList[MeshData])`, which sets its `DATA_LIST_CLASS` and lets
an editor complete `meshes[0].` and `for mesh in meshes:` with `MeshData`'s
members. A list holding a narrower class than its base names it beside the
base, `class UVList(MeshList, DataList[UVData])`. `forward()` passes a member
of the items on in one line of the list's body: `merge = forward(MeshData.merge)`
calls each mesh's `merge` in order, and a property, or a field given by name,
becomes a property (`uuid = forward("uuid", returns="list")` in a
`class TransformList(DataList[TransformData])`, whose items declare `uuid`).

### Saving and loading

`pkl`, `npz` and `json` hold one tree, the dict `to_dict()` returns: every
field that differs from its default, and nothing about the class. A field
exactly equal to its default is left out and loads back as a fresh copy of
the default. A `DataList` saves `"__items__"` (one tree per item) and its
`LIST_FIELDS`. `copy()` is the same round trip, in memory.

- **The class you load with builds the file.** `load`, `load_json`,
  `load_npz`, `load_pickle`, `from_dict`, `from_json` and `from_bytes`
  called on a class
  build that class from the fields the file holds, whatever class saved it: a
  file names none. A field the class lacks is dropped with a warning; one the
  class requires and the file lacks raises `ValueError` naming it, and so does
  a value a field refuses (`MeshData.load()` on a saved `UVData`, whose points
  are `(N, 2)` where a mesh's are `(N, 3)`). `Data.load()` and
  `DataList.load()` themselves build nothing and raise `TypeError`. A module's
  `load` reads its main class: `cgmath.hierarchy.load` a `HierarchyData` (a
  saved clip is loaded with `ClipData.load`), `skin_weights.load` a
  `SkinList`. What a file holds, a field's object or a list's items, is built
  as the class the field or the list declares: a `MeshList`'s items as
  `MeshData`, a field declared `Optional[MeshData]` as a `MeshData`, a render
  `Scene`'s `hierarchy` as a `HierarchyData` and its `meshes` as a `MeshList`.
  A file saved up to cgmath 3.2 names its class under `"__class__"`, a key a
  load skips.
- **A field is saved under the name a caller sets it by.** A private field
  behind a public property of its own name is saved as the property:
  `UVData._resolution` as `resolution`, a node's `_translate` as `translate`,
  in every format and in the `"__dtypes__"` / `"__shapes__"` notes. A
  `DataList`'s `LIST_FIELDS` follow the same rule. A load takes either name,
  so a file that names the private field still loads, and a tree that names
  one field both ways raises `ValueError`. A field with no such property
  keeps its own name. A load sets the field itself, as a file holds the
  value the field keeps; a tree built by hand is read the same way.
- **A file saved from this version on needs this cgmath or newer.** An older
  cgmath expects a `"__class__"` entry and the private names: it refuses a
  file saved now as one of an older cgmath.
- **npz holds no pickles.** One `.npy` member per array or value, read with
  `allow_pickle=False`. A 1M-point mesh loads in about 0.2 s.
- **json is utf-8 and plain lists.** NaN and the infinities are written as the
  bare `NaN` / `Infinity` tokens Python's `json` reads back. The field
  declarations restore the dtypes; a small `"__dtypes__"` / `"__shapes__"` note
  covers what a list cannot say (a material's texture dtype, the shape of an
  empty array).
- **A pickle carries the same tree as plain data**, dicts, lists, scalars and
  bytes, an array as its dtype, shape and raw bytes under `"__array__"`, so it
  holds no numpy object and no cgmath name: a pickle written under numpy 2
  reads under Maya's numpy 1.24, a bare `pickle.load` gives the tree, and a
  class moved to another module breaks no file. A pickle saved up to cgmath
  3.2 names `cgmath.data`'s functions and the class by module; `load` still
  reads one.
- **Any dict key comes back.** An int or tuple key, or text a zip member name
  cannot hold, is saved as a list of keys beside a list of values. Text with a
  NUL, an int past 64 bits and bytes come back too.
- **A failed save leaves the file as it was.** The whole file is written to
  scratch first, then over the target in place, so a reader holding it open,
  a link or a read-only file behave as with any plain write.
- **An object held twice is saved twice.** One `MeshData` put in two lists
  saves with each and loads as two meshes; a scene holds each mesh once and
  places it by a node, so nothing is held twice there. A load builds the
  fields in the order the file holds them, so a class that reorders its
  fields still loads its files. An object, a dict or a list that holds
  itself cannot be saved.
- **Copies.** `copy()` is the save and load round trip, in memory. `copy.copy`
  is shallow: the same field values, caches and links rebuilt; a list's is a
  new list over the same items, but a hierarchy, which owns its nodes, gets
  `copy()`'s own. `copy.deepcopy` copies every field and keeps what the
  copied structure shares shared. A reloaded module's class still loads and
  copies its own files.
- **An `Enum` member is saved as its value**, in every format. A field that
  declares the `Enum`, alone or in a `List` / `Tuple`, gives the member back.
- **json keeps no type a field does not declare.** A tuple or a numpy array in
  a field typed `dict` or `Any` reads back as a list; declared fields restore
  theirs (`Tuple[int, int]`, `List[np.ndarray]`, `Array(...)`).

Array fields are declared with `Array(dtype, *shape)`, where an int fixes a
dimension and a name such as `"N"` leaves it free. A value is converted to the
dtype whenever it is set or loaded, with no copy when it already matches. A
fixed dimension that does not match raises `ValueError`, and an empty value
takes the declared trailing size.

| Arrays | dtype |
|---|---|
| indices, counts, face and vertex ids | `int32` |
| points, normals, offsets, weights, values | `float64` |
| masks (`hit`, `occluded`) | `bool` |

`MeshData.points` is `(N, 3)`, `UVData.points` is `(N, 2)`.

Your own type follows the same rules. Subclass `Data` under
`@dataclass(repr=False, eq=False)`, which keeps its value equality and `repr`,
and declare arrays with `Array`, both from `cgmath.data`. A field named in
`TRANSIENT_FIELDS` is never saved and `==` skips it: use it for caches and
links, and rebuild them in `_post_load()`, which runs once a load or `copy()`
has set every field. An instance takes a write to nothing its class does not
declare: a cache kept on a private attribute rather than a field is named in
the class's `_STATE`, a tuple, `_STATE = ("_index",)`, each class listing its
own and a subclass adding to its parents'. A `DataList` subclass names the
class it holds in brackets, `class PinList(DataList[PinData])`, what it saves
beside its items in `LIST_FIELDS`, and its private state in `_STATE` too; a
name it annotates takes a write as well. A private field behind a property of
its own name is saved as the property; `SAVED_NAMES`, `{field: saved name}`,
saves one under another name, such as a field behind a property named
differently, and keeps a field mapped to itself, `{"_count": "_count"}`, under
its own name, for a property `count` that does not read it. Only cgmath modules
are imported on demand, so a class of your own must be imported before a file
that names it is loaded.

```python
import os
import tempfile
from dataclasses import dataclass
from typing import Optional

import numpy as np

from cgmath.data import Array, Data, DataList


@dataclass(repr=False, eq=False)
class PinData(Data):
    """Vertices pinned to target positions."""

    TRANSIENT_FIELDS = ("lookup",)

    name:    str
    indices: Array(np.int32, "N")
    targets: Array(np.float64, "N", 3)
    weight:  float = 1.0
    lookup:  Optional[dict] = None  # vertex id -> row: a cache, never saved

    def __post_init__(self) -> None:
        super().__post_init__()
        self._post_load()

    def _post_load(self) -> None:
        self.lookup = {int(i): row for row, i in enumerate(self.indices)}


class PinList(DataList[PinData]):
    LIST_FIELDS = ("label",)

    def __init__(self, iterable=None, label=""):
        super().__init__(iterable)
        self.label = label


pins = PinData(name="lips", indices=[4, 9], targets=[[0, 1, 0], [0, 1, 0.5]])
print(pins.indices.dtype, pins.targets.dtype)  # int32 float64

# weight is at its default and lookup is transient: neither is saved
print(sorted(pins.to_dict()))  # ['indices', 'name', 'targets']

tmp  = tempfile.mkdtemp()
path = PinList([pins], label="mouth").save(os.path.join(tmp, "pins.json"))
back = PinList.load(path)
print(back.label, type(back[0]).__name__, back[0].lookup)  # mouth PinData {4: 0, 9: 1}

try:
    pins.targets = np.zeros((2, 2))
except ValueError as err:
    print(err)  # PinData.targets must have shape (N, 3), got (2, 2)

pins.targets = []
print(pins.targets.shape)  # (0, 3)
```

One object held twice, here one pin set twice in a list, loads back as one:

```python
twice = PinList([pins, pins], label="twice")
back  = PinList.load(twice.save(os.path.join(tmp, "twice.npz")))
print(back[0] is back[1], back[0] is pins)  # True False
```

### A mesh is a face-vertex stream

| Field | Shape | Meaning |
|---|---|---|
| `points` | `(V, 3)` | vertex positions (`UVData` uses `(V, 2)`) |
| `indices` | `(sum(counts),)` | vertex id per face-corner, faces back to back |
| `counts` | `(F,)` | corners per face |

Not a triangle array. Mixed triangles / quads / n-gons in one mesh are normal.
A mesh holds no transform of its own: it is a shape (`ShapeData`), with a
`uuid` and the `parent_uuid` of the `TransformData` it sits under, which
places it; `points` are in that transform's space, the world's with none.

Counts are `point_count` / `face_count` / `edge_count` / `shell_count` — there
is no `num_points`.

### Topology matrices are lazy, padded and cached

Every relation (`f2v`, `v2f`, `e2v`, `e2f`, `f2e`, `v2e`, `ue2v`, `ue2f`,
`f2ue`, `v2ue`, `ue`, `uep`) is an integer matrix built on first access and
cached. Ragged rows are padded with `-1`, so `row[row != -1]` is the standard
idiom. Any topology edit drops the caches, and so does a write of `indices`,
`counts` or the hole fields.

Edges exist in two forms, and the names read backwards from what you expect:

- **`ue*` are the raw ones** — one row per entry of the index stream, so an
  interior edge appears twice, once per face. `ue2v` is `(sum(counts), 2)`.
- **`e*` are the deduplicated ones** — the real edges. `e2v` is `(E, 2)`, `e2f`
  is `(E, k)` with `-1` where a border leaves a face missing, `k` the most
  faces an edge has (2 on a closed surface, 1 where no two faces share an
  edge), and `edge_count == E`. `v2f` and `v2e` hold a row for each point
  up to the last one a face holds.
- `ue` bridges them: `e2v == ue2v[ue]`. `uep` lists the pairs of raw rows that
  turned out to be the same edge.

On the unit cube that is `e2v (12, 2)` against `ue2v (24, 2)`.

### Face-local *rules* keep a mesh and its UVs in sync

A `MeshData` and its `UVData` share face topology but not vertex ids — UV seams
split vertices. So every operation that must apply to both is expressed in
**face-local slots** rather than vertex ids, and the identical rules object is
handed to each side.

| Producer | Consumer | Rules |
|---|---|---|
| `get_subset_rules(verts)` | `from_vertices(rules)` | `(F, max(counts))` of kept slots, `-1` padded |
| `get_triangulate_rules(method=…)` | `triangulate(rules)` | a `TriangulateRules` (per-face split code + `ngon_tris` local fans) |
| `get_quadrangulate_rules(…)` | `quadrangulate(rules)` | `(N, 4)` of `(fa, fb, oa_slot, ob_slot)` |

`triangulate` takes rules, not keyword arguments — `mesh.triangulate(mesh.get_triangulate_rules(method="fast"))`.

### Geometric normals vs shading normals

Two independent things.

- `get_face_normals()` / `get_vertex_normals()` / `get_edge_normals()` are
  **geometric** — derived from `points` on demand. A vertex normal is
  Maya's by default: each face's Newell vector (its normal, as long as
  twice the area of its outline) times its corner's angle, summed and made
  unit. There is no `get_normals()`.
  The face normals and corner angles are kept once worked out and dropped
  when `points` is assigned, with the BVHs `raycast` casts through; after a
  write inside the array (`mesh.points[:, 1] += 5`) pass `force=True`, or
  assign the array back (`mesh.points = mesh.points`), which drops the BVHs
  too.
- `normals` / `normal_indices` are **shading** fields you populate with
  `set_normals(...)`. With no arguments they are the normals the mesh
  shades by already: per-vertex, `normal_indices` staying `None`, unless it
  holds `hard_edges`. With `hard_edge_angle` or explicit `hard_edges` (a
  pair of vertices an edge; `mesh.e2v[ids]` for edge ids) they break at
  those edges instead. `recompute_normals()` refreshes the
  vectors after a deformation while keeping the splits. Topology edits clear
  both. Both families take triangles, quads and n-gons.
- A mesh need not store them. What it holds says how it shades:

  | `normals` | `normal_indices` | `hard_edges` | Shades by |
  |---|---|---|---|
  | None | None | None | the derived normals, every edge soft |
  | None | None | `(n, 2)`, a pair of vertices an edge | the derived normals, broken at those edges: the corners around a vertex that no hard edge parts share one |
  | stored | None (one a vertex), or the row each face corner reads | not read | the stored ones (authored; locked, in Maya) |

  `normal_indices` name stored normals only: held with no `normals` they
  are refused, a ValueError where the normals are read. Any edge can be
  hard, a border edge too; a pair that is no edge of the mesh is a
  RuntimeError at the same read. Face edits keep the hard edges that are
  still edges (`delete_faces`, `from_faces`, `from_vertices`, `merge`,
  `triangulate`, `detach_faces`, `union`, `difference`); `subdivide` keeps
  each as the edges it is cut into when asked (`hard_edges=True`) and drops
  them by default; `quadrangulate` drops them.

  The hard edges also fold the surface `sample` and `raycast` work on,
  fully sharp, whether the mesh stores normals or not, and the surface
  `subdivide` works on when asked: `subdivide` keeps them only with
  `hard_edges=True`, and by default (`hard_edges=False`) subdivides as a
  mesh holding none and drops them.
  Catmull-Clark gives a hard edge the rules an open border has: the point
  made on it is its middle, a vertex on two sharp edges (hard, or an open
  border) moves along them alone, 3/4 of itself and 1/8 of each neighbour
  on them, and one on three or more stays. `BEZIER` and `GREGORY` take one
  normal a face corner, the normal of the corners around a vertex that no
  hard edge parts (corner angle weights, no area), and along a hard edge
  the two faces build one curve and fold along it. Where the fold is clear
  (the two normals 30 degrees apart or more) and the edge runs along the
  line the two tangent planes share (30 degrees from it or less), the curve
  leaves each vertex along that line; where the fold is slight, or the edge
  leaves the line (60 degrees or more), it leaves in the plane of the two
  normals' mean, as a soft edge's would; smoothly between. So the surface
  moves as little as the points do, a nearly flat hard edge included. A
  cube with every edge hard stays the flat cube; a cylinder with hard rims
  keeps flat caps. The normal `sample` and `raycast` return with a hit
  folds too, with all three methods, `BILINEAR` included: it blends, by the
  hit's weights, the 4 corner normals of the face hit (those above), at
  unit length, so it never leans across a hard edge, and `occluded` is made
  from it. On the hard cube every normal is its face's, right up to the
  edges. `hard_edges=False` on the three methods gives the surface and the
  normals of a mesh holding none (and `subdivide` then drops them); it is
  `subdivide`'s default, while `sample` and `raycast` fold unless given it.
  `skin.subdivide` and `morphs.subdivide` take `hard_edges` as the mesh's
  call does, False by default there too, so the records follow the mesh.
  `materials.subdivide` takes it too, as it takes `keep_borders` and
  `keep_edges`, so the call is the mesh's own; a material's faces are the
  same either way. A pair that is no edge of the mesh makes `subdivide`
  raise RuntimeError, by every method, at `steps` above 0 with
  `hard_edges=True`; a skin, targets and materials called first refuse the
  same call with the same error, before anything changes.
  `resample` and the renderer curve a source by its hard edges alike, and
  the renderer shades by the folded normals.

  `get_face_vertex_normals()` gives the normal of every face corner in all
  three, `(indices.size, 3)`, and is what `get_tangent_space()` and the
  writers read: `save_obj`, `save_fbx` and `to_prim` write the derived
  normals of a mesh holding `hard_edges`, and none for one holding neither.
  The derived normals follow the points, so nothing goes stale;
  `recompute_normals()` is for stored ones and raises without them.
  `load_fbx` stores the least of the three that shades a mesh as its file
  does: a mesh off Maya's FBX export stores its normals only where Maya
  held locked ones on it.
- `colors` / `color_indices` are RGBA vertex colours in 0..1: one a vertex
  (`color_indices` None) or the ones `color_indices` name a face corner each.
  The operations that keep face corners keep them (`delete_faces`,
  `detach_faces`, `triangulate`, `merge`); the ones that rebuild faces drop
  them (`subdivide`, `quadrangulate`, `union`, `difference`).
  `Scene.vertex_colors` shows them in a render; fbx carries them as a colour
  set, a glb's `COLOR_0` reads as them.
- `topology_hash` is the signature of a mesh's structure: a 32-character
  hex digest of its vertex count, faces and hole streams. The same value
  means the same vertex numbering and face order, so data that follows a
  mesh fits either; points, name, uuids, normals, colours and UV sets play
  no part. Stable across sessions and machines.

### Skin weights, morph targets, maps

- `SkinData.weights` is **dense** `(V, I)` paired with an `influences` list of
  joint names. `valid` means every row sums to `1.0` *and* the widths agree.
  `CompactSkinData` is the top-k form used for disk and USD; convert with
  `to_compact_skin_data()` / `to_skin_data()`. Mirroring is name-driven through
  `patterns` / `Patterns`. Skin *deformation* is not here — see
  [`deform/`](deform/README.md).
- `MorphData` is **sparse**: `offsets` `(N, 3)` plus the `indices` they apply
  to. `+` and `-` take another `MorphData`, merging the two index sets, and
  `*` and `/` a number; a `MorphList` does the same shape by shape, or with
  one operand a shape. A number added or subtracted, on either side (but 0
  on the left: `0 + a` is a copy and `0 - a` is `a * -1`, so
  `sum(morph_list)` works), a number over a morph, a morph times or over a
  morph and `**` raise `TypeError`.
- `MapData` is a sparse per-component scalar map; `GeomSubsetData` is a
  component selection. Both carry `component_type` of `"v"`, `"f"` or `"e"` and
  convert to and from a single-influence `SkinData`.

### Quads are bilinear patches, not two triangles

`_bilinear_surface` is the engine behind `MeshData.sample()`, `MeshData.raycast()`,
`MeshData.area` and `MeshData.get_face_areas()`. A quad whose corners are not
coplanar is integrated and intersected as a genuine saddle. Triangles are padded
to quads with a `-1` fourth index. An n-gon's area is the sum of the triangles
it triangulates into; `sample()` and `raycast()` **raise on n-gons** —
triangulate first.

The closest point on a bilinear patch is exact: corners, edges and the inside
are all solved for, so a twisted or folded quad gives its true closest point.
The closest point's, the raycast's and the vertex match's tolerances are all
fractions of the face, so a mesh answers the same at any size, and a raycast
hit's `(u, v)` and `t` are precise to rounding. The raycast solves a face as
seen from the ray's origin and never asks for more than the rounding there, so
a small face far from the world's origin, or far from the ray's, is still hit.

Passing `surface_normals=` swaps flat bilinear patches for PN-Quad bicubic
Bézier patches: slower, but each patch curves to match the vertex normals.
Two Bézier patches agree on the edge they share, and on its tangent plane at
the edge's two vertices only, so a coarse mesh shows a ridge along its edges.
`method="gregory"` beside the normals swaps them for Gregory patches on the
same edge curves, which share one tangent plane all along a shared edge: use
it when neighbouring patches must join with no crease.
`SampleMethod.BILINEAR`, `SampleMethod.BEZIER` and `SampleMethod.GREGORY`
select the three on the `MeshData` wrappers, and `SubdivisionMethod.BILINEAR`,
`SubdivisionMethod.BEZIER` and `SubdivisionMethod.GREGORY` subdivide a mesh
onto them: `mesh.subdivide(steps,
method="bezier")` cuts each edge `steps` times in one pass (a quad into
`(steps + 1) ** 2` quads, a triangle into as many triangles, an n-gon a fan of
triangles about its centroid), keeps the mesh's own points, and places every
point made on the patches the mesh had: the surface the sampler finds points
on. Catmull-Clark (`SubdivisionMethod.CATMULL_CLARK`) stays the default, its
`steps` the passes; `SubdivisionMethod.CATMULL_CLARK_FIT`
(`method="catmull-clark-fit"`) makes the same passes through the points
given, the mesh's points moved first so that each is back where it was after
the passes, found in one solve (`tolerance`, `iterations` and `damping` are
its alone, and matter only where that solve fails). A mesh holding
`hard_edges` folds every curved surface along them, in `subdivide` when
asked (`hard_edges=True`; see the normals section above); the low-level
functions take the fold as `surface_normals` of shape
`(faces, 12, 3)`, the 12 normals a face that `MeshData` builds, in place of
one normal a vertex.

### Misses are NaN, not exceptions

Raycast results carry a boolean `hit` mask. On a miss `distances` is `NaN`,
`indices` is `-1`, and `points` / `projections` fall back to the ray origin so
the arrays keep their shape. Always filter by `hit` before reading.

`occluded` flags queries **inside** the mesh for `sample()` and **front-face**
hits for `raycast()`. The low-level functions need a `normals=` argument to
populate it; the `MeshData` wrappers pass their own vertex normals for you,
or, on a mesh holding `hard_edges`, each face's corner normals as
`corner_normals=` (`(faces, 4 or more, 3)`), so a hit's normal blends only
its own face's.

### Curves and patches live in knot space

`u` runs `[min_param, max_param]`. Without `knots` that is `[0, spans]`,
`spans` being `count - degree` for an open curve and `count` for a periodic
one. With `knots`, in Maya's layout (`MFnNurbsCurve.knots()`), it is the
knots' own range, Maya's `knotDomain`: a parameter names the same point here
and in Maya, and tangents are derivatives with respect to it. It is **not**
normalised — pass `uniform=True` for arc-length parameterization, where `u`
runs `[0, 1]` and equal steps in `u` are equal steps *along* the curve.
Patches carry these per direction (`uniform_u`, `uniform_v`, `knots_u` and
`knots_v` from `MFnNurbsSurface.knotsInU()` / `knotsInV()`), and every
parameter, degree and periodic flag comes in a `_u` / `_v` pair because a
patch is a tensor product.

Open curves **extrapolate** outside the domain along the endpoint tangent; they
do not clamp. A periodic curve wraps *control points*, not parameters: `cv` is
`points` with the first `degree` control points appended, and
`basis(u, collapse=True)` folds them back. `registered=True` (periodic only)
moves the start of the range (`min_param`) onto the curve point nearest
`points[0]`, and parameters still come back inside the range.

`basis` is the transfer operator. Every sample and raycast result carries a
`basis` (or `weights`) matrix plus `compute(values)` and an `__call__` alias —
project once, then push any per-control-point or per-vertex attribute stream
through the same weights.

### Weights: rational curves and surfaces

`weights` holds one value per control point, `(N,)` on a curve and `(U, V)`
on a surface; None is every weight at 1. A shape holding them is rational:
each control point pulls it by its weight, which is what makes a conic (a
circle's arc, a cylinder) exact. `points` stay the control points
themselves, not multiplied by their weights, as Maya's cvs and an fbx file
hold them. The weights are checked on first use: one per control point,
finite, above zero.

Evaluation, `basis`, lengths, area, `uniform` and `control_point_params`
follow the weights. A weighted curve's `sample()` takes the nearest of 32
samples a span, then Newton's method. What does not solve with weights
raises `ValueError`: a curve's `fit()` and `rebuild()` with arguments, a
surface's `sample()` and `raycast()`.

### Control points are held by reference

`NurbsCurveData(points=arr)` stores `arr` itself when it is already a `float64`
array; it does not copy. Any other input is converted to a new `float64`
array. Two splines built from one array alias each other, and mutating the
array behind a built spline leaves stale knot vectors, scipy splines and
arc-length tables. After an in-place edit call `invalidate()` (rebuild lazily),
`rebuild()` (rebuild now) or `rebuild_arc_length_table()`.

### An SDF is a grid of floats

Negative inside, positive outside, zero on the surface. The functional pipeline
is `make_grid` → `eval_*` → `sdf_*` → `dual_marching_cubes`, and cost is cubic
in resolution. Primitives are always evaluated **at the origin** —
`transform_points()` moves the *sample grid* by the inverse transform instead.
Dual Marching Cubes places one vertex per active cube, so its output is
quad-only.

The OOP layer wraps the same thing: `SDFSphere`, `SDFBox` and `SDFCylinder`
(there is no plane) subclass `TransformData`, so they carry the whole SRT
surface. A `DMCField` stacks them with `add` / `subtract` / `intersect` /
`remove` and exposes a lazy `mesh_data`; its `resolution` is *subdivisions per
world unit*, not a total grid size.

### Resampling is topology transfer, not remeshing

`MeshDataResampler(src_mesh, dst_mesh)` never changes the destination topology.
It answers *"what does this source-indexed array become when re-indexed onto the
destination's vertices?"* Morph targets, skin weights, painted maps, geom
subsets and whole meshes all ride the same correspondence — a `BilinearSampleData`
computed lazily and **cached per `(mode, method)` pair**, so build one resampler
and call it many times.

| `ResampleMode` | Correspondence | Requires |
|---|---|---|
| `SPATIAL` | closest point on the source surface | nothing |
| `UV` | matching UV coordinates | `src_uv` **and** `dst_uv` |
| `ROBUST_BILINEAR` | closest surface + Laplacian inpaint, quad-native | nothing |

`SPATIAL` and `UV` interpolate a weight for *every* destination vertex,
including ones that project somewhere nonsensical. `ROBUST_BILINEAR` additionally
**rejects** matches beyond `search_radius` (a fraction of the target bounding-box
diagonal) or `normal_threshold`, then solves for the rejects by diffusing from
their matched neighbours. That rejection step is the whole difference — reach
for robust when the two meshes genuinely differ.

The smoothing that follows touches the rejects only: every matched vertex keeps
the weights it sampled, so on a topology edit the vertices that did not move
keep their skin exactly. `smooth_matched=True` also smooths the matched
vertices within `search_radius` of a reject (along the surface), as robust did
before that option; it can change weights on vertices that sit exactly on the
source.

Each `ResampleMode` *value* is literally that mode's options dataclass
(`ResampleMode.SPATIAL.value is SpatialSkinTransferOptions`).

**UVs go both ways.** `resample_uv()` builds a destination UV set from
`src_uv` by projecting the destination onto the source in world space;
`resample_mesh(mode=ResampleMode.UV)` goes back, placing every destination
vertex where its UV sits on the source surface, and never reads the
destination's points. The way back rebuilds the destination only where the
source's seams follow destination edges: beside a seam that cuts through a
destination face, a vertex can come back on the seam: up to about half a face
away beside one seam, and up to about half a face diagonal where seams cross
inside a face.

<!-- notest -- teaser; `src`, `dst` and `src_uv` are whatever meshes and UVs you have, CHEATSHEET.md runs one -->

```python
resampler = MeshDataResampler(src, dst, src_uv=src_uv)
dst_uv    = resampler.resample_uv()              # closest point
dst_uv    = resampler.resample_uv(raycast=True)  # along dst normals
dst_uv    = resampler.resample_uv(raycast=True, use_mesh_normals=False, area_weighted=False)
```

A UV is one per destination vertex *and source shell*, not one per vertex:
each destination face reads all its corners from the shell under its centroid,
so a seam between two source shells that runs along destination edges splits
the result there instead of stretching faces across the atlas. Such a seam
cutting through a destination face clamps that face's far corners to the shell
border. A cut inside one shell is not split: faces across it stretch. With
`raycast=True`, rays follow `dst.normals` when stored (face-varying ones summed
per vertex), else `get_vertex_normals()`; neither mesh is modified, and a ray
that misses takes the closest point. A source face with UVs must be a triangle
or a quad.

---

## Conventions

- **Row-major matrices**, like the rest of the package: `p' = p @ M`,
  translation at `M[3, :3]`, Maya rotate orders.
- **`-1` is the pad.** Every adjacency matrix is dense `(rows, max_width)` with
  short rows padded; `-1` also marks a missing face in `e2f` and a miss in a
  raycast's `indices`.
- **Angles are degrees** (`hard_edge_angle`, `normal_threshold`, `rotate`).
- **UV `v` increases up**, `v = 0` is the bottom of the texture. A UV face
  `count` of `0` is a legal hole.
- **Verbs mutate, `from_*` and `get_*` return.** `triangulate`, `quadrangulate`,
  `merge`, `detach_faces`, `delete_faces`, `subdivide`, `smooth`, `union`,
  `difference`, `normalize` and `pack` edit in place and drop the
  caches; `copy`, `from_faces`, `from_vertices`, `to_uvdata` and every
  `resample_*` hand back a new object.
- **Optional dependencies** (`cv2`, `PIL`, `trimesh`, `pygltflib`, `pxr`,
  the FBX SDK) are imported lazily behind `try/except ImportError`
  and raise a friendly `ImportError` when a path that needs them is taken.
- **Numba compiles on first call**, cached to disk. The first `sample()`,
  `subdivide()` or `raycast()` in a fresh interpreter pays for it.

### Which loaders exist

Every module with a file interface has `load` (picks the reader from the file),
`load_fbx` and `load_glb`. No loader strips namespaces: fbx and glb node and skin
names come back as written (obj meshes are named after their group plus `Shape`,
and trimesh renames duplicate glb meshes `part`, `part_1`). A list type's
`load_<format>` gives every item in the file; a data type's gives one, the first
or `name=`, except `MeshData.load_obj`, which merges every group into one mesh.

A class's `load()` and an object's `save()` route a file to the class's own
`load_<format>` / `save_<format>`: the type the file reads as, or the save's
extension, or `mode=`, names it (`.gltf` is glb, `.usda` / `.usdc` / `.usdz`
usd, `.pkl` / `.pickle` pickle). Arguments after `mode` go to that route by
keyword, checked against its signature before the file is read or written, so
`MeshData.load("hero.fbx", name="body")` is `MeshData.load_fbx("hero.fbx",
name="body")` and a misspelt one raises `TypeError` naming the ones it takes.
Every fbx route reads through `cgmath.formats.load_fbx`, in Maya's Y-up and
cm: a mesh goes by its own name or its node's (Maya's FBXExport leaves every
FbxMesh unnamed), a skin by its mesh's, and each shape names its node or its
mesh by uuid; a mesh stores no normal its points already give ("Geometric
normals vs shading normals"). A
format the class has no route for, an unknown extension too, raises
`ValueError` naming the routes it has. `Data.load` and `DataList.load` read
cgmath's own files only, which name their class: an asset raises, naming the
classes that read it. An asset keeps only what its writer writes: npz, json and
pkl keep everything.

| Entry point | Returns |
|---|---|
| `mesh.load` / `load_obj` / `load_glb` / `load_fbx` / `load_usd` | `list[(MeshData, UVList)]`, from assets only: a cgmath file loads through its class or `Data.load` |
| `mesh.save_obj(path, data)` | writes that same list shape |
| `MeshList.load` / `load_obj` / `load_glb` / `load_fbx` / `load_usd` | every mesh, a `MeshList` |
| `MeshData.load` / `load_obj` / `load_glb` / `load_fbx` / `load_usd` | one `MeshData` |
| `MeshData.save("x.obj")` / `save_obj` | the points, the faces and the normals (`vn`) the mesh stores, or derives between its `hard_edges`; not its matrix, holes or UVs |
| `UVList.load` / `load_obj` / `load_glb` / `load_fbx` / `load_usd` | one mesh's UV channels |
| `UVData.load` / `load_obj` / `load_glb` / `load_fbx` / `load_usd` | one `UVData`; no obj writer (its points are 2D) |
| `skin_weights.load` / `load_fbx` / `load_glb`, `SkinList.load_*` | a `SkinList`, each skin naming its mesh by uuid (an fbx's named as its deformer is, a glb's after its primitive) |
| `SkinData.load_fbx` / `load_glb` | one `SkinData`, the first or its mesh's `name=` |
| `cgmath.hierarchy.load` / `load_fbx` / `load_glb` | a `HierarchyData` from fbx, glb or a cgmath file; a saved clip is loaded with `ClipData.load` |
| `from_prim` / `to_prim` on `MeshData`, `UVData`, `MapData`, `GeomSubsetData`, `MorphData`, `CompactSkinData` | USD |

OBJ is pure python and always available. `cgmath.render.Scene.load_obj` reads
every mesh of a file with its UV sets into a scene, at identity.

### Namespaces

`strip_namespace()` and `namespace` work on every named data type and list.
A skin strips its influences and a skin deformer its joints along with the
name, so strip the rig first, then its skins and meshes: names that still
match bind. Anything that would give two items (or two influences) one name
raises `ValueError` and renames nothing; a type with no name raises
`AttributeError`.

---

## Quick taste

No mesh assets ship with this package, so build one inline. A unit cube of six
quads is the standard fixture.

```python
import numpy as np

from cgmath.geometry import MeshData, UVData

cube = MeshData(
    name="cube",
    points=np.array([
        [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5],
        [-0.5,  0.5,  0.5], [ 0.5,  0.5,  0.5],
        [-0.5,  0.5, -0.5], [ 0.5,  0.5, -0.5],
        [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5],
    ]),
    indices=np.array([0, 1, 3, 2,  2, 3, 5, 4,  4, 5, 7, 6,
                      6, 7, 1, 0,  1, 7, 5, 3,  6, 0, 2, 4]),
    counts=np.array([4, 4, 4, 4, 4, 4]),
)

print(cube.point_count, cube.face_count, cube.edge_count)
print(cube.closed, cube.quads, round(cube.area, 4))
```

### Triangulate a mesh and its UVs with one rules object

```python
cube_uv = UVData(
    name="map1",
    points=np.array([
        [0.33, 0.00], [0.66, 0.00], [0.33, 0.25], [0.66, 0.25],
        [0.33, 0.50], [0.66, 0.50], [0.33, 0.75], [0.66, 0.75],
        [0.33, 1.00], [0.66, 1.00], [1.00, 0.00], [1.00, 0.25],
        [0.00, 0.00], [0.00, 0.25],
    ]),
    indices=np.array([0, 1, 3, 2,  2, 3, 5, 4,  4, 5, 7, 6,
                      6, 7, 9, 8,  1, 10, 11, 3,  12, 0, 2, 13]),
    counts=np.array([4, 4, 4, 4, 4, 4]),
)

rules = cube.get_triangulate_rules()      # face-local, no vertex ids
mesh, uv = cube.copy(), cube_uv.copy()
mesh.triangulate(rules)
uv.triangulate(rules)
print(mesh.face_count, uv.face_count, mesh.triangles)
```

### Project points onto the quad surface, then carry an attribute along

```python
queries = np.array([[0.0, 0.0, 1.5], [0.0, 0.2, 0.0]])
sd      = cube.sample(queries)

print(np.round(sd.projections, 3))          # closest point on the surface
print(np.round(sd.distances, 3), sd.indices, sd.occluded)
print(np.round(sd(cube.points * 10.0), 3))  # any per-vertex stream, same weights
```

### Transfer skin weights onto a different topology

```python
from cgmath.geometry import SkinData
from cgmath.geometry.resample import MeshDataResampler, ResampleMode

dense = cube.copy()
dense.subdivide(1)                          # same shape, different topology

y    = cube.points[:, 1] + 0.5
skin = SkinData(weights=np.column_stack([1.0 - y, y]), influences=["root", "tip"])

dst  = MeshDataResampler(cube, dense).resample_skin_weights(skin, mode=ResampleMode.SPATIAL)
print(dst.weights.shape, dst.influences, dst.valid)
```

---

## Rough edges

Real behaviour, verified — not bugs to work around blindly.

- `NurbsSurfaceData.get_area()`, and `area` with its 51 samples a direction,
  samples evenly in the native parameters, not lined up with the knots, so
  uneven `knots_u` / `knots_v`, short end spans most of all, need more
  `samples` for the same accuracy. An odd count and an even one are as
  accurate.
- The `sdf` module docstring advertises
  `from cgmath.geometry import dual_marching_cubes`, which raises
  `ImportError`. The working path is `from cgmath.geometry.sdf import …`.
  Neither `sdf` nor `_cdt` is re-exported at package level, and neither is
  `PatchRaycastData`, `CurveSampleData` or `BilinearSampleData`.
- `BilinearSampleData.remap(src_mesh, dst_mesh, dst_uv)` indexes its arrays by *UV
  point*, so it needs one sample per UV point of `dst_uv` and returns one per
  mesh vertex.
- `max_influences` on `RobustBilinearSkinTransferOptions` is applied only by
  `MeshDataResampler.resample_skin_weights`, never by the transfer function
  itself.
- `MeshData.ngons` is a count, not an index list. `get_ngons()` is the list. The
  same holds for `triangles` / `get_triangles()` and `quads` / `get_quads()`.
- `get_border_vertices()`, `get_non_manifold_vertices()`, `get_lamina_faces()`
  and `get_overlap_vertices()` are **methods**, not properties.
  `shell_points` / `shell_faces` / `shell_edges` / `shell_count` *are*
  properties.
