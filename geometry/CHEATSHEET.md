# `cgmath.geometry` — cheatsheet

Copy-paste recipes for every public class, function and notable property in the
package. The blocks run top to bottom as one script and share a namespace — the
fixtures built in **Setup** are reused everywhere below.

Concepts, conventions and the file map live in [`README.md`](README.md).

## Contents

| Section | Covers |
|---|---|
| [Setup](#setup) | fixtures: a unit cube, its UVs, two quad grids |
| [Import surface](#import-surface) | what the package re-exports, and what it does not |
| [`cgmath.data` — the `Data` contract](#cgmathdata--the-data-contract) | fields, round trips, `save`/`load`, equality, `DataList` |
| [`MeshData` — the polygonal mesh](#meshdata--the-polygonal-mesh) | construction, counts, extents, placement, topology hash, booleans |
| [Topology maps](#topology-maps) | `f2v` / `v2f` / `e2v` / `ue2v` …, `-1` padding, face census |
| [Diagnostics](#diagnostics) | borders, shells, non-manifold, lamina, degenerate, unused |
| [Normals, areas, curvature](#normals-areas-curvature) | geometric vs shading normals, `AreaMethod`, curvature, tangents |
| [Vertex colours](#vertex-colours) | RGBA `colors`, one a vertex or one a face corner; which ops keep them |
| [Subsets — rebuild a mesh from a selection](#subsets--rebuild-a-mesh-from-a-selection) | `from_faces`, `from_vertices`, subset rules, component plumbing |
| [Mutating ops — triangulate, quadrangulate, merge](#mutating-ops--triangulate-quadrangulate-merge) | rules objects, merge/detach, subdivide, smooth |
| [`UVData` and `UVList`](#uvdata-and-uvlist) | projections, holes, layout, rasterising, channels |
| [`MeshList`](#meshlist) | the mesh collection |
| [`camera` and `light` — `CameraData`, `LightData`](#camera-and-light--cameradata-lightdata) | Maya's camera and light attributes as shapes under transforms |
| [`material` — `MaterialData`](#material--materialdata) | Maya's lambert and phong attributes, a colour map, on the faces of one mesh |
| [File loaders and savers](#file-loaders-and-savers) | OBJ round trip, and which GLB / FBX / USD entry points exist |
| [`map` — `MapData` and `GeomSubsetData`](#map--mapdata-and-geomsubsetdata) | painted weight maps and component selections |
| [`morph_target` — `MorphData` and `MorphList`](#morph_target--morphdata-and-morphlist) | sparse offsets, arithmetic, pruning |
| [`skin_weights` — `SkinData`, `SkinList`, `CompactSkinData`](#skin_weights--skindata-skinlist-compactskindata) | dense weights, cleanup, influence editing, smoothing, top-k |
| [`pack` — UV island packing](#pack--uv-island-packing) | `UVData.pack`, `pack_islands`, resolution / padding / rotations |
| [`bspline` — curves](#bspline--curves) | knot space, periodic, `from_edit_points`/`fit`, stacked ends, `rebuild`, arc length, basis, `sample()` |
| [`bspline_patch` — surfaces](#bspline_patch--surfaces) | tensor products, `knots_u`/`knots_v` (Maya's knots), `compute`/`evaluate`, `sample`, `raycast`, area |
| [`_bilinear_surface` — quad-aware surface queries](#_bilinear_surface--quad-aware-surface-queries) | `integrate`, `sample`, `remap`, `raycast`, the `MeshData` wrappers |
| [`sdf` — signed distance fields, functional API](#sdf--signed-distance-fields-functional-api) | `make_grid`, `eval_*`, CSG, `dual_marching_cubes` |
| [`sdf` — signed distance fields, OOP API](#sdf--signed-distance-fields-oop-api) | `SDFSphere` / `SDFBox` / `SDFCylinder`, `DMCField` |
| [`_cdt` — constrained Delaunay triangulation](#_cdt--constrained-delaunay-triangulation) | the n-gon triangulator behind `get_triangulate_rules` |
| [`resample` — `MeshDataResampler`](#resample--meshdataresampler) | modes, cached sample data, mesh / morph / skin / map transfer, UVs from another mesh |
| [Robust skin weight transfer](#robust-skin-weight-transfer) | bilinear weight inpainting, and when to reach for it |

---

## Setup

No mesh assets ship with this package — build geometry inline. Everything below
reuses `cube` (a closed unit cube), `cube_uv` (its UV layout), `src_grid` /
`dst_grid` (two quad grids over the same domain) and `tmp` (a scratch dir).

```python
import os
import tempfile

import numpy as np

from cgmath.geometry import MeshData, UVData

tmp = tempfile.mkdtemp()

# canonical unit cube -- 8 points, 6 quads, centred on the origin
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

# its UV layout -- same face topology, 2d points, seams split the corners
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


def quad_grid(rows, cols, spacing=1.0, z=0.0):
    """An all-quad grid in the XY plane, wound CCW seen from +Z."""
    xs, ys = np.meshgrid(
        np.arange(cols) * spacing, np.arange(rows) * spacing, indexing="xy"
    )
    points  = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)])
    indices = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            i0 = r * cols + c
            indices += [i0, i0 + 1, i0 + cols + 1, i0 + cols]
    return MeshData(
        indices = np.array(indices, dtype=np.int32),
        counts  = np.full((rows - 1) * (cols - 1), 4, dtype=np.int32),
        points  = points,
    )


src_grid = quad_grid(5, 5, spacing=1.0)        # coarse source
dst_grid = quad_grid(7, 7, spacing=4.0 / 6.0)  # finer target, same domain

print(cube.point_count, cube.face_count, cube_uv.point_count)
print(src_grid.point_count, dst_grid.point_count)
```

---

## Import surface

Twenty-three names are re-exported from the package root.

```python
from cgmath.geometry import (
    NurbsCurveData,
    NurbsSurfaceData,
    CompactSkinData,
    Data,
    DataList,
    DeltaMushData,
    GeomSubsetData,
    ImmutableArray,
    MapData,
    MeshData,
    MeshList,
    MorphData,
    MorphList,
    PatchRelaxData,
    PatchSampleData,
    RaycastData,
    SkinData,
    SkinList,
    SubdivisionMethod,
    TriangulateMethod,
    TriangulateRules,
    UVData,
    UVList,
)
```

Everything else comes from its own module. Note the asymmetries: `RaycastData`
is the *bilinear-surface* one, `PatchRaycastData`, `CurveSampleData` and
`BilinearSampleData` are **not** re-exported, and nothing from `sdf` or `_cdt` is either — the
`sdf` module docstring's `from cgmath.geometry import dual_marching_cubes`
raises `ImportError`.

```python
from cgmath.geometry import _bilinear_surface
from cgmath.geometry._cdt import triangulate_ngon
from cgmath.geometry.bspline import CurveSampleData
from cgmath.geometry.bspline_patch import PatchRaycastData
from cgmath.geometry.mesh import AreaMethod, Axis, SampleMethod
from cgmath.geometry.pack import pack_islands
from cgmath.geometry.resample import MeshDataResampler, ResampleMode
from cgmath.geometry.sdf import DMCField, SDFBox, SDFCylinder, SDFSphere

print(AreaMethod, [m.name for m in ResampleMode])
print(_bilinear_surface.RaycastData is RaycastData)
```

The two subpackages document themselves — [`deform/CHEATSHEET.md`](deform/CHEATSHEET.md)
for the deformers, [`utils/CHEATSHEET.md`](utils/CHEATSHEET.md) for the 59
numba kernels underneath everything here.

```python
from cgmath.geometry import utils as gu
from cgmath.geometry.deform import (
    DeltaMushData,
    FFDData,
    PatchRelaxData,
    SkinDeformData,
    WrapData,
)

print(gu.compute_neighbors(cube.v2f, cube.f2v).shape)
```

---

## `cgmath.data` — the `Data` contract

`Data` and `DataList` live in `cgmath.data`, which imports nothing of
geometry, and `cgmath.geometry` exports them too.

Every geometry type is a `@dataclass` deriving from `Data`. Fields are the
whole payload: equality, hashing, `repr`, pickling and every file format read
the same annotated fields, nothing else. Array fields have a fixed dtype:
`int32` indices and counts, `float64` points, normals, offsets, weights and
values, `bool` masks. A value is converted when it is set or loaded.

```python
from cgmath.geometry import Data, DataList, ImmutableArray

print(sorted(MeshData._dataclass_field_names()))
print(cube.to_dict().keys())                  # the fields that differ from their defaults, and no class
print(str(cube), repr(cube))                  # __str__ is the name when one is set
print(cube.indices.dtype, cube.points.dtype)  # int32 float64, whatever was passed in
```

### Round trips

`to_dict` / `from_dict` is the canonical form; every other format goes through
it. A field exactly equal to its default is left out and loads back as a fresh
copy of the default.

```python
d = cube.to_dict()
assert MeshData.from_dict(d) == cube

b = cube.to_bytes()                   # zipped .npy payload
assert MeshData.from_bytes(b) == cube

s = cube.to_json()                    # human readable, columnar arrays
assert isinstance(s, str)
assert MeshData.from_json(s) == cube
```

A private field behind a public property of its own name is saved under the
property's name, the one a caller sets. A load takes the field's own name
too, so a tree that names it still loads; one that names both raises
`ValueError`.

```python
uv            = cube_uv.copy()
uv.resolution = 64                    # kept in the private field _resolution
tree          = uv.to_dict()
print("resolution" in tree, "_resolution" in tree)  # True False

tree["_resolution"] = tree.pop("resolution")        # the field's own name
assert UVData.from_dict(tree).resolution.tolist() == [64, 64]
```

### Files — `save` / `load` pick the format

The extension picks the writer. The reader goes by the file: an npz or a json
file by its first bytes, under any name but a `.gltf` or a usd one, a pickle
by its `.pkl` or `.pickle` extension, so a pickle under any other name needs
`mode=`, which names the format whatever the name: under a `.json` or `.npz`
name, the json or npz reader raises `ValueError` saying it does not start as
one. A json in utf-16, as Windows PowerShell 5.1's `Out-File` and `>` write
one, raises `ValueError` saying so, and one with utf-8's byte order mark
json's own error naming the mark. All three formats hold the `to_dict()`
tree: npz has no pickled objects (it is read with `allow_pickle=False`), json
is utf-8 with NaN and the infinities as bare tokens, and a pickle holds its
arrays as raw bytes, so it reads under another numpy version. A save that
fails part way leaves the file as it was. `tmp` is the scratch directory from
[Setup](#setup).

```python
for ext in ("pkl", "json", "npz"):
    path = cube.save(os.path.join(tmp, f"cube.{ext}"))
    assert MeshData.load(path) == cube

# explicit mode overrides the extension: an npz reads by its first bytes,
# a pickle under another name by mode= again
path = cube.save(os.path.join(tmp, "cube.dat"), mode="npz")
assert MeshData.load(path) == cube
path = cube.save(os.path.join(tmp, "cube.bin"), mode="pkl")
assert MeshData.load(path, mode="pkl") == cube
path = cube.save(os.path.join(tmp, "pickled.json"), mode="pkl")
try:
    MeshData.load(path)
except ValueError as err:
    print(err)  # .../pickled.json does not start as a json file does; load() reads it with mode= ...
assert MeshData.load(path, mode="pkl") == cube
```

An asset goes the same way to the class's own reader or writer,
`load_<format>` / `save_<format>`: an fbx and a glb read by their first
bytes, a glb under a `.gltf` name too, as the glb readers read a glb or a
gltf by its first bytes under any name, `.glb` too; a gltf, which starts as
a json does, reads by its `.gltf` name or with `mode="glb"`. An obj and a
usd (`.usd`, `.usda`, `.usdc`, `.usdz`) go by the extension, and a save,
`.obj` or `.fbx`, goes by its extension too. Arguments after `mode` go to it
by keyword, and one it does not take raises `TypeError` before the file is
read or written. An asset keeps only what its writer writes: an obj the
points, the faces and the normals. A format the class has no route for, an
unknown extension too, raises `ValueError` naming the routes it has;
`Data.load` refuses an asset, which names no class.

```python
path = cube.save(os.path.join(tmp, "cube.obj"))  # MeshData.save_obj
assert MeshData.load(path) == cube               # MeshData.load_obj

for bad in ("cube.stl", "cube"):
    try:
        cube.save(os.path.join(tmp, bad))
    except ValueError as err:
        print(err)  # MeshData has no writer for stl files: .../cube.stl; it saves json, npz, obj, pickle
try:
    Data.load(path)
except TypeError as err:
    print(err)  # Data.load() builds nothing: a file names no class; load it with the class you expect, ...
try:
    MeshData.load(path, nme="cube")
except TypeError as err:
    print(err)  # MeshData.load_obj: got an unexpected keyword argument 'nme'; it takes no argument
```

<!-- notest -->
```python
MeshData.load("hero.fbx", name="body")       # MeshData.load_fbx("hero.fbx", name="body")
HierarchyData.load("hero.fbx", pose="bind")  # TransformList.load_fbx, a HierarchyData
rig.save("rig.fbx", as_ascii=True)           # HierarchyData.save_fbx
```

A file names no class: the class you load it with builds it from the fields
the file holds, so a file is loaded with the class expected. A field the
class lacks is dropped with a warning; one the class requires and the file
lacks raises `ValueError` naming it, and so does a value a field refuses, a
`UVData`'s `(N, 2)` points read as a `MeshData`'s `(N, 3)`. A file saved up
to cgmath 3.2 names its class under `"__class__"`, a key a load skips.

```python
path = cube_uv.save(os.path.join(tmp, "map1.npz"))
try:
    MeshData.load(path)
except ValueError as err:
    print(err)  # MeshData.points must have shape (N, 3), got (..., 2)
print(type(UVData.load(path)).__name__)  # UVData

old = os.path.join(tmp, "old.json")
with open(old, "w") as f:
    f.write('{"__class__": "cgmath.geometry.mesh.MeshData", "points": [], "indices": [], "counts": []}')
print(MeshData.load(old).point_count)  # 0: the class a file of 3.2 names is skipped
```

A pickle holds plain data, dicts, lists, scalars and bytes, an array as its
dtype, shape and bytes: `pickle.load` gives the tree, and nothing of cgmath's
layout is in the file, so a class moved to another module breaks none. A
pickle saved up to cgmath 3.2 names `cgmath.data`'s functions and the class
by module, under the module's older name `cgmath.geometry._base` as well:
`load` still reads one, with an unpickler that finds those names, where a
bare `pickle.load` raises `ModuleNotFoundError` for a 2.x pickle.

Cached topology is never written — a reloaded object recomputes lazily.

```python
mesh = cube.copy()
_    = mesh.e2v                          # populates the private cache
path = mesh.save(os.path.join(tmp, "nocache.pkl"))
assert MeshData.load(path)._e2v is None

mesh.reset_cached_data()              # or drop it by hand
assert mesh._e2v is None
```

### Equality, copy, match, info

```python
assert cube == cube.copy()            # deep copy, then field-by-field compare
other      = cube.copy()
other.name = "cube_B"
assert other == cube                  # 'name' is in MeshData.EQUALITY_TEST_IGNORE
print(MeshData.EQUALITY_TEST_IGNORE)

assert cube.match("cu*")              # fnmatch against .name
assert not cube.match("sphere")
assert cube.match("CU*", exact=False) # case-insensitive
print(MeshData.info())                # the class docstring
```

### Strict attribute setting

An instance takes a write only to what its class declares: a field, a
property with a setter, or the private state the class lists in `_STATE`
(its caches). Anything else raises `AttributeError`, so a typo fails
instead of silently creating dead state, and so does a private name the
class does not declare, or a write over a method, a class setting or a
read-only property, which the error names for what it is.

```python
mesh      = cube.copy()
mesh.name = "ok"  # a declared field

try:
    mesh.pointz = mesh.points         # typo
except AttributeError as err:
    print(type(err).__name__)

for name in ("_scratch", "copy", "load", "EQUALITY_TEST_IGNORE", "namespace"):
    try:
        setattr(mesh, name, 123)
    except AttributeError as err:
        print(err)  # "'copy' is a method of MeshData, not a setting", ...

print(MeshData._STATE[:3])  # the caches MeshData holds: ('_f2v', '_v2f', '_f2e')
```

A `DataList` holds the same rule: its `list`, its `LIST_FIELDS`, a name its
class annotates, a property with a setter and its `_STATE`.

### `DataList` — the list flavour

`MeshList`, `UVList`, `MorphList` and `SkinList` all derive from `DataList`.
It is a `MutableSequence` that also indexes by name and by numpy-style
selections, and carries the same serialization surface as `Data`. Each names
the class it holds in brackets, `class MeshList(DataList[MeshData])`: that is
its `DATA_LIST_CLASS`, and what an editor completes `meshes[0].` with. On a
`UVList` jedi reads `MeshList`'s brackets before its own, and offers
`MeshData`'s members.

```python
from cgmath.geometry import MeshList

a, b = cube.copy(), cube.copy()
a.name, b.name = "boxA", "boxB"
meshes = MeshList([a, b])

print(len(meshes), meshes)
print(meshes[0].name)                           # by position
print(meshes["boxB"].name)                      # by name
print(meshes.index("boxB"))                     # name -> position
print(meshes.index("boxB", 1, 2))               # searched from start up to stop
print(meshes.index("boxB", -1))                 # a negative bound counts from the end -> 1
print("boxA" in meshes)                         # membership by name

print([m.name for m in meshes[[1, 0]]])         # fancy indexing -> MeshList
print([m.name for m in meshes[[True, False]]])  # boolean mask
print([m.name for m in meshes[::-1]])           # slice -> MeshList
print([m.name for m in meshes.match("box*")])   # fnmatch filter
print([m.name for m in meshes.match("boxA", exclude=True)])

meshes.sort()                                   # by .name unless a key is given
meshes.append(cube.copy())                      # type-checked against DATA_LIST_CLASS
print(MeshList.DATA_LIST_CLASS.__name__, MeshList.UNIQUE_LIST)
```

`DataList` saves and loads exactly like `Data`. Its tree is `"__items__"`
(one tree per item, each loaded as the list's item class) and the class's
own `LIST_FIELDS`, named by the same rule (a `ClipList` saves `_active` as
`active`).

```python
path = meshes.save(os.path.join(tmp, "meshes.npz"))
assert MeshList.load(path) == meshes
assert MeshList.from_bytes(meshes.to_bytes()) == meshes
print(sorted(meshes.to_dict()), MeshList.LIST_FIELDS)  # ['__items__'] ()
```

A list passes a member of its items on in one line of its class body,
`forward(member)`: each item's, called by name, in order. A function gives a
plain function with the item's parameters and docstring; a property, or a
field given by name, a real property, writable when the line says how deep
one value per item is (`per_item_ndim`). `returns` says what comes back:
`"none"`, `"list"`, `"array"`, `"same"` (a list of the list's own class) or
a list class. A member the item class lacks, or a name `DataList` itself
needs (`copy`, `index`, `sort` ...), raises TypeError when the class is made.

```python
from dataclasses import dataclass
from typing import Optional

from cgmath.data import Data, DataList, forward


@dataclass(repr=False, eq=False)
class Peg(Data):
    name:   Optional[str] = None
    height: float = 1.0

    def raise_by(self, amount: float) -> float:
        """raises the peg; returns its new height"""
        self.height += amount
        return self.height


class Pegs(DataList[Peg]):
    raise_by = forward(Peg.raise_by, returns="array")
    height   = forward("height", returns="array", per_item_ndim=1)


pegs = Pegs([Peg("a", 1.0), Peg("b", 2.0)])
print(pegs.raise_by(0.5))                       # [1.5 2.5]: each peg's, in order
pegs.height = [3.0, 4.0]  # one value per item ...
pegs.height = 0.0         # ... or one for every item
print(pegs.height)                            # [0. 0.]
print(Pegs.raise_by.__doc__.splitlines()[0])  # Peg.raise_by() on every item, in order
```

### Module helpers

The serialization primitives are importable on their own, for dicts that are
not `Data` objects.

```python
from cgmath.data import (
    bytes_to_dict,
    dict_to_bytes,
    dict_to_zip,
    flatten_nested_lists,
    get_annotations,
    get_file_type,
    is_ndarray_annotation,
    zip_to_dict,
)

payload = {"points": np.zeros((3, 3)), "nested": {"ids": np.arange(4)}}

path = os.path.join(tmp, "payload.npz")
dict_to_zip(payload, path)
back = zip_to_dict(path)
assert np.allclose(back["nested"]["ids"], [0, 1, 2, 3])

assert bytes_to_dict(dict_to_bytes(payload))["points"].shape == (3, 3)

print(get_file_type(path))                           # 'npz' | 'json' | 'pkl' | an asset's | the extension
print(list(flatten_nested_lists([1, [2, [3, 4]]])))  # [1, 2, 3, 4]
print(get_annotations(MeshData)["points"])           # resolved type hints
print(is_ndarray_annotation("np.ndarray"), is_ndarray_annotation("int"))
```

`Array(dtype, *shape)` declares an array field: an int fixes a dimension, a
name leaves it free. A wrong fixed dimension raises `ValueError`, and an empty
value takes the declared trailing size. The error names the field the way it
is set, and saved: a private `_field` behind a public property of the same
name reads as the property, so `TransformData(translate=(1, 2))` says
`TransformData.translate must have shape (3,), got (2,)`.

```python
from cgmath.data import Array

print(Array(np.float64, "N", 3))  # the annotation MeshData.points carries

mesh = cube.copy()
try:
    mesh.points = np.zeros((8, 2))
except ValueError as err:
    print(err)  # MeshData.points must have shape (N, 3), got (8, 2)

mesh.points = []
print(mesh.points.shape, mesh.points.dtype)  # (0, 3) float64
```

`ImmutableArray` exists so a numpy array can be a dataclass *default*
(`NurbsCurveData.points`, an empty `(0, 3)`). `__post_init__` converts it
back to a plain `ndarray`, so instances never hold one.

```python
from cgmath.geometry import NurbsCurveData

arr = ImmutableArray(np.eye(4))
print(isinstance(arr, np.ndarray), hash(arr) is not None)
print(type(NurbsCurveData().points).__name__)  # ndarray, not ImmutableArray
```

---

## `MeshData` — the polygonal mesh

Three required fields describe any polygon soup:

| Field | Shape | Meaning |
|---|---|---|
| `points` | `(V, 3)` | vertex positions |
| `indices` | `(sum(counts),)` | flat face-vertex stream |
| `counts` | `(F,)` | vertices per face — mixed tri/quad/n-gon is fine |

Optional fields: `name`, `uuid` / `parent_uuid` (the node the mesh sits
under), `normals` / `normal_indices` (shading normals, when the mesh stores
any: see "Normals and areas"), `hard_edges` (the edges the normals it does
not store break at, a pair of vertices each), `colors` / `color_indices`
(RGBA vertex
colours), and `hole_faces` / `hole_counts` / `hole_indices` (n-gon hole
bookkeeping).

```python
quad = MeshData(
    name    = "quad",
    points  = np.array([[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]]),
    indices = np.array([0, 1, 2, 3]),
    counts  = np.array([4]),
)
print(quad.point_count, quad.face_count, quad.edge_count)
print(quad.valid)                     # indices dense, counts consistent, no degenerates
```

### Counts, extents and placement

```python
print(cube.point_count, cube.face_count, cube.edge_count, cube.shell_count)
print(cube.closed, cube.open)         # closed == no border edges

bbx_min, bbx_max = cube.get_extent()
print(bbx_min, bbx_max)
print(cube.get_extent(per_face=True)[0].shape)  # (F, 3)

print(cube.points4.shape)                       # (V, 4), homogeneous, w == 1
print(cube.geometry.shape)                      # (F, max(counts)) -- alias of f2v
```

A mesh holds no transform of its own: it is a shape (`ShapeData`), placed by
the `TransformData` its `parent_uuid` names, and its points are in that
transform's space. A mesh naming none sits at identity.

```python
from cgmath.hierarchy import HierarchyData, TransformData

under             = TransformData("under", translate=[10.0, 0.0, 0.0])
rig               = HierarchyData([under])
moved             = cube.copy()
moved.parent_uuid = under.uuid
print(moved.world_matrix(rig)[3, :3])  # [10. 0. 0.]: where the mesh sits
print(cube.world_matrix(rig)[3, :3])   # [0. 0. 0.]: no transform, identity
```

### Topology hash

`topology_hash` is the signature of a mesh's structure: a 32-character hex
digest of its vertex count, its faces (`counts` and `indices`) and its hole
streams. Two meshes with the same value share their vertex numbering and
face order, so data that follows a mesh (weights, targets, UV sets, colours,
materials) fits either; the points, the name, the uuids, the normals, the
colours and the UV sets play no part. Stable across sessions and machines.

```python
moved        = cube.copy()
moved.points = moved.points * 2.0 + 1.0
moved.name   = "elsewhere"
print(moved.topology_hash == cube.topology_hash)   # True: the same structure

refaced = cube.copy()
refaced.delete_faces([0])
print(len(cube.topology_hash), refaced.topology_hash == cube.topology_hash)   # 32 False
```

### Point arithmetic and booleans

`+= -= *=` act on `points`. `union` / `difference` are face-set operations,
not solid booleans.

```python
face = cube.from_faces([0])
face *= 2                # scale
face += [0.0, 0.0, 1.0]  # translate
print(face.points[0])

open_cube = cube.copy()
open_cube.delete_faces([0])
assert open_cube.open and open_cube.face_count == 5

lid = cube.from_faces([0])
lid.union(open_cube)  # or: lid += open_cube
lid.merge()           # weld the coincident vertices
assert lid == cube

shifted = cube.copy()
shifted.points[:, 0] += 1.0
carved = cube.copy()
carved.difference(shifted)             # or: carved -= shifted
print(carved.face_count)
```

---

## Topology maps

Every relation is a lazily built, `-1` padded integer matrix, cached on the
instance until `reset_cached_data()` or a topology edit.

Edges come in two flavours. `ue*` are the **raw** face-vertex edges: one row
per entry of the index stream, so an interior edge appears twice, once per
face. `e*` are those **deduplicated** — `E` real edges. `edge_count` is `E`.

| Property | Shape | Rows are | Columns are |
|---|---|---|---|
| `f2v` / `geometry` | `(F, max(counts))` | faces | vertex ids |
| `v2f` | `(V, n)` | vertices, up to the last one a face holds | face ids |
| `e2v` | `(E, 2)` | deduplicated edges | its two vertex ids |
| `e2f` | `(E, k)` | deduplicated edges | the faces sharing it, `-1` on a border; `k` the most faces an edge has, 1 where no two faces share an edge |
| `f2e` | `(F, max(counts))` | faces | deduplicated edge ids |
| `v2e` | `(V, n)` | vertices, up to the last one a face holds | deduplicated edge ids |
| `ue2v` | `(S, 2)` | raw edges (`S = sum(counts)`) | its two vertex ids |
| `ue2f` | `(S, n)` | raw edges | the faces sharing it |
| `f2ue` | `(F, max(counts))` | faces | raw edge ids (= index-stream slots) |
| `v2ue` | `(V, n)` | vertices, up to the last one a face holds | raw edge ids |
| `ue` | `(E,)` | — | raw row backing each deduplicated edge |
| `uep` | `(E_dup, 2)` | — | pairs of raw rows that are the same edge |

```python
print(cube.f2v)
print(cube.v2f)
print(cube.e2v.shape, cube.e2f.shape, cube.edge_count)   # (12, 2) (12, 2) 12
print(cube.f2e[5], cube.v2e[0])
print(cube.ue2v.shape, cube.ue2f.shape, cube.f2ue[5], cube.v2ue[0])
print(cube.ue, cube.uep[:3])
assert np.array_equal(cube.e2v, cube.ue2v[cube.ue])      # ue is the bridge

# -1 is padding, strip it before use
row = cube.v2f[0]
print(row[row != -1])
```

### Face-kind census

```python
print(cube.triangles, cube.quads, cube.ngons)                    # counts
print(cube.get_triangles(), cube.get_quads(), cube.get_ngons())  # face indices
print(cube.valence)                                              # max vertex degree
print(cube.get_valence())                                        # per-vertex degree
```

---

## Diagnostics

```python
print(cube.get_border_vertices())                    # [] -- a closed cube has no border
print(cube.get_border_edges(), cube.get_border_faces())
print(cube.get_border_vertices(flatten=True).dtype)  # int32 -- flattened, an empty array

lid_off = cube.copy()
lid_off.delete_faces([4])
print(lid_off.get_border_vertices())        # one array per border loop
print(lid_off.get_border_vertices(flatten=True))
print(lid_off.get_border_edges(flatten=True))
print(lid_off.get_border_faces(flatten=True))
```

Shells are connected components, as vertex / face / edge index arrays.

```python
two = cube.copy()
far = cube.copy()
far.points[:, 0] += 10.0
two.union(far)
print(two.shell_count, [s.size for s in two.shell_faces])
print([s.size for s in two.shell_points], [s.size for s in two.shell_edges])
```

Bad-geometry probes.

```python
# two faces meeting at a single vertex
pinch = MeshData(
    indices = np.array([0, 1, 3, 2, 4, 2, 6, 5]),
    counts  = np.array([4, 4]),
    points=np.array([[0., 0., 1.], [1., 0., 1.], [0., 0., 0.], [1., 0., 0.],
                     [-1., 0., 0.], [-1., 0., -1.], [0., 0., -1.]]),
)
print(pinch.get_non_manifold_vertices())

# the same quad written twice
lamina = MeshData(
    indices = np.array([0, 1, 3, 2, 0, 1, 3, 2]),
    counts  = np.array([4, 4]),
    points  = np.array([[-.5, 0., .5], [.5, 0., .5], [-.5, 0., -.5], [.5, 0., -.5]]),
)
print(lamina.get_lamina_faces(), lamina.get_non_manifold_vertices())

dupes = MeshData(
    points  = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.], [1., 1., 0.]]),
    indices = np.array([0, 1, 3, 2]),
    counts  = np.array([4]),
)
print(dupes.get_overlap_vertices(tolerance=1e-6))   # pairs of coincident ids

stray = MeshData(
    points  = np.vstack([dupes.points, [[9., 9., 9.]]]),
    indices = np.array([0, 1, 3, 2]),
    counts  = np.array([4]),
)
print(stray.get_unused_points())

bad = MeshData(
    points  = cube.points[:6],
    indices = np.array([0, 1, 0, 2,  0, 1, 2, 3]),
    counts  = np.array([4, 4]),
)
print(bad.has_degenerate_faces, bad.get_degenerate_faces())

flat = MeshData(
    points=np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]]),
    indices=np.arange(3), counts=np.array([3]),
)
print(flat.get_zero_area_faces())
```

---

## Normals and areas

Two independent families. `get_face_normals` / `get_vertex_normals` are
*geometric*, worked out of `points`. `set_normals` stores *shading*
normals on the `normals` / `normal_indices` fields, with hard-edge splitting.

The face normals and corner angles are kept once worked out, and dropped
when `points` is assigned (`mesh.points = moved`), with the BVHs `raycast`
casts through. A write inside the array (`mesh.points[:, 1] += 5`) is not
seen: pass `force=True` after one, or assign the array back
(`mesh.points = mesh.points`), which drops the BVHs too.

A vertex normal is Maya's: each face around the vertex gives its Newell
vector (its normal, as long as twice the area of the face's outline seen
along it) times the angle of its corner there, and the sum is made unit.
On flat faces that area is `get_face_areas()`'s; on a bent quad the outline
is smaller than the surface, so the weight is not `get_face_areas()`'s.
`set_normals` and `recompute_normals` use the same rule inside each group
of faces the hard edges leave.

```python
print(cube.get_face_normals().shape)        # (F, 3)
print(cube.get_vertex_normals().shape)      # (V, 3), Maya's rule
print(cube.get_vertex_normals(angle_weighted=False, area_weighted=False)[0])
print(cube.get_edge_normals().shape)        # (E, 3)
print(cube.get_edge_lengths().shape)        # (E,)
print(cube.get_face_vertex_angles().shape)  # (sum(counts),)
```

```python
mesh = cube.copy()
mesh.set_normals()                              # all smooth
print(mesh.normals.shape, mesh.normal_indices)  # per-vertex, no index array

mesh = cube.copy()
mesh.set_normals(hard_edge_angle=45.0)             # split every 90 deg edge
print(mesh.normals.shape, mesh.normal_indices.size)

mesh = cube.copy()
mesh.set_normals(hard_edges=mesh.e2v[:3])  # explicit edges, a pair of vertices each
mesh.points[:, 1] += 5.0
mesh.recompute_normals()                           # keeps the split topology
print(np.allclose(np.linalg.norm(mesh.normals, axis=1), 1.0))
```

Topology edits clear stored normals; `copy()` and the serializers keep them.

```python
mesh = cube.copy()
mesh.set_normals()
mesh.delete_faces([0])
print(mesh.normals, mesh.normal_indices)           # None, None
```

A mesh need not store its normals. With `normals` None it shades by the
derived ones: every edge soft when `hard_edges` is None too, otherwise
broken at the edges `hard_edges` names, `(n, 2)`, a pair of vertices an
edge, either vertex first: the corners around a vertex that no hard edge
parts share a normal. Any edge can be hard, a border edge too; a pair that
is no edge of the mesh raises RuntimeError when the normals are read.
Stored normals speak ahead of `hard_edges`, and `normal_indices` name
stored normals only: held with no `normals` they are a ValueError at the
same read. `set_normals()` with no argument stores the normals the mesh's
own `hard_edges` give, so storing them changes no shading; an argument
speaks ahead of the field (`hard_edges=[]`: every edge soft).
`get_face_vertex_normals()` gives the normal of every face
corner, stored or derived; `get_tangent_space()` and the writers read
through it (`save_obj`, `save_fbx` and `to_prim` write the derived normals
of a mesh holding `hard_edges`, none for one holding neither).
`recompute_normals()` is for stored normals and raises without them.
`load_fbx` gives meshes in the least of these forms that shades as the file
does. Face edits keep the hard edges that are still edges (`delete_faces`,
`from_faces`, `from_vertices`, `merge`, `triangulate`, `detach_faces`,
`union`, `difference`); `subdivide` keeps each as the edges it is cut into
when asked (`hard_edges=True`) and drops them by default; `quadrangulate`
drops them.

```python
mesh = cube.copy()
print(mesh.normals, mesh.normal_indices)  # None None: every edge soft
corners = mesh.get_face_vertex_normals()  # (24, 3), a normal a face corner
print(np.allclose(corners, mesh.get_vertex_normals()[mesh.indices]))  # True

mesh.points = mesh.points * [1.0, 3.0, 1.0]  # nothing stored, nothing stale
print(np.allclose(corners, mesh.get_face_vertex_normals()))  # False

mesh.hard_edges = mesh.e2v
print(mesh.normals, len(mesh.hard_edges))  # None 12: every edge hard, still none stored
flat = np.repeat(mesh.get_face_normals(), mesh.counts, axis=0)
print(np.allclose(mesh.get_face_vertex_normals(), flat))  # True: a corner shades as its face
```

The hard edges also fold the surface `sample` and `raycast` work on, fully
sharp, stored normals or not, and the surface `subdivide` works on when
asked: `subdivide` keeps them only with `hard_edges=True`, and by default
(`hard_edges=False`) subdivides as a mesh holding none and drops them.
Catmull-Clark, fitted or not, gives a hard edge the open border's rules
(the point made on it is its middle; a vertex on two sharp edges moves
along them alone, 3/4 of itself and 1/8 of each neighbour on them; on three
or more it stays). `BEZIER` and `GREGORY` take one normal a face corner,
the normal of the corners no hard edge parts, and the two faces of a hard
edge build one curve and fold along it: along the
line their tangent planes share where the fold is clear (30 degrees or
more) and the edge runs along it, in the plane of the two normals' mean
where the fold is slight, smoothly between, so a nearly flat hard edge does
not jump as the points move. The normal `sample` and `raycast` (and the
renderer) give a hit folds with them, `BILINEAR` included: it blends the 4
corner normals of the face hit, at unit length, so it never leans across a
hard edge, and `occluded` follows it. `hard_edges=False` on the three gives
the surface and the normals of a mesh holding none; it is `subdivide`'s
default, while `sample` and `raycast` fold unless given it.
`skin.subdivide` and `morphs.subdivide` take `hard_edges` as the mesh's
call does, False by default there too, so the records follow the mesh.
`materials.subdivide` takes it too, as it takes `keep_borders` and
`keep_edges`, so the call is the mesh's own; a material's faces are the
same either way.

```python
box            = cube.copy()
box.hard_edges = box.e2v  # every edge hard
for method in ("catmull-clark", "catmull-clark-fit", "bilinear", "bezier", "gregory"):
    sharp = box.copy()
    sharp.subdivide(2, method=method, hard_edges=True)
    print(method, round(float(np.abs(sharp.points).max(axis=1).min()), 12))  # 0.5: still the flat cube
print(len(sharp.hard_edges))  # 36: each of the 12 cut into 3

rounded = box.copy()
rounded.subdivide(2)  # by default: as a cube holding no hard edge
print(rounded.hard_edges, round(float(np.abs(rounded.points).max(axis=1).min()), 3))  # None 0.255: rounded off

found = box.sample(np.array([[0.1, 0.15, 0.9]]), method="gregory")
print(found.projections)  # [[0.1  0.15 0.5 ]]: on the flat face
bulged = box.sample(np.array([[0.1, 0.15, 0.9]]), method="gregory", hard_edges=False)
print(bulged.projections[0, 2] > 0.5)  # True: the patches of a mesh holding none bulge out

hit = box.raycast(np.array([[0.45, 0.1, 2.0]]), np.array([0.0, 0.0, -1.0]))
print(hit.normals)  # [[0. 0. 1.]]: the top face's own, next to its edge too
leaning = box.raycast(np.array([[0.45, 0.1, 2.0]]), np.array([0.0, 0.0, -1.0]), hard_edges=False)
print(leaning.normals.round(3))  # [[0.662 0.147 0.735]]: blended across the edges
```

Face areas.

```python
from cgmath.geometry.mesh import AreaMethod

print(cube.area)                                   # sum of face areas
print(cube.get_face_areas())
print(cube.get_face_areas(method=AreaMethod.PLANAR))
print(cube.get_face_areas(method="gauss", samples=10, tolerance=1e-4))
print([m.value for m in AreaMethod])
```

N-gons take every normal and area call but `get_tangent_space()`, which
still raises on them: triangulate first. An n-gon's area is the sum of the
triangles it triangulates into, whatever the `AreaMethod`, and 0 when its
points lie on one line. A repeated corner is dropped first, and a face that
comes back through one vertex measures the region the loops it makes there
enclose: a loop beside another adds to it (a bowtie, whichever way each lobe
turns), one inside another wound against it is a hole and is taken off (a
keyhole), and one inside wound with it adds nothing. `AreaMethod.TRIANGULATE`
measures only what `triangulate()` makes, so it raises on most of these odd
faces and on points on one line; a quad `triangulate()` leaves whole (a
bowtie, a quad with an edge next to nothing) it measures whole. A `UVData`'s
n-gons measure the same way.
Its corner angles lie between each corner's previous and next edge in its
own loop: on a face with holes, the outer loop and each hole wrap on
themselves. `from_faces()` and `delete_faces()` renumber the holes of the
faces they keep and drop the others' holes; hole metadata naming a
triangle, a quad or no face at all is ignored. Triangles and quads are
measured as before.

```python
hexagon = MeshData(
    points  = [[np.cos(a), np.sin(a), 0.0] for a in np.arange(6) * np.pi / 3],
    indices = np.arange(6),
    counts  = [6],
)
print(hexagon.get_face_areas().round(4))             # [2.5981], 1.5 * sqrt(3)
print(np.degrees(hexagon.get_face_vertex_angles()))  # 120 at every corner
hexagon.set_normals()
print(hexagon.normals.round(4)[0])                   # [0. 0. 1.]

bowtie = MeshData(
    points  = [[0, 0, 0], [1, 1, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]],
    indices = [0, 1, 2, 3, 1, 4],
    counts  = [6],
)
print(bowtie.get_face_areas())                       # [2.] -- two triangles through (1, 1)

figure8 = MeshData(points=bowtie.points, indices=[0, 1, 3, 2, 1, 4], counts=[6])
print(figure8.get_face_areas())                      # [2.] -- the right lobe turns the other way, still beside

keyhole = MeshData(
    points  = [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0], [1, 1, 0], [1, 3, 0], [3, 3, 0], [3, 1, 0]],
    indices = [0, 1, 2, 3, 0, 4, 5, 6, 7, 4],
    counts  = [10],
)
print(keyhole.get_face_areas())                      # [12.] -- 16 less the hole walked the other way
uv_keyhole = UVData(points=keyhole.points[:, :2], indices=keyhole.indices, counts=keyhole.counts)
print(uv_keyhole.get_face_areas())                   # [12.]

twice = MeshData(points=hexagon.points, indices=list(range(6)) * 2, counts=[12])
print(twice.get_face_areas().round(4))               # [2.5981] -- walked twice, enclosed once
try:
    twice.get_face_areas(method=AreaMethod.TRIANGULATE)
except NotImplementedError as exc:
    print(exc)                                       # triangulate() makes no triangle of it
```

Tangent space needs a UV set; returns `(UV, 4)` tangents (`w` is the
bitangent sign) and `(UV, 3)` bitangents.

```python
tangents, bitangents = cube.get_tangent_space(cube_uv)
print(tangents.shape, bitangents.shape)
print(np.unique(tangents[:, 3]))
```

---

## Vertex colours

`colors` are RGBA in 0..1, one a vertex (`color_indices` None) or the ones
`color_indices` name a face corner each; a colour a corner names its corners
(`np.arange`), so a mesh with as many corners as vertices stays unambiguous.
The operations that keep face corners keep them (`delete_faces`,
`detach_faces`, `triangulate`, `merge`); the ones that rebuild faces drop
them, as they drop the normals (`subdivide`, `quadrangulate`, `union`,
`difference`). A render shows them through `Scene.vertex_colors`; fbx
carries them as a colour set and a glb's `COLOR_0` reads as them.

```python
mesh        = cube.copy()
mesh.colors = np.column_stack([np.linspace(0.0, 1.0, 8), np.zeros(8), np.linspace(1.0, 0.0, 8), np.ones(8)])
print(mesh.colors.shape, mesh.color_indices)        # (8, 4) None: a colour a vertex

mesh.colors        = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
mesh.color_indices = np.repeat([0, 1], 12)           # a colour a face corner: three faces red, three blue
mesh.triangulate(np.zeros(6, dtype=int))           # the corners keep their colours
print(mesh.colors.shape, mesh.color_indices.size)  # (2, 4) 36
mesh.subdivide(1)
print(mesh.colors, mesh.color_indices)             # None None
```

## Subsets — rebuild a mesh from a selection

```python
print(cube.contains_vertices([0], contained=False))      # faces touching vert 0
print(cube.contains_vertices([0, 1, 2, 3], contained=True))

top = cube.from_faces([0])
print(top.point_count, top.face_count)
print(cube.from_faces([0], exclude=True).face_count)

whole = cube.from_vertices([0, 1, 2, 3])                 # whole faces only
print(whole.counts, whole.indices)
```

`get_subset_rules` keeps *part* of a face — a quad missing one vertex comes
back as a triangle. Rules are face-local slots, so the identical array
applies to the mesh and to its UV set.

```python
rules = cube.get_subset_rules([0, 1, 2, 3, 4, 5, 7])
print(rules)                                             # (F, max(counts)), -1 padded

part    = cube.from_vertices(rules)
part_uv = cube_uv.from_vertices(rules)
print(part.counts, part_uv.counts)
print(cube.rules_to_vertices(rules))                     # surviving source verts
```

Face and vertex plumbing.

```python
print(cube.faces_to_vertices([0, 1]))
print(cube.vertices_to_faces([0, 1]))
print(cube.vertices_to_edges([0, 1]))
print(cube.edges_to_vertices([0, 1, 2]))
print(cube.edges_to_vertex_pairs([2]))     # sorted pair
print(cube.vertex_pairs_to_edges([0, 1]))  # order independent
```

---

## Mutating ops — triangulate, quadrangulate, merge

`get_triangulate_rules` decides *how*, `triangulate` applies it. The rules
object is topology-only, so a `MeshData` and its `UVData` stay in lockstep.

```python
from cgmath.geometry import TriangulateMethod, TriangulateRules

print([m.value for m in TriangulateMethod])              # fast, trinity, even, odd

mesh, uv = cube.copy(), cube_uv.copy()
rules = mesh.get_triangulate_rules(method=TriangulateMethod.TRINITY)
print(type(rules).__name__, rules.rules, rules.ngon_tris)

mesh.triangulate(rules)
uv.triangulate(rules)
print(mesh.face_count, mesh.triangles, uv.face_count)
```

```python
mesh = cube.copy()
mesh.triangulate(mesh.get_triangulate_rules(method="fast"))       # str works too
print(mesh.counts)

mesh  = cube.copy()
rules = mesh.get_triangulate_rules(invert=True)                   # flip the split
mesh.triangulate(rules, preserve_order=False)                     # faster, reorders
print(mesh.face_count)

hexa = MeshData(
    points=np.array([[np.cos(t), np.sin(t), 0.0]
                     for t in np.linspace(0, 2 * np.pi, 6, endpoint=False)]),
    indices=np.arange(6), counts=np.array([6]),
)
rules = hexa.get_triangulate_rules(ngons_only=True)               # leave tris/quads
print(rules.ngon_tris)
hexa.triangulate(rules)
print(hexa.counts)
```

`quadrangulate` is the inverse: greedy maximum-weight matching on the
triangle dual graph.

```python
mesh, uv = cube.copy(), cube_uv.copy()
tri_rules = mesh.get_triangulate_rules()
mesh.triangulate(tri_rules)
uv.triangulate(tri_rules)

quad_rules = mesh.get_quadrangulate_rules()      # (N, 4): fa, fb, oa_slot, ob_slot
print(quad_rules.shape)
mesh.quadrangulate(quad_rules)
uv.quadrangulate(quad_rules)
print(mesh.counts, uv.counts)

# tune the scoring, or let it pick defaults
mesh2 = cube.copy()
mesh2.triangulate(mesh2.get_triangulate_rules())
mesh2.quadrangulate()
print(mesh2.face_count)
```

`merge` welds coincident points; `detach_faces` is its opposite.

```python
mesh = cube.copy()
mesh.detach_faces()                    # every face gets its own vertices
print(mesh.point_count, mesh.open)
mesh.merge()
print(mesh.point_count, mesh.closed)

mesh = cube.copy()
mesh.detach_faces([0, 1])              # only the listed faces
print(mesh.point_count)
```

Subdivision and Laplacian smoothing are in-place too.

```python
mesh = cube.copy()
mesh.subdivide(1)                                  # Catmull-Clark
print(mesh.point_count, mesh.face_count)

mesh = cube.copy()
mesh.smooth(iterations=3, receptions=0.5, contributions=1.0)
print(mesh.points[0])
```

`subdivide(steps, method=...)` takes a `SubdivisionMethod`, which says what
`steps` counts as well as where the points made go:

| `method` | `steps` | The faces made | The points made | Mesh's own points | Refuses |
|---|---|---|---|---|---|
| `CATMULL_CLARK` (default) | passes | a face of n corners into n quads, a pass | toward the Catmull-Clark limit surface | move too | n-gons |
| `CATMULL_CLARK_FIT` | passes | as `CATMULL_CLARK` | as `CATMULL_CLARK`, from the points that land on the ones given | land where they were given | n-gons, `keep_edges` |
| `BILINEAR` | cuts across each edge, in one pass | a quad into `(steps + 1) ** 2` quads, a triangle into as many triangles, an n-gon a fan of triangles about its centroid, each cut as a triangle | on the bilinear patches `sample(method="bilinear")` samples | stay | nothing |
| `BEZIER` | cuts across each edge, in one pass | as `BILINEAR` | on the PN Quad bicubic patches `sample(method="bezier")` samples, curved by the vertex normals | stay | n-gons |
| `GREGORY` | cuts across each edge, in one pass | as `BILINEAR` | on the Gregory patches `sample(method="gregory")` samples: the Bezier patches' edge curves, and one tangent plane for two faces all along the edge they share | stay | n-gons |

So `steps=1` cuts a quad into 2 x 2 under every method, but `steps=3` gives
it 4 x 4 cut and 8 x 8 by Catmull-Clark. A triangle is cut into triangles: a
patch of quads alone has an even number of segments around it, and a
triangle with each side in an odd number has an odd one. The cuts are even
along an edge, so each face of an edge cuts it alike and the mesh stays
closed. Calling again cuts every face again: two bilinear calls of 1 place
the points one call of 3 places; a second Bezier call curves new patches by
the subdivided mesh's normals, so cut one surface finer with a larger
`steps`, not a second call. A point made on an edge is on the curve both its
faces share. `keep_borders` and `keep_edges` are Catmull-Clark's and are
refused with the others; `CATMULL_CLARK_FIT` takes `keep_borders` and
refuses `keep_edges`, which leaves every corner where it is, so there is
nothing to fit. A triangle's Bezier patch is a quad's whose last corner is
its third, as the sampler has it. A UV set has no normals to curve by, so
`BEZIER` cuts it as `BILINEAR`.

Two Bezier patches agree on the edge they share, and on its tangent plane at
the edge's two vertices only: a cube's faces meet at 46 degrees at the middle
of an edge, which shows as a ridge once the cube is cut fine. `GREGORY` is
the method to use when the patches must join with no crease. It keeps the
edges' curves, so a point made on an edge is where `BEZIER` makes it, and
makes each face's inside so that the two faces of an edge share one tangent
plane all along it. The curvature still changes across an edge. What is said
of `BEZIER` here (triangles, UV sets, a second call) holds for `GREGORY`.

```python
from cgmath.geometry import SubdivisionMethod

flat = cube.copy()
flat.subdivide(2, method=SubdivisionMethod.BILINEAR)   # still a cube, each face cut 3 x 3
round_ = cube.copy()
round_.subdivide(2, method="bezier")                                   # bowed out by the vertex normals
print(round_.face_count)                                               # 54
print(np.array_equal(round_.points[: cube.point_count], cube.points))  # True: the corners stay
print(np.linalg.norm(round_.points, axis=1).min() > 0.5)               # True: the faces bow out
joined = cube.copy()
joined.subdivide(2, method="gregory")                                  # the same edge curves, no crease between the faces
print(np.array_equal(joined.points[: cube.point_count], cube.points))  # True: the corners stay
print(np.abs(joined.points - round_.points).max() > 1e-3)              # True: the insides of the faces differ
```

`method="catmull-clark-fit"` makes Catmull-Clark pass through the points
given: the mesh's points move first, so that after the `steps` passes each
is back where it was given (after these passes, not on the limit surface).
Where each point lands is a fixed blend of the mesh's points, set by the
faces, `keep_borders` and the hard edges alone, so the points to move to are
found in one solve, exact to rounding, a UV set's too. `tolerance`,
`iterations` and `damping` are this method's alone, and matter only where
that solve fails (faces it can not follow, such as an edge of three faces,
or no single answer): the mesh is then fitted step by step, as before, until
it passes within `tolerance` of the points given or comes no closer. The
cube itself has no single answer: each of its points is on three edges and
keeps no weight of its own, so a checkerboard of +1 and -1 lands on 0. Moved
off its symmetry, its points are not all reached, and the loop gets as close
as it can.

The faces and hard edges are plain Catmull-Clark's, so a skin and materials
follow by the same call with the same method: the weights are blended as
plain Catmull-Clark blends them (the fit moves the points, not the weights),
and the materials' faces are its faces. A blend shape target is the moved
mesh fitted less the mesh fitted: every point given has a say in the fit, so
a target that moved a few points moves points far from them too, by less
the farther they are.

```python
cage = cube.copy()
cage.subdivide(1)                                # 26 points, the cage to fit
given = cage.points.copy()
cage.subdivide(2, method="catmull-clark-fit")    # Catmull-Clark through the cage's points
miss = np.abs(cage.points[: len(given)] - given).max()
print(cage.face_count, miss < 1e-12)             # 384 True: each point is where it was given
```

---

## `UVData` and `UVList`

`UVData` is a `MeshData` subclass whose `points` are 2d and whose `counts`
mirror the mesh's, so every topology property above works on it. A count of
`0` is a legal *hole* — a face with no UVs.

```python
print(isinstance(cube_uv, MeshData), cube_uv.points.shape)
print(cube_uv.point_count, cube_uv.face_count, cube_uv.name)
print(cube_uv.f2v[0], cube_uv.get_border_vertices(flatten=True))
```

### Projections and holes

```python
from cgmath.geometry.mesh import Axis

projected = cube.to_uvdata(name="proj", axis=Axis.Y)  # own copy of indices / counts
print(projected.points.shape, projected.name)
print(cube.to_uvdata(axis="x", maintain_ratio=True, swap_uvs=True).points.shape)

holed         = cube_uv.copy()
holed.counts  = np.array([4, 4, 4, 4, 4, 0])
holed.indices = holed.indices[:20]
print(holed.has_holes, holed.get_holes())
holed.fill_holes(cube.counts)
print(holed.has_holes, holed.face_count)
```

### Layout

```python
uv = cube_uv.copy()
uv.normalize()                                     # fit into 0..1
print(uv.get_extent())
uv.normalize(bbx_min=(0.0, 0.0), bbx_max=(0.5, 0.5))
print(uv.get_extent())

uv = cube_uv.copy()
uv.pack(resolution=128, padding=1, rotations=1)    # skyline island packer
print(uv.get_extent())
print(cube_uv.get_minimum_resolution(pixels=3))

uv = cube_uv.copy()                                # deprecated; changes neither UV's resolution
print(uv.get_overlap_faces(uv, resolution=64))
```

### Rasterising

`UVData` owns a render buffer keyed by `resolution`. Faces can be drawn with
an id colour (`color=None`) that decodes back to face indices. `resolution`
(`int32`, `(2,)`) and `antialias` are saved with the UVs; the buffer is not.
`==` ignores both: two UV maps that only render differently are equal.

```python
uv            = cube_uv.copy()
uv.resolution = 64
print(uv.resolution, uv.resolution.dtype)  # [64 64] int32
uv.clear_buffer()
uv.draw_faces(color=(255, 255, 255))
print(uv.buffer.shape, uv.buffer.max())

uv.clear_buffer()
uv.draw_faces(indices=[0, 2], color=None)  # id-encoded
rgb = np.unique(uv.buffer.reshape(-1, 3), axis=0)
rgb = rgb[np.sum(rgb == 0, axis=1) != 3]
print(sorted(np.atleast_1d(uv.decode_rgb(rgb)).tolist()))
print(uv.encode_rgb(5), uv.decode_rgb(uv.encode_rgb(5)))

uv.draw_edges(color=(255, 0, 0), thickness=1)
uv.draw_points(color=(0, 255, 0), radius=1)
uv.draw_mask(contour=False)
uv.convolve(steps=1)  # grow
uv.erode(steps=1)     # shrink
print(uv.pixel_counts.shape, uv.pixel_ratios.shape, uv.pixel_overlaps.shape)
print(uv.to_image().size)
print(uv.imwrite(os.path.join(tmp, "uv.png")))
```

The draws use OpenCV's pixel rules in numba and need neither cv2 nor
scikit-image. cgmath 4.1 removed `uv.renderer` and `RenderMethod`, which let
a UV map draw with scikit-image instead: `uv.renderer` now raises
`AttributeError`, and importing `RenderMethod` raises `ImportError`.

A draw's `color` is one of:

- `None`, for the id colours;
- one colour of 3 values or more for every item, as a tuple or a list;
- a list of such rows, all of the same length, repeated over the items:
  the k-th item drawn takes row `k % len(rows)`;
- a numpy array with a row of 3 values or more for each item drawn, in the
  order drawn: the k-th item drawn takes row k.

The first 3 values (RGB) are drawn. Any other colour raises `ValueError`
naming its shape, before anything is drawn. That covers fewer than 3
values, a single number, more than 2 dimensions, a numpy array of fewer
rows than items drawn, and a 1-D numpy array (pass one colour as a tuple).

### `UVList`

One entry per UV channel of a mesh.

```python
from cgmath.geometry import UVList

uvs         = UVList([cube_uv.copy()])
uvs[0].name = "map1"
print(len(uvs), uvs["map1"].point_count, uvs.has_holes)
print(uvs.get_minimum_resolution())

uvs.triangulate(cube.get_triangulate_rules())      # same rules as the mesh
print(uvs[0].counts)

uvs = UVList([cube_uv.copy()])
uvs.pack(resolution=128, padding=1, rotations=1)
uvs.merge_seams()
uvs.defrag()
print(len(uvs))
```

---

## `MeshList`

```python
a, b = cube.copy(), cube.copy()
a.name, b.name = "boxA", "boxB"
b.points[:, 0] += 3.0
meshes = MeshList([a, b])

print([m.name for m in meshes], [m.point_count for m in meshes])
meshes.merge()        # weld each mesh in place
print([m.point_count for m in meshes])
```

---

## `camera` and `light` — `CameraData`, `LightData`

A camera and a light are shapes like a mesh: a record of Maya's own
attributes, placed by the transform `parent_uuid` names, looking (a camera)
or shining (a directional or spot light) down that transform's -Z, +Y up.
The defaults are a fresh Maya 2025 camera's and light's (measured): 35 mm
on a 1.41732 by 0.94488 inch film back, horizontal fit, clip planes 0.1 and
10000 cm, orthographic width 10; a white light of intensity 1 with no
decay, a spot's cone 40 degrees. The angle of view is derived as Maya's own
query derives it (neither the camera scale nor the lens squeeze enters it,
measured). `camera_scale` and a spot's `dropoff` are Maya's, which FBX
cannot hold (Maya's own export drops them too), and FBX holds an
orthographic width for an orthographic camera only. A light is a point, a
directional or a spot light: Maya's ambient, area and volume lights are
none of them.

```python
from cgmath.geometry import CameraData, CameraList, LightData, LightList
from cgmath.hierarchy import HierarchyData, TransformData

rig = HierarchyData()
rig.append(TransformData("shotCam", translate=(0.0, 150.0, 400.0), rotate=(-15.0, 0.0, 0.0)))
rig.append(TransformData("key", translate=(200.0, 300.0, 200.0), rotate=(-45.0, 45.0, 0.0)))

camera = CameraData(name="shotShape", focal_length=50.0, parent_uuid=rig["shotCam"].uuid)
print(round(camera.angle_of_view, 3), round(camera.vertical_angle_of_view, 3))  # horizontal, vertical, in degrees
print(camera.transform(rig).name, np.allclose(camera.world_matrix(rig), rig["shotCam"].world_matrix))

key = LightData(name="keyShape", kind="spot", intensity=2.5, decay_rate=2, cone_angle=50.0, penumbra_angle=5.0,
                parent_uuid=rig["key"].uuid)
print(key.decay, (-key.world_matrix(rig)[2, :3]).round(3))  # quadratic, and where it shines

cameras = CameraList([camera, CameraData(name="top", orthographic=True, orthographic_width=500.0)])
lights  = LightList([key, LightData(name="sunShape", kind="directional", intensity=0.5)])
path    = cameras.save(os.path.join(tmp, "cameras.json"))
print(CameraList.load(path) == cameras, [c.film_fit for c in cameras], [x.kind for x in lights])

try:
    LightData(kind="ambient")  # point, directional or spot
except ValueError as error:
    print(error)
```

`cgmath.formats.load_fbx` reads a file's cameras and lights as these, on
their nodes, and `save_fbx(..., cameras=, lights=)` writes them as Maya's
own exporter does: the node turned to FBX's camera and light axes with a
post rotation, the focal length and film back as they are, the orthographic
width over 30 as the ortho zoom, a light's intensity times 100, a spot's
cone and penumbra as the inner and outer angles (the hierarchy cheatsheet's
`ClipList` section, and `formats/_load.py`). The render `Scene` holds its
cameras and lights as these records.

---

## `material` — `MaterialData`

A material is what Maya's lambert and phong shaders hold, on the faces of
one mesh: `color`, `transparency`, `ambient_color`, `incandescence` and
`diffuse`; a phong's `specular_color`, `cosine_power` and `reflectivity`;
the colour map's pixels in `texture`, `(H, W, C)` uint8, uint16 or float32
as given, rows top down, with `texture_file` (the name it came from or goes
to), `uv_set` (None for the mesh's first) and `wrap_u` / `wrap_v` (repeat or
clamp). It names its mesh by `mesh_uuid`, as a skin does, and the faces it
covers in `faces`, None for the whole mesh. The defaults are a fresh Maya
2025 lambert's and phong's (measured): 0.5 grey, diffuse 0.8, specular 0.5
grey, cosine power 20, reflectivity 0.5. `kind` is lambert or phong: Maya's
own FBX export writes a blinn as a phong (its eccentricity converted to the
shininess) and a standardSurface as a bare material, which loads as a
default lambert with a warning. Maya's own default material,
`standardSurface1` on `initialShadingGroup`, is such a bare material:
covering the whole mesh with no map it reads as no material at all, in
silence, the mesh as Maya makes one by hand. Maya's own importer makes
a fresh `standardSurface2` in a new shading group of such a file's
default material, and leaves a mesh holding no material on no shading
group at all (measured on Maya 2025).

A bump2d's map rides along: `normal_map` (pixels as `texture`, reading
the colour map's UV set and wraps), `normal_map_file`, `normal_map_kind`
("tangent" for tangent space normals, "bump" for a bump map) and
`bump_depth` (Maya's bumpDepth). Maya's exporter writes tangent space
normals on FBX's NormalMap slot and a bump map on Bump, object space
normals as a bump map too, the depth as BumpFactor, and its importer keeps
the bump map of a file holding both (measured); `load_fbx` and `save_fbx`
follow. The renderer carries the map and does not shade by it.

Each material has a `uuid` of its own, made when none is given and kept
by a copy: the records of one material on several meshes share it (a
shader on two Maya meshes reads as two records, one a mesh, with one uuid,
and `save_fbx` writes one shader per uuid, so records sharing one agree but
for their faces). `==` leaves `name`, `mesh_uuid` and `uuid` out. A
`MaterialList`, like a `UVList` or a `MorphList`, is a list of any mesh's
records (`mesh_uuid` None, as a file holds them) or of one mesh's alone,
which refuses a record of another mesh.

```python
from cgmath.geometry import MaterialData, MaterialList
from cgmath.hierarchy import generate_uuid

skin           = MaterialData(name="skinLambert", mesh_uuid=cube.uuid, faces=[0, 1, 2], diffuse=0.6, transparency=[0.1, 0.1, 0.1])
pixels         = np.zeros((4, 8, 3), dtype=np.uint8)
pixels[..., 0] = np.linspace(0, 255, 8, dtype=np.uint8)[None, :]  # red along u
pixels[..., 1] = np.linspace(0, 255, 4, dtype=np.uint8)[:, None]  # green along v
skin.texture, skin.texture_file, skin.uv_set = pixels, "grad.png", "map1"
skin.normal_map, skin.normal_map_file, skin.normal_map_kind, skin.bump_depth = pixels[:, :, ::-1].copy(), "bump.png", "bump", 0.7
shiny = MaterialData(name="shinyPhong", mesh_uuid=cube.uuid, faces=[3, 4, 5], kind="phong", color=[0.9, 0.2, 0.1], cosine_power=35.0)
print(skin.textured, shiny.textured, skin.covers(cube), shiny.covers(cube))

materials = MaterialList([skin, shiny])
path      = materials.save(os.path.join(tmp, "materials.npz"))
back      = MaterialList.load(path)
print(back == materials, back[0].texture.dtype, back[0].texture.shape, [m.kind for m in back])
print(back[0].normal_map_kind, back[0].bump_depth, back[0].normal_map.shape, back[1].normal_map)

twin = skin.copy()                                        # the same material, on another mesh
print(twin.uuid == skin.uuid, twin == skin, twin.uuid != shiny.uuid)

mine = MaterialList([skin, shiny], mesh_uuid=cube.uuid)   # a list of one mesh's materials
print(mine.mesh_uuid == cube.uuid, mine == materials)
try:
    mine.append(MaterialData(name="stray", mesh_uuid=generate_uuid()))
except ValueError as error:
    print(str(error)[:48])

try:
    MaterialData(kind="blinn")  # lambert or phong
except ValueError as error:
    print(error)
```

A mesh edit that renumbers faces is called on the mesh's materials as it is
on its UV sets and its skin, so each material covers, of the edited mesh,
what it covered before. On a `MaterialList` the call takes the mesh first
and reaches the records that name it, so the list a file holds for all its
meshes takes it as it is; a `MaterialData` takes the same call without the
mesh where none is needed. A material covering its whole mesh (`faces`
None) still does.

| Mesh edit | On its materials | Order |
|---|---|---|
| `mesh.quadrangulate(rules)` | `materials.quadrangulate(mesh, rules)`; `materials.keep_borders(mesh, rules)` first leaves out the pairs that would merge two triangles of different materials, which `quadrangulate` refuses | either |
| `mesh.triangulate(rules)` | `materials.triangulate(mesh)` | materials first: they read the faces the mesh has |
| `mesh.subdivide(steps, method)` | `materials.subdivide(mesh, steps, method)`: each face's faces made follow it, as many as the method makes (n a pass of Catmull-Clark, fitted or not, `(steps + 1) ** 2` cut, an n-gon n times that); a call the mesh refuses (an n-gon to Catmull-Clark, fitted or not, Bezier or Gregory; `keep_borders` or `keep_edges` with bilinear, Bezier or Gregory; `keep_edges` with `CATMULL_CLARK_FIT`; at `steps` above 0 with `hard_edges=True`, a pair of the mesh's `hard_edges` that is no edge of it) is refused here too, with the mesh's error; `keep_borders`, `keep_edges` and `hard_edges` go with the mesh's, the faces the same whatever they are (they move points, not faces) | materials first, as `skin.subdivide(mesh)` |
| `mesh.delete_faces(faces)` | `materials.delete_faces(mesh, faces)`: a material left with no face leaves the list | either |
| `part = mesh.from_faces(faces)` | `materials.from_faces(mesh, faces, part)`: a new list of new records of the same materials (the same uuids), naming `part` | once `part` has a uuid of its own |
| `part = mesh.from_vertices(vertices)` | `materials.from_vertices(mesh, vertices, part)`, with the same `contained` and `exclude`, or the same subset rules | once `part` has a uuid of its own |
| `mesh.union(*others)` | `materials.union(mesh, *others)`: the others' records move onto `mesh`, their faces after its own; the records of one material become one | materials first |

These seven are every `MeshData` edit that renumbers faces: a test
(`TestAligned` in `_tests/test_material_faces.py`) runs each public method
of `MeshData` and fails when one that renumbers faces has no `MaterialData`
and `MaterialList` method of its name.

```python
grid = cube.copy()                                 # the copy keeps cube's uuid, which skin and shiny name
held = MaterialList([skin.copy(), shiny.copy()])
held.subdivide(grid, 1)                                # before the mesh's
grid.subdivide(1)
print(len(grid.counts), [len(m.faces) for m in held])  # 24 [12, 12]

held.triangulate(grid)
grid.triangulate(grid.get_triangulate_rules())
print(len(grid.counts), [len(m.faces) for m in held])  # 48 [24, 24]

rules = held.keep_borders(grid, grid.get_quadrangulate_rules())        # no quad of two materials
held.quadrangulate(grid, rules)
grid.quadrangulate(rules)
print(sum(len(m.faces) for m in held) == len(grid.counts))             # True

faces     = np.asarray(held[0].faces)
part      = grid.from_faces(faces)
part.uuid = generate_uuid()                        # a part keeps its source's uuid
parts     = held.from_faces(grid, faces, part)
print([m.name for m in parts], parts[0].uuid == skin.uuid, parts[0].mesh_uuid == part.uuid)  # ['skinLambert'] True True
held.delete_faces(grid, faces)
grid.delete_faces(faces)
print([m.name for m in held], len(held[0].faces) == len(grid.counts))                        # ['shinyPhong'] True

both = MaterialList(list(held) + list(parts))      # the two halves put back together
both.union(grid, part)                                                              # before the mesh's
grid.union(part)
print([m.name for m in both], sum(len(m.faces) for m in both) == len(grid.counts))  # ['shinyPhong', 'skinLambert'] True
```

`cgmath.formats.load_fbx` reads a file's materials as these, each on its
mesh with the faces its material element gives it, and `save_fbx(...,
materials=)` writes them as Maya's own exporter does (measured): an
`FbxSurfaceLambert` or `FbxSurfacePhong`, the colour as the diffuse colour
and the diffuse as its factor, the other colours with factors of 1, the
cosine power as the shininess, the reflectivity as the reflection factor;
one material covering the whole mesh as an all-same element, materials
covering faces by polygon (every face covered, or the save refuses); the
texture as an 8 bit PNG embedded in the file (a uint16 or float32 map is
refused: scale it to uint8), feeding the diffuse colour, extracted to a
temporary folder on load. Maya's exporter writes the texture's wrap modes
as repeat and its importer leaves them on whatever the file says, and
writes a textured colour white; a texture on any other slot is left out
with a warning. The render package shades a mesh by its materials: see
`render/README.md`.

---

## File loaders and savers

Module-level readers return `list[(MeshData, UVList)]`; the classmethods pull
a single object out of the file. OBJ is pure python and round-trips here. A
`v` line keeps its x y z and a `vt` line its u v; a trailing `w` or vertex
colour is dropped.

```python
from cgmath.geometry.mesh import load_obj, save_obj

path = os.path.join(tmp, "cube.obj")
save_obj(path, [(cube, UVList([cube_uv]))])

data = load_obj(path)
mesh2, uvs2 = data[0]
print(len(data), type(mesh2).__name__, type(uvs2).__name__, len(uvs2))
assert mesh2 == cube and uvs2[0] == cube_uv

# single-object form
cube.save_obj(path)
assert MeshData.load_obj(path) == cube

# the normals a mesh has go along, a vn line each, every face corner naming its own
shaded = cube.copy()
shaded.set_normals(hard_edge_angle=30.0)
assert MeshData.load(shaded.save(path)) == shaded
```

GLB / FBX / USD need their optional SDKs and a real asset on disk.

<!-- notest -->
```python
from cgmath.geometry.mesh import load, load_fbx, load_glb, load_usd

load("hero.fbx")                            # list[(MeshData, UVList)], reader by file
load_glb("hero.glb", scale_factor=100.0)
load_fbx("hero.fbx")                        # as cgmath.formats.load_fbx reads them
load_usd("hero.usd")

MeshData.load_glb("hero.glb", name="body")  # one mesh; name=None -> first
MeshData.load_fbx("hero.fbx", name="body")  # by the mesh's own name, or its node's
MeshList.load_glb("hero.glb")               # every mesh
UVData.load_fbx("hero.fbx", channel=0)
UVList.load_glb("hero.glb", name="body")    # one mesh's UV channels
```

The FBX routes are slices of one read, `cgmath.formats.load_fbx`: every
mesh in Maya's Y-up and cm, the file's unit converted, its points as the
file holds them on its node, the least normals that shade it as the file
does (none where the file's are the ones Maya derives from the points,
`hard_edges` then holding the edges they break at; the file's
own, one a face corner, where they are authored), its UV sets and skin
naming it by uuid. A mesh's
`parent_uuid` names its node in the hierarchy that read gives (two loads
of one file mint their own uuids); under that node's world matrix,
`points @ W[:3, :3] + W[3, :3]` is where Maya's import puts the mesh, and
`cgmath.render.Scene.placed_meshes` does the placing. Maya's FBXExport
leaves every FbxMesh unnamed, so a mesh goes by its node's name as well as
its own. A node holding a geometric transform, which no field holds, or a
mesh with polygon holes is refused with `ValueError`. The hierarchy
cheatsheet's "Importers and exporters" has the measured axes and units.

<!-- notest -->
```python
from cgmath.hierarchy import HierarchyData

rig   = HierarchyData.load_fbx("hero.fbx")
body  = MeshData.load_fbx("hero.fbx", name="body")
W     = rig["body"].world_matrix
world = body.points @ W[:3, :3] + W[3, :3]  # where Maya's import puts the mesh
```

USD prims round-trip through `from_prim` / `to_prim` on `MeshData`, `UVData`,
`MapData`, `GeomSubsetData`, `MorphData` and `CompactSkinData`.

<!-- notest -->
```python
mesh = MeshData.from_prim(prim)
mesh.to_prim(prim)
```

---

## `map` — `MapData` and `GeomSubsetData`

`MapData` is a sparse per-component scalar map (a painted weight map):
`int32` indices, `float64` values, and a `default_value` of `0.0` for every
component it does not list. `GeomSubsetData` is a component *selection*. Both
carry a `component_type` of `"v"`, `"f"` or `"e"`.

```python
from cgmath.geometry import GeomSubsetData, MapData

weights = MapData(
    name           = "tension",
    indices        = np.array([0, 2, 5]),
    values         = np.array([0.25, 0.5, 1.0]),
    default_value  = 0.0,
    component_type = "v",
)
print(weights.to_dense_array(cube.point_count))  # float64, default_value where unlisted

skin = weights.to_skin_data(cube, influence="jaw")
print(skin.influences, skin.weights.shape)
print(MapData.from_skin_data(skin, name="tension").indices)
```

```python
subset = GeomSubsetData(name="cap", indices=np.array([0, 1, 3, 2]), component_type="v")
print(subset.component_type, subset.indices)

skin = subset.to_skin_data(cube, influence="cap_jnt")
print(skin.weights[:, 0])
print(GeomSubsetData.from_skin_data(skin, name="cap").indices)

faces = GeomSubsetData(name="top", indices=np.array([0]), component_type="f")
print(faces.to_skin_data(cube).weights[:, 0])

islands = subset.split_to_array_by_clusters(cube)
print(len(islands), [i.name for i in islands])
```

Both are `Data`, so the whole serialization surface applies.

```python
assert MapData.from_bytes(weights.to_bytes()) == weights
assert GeomSubsetData.load(subset.save(os.path.join(tmp, "subset.json"))) == subset
```

---

## `morph_target` — `MorphData` and `MorphList`

A morph target is a sparse set of point offsets, `float64` `(N, 3)`, and the
`int32` `indices` they apply to. `indices` defaults to `arange(len(offsets))`,
i.e. the whole mesh, and a saved morph without them loads the same way. It
is a blend shape target as Maya's blendShape holds one: `mesh_uuid` names
the mesh it deforms (as a skin names its), `weight` is Maya's weight (1 the
target reached, default 0), `at` the weight the target is reached at (1 for
a full target, below 1 for an in-between, Maya's inBetween weight; above
0), and `deformer` the blendShape node's name. Targets of one name under
one deformer are one channel, its shapes by `at`. `==` ignores the name,
the mesh and the deformer and compares the weight and `at`; arithmetic
keeps the left shape's fields.

```python
from cgmath.geometry import MorphData, MorphList

bulge = MorphData(
    name    = "bulge",
    indices = np.array([0, 1, 2]),
    offsets = np.array([[0.0, 0.5, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.0]]),
)
print(bulge.size, bulge.magnitudes, bulge.min, bulge.max, bulge.mse)
print(bulge.unit)                       # offsets as unit vectors
print(bulge.is_zero())

dense = MorphData(name="dense", offsets=np.zeros((cube.point_count, 3)))
print(dense.size, dense.is_zero())

smile = MorphData("smile", [[0.0, 0.5, 0.0]], [0], mesh_uuid=cube.uuid, weight=0.3, deformer="faceShapes")
half  = MorphData("smile", [[0.0, 0.2, 0.0]], [0], mesh_uuid=cube.uuid, weight=0.3, at=0.5, deformer="faceShapes")
print(smile.weight, half.at, smile == half, (smile * 2).deformer)   # 0.3 0.5 False faceShapes
try:
    MorphData("flat", [[0.0, 0.0, 0.0]], [0], at=0.0)                # reached above 0
except ValueError as error:
    print(error)
```

### Deriving one from two meshes, and applying it

```python
target = cube.copy()
target.points[0] += [0.0, 1.0, 0.0]

delta = MorphData.from_mesh_data(cube, target, target_name="lift")
print(delta.name, delta.indices, delta.offsets)

mesh = cube.copy()
mesh.apply_morph_target(delta)
assert np.allclose(mesh.points, target.points)
```

### Pruning and sorting

```python
morph = bulge.copy()
morph.prune_offsets(tolerance=0.1)      # drop offsets at or below the threshold
print(morph.indices, morph.size)

morph = bulge.copy()
morph.prune_offsets(tolerance=0.1, neighbors=cube.get_edge_vertex_neighbors())
print(morph.size)                       # keeps a vertex whose neighbour survived

morph = MorphData(name="m", indices=np.array([5, 1, 3]), offsets=np.eye(3))
morph.sort()
print(morph.indices)
```

### Smoothing

`smooth` blurs the offsets over the mesh in place, as `SkinData.smooth` blurs
weights: each pass moves an offset `receptions` of the way to its neighbours'
average. Over every vertex the shape spreads a ring a pass; over the vertices
it moves (`indices=`) it stays where it is and its border softens inward. A
`MorphList` smooths each shape.

```python
neighbors = cube.get_edge_vertex_neighbors()

spread = bulge.copy()
spread.smooth(neighbors, iterations=2, receptions=0.5)
print(bulge.size, "->", spread.size)              # it reaches more vertices

kept = bulge.copy()
kept.smooth(neighbors, indices=kept.indices[kept.magnitudes > 0], iterations=2)
print(set(kept.indices) <= set(bulge.indices))    # True: no new vertex
```

### Arithmetic

`a + b` and `a - b` add or subtract another `MorphData`, merging the two
index sets; names are concatenated on the union of their `_` separated
parts. A number scales the offsets, `a * 2`, `2 * a`, `a / 2`, and three
numbers their x, y and z, `a / [1, 1, 2]`. `0 + a` is a copy of `a` and
`0 - a` is `a * -1`, so `sum()` works. Nothing else has a meaning: a
number added or subtracted (which shifted the indices), a morph times or
over a morph and a number less or over a morph (`5 - a`, `2 / a`) raise
`TypeError` saying what has one; `**` is gone and raises Python's own
`TypeError`.

```python
a = MorphData(name="a", indices=np.array([0, 1]), offsets=np.array([[1., 0, 0], [1., 0, 0]]))
b = MorphData(name="b", indices=np.array([1, 2]), offsets=np.array([[0., 1, 0], [0., 1, 0]]))

print((a + b).name, (a + b).indices, (a + b).offsets)
print((a - b).offsets)
print((a * 2.0).offsets, (2.0 * a).offsets, (a / 2.0).offsets)
print(sum([a, b]).name, sum([a]) is a)  # a_b False: 0 + a is a copy

for refused in (lambda: a + 2, lambda: a * b, lambda: 2 / a, lambda: a ** 2):
    try:
        refused()
    except TypeError as err:
        print(err)  # MorphData + int has no meaning: a MorphData adds or subtracts another MorphData ...
```

### `MorphList`

```python
shapes = MorphList([a.copy(), b.copy(), MorphData(name="z", offsets=np.zeros((3, 3)))])
print(shapes.size, shapes.min, shapes.max, shapes.mse)

shapes.remove_unused()                  # drops all-zero targets
print([s.name for s in shapes])

shapes.prune_offsets(tolerance=0.5)
print(shapes.size)

combined = sum(MorphList([a.copy(), b.copy()]))     # __radd__ makes sum() work
print(combined.name, combined.size)

scaled = MorphList([a.copy(), b.copy()]) * 0.5
print(scaled[0].offsets.max())

# shape by shape: a MorphData to every shape, a list of them one a shape,
# and a number, or a list of numbers one a shape, for * and /
pair = MorphList([a.copy(), b.copy()])
print((pair + a).name, (pair - [a, b]).size)  # ['a', 'b_a'] [2 2]
each = pair * [2.0, 4.0]
assert each / [2.0, 4.0] == pair

# three numbers: a MorphData divides its x, y and z by them, a MorphList of
# three shapes each shape by its own (a list of any other length raises)
ones = MorphData(name="ones", offsets=np.ones((2, 3)))
trio = MorphList([ones.copy(), ones.copy(), ones.copy()])
print((ones / [1.0, 2.0, 4.0]).offsets[0].tolist())              # [1.0, 0.5, 0.25]: x, y and z
print([s.offsets[0, 0].item() for s in trio / [1.0, 2.0, 4.0]])  # [1.0, 0.5, 0.25]: shape by shape
```

### Through FBX

`cgmath.formats.load_fbx` reads a file's blend shape targets as these, mesh
by mesh, each on its mesh with its deformer, weight and `at`, the offsets
the shape's points less the mesh's at the points that differ, and
`save_fbx(..., morphs=)` writes them as Maya's own exporter does
(measured): one `FbxBlendShape` a mesh named after the deformer (None as
"blendShape"), a channel "deformer.name" a target name (Maya's import
strips the prefix) with DeformPercent = weight × 100, a shape a target over
every point, in-betweens first by `at` with full weights at × 100; Maya's
import rebuilds the blendShape node, its aliases, weights and in-betweens.
A weight keyed over a take is read at the active take's first frame with a
warning; a target's normals are lost both ways; two deformer names on one
mesh are refused, since Maya's import deforms a mesh by its last blend
shape deformer alone (measured).

---

## `skin_weights` — `SkinData`, `SkinList`, `CompactSkinData`

`SkinData.weights` is dense `(V, I)`; `influences` is the matching list of
joint names. Valid means every row sums to 1 and the widths agree.

```python
from cgmath.geometry import CompactSkinData, SkinData, SkinList

skin = SkinData(
    name="cube_skin",
    weights=np.array([
        [1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.5, 0.5, 0.0], [0.2, 0.8, 0.0],
        [0.0, 0.9, 0.1], [0.0, 0.5, 0.5], [0.0, 0.2, 0.8], [0.0, 0.0, 1.0],
    ]),
    influences=["root", "spine", "head"],
)
print(skin.size, skin.valid, skin.counts)  # counts = influences per vertex
print(skin.index("spine"), "head" in skin)
print(skin.get_influences("*a*"))          # fnmatch
print(skin.get_influences("HEAD", exact=False))
print(skin.rank(["head", "root"]))         # names -> column ids
```

### Cleanup

```python
s = skin.copy()
s.weights *= 0.5
print(s.valid)
s.normalize()
print(s.valid)

s = skin.copy()
s.prune(0.3)                                       # zero anything smaller, renormalise
print(s.counts.max(), s.valid)
s = skin.copy()
s.prune(0.3, optimize=True)                        # also drop emptied influences
print(s.influences)

s = skin.copy()
s.round(2)
print(s.weights[1], s.valid)

s = skin.copy()
s.sort()                                           # influences alphabetical
print(s.influences)

s = skin.copy()
print(s.get_max_influences(), s.get_indices_over_max(1))
s.set_max_influences(1)
print(s.get_max_influences(), s.valid)
```

### Editing the influence list

```python
s = skin.copy()
s.append("tail", weight=0.0)
s.insert(1, "neck", weight=0.0)
s.extend(["jaw", "tongue"])
print(s.influences, s.valid)

s.remove("tongue", optimize=False)
s.remove_unused()                                  # drop influences with no weight
print(s.influences, s.valid)

s = skin.copy()
s.transfer_influences(["spine"], ["root", "head"], weighted=True)
print(s.weights[2], s.valid)
```

### Combining and slicing

```python
other = SkinData(
    weights    = np.array([[1.0, 0.0], [0.0, 1.0]]),
    influences = ["tail", "root"],
)
merged = skin + other                              # concatenates vertices
print(merged.size, merged.influences, merged.valid)
assert other.influences == ["tail", "root"]        # + and += leave other as it was

head = merged[: skin.size]                         # slicing keeps all influences
print(head.size, head.influences)
print(merged[np.arange(2)].size)

a2, b2 = skin.copy(), other.copy()
SkinData.conform(a2, b2)       # align influence lists in place
print(a2.influences == b2.influences)
print(a2.is_equivalent(skin))  # the same weights on the influences both hold, in the same order
```

### Smoothing over mesh topology

```python
neighbors = cube.get_edge_vertex_neighbors()

s = skin.copy()
s.smooth(neighbors, iterations=2, receptions=0.5, contributions=1.0)
print(s.valid)

s            = skin.copy()
s.weights[3] = 0.0                                 # a hole to fill
s.inpaint(neighbors, indices=np.array([3]), iterations=4)
print(np.round(s.weights[3], 3))

s = skin.copy()
s.subdivide(cube.copy(), steps=1)                  # Catmull-Clark, matches mesh.subdivide
print(s.size)
```

### Following the mesh's edits

A skin holds one row a point of its mesh and no faces, so a mesh edit that
renumbers points is called on the skin with the mesh first, as the mesh is
before the edit: each row then weighs the point it weighed, wherever the
edit put that point. On a `SkinList` the same calls reach the skin that
names the mesh.

| Mesh edit | On its skin | Order |
|---|---|---|
| `mesh.subdivide(steps, method)` | `skin.subdivide(mesh, steps, method)`: a weight has no normal to curve by, so `BILINEAR`, `BEZIER` and `GREGORY` all blend the weights as the bilinear patch blends the points; `hard_edges` goes with the mesh's, False by default there too, and with `hard_edges=True` Catmull-Clark keeps the mesh's hard edges sharp, as the mesh does; `CATMULL_CLARK_FIT` blends them as `CATMULL_CLARK` does (the fit moves the points, not the weights) | skin first |
| `mesh.delete_faces(faces, exclude)` | `skin.delete_faces(mesh, faces, exclude)`: the rows of the points no face is left using go | skin first |
| `mesh.detach_faces(indices)` | `skin.detach_faces(mesh, indices)` | skin first |
| `part = mesh.from_faces(faces, exclude)` | `skin.from_faces(mesh, faces, exclude, mesh_uuid=part.uuid)`: a new skin of the same influences | either |
| `part = mesh.from_vertices(vertices, ...)` | `skin.from_vertices(mesh, vertices, contained, exclude, mesh_uuid=part.uuid)` | either |
| `mesh.union(*others)` | `skin.union(*their_skins)`: their rows after its own, influences matched by name; on a list, `skins.union(mesh, *others)` | either |
| `mesh.triangulate(...)`, `mesh.quadrangulate(...)` | none: the points stay | |

These six are every `MeshData` edit that renumbers points: a test
(`TestAligned` in `_tests/test_skin_points.py`) runs each public method of
`MeshData` and fails when one that renumbers points has no method of its
name on `SkinData`, `SkinList`, `MorphData` and `MorphList`.

A blend shape target holds an offset a point, so `MorphData` and
`MorphList` take the same six calls, with the mesh first:
`morphs.subdivide(mesh, steps, method)`, `hard_edges` with the mesh's, False by default there too (the subdivided mesh moved by the
target is the moved mesh subdivided: Catmull-Clark and bilinear subdivide
the offsets as they do the points; Bezier's patches curve by the normals the
target turns, and `CATMULL_CLARK_FIT` finds its points from the points
given, so their offsets are the moved mesh subdivided less the mesh
subdivided, and reach the points around the ones it moves), `delete_faces`,
`detach_faces`, `from_faces`,
`from_vertices`, and `morphs.union(mesh, *others)`, which moves the
others' targets onto the mesh and makes one target of those of one name.
A target left as it was after such an edit moves the points of those
numbers in the edited mesh: nothing in a target says which mesh it was
made for.

```python
box, s    = cube.copy(), skin.copy()
part      = box.from_faces([0, 1])
part.uuid = generate_uuid()                        # a part keeps its source's uuid
half      = s.from_faces(box, [0, 1], mesh_uuid=part.uuid)
print(len(half.weights) == len(part.points), half.influences == s.influences)  # True True

s.delete_faces(box, [0, 1])                                                    # before the mesh's
box.delete_faces([0, 1])
s.detach_faces(box)                                                            # before the mesh's
box.detach_faces()
print(len(s.weights) == len(box.points))                                       # True

s.union(half)                                                                  # the part's rows after its own
box.union(part)
print(len(s.weights) == len(box.points))                                       # True
```

### Symmetry

Mirroring is name driven. `patterns` is a `{"positive": [...], "negative": [...]}`
pair of fnmatch globs that picks the two sides; `Patterns` ships the usual rig
conventions and a fresh `SkinData` starts on `Patterns.DEFAULT` (`l_*` / `r_*`).
`axis` and `pivot` say where the mesh's mirror plane is.

```python
from cgmath.geometry.skin_weights import Patterns

sym = SkinData(name="sym", weights=np.zeros((8, 3)),
               influences=["root", "l_arm", "r_arm"])
left                  = cube.points[:, 0] < 0
sym.weights[left, 1]  = 1.0
sym.weights[~left, 2] = 1.0

print(sym.patterns, sym.positive_patterns, sym.negative_patterns)
print(Patterns.DEFAULT, Patterns.SHORT, Patterns.STYLE2)

mapping, positive, negative, rest = sym.get_symmetry_map()
print(mapping, positive, negative, rest)                    # column -> mirrored column, then the sides
print(sym.symmetrical(cube))                                # every influence has a partner
print(sym.get_asymmetric_weights(cube, axis=0, pivot=0.0))  # [] -- nothing to fix
```

Break one side and mirror it back. `side=-1.0` copies the negative half onto
the positive half; `side=1.0` goes the other way.

```python
broken            = sym.copy()
broken.weights[1] = [1.0, 0.0, 0.0]
print(broken.get_asymmetric_weights(cube, axis=0, pivot=0.0))   # [0 1]
print(broken.fix_symmetry(cube, axis=0, pivot=0.0, side=-1.0))
print(broken.get_asymmetric_weights(cube, axis=0, pivot=0.0), broken.weights[1])
```

`patterns` is settable, so a rig with a different naming style just swaps it.

```python
s          = sym.copy()
s.patterns = Patterns.SHORT                  # '*_l_*' / '*_r_*'
print(s.positive_patterns, s.negative_patterns)
```

A pickled `SkinData` stores its weights as their nonzero entries, and keeps
its name and patterns. npz and json save the weights dense.

```python
import pickle

back = pickle.loads(pickle.dumps(s))
print(back.name, back.patterns == Patterns.SHORT, back == s)
```

### `CompactSkinData`

Top-k storage: `max_influences` per vertex, flat `influence_indices` and
`weights`. Smaller on disk, and what USD/`SkinWeights` prims want.

```python
compact = skin.to_compact_skin_data()
print(compact.max_influences, compact.influence_indices.shape, compact.weights.shape)
print(compact.valid)
compact.round(3)
print(compact.to_skin_data().is_equivalent(skin))

manual = CompactSkinData(
    max_influences    = 2,
    influence_indices = np.array([0, 1, 0, 1]),
    weights           = np.array([0.3, 0.7, 0.5, 0.5]),
    influences        = ["root", "head"],
)
print(manual.valid, manual.to_skin_data().weights)
```

### `SkinList`

```python
s1, s2 = skin.copy(), skin.copy()
s1.name, s2.name = "bodySkin", "headSkin"
skins = SkinList([s1, s2])

print([s.name for s in skins], skins["headSkin"].size)
print([s.name for s in skins.match("body*")])
skins.transfer_influences(["head"], ["spine"])     # applies to every element
print(skins[0].valid)

path = skins.save(os.path.join(tmp, "skins.npz"))
assert SkinList.load(path) == skins
```

Skin *deformation* (LBS / DQS) lives in `cgmath.geometry.deform.SkinDeformData`.

FBX and GLB skin readers need their SDKs and an asset.

<!-- notest -->
```python
from cgmath.geometry.skin_weights import load, load_fbx, load_glb
from cgmath.hierarchy import load_fbx as load_rig

skins = load_fbx("hero.fbx")  # SkinList, each skin named after its mesh
skins = load("hero.glb")      # reader by file
body  = skins["body"]         # or skins.get("body", None)
SkinData.load_fbx("hero.fbx", name="body")
SkinData.load_glb("hero.glb")

# namespaces: strip the rig first, then its skins (influences go with the name)
rig = load_rig("hero.fbx")
rig.strip_namespace()
skins.strip_namespace()
```

---

## `pack` — UV island packing

Rasterized bitmap skyline packer. Rearranges UV shells inside `[0, 1]²` to
kill dead space. Typical utilisation goes 40-60% → 85-95%. A column-profile
skyline lets irregular island bottoms nestle into gaps, worth another 5-15%
over rectangular skyline packing.

### The ergonomic entry point: `UVData.pack`

```python
def quad_island(origin, size=0.4):
    ox, oy = origin
    return np.array([
        [ox, oy], [ox + size, oy], [ox + size, oy + size], [ox, oy + size],
    ])


islands = [quad_island((0.0, 0.0), 0.5),
           quad_island((3.0, 3.0), 0.3),
           quad_island((6.0, 0.0), 0.2)]

scattered = UVData(
    points  = np.vstack(islands),
    indices = np.arange(4 * len(islands), dtype=np.int32),
    counts  = np.full(len(islands), 4, dtype=np.int32),
)
print(len(scattered.shell_faces), scattered.points.max(axis=0))  # 3 islands, far outside [0,1]

scattered.pack()                                                 # in place
print(scattered.points.min(axis=0), scattered.points.max(axis=0))
assert scattered.points.min() >= -1e-7 and scattered.points.max() <= 1 + 1e-7
```

### The free function

`UVData.pack` forwards to it — reach for the function when you already hold
the module.

```python
from cgmath.geometry.pack import pack_islands

again = UVData(
    points  = np.vstack(islands),
    indices = np.arange(4 * len(islands), dtype=np.int32),
    counts  = np.full(len(islands), 4, dtype=np.int32),
)
pack_islands(again, resolution=1024, padding=2, rotations=4)
assert np.allclose(again.points, scattered.points)
```

### Parameters

| Arg | Default | Meaning |
|---|---|---|
| `resolution` | `1024` | Rasterisation pixels per UV unit. Higher = tighter, slower. |
| `padding` | `2` | Pixel gutter dilated around each island before placement. |
| `rotations` | `4` | Rotation candidates tried in `[0°, 180°)`. `1` disables rotation. |

```python
tight = UVData(points=np.vstack(islands),
               indices=np.arange(4 * len(islands), dtype=np.int32),
               counts=np.full(len(islands), 4, dtype=np.int32))
tight.pack(resolution=2048, padding=0, rotations=1)
assert tight.points.max() <= 1 + 1e-7
```

### Degenerate inputs are no-ops

```python
single = UVData(points=quad_island((5.0, 5.0), 2.0),
                indices=np.arange(4, dtype=np.int32),
                counts=np.array([4], dtype=np.int32))
single.pack()                            # one island -> just normalize()
assert single.points.max() <= 1 + 1e-7

empty = UVData(points=np.empty((0, 2)),
               indices=np.array([], dtype=int),
               counts=np.array([], dtype=int))
empty.pack()                             # no faces -> returns immediately
assert empty.face_count == 0
```

Packing preserves topology and each island's internal proportions — only a
rigid rotation plus one global uniform scale is applied.

---

## `bspline` — curves

### Build a curve

```python
from cgmath.geometry import NurbsCurveData

cvs = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 2.0, 0.0],
    [3.0, 2.0, 0.0],
    [4.0, 0.0, 0.0],
    [6.0, 1.0, 0.0],
])

curve = NurbsCurveData(points=cvs, degree=3, periodic=False)

print(curve.count)      # 5 control points
print(curve.degree)     # 3
print(curve.max_param)  # count - degree == 2 for an open curve
print(curve.cv.shape)   # (5, 3) — periodic curves wrap `degree` extra CVs
print(curve.kv)         # unpadded knot vector (Maya convention, m + n - 1)
print(curve.geometry)   # index of each CV into `points`
```

`points` is `float64` `(N, D)`, with `D` free (3 in practice), and `knots`,
when given, is `float64` `(K,)`. A value of another shape raises `ValueError`;
an empty one such as `[]` becomes the default's `(0, 3)`.

```python
print(NurbsCurveData(points=[]).points.shape)  # (0, 3), an empty cubic for fit()

try:
    NurbsCurveData(points=np.zeros(4))
except ValueError as err:
    print(err)  # NurbsCurveData.points must have shape (N, D), got (4,)
```

### Evaluate: points and tangents

```python
u = np.linspace(0, curve.max_param, 7)
points, tangents = curve.compute(u)
print(points.shape, tangents.shape)      # (7, 3) (7, 3)

# scalar u collapses the leading axis
p, t = curve.compute(1.0)
print(p.shape, t.shape)                  # (3,) (3,)

# same result, numba-only fast path
points_fast, _ = curve.compute_fast(u)
assert np.allclose(points, points_fast)
```

### Open curves extrapolate outside the domain

```python
# u < 0 or u > max_param extends linearly along the endpoint tangent
p_before, _ = curve.compute(-0.25)
p_after, _ = curve.compute(curve.max_param + 0.25)
print(np.round(p_before, 3), np.round(p_after, 3))
```

### Periodic (closed) curves

```python
ring = NurbsCurveData(points=cvs, degree=3, periodic=True)
print(ring.max_param)  # == count for a periodic curve
print(ring.cv.shape)   # (5 + degree, 3) — first `degree` CVs wrapped

# u wraps automatically
a, _ = ring.compute(0.0)
b, _ = ring.compute(float(ring.max_param))
assert np.allclose(a, b)
```

### Weights — rational curves

`weights` holds one value per control point, each above zero; None is every
weight at 1. A control point pulls a weighted curve by its weight, which
makes a conic exact. `points` stay the control points themselves, not
multiplied by their weights, as Maya's cvs and an fbx file hold them.

```python
arc_points = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
quarter    = NurbsCurveData(points=arc_points, degree=2, weights=[1.0, np.sqrt(0.5), 1.0])

on_arc, _ = quarter.compute(np.linspace(0.0, 1.0, 5))
print(np.linalg.norm(on_arc, axis=1).round(12))  # [1. 1. 1. 1. 1.]: a quarter circle of radius 1
print(quarter.get_length(fast=False))            # 1.5707963267948966, pi / 2
print(quarter.basis(0.5).round(4))               # [[0.2929 0.4142 0.2929]]: the shares sum to 1

plain = NurbsCurveData(points=arc_points, degree=2)
print(np.linalg.norm(plain.compute(0.5)[0]).round(4))  # 1.0607: without weights, a parabola off the circle

found = quarter.sample(np.array([[2.0, 2.0, 0.0]]))
print(found.points.round(4), found.params.round(4))  # [[0.7071 0.7071 0.    ]] [0.5]
```

The middle weight is the cosine of half the arc's angle. The weights are
checked on first use: one per control point, finite, above zero. `fit()`
and `rebuild()` with arguments raise `ValueError` on a curve holding
weights.

### `open()` / `close()` flip the topology in place

```python
ring.open()
print(ring.periodic, ring.max_param)  # False 2   (count - degree)
ring.close()
print(ring.periodic, ring.max_param)  # True 5    (count)
```

### `from_edit_points()` / `fit()` — a curve through points

`NurbsCurveData.from_edit_points(points)` builds the curve Maya's EP Curve
Tool builds, which is also the spline IK curve `ikHandle` builds with
`simplifyCurve=False`. Each point becomes an edit point, the spans are
spaced by the distance between the points (kept in `knots`), and an open
curve gets `points + degree - 1` control points. Those distances are the
curve's parameters, as in Maya: `kv` is Maya's knots and `domain` its
`knotDomain`. Knots given by hand are checked on first use: finite, never
decreasing, a range longer than zero, and no value repeated more than
`degree` times (the curve would come apart there); others raise
`ValueError`.

`fit()` does the same to an existing curve, in place, and returns each
point's `u`: in order, each on its own stretch of the curve. On a smooth
chain `sample()` finds the same values, but it searches the whole curve, so
on a tight fold or a point the chain passes twice it can pick another
stretch. `NurbsCurveData()` is an empty cubic, ready to fit.

`count` picks the control point count: `None` (default) keeps the curve's
own (an empty curve takes Maya's), `-1` takes Maya's, an int sets it. More
than Maya's give the same curve with knots inserted; fewer still pass
through every point while there is one control point per point, and are a
best fit below that, the ends always on the first and last point. On a best
fit each point's `u` is its closest spot on the curve between its
neighbours' `u`.

```python
joints = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 2.0, 0.0],
    [1.5, 5.0, 0.5],
    [3.0, 7.0, 1.0],
    [5.0, 8.0, 1.0],
])

chain = NurbsCurveData.from_edit_points(joints)
print(chain.count)            # 7 == len(joints) + degree - 1
print(np.round(chain.kv, 3))  # Maya's knots: the distance along the joints
print(chain.domain)           # (0.0, 10.10...): the parameter range

# fit() refits in place and returns each joint's u: its distance along the chain
u = chain.fit(joints)
print(np.round(u, 3))  # [ 0.  2.236  5.318  7.868 10.104]

# the curve passes through the joints at u, each joint on its knot
p, _ = chain.compute(u)
assert np.allclose(p, joints)
assert np.all(np.isin(u, chain.kv))

# a curve keeps its count: more CVs give the same curve, fewer a best fit
dense = NurbsCurveData(points=np.zeros((12, 3)))
dense.fit(joints)
print(dense.count)                    # 12
dense.fit(joints, count=-1)           # Maya's count
print(dense.count)                    # 7
dense.fit(joints, count=4, degree=2)  # any count and degree
print(dense.count, dense.degree)      # 4 2

# closed curves get one control point per point
loop = NurbsCurveData.from_edit_points(joints, periodic=True)
print(loop.count)  # 5

# knots in Maya's layout (MFnNurbsCurve.knots()) load as they are
same = NurbsCurveData(points=chain.points, knots=chain.kv)
assert same == chain
```

### Stacked end control points — `collapse`

Two or more control points at the same position on an end of an open
curve leave it no tangent there: `k` stacked CVs zero derivatives `1` to
`k - 1`. A stacked end replaces Maya's "no bend at the end" rule there, so
that end differs from Maya's curve. Cubic pairs need no extra control
point, a triple one more. `fit()` and `rebuild()` take
`collapse=(start, end)`, each `0` or `2` to `degree`; `None` (default)
keeps the stacks `get_collapsed_points()` finds at the ends, and `(0, 0)`
removes them. Stacked CVs come out exactly equal. Closed curves have no
ends to stack.

```python
spine = NurbsCurveData.from_edit_points(joints, collapse=(2, 2))
print(spine.count)                   # 7: pairs cost nothing on a cubic
print(spine.get_collapsed_points())  # [[0, 1], [5, 6]]
assert np.allclose(spine.compute(0.0)[1], 0.0)  # no tangent at the start

raised = joints + [0.0, 1.0, 0.0]
u      = spine.fit(raised)           # a refit keeps the count and the pairs
print(spine.get_collapsed_points())  # [[0, 1], [5, 6]]
assert np.allclose(spine.compute(u)[0], raised)

spine.fit(joints, collapse=(3, 0), count=-1)
print(spine.count)                   # 8: a triple needs one more

# stacking applies to control points: a repeated edit point raises
try:
    NurbsCurveData.from_edit_points(np.vstack([joints[:1], joints]))
except ValueError as error:
    print(error)  # ...points 0 and 1 share a position; ...pass collapse=(2, 0) instead

# every run of neighbouring CVs within tol, anywhere on the curve
print(NurbsCurveData(points=[[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]]).get_collapsed_points())
# [[0, 1]]
```

### `rebuild()` — a new count, degree or stacks, same shape

`rebuild(count=None, degree=None, collapse=None, knots="best")` refits the
curve to itself and returns the largest distance it moved. It keeps the
parameter range (`domain`) and the end points. More control points at the
same degree are exact (knots inserted). Otherwise `knots="best"` keeps the
closest of three knot placements (evenly spaced, following the current
spacing, denser where the curve bends) and `knots="even"` spaces them
evenly. Called bare it changes nothing and refreshes the caches. It isn't
Maya's `rebuildCurve`.

```python
spine = NurbsCurveData.from_edit_points(joints, collapse=(2, 2))
print(spine.rebuild(count=12) < 1e-12)  # True: more CVs, the same shape
print(spine.get_collapsed_points())     # [[0, 1], [10, 11]]: stacks kept

moved = spine.rebuild(count=5)          # fewer CVs: closest shape
print(round(moved, 3))  # how far it moved
print(spine.domain)     # (0.0, 10.10...): same range

flat = NurbsCurveData.from_edit_points(joints)
flat.rebuild(count=6, knots="even")  # evenly spaced knots, same range
print(np.round(np.diff(np.unique(flat.kv)), 3))

flat.rebuild(degree=5, count=8)      # a new degree
print(flat.degree, flat.count)       # 5 8
```

### Arc length

```python
print(curve.length)                  # fast sampled approximation
print(curve.total_length)            # cached when uniform=True
print(curve.get_length(fast=False))  # precise scipy quad integration
print(curve.get_length(fast=True, samples=500))
```

### `uniform=True` — arc-length parameterization

With `uniform=False` (default) `u` runs `[min_param, max_param]`: the
knots' own range, or `[0, spans]` without `knots`. With `uniform=True` `u`
runs `[0, 1]` and equal steps in `u` are equal steps *along the curve*.

```python
arc  = NurbsCurveData(points=cvs.copy(), degree=3, periodic=False, uniform=True)

even = arc.compute(np.linspace(0, 1, 9))[0]
seg  = np.linalg.norm(np.diff(even, axis=0), axis=1)
print(np.round(seg, 4))                   # near-identical segment lengths
```

### `registered=True` — align `u=0` with `points[0]`

Only meaningful on periodic curves: it shifts the parameter origin to the
curve point nearest `points[0]`.

```python
plain = NurbsCurveData(points=cvs, degree=3, periodic=True)
reg   = NurbsCurveData(points=cvs, degree=3, periodic=True, registered=True)

print(np.round(plain.compute(0.0)[0], 3))  # not at points[0]
print(np.round(reg.compute(0.0)[0], 3))    # close to points[0]
```

### Control point parameters

One u per CV, in order: each CV's closest spot on the curve between its
neighbours' u. The values never decrease, but neighbours can share one (two
CVs in one spot, or a CV whose own closest spot lies past its neighbour's).

```python
print(np.round(curve.control_point_params, 4))  # one u per CV, never decreasing
print(np.round(ring.control_point_params, 4))   # count + 1, last closes the loop
```

### Basis functions

`basis(u)` returns the per-control-point weights — multiply any per-CV
attribute stream by it to interpolate that attribute along the curve.

```python
b = curve.basis(np.linspace(0, curve.max_param, 5))
print(b.shape)                     # (5, n_cv)
print(np.round(b.sum(axis=1), 6))  # partition of unity → all 1.0

# reconstruct positions straight from the basis
assert np.allclose(b @ curve.cv, curve.compute(np.linspace(0, curve.max_param, 5))[0])

# collapse=True folds the wrapped CVs back onto the originals (periodic only)
print(ring.basis(np.array([0.5]), collapse=True).shape)   # (1, 5)
```

### Closest point projection — `sample()`

`sample()` returns each query's exact closest spot on the whole curve: on a
tight fold, a coil or past an open end it never settles for a stretch that
only looks closest. A query exactly as close to two spots gets the smaller
`u`: an open curve's ends are measured exactly where `compute()` puts them,
so they tie exactly when it says they do, while other spots are found to
within rounding, so two mirror images go to whichever comes out closer.
There is nothing to tune, and `use_numba=False` runs the same search, then
evaluates the result with scipy. The curve's size does not matter (scaled by
1e160 or 1e-170 it gives the same `u`); a query some 1e150 times the curve's
largest coordinate out raises `ValueError`.

```python
queries = np.array([[0.0, 3.0, 0.0], [3.0, -1.0, 0.0], [6.0, 3.0, 0.0]])
sd      = curve.sample(queries)

print(sd.points.shape)         # (3, 3) closest point on the curve
print(sd.tangents.shape)       # (3, 3) tangent there
print(np.round(sd.distances, 4))
print(np.round(sd.params, 4))  # u of each projection, in user space
print(sd.basis.shape)          # (3, n_cv)
```

`sample()` also accepts anything with a `.points` attribute:

```python
sd_mesh = curve.sample(cube)
print(sd_mesh.points.shape)      # (8, 3) — one projection per cube vertex
```

### `CurveSampleData.compute()` — transfer per-CV values to the samples

```python
colors = np.array([
    [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
    [0.0, 1.0, 1.0], [0.0, 0.0, 1.0],
])
print(np.round(sd.compute(colors), 3))
print(np.round(sd(colors), 3))       # __call__ is an alias for compute()

sd2           = sd.copy()                      # deep copy of every array
sd2.points[0] = 0.0
assert not np.allclose(sd.points[0], sd2.points[0])
```

### Smoothing control points

```python
noisy = NurbsCurveData(
    points=cvs + np.array([[0, 0.4, 0], [0, -0.4, 0], [0, 0.4, 0],
                           [0, -0.4, 0], [0, 0.4, 0]]),
    degree   = 3,
    periodic = False,
)
noisy.smooth(n=1, polyorder=1, lock_endpoints=True)
print(np.round(noisy.points, 3))
```

### Invalidating caches after editing control points

`points` is stored by reference (a `float64` array is kept as given), so an
in-place edit leaves the cached knot vector, scipy spline and arc-length table
stale. A field set anew (`curve.points = cv`, `curve.degree = 2`, a surface's
fields too) drops what it leaves stale by itself: only an edit inside an array
needs one of the calls below.

```python
curve.points[0] = [-1.0, 0.0, 0.0]
curve.invalidate()               # lazy: rebuilds on next access
print(np.round(curve.compute(0.0)[0], 3))

curve.points[0] = [0.0, 0.0, 0.0]
curve.rebuild()                  # eager: bare, it rebuilds everything now
print(np.round(curve.compute(0.0)[0], 3))

arc.points[-1] = [7.0, 1.0, 0.0]
arc.rebuild_arc_length_table()   # spline + arc-length table only
print(round(arc.total_length, 4))
```

### Pure-scipy evaluation

```python
scipy_curve = NurbsCurveData(points=cvs, degree=3, periodic=False, use_numba=False)
assert np.allclose(scipy_curve.compute(u)[0], curve.compute(u)[0])
```

---

## `bspline_patch` — surfaces

### Build a patch from a control grid

Control points are a `float64` `(nu, nv, dims)` grid — a *tensor product*
surface, so every parameter, degree and periodic flag comes in a `_u` / `_v`
pair. Points that are not a 3-d array raise `ValueError`.

```python
from cgmath.geometry import NurbsSurfaceData

gx, gy = np.meshgrid(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5), indexing="ij")
grid = np.stack([gx, gy, 0.35 * (gx**2 - gy**2)], axis=-1)   # a saddle

patch = NurbsSurfaceData(
    points=grid,
    degree_u=3, degree_v=3,
    periodic_u=False, periodic_v=False,
)

print(patch.count_u, patch.count_v)          # 5 5
print(patch.max_param_u, patch.max_param_v)  # 2 2
print(patch.cv.shape)                        # (5, 5, 3)
print(patch.kv_u.shape, patch.kv_v.shape)
```

### Knots — `knots_u` / `knots_v`, Maya's layout

A Maya surface's knots load as they are: `MFnNurbsSurface.knotsInU()` and
`knotsInV()`, the layout `kv_u` / `kv_v` give back (count + degree - 1
values on an open direction, count + 2 * degree - 1 on a periodic one,
count without the periodic wrap). Each takes the same checks and meaning as
`NurbsCurveData.knots`: its range is that direction's parameter range, Maya's
`knotDomainInU` / `knotDomainInV`, so a `(u, v)` names the same point here
and in Maya, tangents are derivatives with respect to it, and `sample()` and
`raycast()` give parameters in it. A periodic direction rebuilds the knots
outside its range from the ones inside, so the seam stays smooth.
`open_u()` / `close_u()` (`_v`) drop that direction's knots.

No value may repeat more than the direction's degree times, so a degree-1
direction's knots, its rows' parameters, must increase (a repeated one
raises `ValueError`). There, as on any knot where a direction is only C0,
the tangent is the span above's. Maya's `getDerivativesAtParam` gives
either span's there: the side of its previous query (the span below's along
an ascending sweep). A knot repeated `degree` times in a direction of degree
2 or more creases the patch, and `sample()` searches each smooth piece
between such creases on its own, so a closest point on a crease is exact.

```python
sheet = NurbsSurfaceData(
    points     = grid,                                 # the 5 x 5 saddle above
    degree_u   = 3,
    degree_v   = 1,
    periodic_u = False,
    periodic_v = False,
    knots_u    = [0.0, 0.0, 0.0, 1.2, 3.0, 3.0, 3.0],  # knotsInU()
    knots_v    = [0.0, 0.5, 2.0, 2.5, 4.0],            # knotsInV(): one per row
)
print(sheet.domain_u, sheet.domain_v)  # (0.0, 3.0) (0.0, 4.0): knotDomainInU / InV
print(sheet.kv_v)                      # [0.  0.5 2.  2.5 4. ]
p, du, dv = sheet.compute(1.2, 2.0)    # the point on a knot line of each direction
```

`knots_u` and `knots_v` are the last fields, after `arc_length_samples`,
and each is saved only when set; `==` compares them (the same control points
on other knots are another surface).

### Evaluate: positions and partial derivatives

```python
uu  = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
vv  = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

pts = patch.evaluate(uu, vv)                 # positions only, fastest
print(pts.shape)                             # (5, 3)

pts, du, dv = patch.compute(uu, vv)          # + dS/du and dS/dv
print(du.shape, dv.shape)                    # (5, 3) (5, 3)

normals = np.cross(du, dv)
normals /= np.linalg.norm(normals, axis=1, keepdims=True)
print(np.round(normals[2], 3))

# compute_fast() is the numba-only variant of compute()
p2, _, _ = patch.compute_fast(uu, vv)
assert np.allclose(pts, p2)

# scalars work too
print(np.round(patch.evaluate(1.0, 1.0), 3))
```

### Sampling a full (u, v) grid

```python
n = 12
ug, vg = np.meshgrid(
    np.linspace(0, patch.max_param_u, n),
    np.linspace(0, patch.max_param_v, n),
    indexing="ij",
)
surface = patch.evaluate(ug.ravel(), vg.ravel()).reshape(n, n, 3)
print(surface.shape)
```

### Basis functions

```python
b = patch.basis(uu, vv)
print(b.shape)                     # (5, count_u * count_v) — flattened
print(np.round(b.sum(axis=1), 6))  # partition of unity

flat_cv = patch.cv.reshape(-1, 3)
assert np.allclose(b @ flat_cv, patch.evaluate(uu, vv))
```

### Closest point projection — `sample()`

Each query's closest point on the patch: its edges and corners, the knot
lines a degree-1 patch folds on (a row repeated within roundoff makes a
span of no width, one more such line), the creases of knots repeated
`degree` times (each smooth piece between them searched on its own),
poles (an edge collapsed to one
point as on a sphere, or nearly, as a small hole or a tapered tip) and a
patch collapsed onto a curve (every row the same) included. The 8 samples of a
coarse grid nearest to a query (`initial_samples` per control point per
direction) seed a Newton search that only takes steps that come closer,
so no result is farther than its nearest grid sample.
Where another part of the patch comes nearly as close (a patch folded back
onto itself, say), all 8 can sit on that part: a larger `initial_samples`
finds the closest point.

```python
queries = np.array([[0.0, 0.0, 2.0], [1.0, -1.0, -1.5], [-1.5, 1.5, 0.5]])
ps      = patch.sample(queries)

print(ps.points.shape)          # (3, 3)
print(ps.params.shape)          # (3, 2) → [:, 0] = u, [:, 1] = v
print(ps.tangents.shape)        # (3, 2, 3) → [:, 0] = dS/du, [:, 1] = dS/dv
print(np.round(ps.distances, 4))
print(np.round(ps.normals, 3))  # cross(dS/du, dS/dv), normalized; None on a 2-D patch
print(ps.basis.shape)           # (3, count_u * count_v)
```

`PatchSampleData.compute()` takes a `(nu, nv, d)` or `(nu*nv, d)` value grid:

```python
heat = np.linspace(0.0, 1.0, patch.count_u * patch.count_v).reshape(
    patch.count_u, patch.count_v, 1
)
print(np.round(ps.compute(heat).ravel(), 3))
print(np.round(ps(heat).ravel(), 3))       # __call__ alias
ps_copy = ps.copy()
```

### Raycast — `raycast()`

```python
origins    = np.array([[0.0, 0.0, 3.0], [1.0, 1.0, 3.0], [9.0, 9.0, 3.0]])
directions = np.array([[0.0, 0.0, -1.0]] * 3)

rc = patch.raycast(origins, directions)
print(rc.hit)                     # [ True  True False]
print(np.round(rc.distances, 4))  # ray t at hits, NaN at misses
print(np.round(rc.params[rc.hit], 4))
print(np.round(rc.normals[rc.hit], 3))
print(rc.occluded)                # True where the ray faces into the surface
print(rc.points.shape)            # misses fall back to the ray origin
```

A single direction vector is tiled across all origins, and `twosided=False`
rejects back-face hits:

```python
rc_one = patch.raycast(origins, np.array([0.0, 0.0, -1.0]))
print(rc_one.hit)

rc_front = patch.raycast(origins, np.array([0.0, 0.0, -1.0]), twosided=False)
print(rc_front.hit)
```

`raycast` also accepts a `MeshData` as origins; with `directions=None` it uses
that mesh's vertex normals:

```python
rc_mesh = patch.raycast(cube)
print(rc_mesh.hit.shape)            # (8,) — one ray per cube vertex
print(rc_mesh.compute(heat).shape)  # (8, 1) — attribute lookup at hits
```

### Lengths and area

```python
print(round(patch.length_u, 4), round(patch.length_v, 4))
print(round(patch.get_length_u(fast=False), 4))    # scipy quad, precise
print(round(patch.total_length_u, 4), round(patch.total_length_v, 4))
```

`get_area()` works each direction by its own rule: composite Simpson's
rule on an open direction, odd count or even, and the trapezoid rule around
a periodic one. `area` is `get_area()` with the default `samples=51`;
fewer than 2 `samples` raise `ValueError`.

```python
print(round(patch.area, 4))                  # samples=51
print(round(patch.get_area(samples=50), 4))  # an even count is as accurate
print(round(patch.get_area(samples=201), 4))
```

### Control point parameters, per direction

```python
cp_u, cp_v = patch.control_point_params
print(np.round(cp_u, 4))
print(np.round(cp_v, 4))
```

### Periodic directions — a tube

```python
theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
rings = []
for z in np.linspace(-1, 1, 4):
    rings.append(np.stack([np.cos(theta), np.sin(theta), np.full_like(theta, z)], -1))
tube_cv = np.stack(rings, axis=0)          # (4, 8, 3) → u = along, v = around

tube = NurbsSurfaceData(
    points=tube_cv,
    degree_u=2, degree_v=3,
    periodic_u=False, periodic_v=True,
)
print(tube.max_param_u, tube.max_param_v)  # 2 8
print(tube.cv.shape)                       # (4, 8 + degree_v, 3)

# v wraps
assert np.allclose(tube.evaluate(1.0, 0.0), tube.evaluate(1.0, float(tube.max_param_v)))
```

### Flipping periodicity per direction

```python
tube.open_v()
print(tube.periodic_v, tube.max_param_v)
tube.close_v()
print(tube.periodic_v, tube.max_param_v)
tube.close_u(); tube.open_u()
```

### Arc-length (`uniform_*`) and registration

```python
uni = NurbsSurfaceData(
    points=grid,
    degree_u=3, degree_v=3,
    periodic_u=False, periodic_v=False,
    uniform_u=True, uniform_v=True,
)
print(np.round(uni.evaluate(np.array([0.0, 0.5, 1.0]), np.array([0.5, 0.5, 0.5])), 3))

reg = NurbsSurfaceData(
    points=tube_cv,
    degree_u=2, degree_v=3,
    periodic_u=False, periodic_v=True,
    registered_v=True,
)
print(np.round(tube.evaluate(1.0, 0.0), 3))  # v=0 lands wherever the knots fall
print(np.round(reg.evaluate(1.0, 0.0), 3))   # v=0 now sits under tube_cv[:, 0]
print(np.round(tube_cv[1, 0], 3))
```

### Weights — rational surfaces

`weights` is a `(U, V)` grid, one value per control point, laid out as
`points`; None is every weight at 1.

```python
wall = NurbsSurfaceData(
    points=np.stack([arc_points, arc_points + [0.0, 0.0, 2.0]], axis=1),  # the arc along u, 2 high along v
    degree_u=2, degree_v=1,
    periodic_u=False, periodic_v=False,
    weights=np.stack([quarter.weights, quarter.weights], axis=1),
)
print(wall.evaluate(0.5, 0.5).round(4))     # [0.7071 0.7071 1.    ]: on a cylinder of radius 1
print(round(wall.get_area(samples=51), 6))  # 3.141593: a quarter of the cylinder's 4 * pi
print(wall.get_length_u(fast=False))        # 1.5707963267948966
```

Evaluation, `basis`, lengths, area and `control_point_params` follow the
weights. `sample()` and `raycast()` raise `ValueError` on a surface holding
them.

### Smoothing and cache control

```python
bumpy = NurbsSurfaceData(
    points=grid + np.random.default_rng(0).normal(0, 0.05, grid.shape),
    degree_u=3, degree_v=3,
    periodic_u=False, periodic_v=False,
)
bumpy.smooth(n_u=1, n_v=1, polyorder=2)  # new points; the caches rebuild on next use

bumpy.points[0, 0] = [-2.0, -2.0, 1.0]
bumpy.invalidate()                # lazy rebuild
print(np.round(bumpy.evaluate(0.0, 0.0), 3))
bumpy.rebuild()                   # eager rebuild
bumpy.rebuild_arc_length_table()  # spline + arc-length tables only
```

---

## `_bilinear_surface` — quad-aware surface queries

Every quad in this library is treated as a **bilinear (saddle) patch**, not
as two triangles. `MeshData.sample()`, `MeshData.raycast()` and
`MeshData.area` are the friendly wrappers; the functions below are the
engine underneath, and take raw `points` / `geometry` arrays.

### `integrate()` — true bilinear face areas

```python
from cgmath.geometry._bilinear_surface import integrate

quad = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
geom = np.array([[0, 1, 2, 3]])
print(integrate(quad, geom, samples=100))          # [1.] — one area per face

# a warped (saddle) quad has more area than the flat one
warped       = quad.copy()
warped[2, 2] = 0.5
print(integrate(warped, geom, samples=100))                            # [1.079...]

print(integrate(quad, geom, samples=100, method="gauss"))
print(np.round(integrate(cube.points, cube.geometry, samples=20), 4))  # per-face
```

Triangles are accepted (padded to quads internally); n-gons raise:

```python
tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
print(integrate(tri, np.array([[0, 1, 2]]), samples=100))   # [0.5]

try:
    integrate(np.zeros((5, 3)), np.array([[0, 1, 2, 3, 4]]))
except ValueError as e:
    print(e)                                                 # "ngons detected"
```

### `sample()` — closest point on the quad surface

```python
from cgmath.geometry._bilinear_surface import sample

queries = np.array([
    [0.0, 0.0, 1.5],       # outside, above the +Z face
    [0.6, 0.0, 0.0],       # just outside the +X face
    [0.0, 0.2, 0.0],       # inside the cube
])
sd = sample(queries, cube.points, cube.geometry)

print(np.round(sd.projections, 4))  # closest point on the surface
print(np.round(sd.distances, 4))    # distance to it
print(sd.indices)                   # winning face index per query
print(np.round(sd.uvs, 4))          # bilinear (u, v) inside that face
print(np.round(sd.weights, 4))      # the 4 corner weights, sum to 1
print(sd.geometry)                  # the 4 corner vertex indices
```

The answer is the face's true closest point, not the nearest local one: its
corners, its edges and the points inside where the distance stops changing are
all solved for, so a twisted quad or a folded UV face is answered exactly, at
any scale. A query on a vertex, closer than `perfect_match_tolerance` (a
millionth) of the shortest edge of the faces around it, gets that vertex at its
real distance. A vertex no face uses is never matched, even a copy of a corner
stored before it, so it changes no answer; its queries get the surface's
closest point like any other:

```python
sd_v = sample(np.array([[0.5, 0.5, 0.5 + 1e-8]]), cube.points, cube.geometry)
print(sd_v.projections, sd_v.distances.round(10))  # [[0.5 0.5 0.5]] [1.e-08]
```

Results are `float64` whatever the query dtype, with `int32` `indices` and
`geometry` and `bool` masks. `geometry` is always `(N, 4)`, `-1` padded for
a triangle.

```python
print(sd.projections.dtype, sd.indices.dtype, sd.occluded.dtype)  # float64 int32 bool

tri_sd = sample(np.array([[0.2, 0.2, 1.0]], dtype=np.float32), tri, np.array([[0, 1, 2]]))
print(tri_sd.distances.dtype, tri_sd.geometry)  # float64 [[ 0  1  2 -1]]
```

Pass vertex normals to get interpolated normals, at unit length (a blend of
no length stays zero), and an inside/outside test:

```python
normals = cube.get_vertex_normals()
sd      = sample(queries, cube.points, cube.geometry, normals=normals)
print(np.round(sd.normals, 3))
print(sd.occluded)                     # [False False  True] — True == inside
```

Or pass `corner_normals=`, `(faces, 4 or more, 3)`: each face's own normal
at each of its corners, a triangle's fourth its third. A query's normal then
blends its own face's, at unit length, and `occluded` follows it; this is
how `MeshData.sample()` and `raycast()` keep a normal from leaning across a
mesh's `hard_edges`. `raycast()` takes it too:

```python
corners = np.repeat(cube.get_face_normals()[:, None], 4, axis=1)  # every edge hard
sd_flat = sample(queries, cube.points, cube.geometry, corner_normals=corners)
print(np.round(sd_flat.normals, 3))  # [[0. 0. 1.] [1. 0. 0.] [0. 1. 0.]]: each query its face's own
print(sd_flat.occluded)              # [False False  True]
```

`surface_normals=` switches from flat bilinear patches to PN-Quad bicubic
Bézier patches — slower, but curves the patch to match the vertex normals.
Their closest point is Newton's from two starts, the boundary curves and
corners checked, and `iteration_count` / `iteration_tolerance` stop it as they
stop the bilinear solve:

```python
sd_bezier = sample(
    queries, cube.points, cube.geometry,
    normals=normals, surface_normals=normals,
)
print(np.round(sd_bezier.distances, 4))
```

### `BilinearSampleData.compute()` — transfer any per-vertex attribute

```python
attr = cube.points * 10.0                # any (V, k) stream
print(np.round(sd.compute(attr), 3))
print(np.round(sd(attr), 3))             # __call__ alias
```

### `BilinearSampleData.remap()` — collapse per-UV-point samples to per-vertex

`remap()` expects **one sample per UV point** of `dst_uv` and returns **one
sample per vertex** of `dst_mesh` — the UV split that landed closest wins.
`.geometry` comes back re-keyed to `src_mesh.geometry`.

```python
uv_to_vert                  = np.zeros(cube_uv.points.shape[0], dtype=int)
uv_to_vert[cube_uv.indices] = cube.indices
uv_queries                  = cube.points[uv_to_vert] * 1.2         # one query per UV point

sd_uv = sample(uv_queries, cube.points, cube.geometry, normals=normals)
print(sd_uv.distances.shape)          # (14,) — one per UV point

remapped = sd_uv.remap(cube, cube, cube_uv)
print(remapped.distances.shape)  # (8,) — one per mesh vertex
print(remapped.geometry.shape)   # (8, 4) — re-keyed to src_mesh.geometry
```

### `raycast()` — rays against bilinear / Bézier patches

```python
from cgmath.geometry._bilinear_surface import raycast

origins    = np.array([[0.0, 0.0, 2.0], [0.25, 0.25, 2.0], [5.0, 5.0, 2.0]])
directions = np.array([[0.0, 0.0, -1.0]] * 3)

rc = raycast(cube.points, cube.points, cube.geometry, origins, directions,
             normals=normals)
print(rc.hit)                     # [ True  True False]
print(np.round(rc.distances, 4))  # ray t; NaN at misses
print(rc.indices)                 # hit face index, -1 for misses
print(np.round(rc.uvs[rc.hit], 4))
print(np.round(rc.normals[rc.hit], 3))
print(rc.occluded)                # ray entering the surface front-face
print(np.round(rc.compute(attr)[rc.hit], 3))
```

```python
# forward_only=False also casts backwards and keeps the closer hit
rc_both = raycast(cube.points, cube.points, cube.geometry, origins, directions,
                  normals=normals, forward_only=False)
print(rc_both.hit)

# twosided=False rejects back-face hits
rc_front = raycast(cube.points, cube.points, cube.geometry, origins, directions,
                   normals=normals, twosided=False)
print(rc_front.hit)

# surface_normals=... uses PN-Quad bicubic Bézier patches
rc_bezier = raycast(cube.points, cube.points, cube.geometry, origins, directions,
                    normals=normals, surface_normals=normals)
print(rc_bezier.hit)
```

### The `MeshData` wrappers

```python
print(np.round(cube.sample(queries).distances, 4))
print(np.round(cube.sample(queries, method="bezier").distances, 4))
print(cube.raycast(origins, directions).hit)
print(np.round(cube.area, 4))                  # sum of integrate() over all faces
print(np.round(cube.get_face_areas(), 4))
```

---

## `sdf` — signed distance fields, functional API

An SDF is just a `float` array sampled on a regular grid: negative inside
the shape, positive outside, zero on the surface. Build the grid, evaluate
primitives on it, combine with `min`/`max` CSG, then polygonise.

### Grid + primitive + mesh, end to end

```python
from cgmath.geometry.sdf import (
    dual_marching_cubes, eval_sphere, make_grid,
)

shape  = (32, 32, 32)
bounds = (np.array([-2.0, -2.0, -2.0]), np.array([2.0, 2.0, 2.0]))
X, Y, Z, origin, spacing = make_grid(shape, bounds)
print(X.shape, np.round(origin, 3), np.round(spacing, 4))

field = eval_sphere(X, Y, Z, radius=1.0)
print(field.shape, round(float(field.min()), 3), round(float(field.max()), 3))

mesh = dual_marching_cubes(field, iso_value=0.0,
                           grid_origin=origin, grid_spacing=spacing,
                           name="sphere")
print(mesh.point_count, mesh.face_count, mesh.name)
print(np.all(mesh.counts == 4))     # dual marching cubes is quad-only
```

### The primitive evaluators

```python
from cgmath.geometry.sdf import eval_box, eval_cylinder

box = eval_box(X, Y, Z, half_extents=np.array([0.8, 0.4, 0.6]))
cyl = eval_cylinder(X, Y, Z, radius=0.5, height=1.5, axis=1)   # 0=X, 1=Y, 2=Z
print(round(float(box.min()), 3), round(float(cyl.min()), 3))
```

### `transform_points()` — place a primitive in the world

Primitives are always evaluated at the origin. To move one, transform the
*grid* by the inverse of what you want the shape to do.

```python
from cgmath.geometry.sdf import transform_points

Xt, Yt, Zt = transform_points(
    X, Y, Z,
    translation = np.array([0.5, 0.0, 0.0]),
    rotation    = np.array([30.0, 0.0, 0.0]),  # euler degrees, XYZ order
    scale       = 1.0,                         # scalar (exact) or (3,) (approximate)
)
fin = eval_box(Xt, Yt, Zt, half_extents=np.array([0.15, 1.0, 0.15]))
print(round(float(fin.min()), 3))
```

### CSG

```python
from cgmath.geometry.sdf import (
    sdf_difference, sdf_intersection, sdf_smooth_difference,
    sdf_smooth_intersection, sdf_smooth_union, sdf_union,
)

a = eval_sphere(X, Y, Z, radius=1.0)
b = fin

print(round(float(sdf_union(a, b).min()), 4))         # min(a, b)
print(round(float(sdf_intersection(a, b).min()), 4))  # max(a, b)
print(round(float(sdf_difference(a, b).min()), 4))    # max(a, -b)

# smooth variants fillet the seam; k is the blend radius
print(round(float(sdf_smooth_union(a, b, k=0.25).min()), 4))
print(round(float(sdf_smooth_intersection(a, b, k=0.25).min()), 4))
print(round(float(sdf_smooth_difference(a, b, k=0.25).min()), 4))
```

```python
combined = sdf_smooth_union(a, b, k=0.2)
blob     = dual_marching_cubes(combined, grid_origin=origin, grid_spacing=spacing)
print(blob.point_count, blob.face_count, blob.valid)
```

### Ready-made test fields

`sphere_sdf` / `box_sdf` / `cylinder_sdf` build the grid *and* the field in
one call, returning `(field, grid_origin, grid_spacing)` ready for
`dual_marching_cubes`.

```python
from cgmath.geometry.sdf import box_sdf, cylinder_sdf, sphere_sdf

f, o, s = sphere_sdf((32, 32, 32), radius=1.0)
print(dual_marching_cubes(f, grid_origin=o, grid_spacing=s).point_count)

f, o, s = box_sdf((32, 32, 32), half_extents=np.array([0.5, 0.3, 0.4]))
print(dual_marching_cubes(f, grid_origin=o, grid_spacing=s).point_count)

f, o, s = cylinder_sdf((32, 32, 32), radius=0.4, height=1.2, axis=1,
                       bounds=(np.array([-1.0] * 3), np.array([1.0] * 3)))
print(dual_marching_cubes(f, grid_origin=o, grid_spacing=s).point_count)
```

### `iso_value` — offset the surface

```python
shell = dual_marching_cubes(a, iso_value=0.25,
                            grid_origin=origin, grid_spacing=spacing)
print(shell.point_count)              # a sphere inflated by 0.25
```

---

## `sdf` — signed distance fields, OOP API

`SDFSphere`, `SDFBox` and `SDFCylinder` subclass `TransformData`, so they
carry the whole Maya-style `translate` / `rotate` / `scale` surface. A
`DMCField` collects them into a CSG stack and lazily polygonises it.

### Primitives are transforms

```python
from cgmath.geometry.sdf import SDFBox, SDFCylinder, SDFSphere

sphere = SDFSphere(radius=1.0, name="dome")
box    = SDFBox(half_extents=[0.15, 1.0, 0.15], name="fin")
cyl    = SDFCylinder(radius=0.3, height=3.0, axis=1, name="hole")

box.translate = [0.5, 0.0, 0.0]
box.rotate    = [30.0, 0.0, 0.0]            # euler degrees
sphere.scale  = [1.0, 0.6, 1.0]

print(sphere.name, sphere.radius, np.round(sphere.scale, 3))
print(np.round(box.translate, 3), np.round(box.rotate, 3))
print(box.half_extents, cyl.radius, cyl.height, cyl.axis)
print(np.round(box.world_matrix, 3))
```

The settings are saved fields, so they survive `copy()`, pickling and `save()`.
`radius` and `height` are stored as floats, `half_extents` as `float64` `(3,)`,
and `axis` must be 0, 1 or 2 (X, Y, Z).

```python
spare = SDFCylinder.load(cyl.save(os.path.join(tmp, "hole.json")))
print(spare.radius, spare.height, spare.axis)  # 0.3 3.0 1

try:
    SDFCylinder(axis=3)
except ValueError as err:
    print(err)  # a cylinder axis is 0 (X), 1 (Y) or 2 (Z), not 3
```

### `bounding_box()`, `evaluate()` and `sample()`

`evaluate()` reads *local* coordinates (the primitive at the origin);
`sample()` reads *world* coordinates and applies the transform for you.

```python
lo, hi = box.bounding_box()
print(np.round(lo, 3), np.round(hi, 3))

print(round(float(sphere.evaluate(X, Y, Z).min()), 4))  # local, ignores scale
print(round(float(sphere.sample(X, Y, Z).min()), 4))    # world, honours SRT
```

A primitive saves `shear` with its other channels and does not evaluate
it: `sample()` and `bounding_box()` ignore it, as they ignore
`rotate_axis`, `joint_orient` and parents. The constructors take no
`shear`: set the property.

### `DMCField` — CSG stack with a lazy mesh

`resolution` is *subdivisions per world unit*; bounds are auto-derived from
the primitives' bounding boxes plus 10% padding.

```python
from cgmath.geometry.sdf import DMCField

field = DMCField(resolution=12, name="widget")
field.add(SDFSphere(radius=1.0, name="body"))
field.add(box, smoothing=0.15)  # smoothing > 0 → smooth union
field.subtract(cyl)             # boolean difference

print([p.name for p in field.primitives])
print(field.resolution, field.iso_value, field.name)
print(np.round(field.position, 3))

mesh = field.mesh_data                   # computed here, then cached
print(mesh.point_count, mesh.face_count, mesh.valid)
```

`add` / `subtract` / `intersect` / `remove` all return the field, so they chain:

```python
chained = (
    DMCField(resolution=10, name="chained")
    .add(SDFSphere(radius=1.0))
    .intersect(SDFBox(half_extents=[0.7, 0.7, 0.7]))
    .subtract(SDFCylinder(radius=0.3, height=3.0))
)
print(chained.mesh_data.point_count)
```

The stack itself is a list of private `CSGNode(primitive, operation, smoothing)`
records; `field.primitives` is the public view of it and `CSGOp` names the four
operations `add` / `intersect` / `subtract` can record.

```python
from cgmath.geometry.sdf import CSGOp

print([e.value for e in CSGOp])
```

### The mesh is lazy — edit a primitive and just read it again

```python
before             = field.mesh_data
sphere_body        = field.primitives[0]
sphere_body.radius = 1.4              # marks the field dirty
after              = field.mesh_data  # recomputed automatically
print(before.point_count, after.point_count)

assert field.mesh_data is after          # nothing changed → cache hit

sphere_body.translate = [0.0, 0.25, 0.0]  # moving it marks the field dirty too
print(field.mesh_data is after)           # False -- recomputed
```

Every mutating knob invalidates the cache: primitive `radius` /
`half_extents` / `height` / `axis`, any change to its transform (`translate`
/ `rotate` / `scale` and the rest), and the field's `resolution` /
`position` / `iso_value` / `name`. A copy of a primitive starts detached
from the field, so editing it leaves the field alone.

```python
field.resolution = 8
field.iso_value  = 0.05
field.position   = [0.0, 0.25, 0.0]
print(field.mesh_data.point_count)
```

### `remove()` and export

```python
field.remove(cyl)
print([p.name for p in field.primitives])

path = os.path.join(tmp, "widget.obj")
field.to_obj(path)
print(os.path.exists(path))
```

An empty field yields an empty mesh rather than raising:

```python
print(DMCField().mesh_data.point_count)   # 0
```

---

## `_cdt` — constrained Delaunay triangulation

N-gons (faces with 5+ vertices) cannot be fanned safely: a naive fan spills
outside concave faces and ignores holes. `_cdt` runs a **constrained
Delaunay triangulation** instead — scipy Delaunay, then Sloan constraint
insertion so every boundary edge survives, then edge flips to restore the
Delaunay property, a Maya-compatible cocircular tiebreak, and a flood fill
that deletes triangles outside the outline or inside a hole. A flip needs a
point inside the circle by more than a relative `1e-9`, so cocircular points
(a regular polygon's) never flip on rounding noise.

You rarely call it directly: `MeshData.get_triangulate_rules()` routes every
n-gon face through it and stashes the result in `TriangulateRules.ngon_tris`.

### Through `MeshData`

```python
pent = MeshData(
    points=np.array([
        [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0],
        [1.0, 0.6, 0.0],                       # concave notch
        [0.0, 2.0, 0.0],
    ]),
    indices = np.array([0, 1, 2, 3, 4]),
    counts  = np.array([5]),
    name    = "pentagon",
)
print(pent.ngons)                              # 1 — one n-gon face

rules = pent.get_triangulate_rules()
print(rules.ngon_tris)    # {0: (T, 3) local indices}

pent.triangulate(rules)
print(pent.face_count, np.all(pent.counts == 3))
print(pent.points.shape)  # no new points added
```

### Calling `triangulate_ngon()` directly

Returns **local** indices into `face_vertices + holes`, so the same result
can be reused for the matching UV face.

```python
from cgmath.geometry._cdt import triangulate_ngon

pts = np.array([
    [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0],
    [1.0, 0.6, 0.0], [0.0, 2.0, 0.0],
])
tris = triangulate_ngon(pts, [0, 1, 2, 3, 4])
print(tris)                    # (3, 3) local indices
print(tris.shape[0] == 5 - 2)  # n - 2 triangles, no holes
```

With a hole boundary, the count becomes `n_outer + n_hole` triangles:

```python
outer = [0, 1, 2, 3]
hole  = [4, 5, 6, 7]
pts = np.array([
    [0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [0.0, 3.0, 0.0],
    [1.0, 1.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [2.0, 1.0, 0.0],
])
tris = triangulate_ngon(pts, outer, [hole])
print(tris.shape)                              # (8, 3)
```

### The helpers

```python
from cgmath.geometry._cdt import flatten_3d_to_2d, get_boundary_edges

print(sorted(get_boundary_edges([0, 1, 2, 3])))

tilted = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
pts_2d, axis_u, axis_v, origin_3d = flatten_3d_to_2d(tilted)
print(pts_2d.shape, np.round(axis_u, 3), np.round(axis_v, 3), np.round(origin_3d, 3))
```

---

## `resample` — `MeshDataResampler`

One object that transfers every mesh-dependent data type from a source
topology onto a destination topology.

```python
from cgmath.geometry.resample import MeshDataResampler, ResampleMode

resampler = MeshDataResampler(src_grid, dst_grid)
resampler.src_mesh, resampler.dst_mesh          # what it was built with
resampler.src_uv, resampler.dst_uv              # None here
```

### Modes

| `ResampleMode` | Correspondence | Needs |
|---|---|---|
| `SPATIAL` | closest point on the source surface | nothing |
| `UV` | matching UV coordinates | `src_uv` + `dst_uv` |
| `ROBUST_BILINEAR` | closest-surface + Laplacian inpaint, quad-native | nothing |

Each enum *value* is the options dataclass for that mode:

```python
print(ResampleMode.SPATIAL.value.__name__)          # SpatialSkinTransferOptions
print(ResampleMode.UV.value.__name__)               # UVSkinTransferOptions
print(ResampleMode.ROBUST_BILINEAR.value.__name__)  # RobustBilinearSkinTransferOptions
print([m.name for m in ResampleMode])
```

### Sample data is computed once and cached

```python
sample = resampler.spatial_sample_data           # == get_sample_data(ResampleMode.SPATIAL)
assert resampler.spatial_sample_data is sample   # cached by (mode, method)

print(sample.projections.shape)  # (dst points, 3) closest point on the source
print(sample.distances.shape)    # (dst points,)  distance to that point
print(sample.weights.shape)      # (dst points, 4) patch weights
print(sample.geometry.shape)     # (dst points, 4) source vertex ids, -1 padded
print(sample.normals.shape)      # (dst points, 3) source normal at the projection
```

Calling it interpolates any per-source-vertex array onto the target:

```python
transferred = sample(src_grid.points)            # -> (dst points, 3)
assert transferred.shape == (dst_grid.point_count, 3)
```

### UV mode

Needs a `UVData` on both sides. `MeshData.to_uvdata` makes a throwaway planar
projection.

```python
src_uv = src_grid.to_uvdata(axis="z")
dst_uv = dst_grid.to_uvdata(axis="z")

uv_resampler = MeshDataResampler(src_grid, dst_grid, src_uv=src_uv, dst_uv=dst_uv)
uv_resampler.uv_sample_data.projections.shape    # UV projections are 2-D!

try:
    MeshDataResampler(src_grid, dst_grid).uv_sample_data
except RuntimeError as err:
    print(err)                                   # "UV data not supplied."
```

### `resample_mesh`

Push the source mesh's *shape* onto the destination *topology*.

```python
warped        = src_grid.copy()
warped.points = warped.points + np.array([0.0, 0.0, 0.3])

out = resampler.resample_mesh(warped, mode=ResampleMode.SPATIAL)
assert out.point_count == dst_grid.point_count   # destination topology
assert np.allclose(out.points[:, 2], 0.3)        # source shape
```

`maintain_offset` keeps each destination vertex at its original signed
standoff from the source surface; `orient_offset` recomputes the offset
direction from `mesh_data`'s normals instead of reusing the cached ones.

```python
floating         = quad_grid(7, 7, spacing=4.0 / 6.0, z=0.5)
offset_resampler = MeshDataResampler(src_grid, floating)

glued = offset_resampler.resample_mesh(maintain_offset=False)
kept  = offset_resampler.resample_mesh(maintain_offset=True, orient_offset=True)
print(glued.points[:, 2].mean(), kept.points[:, 2].mean())   # 0.0 vs 0.5
```

`maintain_offset` is rejected in UV mode — UV sample data has 2-D projections
and no normals to offset along.

```python
try:
    uv_resampler.resample_mesh(mode=ResampleMode.UV, maintain_offset=True)
except ValueError as err:
    print(err)
```

`raycast=True` (SPATIAL mode) finds each destination vertex's spot where a ray
along its normal hits the source, instead of at its closest point; a ray that
misses takes the closest point. `forward_only=False` (the default) also casts
backward and keeps the closer hit, `twosided=False` rejects back faces.
`resample_skin_weights` and `resample_morph_target` take the same three
arguments; UV mode refuses them.

```python
leaning = quad_grid(3, 3, spacing=1.0, z=1.0)
pts     = leaning.points.copy()
pts[:, 2] += 0.5 * pts[:, 0]                 # leans over the source
leaning.points = pts

rays    = MeshDataResampler(src_grid, leaning)
closest = rays.resample_mesh()              # straight down
hit     = rays.resample_mesh(raycast=True)  # along each normal
print(np.abs(hit.points - closest.points).max())  # > 0
```

### `SampleMethod` — BILINEAR vs BEZIER vs GREGORY

`BILINEAR` treats each quad as a flat patch; `BEZIER` fits a PN-Quad bicubic
patch using the vertex normals, which is more accurate on curved surfaces.
`GREGORY` fits a Gregory patch on the same edge curves: use it when the
patches must join with no crease, as two Bezier patches meet at an angle
along the edge they share. Every `method=` of the resampler takes it where
it takes `BEZIER`.

```python
from cgmath.geometry.mesh import SampleMethod

bowed        = quad_grid(5, 5, spacing=1.0)
pts          = bowed.points.copy()
pts[:, 2]    = 0.4 * np.sin(np.pi * pts[:, 0] / 4.0)
bowed.points = pts

curved = MeshDataResampler(bowed, quad_grid(9, 9, spacing=0.5))
flat   = curved.resample_mesh(method=SampleMethod.BILINEAR)
smooth = curved.resample_mesh(method=SampleMethod.BEZIER)
print(np.abs(flat.points - smooth.points).max())     # > 0 on a curved source
joined = curved.resample_mesh(method=SampleMethod.GREGORY)
print(np.abs(joined.points - smooth.points).max() < np.abs(flat.points - smooth.points).max())   # True: close to BEZIER
```

### `resample_morph_target`

```python
from cgmath.geometry import MorphData

offsets     = np.zeros_like(src_grid.points)
offsets[12] = [0.0, 0.0, 1.0]                       # poke one vertex
blink       = MorphData(name="poke", offsets=offsets, indices=np.arange(src_grid.point_count))

moved = resampler.resample_morph_target(blink, mode=ResampleMode.SPATIAL)
print(type(moved).__name__, moved.offsets.shape, moved.indices.size)
```

Pass a `MeshData` instead of a `MorphData` (same topology as the source) and
you get a posed `MeshData` back:

```python
posed_src        = src_grid.copy()
posed_src.points = posed_src.points + offsets
posed_dst        = resampler.resample_morph_target(posed_src, mode=ResampleMode.SPATIAL)
print(type(posed_dst).__name__, posed_dst.point_count)
```

`tolerance` / `use_neighbors` control the offset pruning done on the result.
`ROBUST_BILINEAR` is not supported for morph targets:

```python
try:
    resampler.resample_morph_target(blink, mode=ResampleMode.ROBUST_BILINEAR)
except NotImplementedError as err:
    print(err)
```

`method=SampleMethod.BEZIER` reads the offsets off curved patches, in
`SPATIAL` and `UV` mode alike: the posed source's PN-quad surface minus the
rest source's, the two surfaces `resample_mesh(method=BEZIER)` builds.

```python
lift          = np.zeros_like(bowed.points)
lift[12, 2]   = 0.5                              # raise the middle vertex
bump          = MorphData(name="bump", offsets=lift, indices=np.arange(bowed.point_count))
raised        = bowed.copy()
raised.points = bowed.points + lift

out                = curved.resample_morph_target(bump, method=SampleMethod.BEZIER)
dense              = np.zeros((curved.dst_mesh.point_count, 3))
dense[out.indices] = out.offsets

moved = curved.resample_mesh(raised, method=SampleMethod.BEZIER).points
rest  = curved.resample_mesh(method=SampleMethod.BEZIER).points
assert np.allclose(dense, moved - rest)

# in UV mode too: BILINEAR and BEZIER differ
flat_poke   = uv_resampler.resample_morph_target(blink, mode=ResampleMode.UV, method="bilinear")
curved_poke = uv_resampler.resample_morph_target(blink, mode=ResampleMode.UV, method="bezier")
print(flat_poke.offsets[:, 2].sum(), curved_poke.offsets[:, 2].sum())
```

### `resample_skin_weights`

```python
from cgmath.geometry import SkinData

x         = src_grid.points[:, 0]
t         = (x - x.min()) / (x.max() - x.min())
ramp_skin = SkinData(weights=np.column_stack([1.0 - t, t]), influences=["a", "b"])

dst_skin  = resampler.resample_skin_weights(ramp_skin, mode=ResampleMode.SPATIAL)
print(dst_skin.weights.shape, dst_skin.influences)
assert np.allclose(dst_skin.weights.sum(axis=1), 1.0)
```

Pass `options` to cap influences (and to feed the robust algorithm):

```python
from cgmath.geometry.resample import SpatialSkinTransferOptions

capped = resampler.resample_skin_weights(
    ramp_skin, mode=ResampleMode.SPATIAL, options=SpatialSkinTransferOptions(max_influences=1)
)
print(capped.get_max_influences())               # 1
```

Each mode takes its own options class — `ResampleMode.UV` pairs with
`UVSkinTransferOptions`:

```python
from cgmath.geometry.resample import UVSkinTransferOptions

uv_capped = uv_resampler.resample_skin_weights(
    ramp_skin, mode=ResampleMode.UV, options=UVSkinTransferOptions(max_influences=1)
)
print(uv_capped.get_max_influences())            # 1
```

`SampleMethod.BEZIER` and `SampleMethod.GREGORY` move the `SPATIAL` and
`ROBUST_BILINEAR` lookups onto the source's curved surface. UV mode refuses
them, for skins and for `resample_map`: the UV lookup is flat, and weights
carry no normals to curve a patch with, so either would give the BILINEAR
result.

```python
try:
    uv_resampler.resample_skin_weights(ramp_skin, mode=ResampleMode.UV, method="bezier")
except ValueError as err:
    print(err)
```

`CompactSkinData` in, `CompactSkinData` out:

```python
compact = resampler.resample_skin_weights(ramp_skin.to_compact_skin_data())
print(type(compact).__name__, compact.max_influences)
```

### `resample_map` — `MapData` and `GeomSubsetData`

A map's value at a destination point is the blend of the source values by
the weights of the spot the lookup found for that point; a point the map does
not list holds its `default_value`. Nothing normalises or clamps the values.
The result keeps `name`, `component_type`, `default_value` and `categories`,
and lists the points whose value differs from the default. Maps of points
(`component_type="v"`) only.

`resample_map` takes the lookup's arguments: `method`, `mode` (`SPATIAL` or
`UV`), `raycast`, `forward_only` and `twosided`. It refuses
`ResampleMode.ROBUST_BILINEAR` and `options`, which are for skins.

The points of a subset's members read 1 and the other points 0: a destination
point is a member where that blend is not 0, and a face or an edge is one when
any of its points is (as `GeomSubsetData.from_skin_data` takes it), so a
subset of faces comes back with the faces round it.

```python
from cgmath.geometry.map import GeomSubsetData, MapData

mask     = SkinData(weights=t.reshape(-1, 1), influences=["mask"])
map_data = MapData.from_skin_data(mask, mesh_data=src_grid, name="wrinkle", component_type="v")

out_map  = resampler.resample_map(map_data)
print(type(out_map).__name__, out_map.name, out_map.values.shape)
read = resampler.spatial_sample_data(t.reshape(-1, 1))[:, 0]  # the lookup's blend of t
assert np.allclose(out_map.to_dense_array(dst_grid.point_count), read)

subset     = GeomSubsetData.from_skin_data(mask, mesh_data=src_grid, name="cheek", component_type="f")
out_subset = resampler.resample_map(subset)
print(type(out_subset).__name__, out_subset.indices.size, dst_grid.face_count)
```

### `resample_uv` — a UV set built from the source's

`resample_uv()` builds the destination's UV set from `src_uv` (or `uv_data=`),
projecting the destination onto the source in world space: the closest point,
or with `raycast=True` a ray along each destination normal, stored or computed,
where a miss takes the closest point. It makes one UV per destination vertex
and source shell, so a seam between two shells along destination edges splits
the result instead of stretching faces across it. A cut inside one shell (a
shell that wraps round to join itself, as a tube unwrapped flat) splits it too
with `split_cuts=True`, the default: each destination face reads its corners
only on its side of the cut, and a vertex on the cut holds a UV per side;
`split_cuts=False` reads each face's whole shell, so faces across such a cut
stretch. `resample_mesh(mode=ResampleMode.UV)` goes back, exactly here, where
the one shell has no seam. Beside a seam that cuts through a destination face,
a vertex can come back on the seam: up to about half a face away beside one
seam, and up to about half a face diagonal where seams cross inside a face.

```python
built = MeshDataResampler(src_grid, dst_grid, src_uv=src_uv).resample_uv()
print(built.name, built.point_count, dst_grid.point_count)  # map1 49 49: one shell
assert np.allclose(built.points, dst_uv.points)             # dst's own planar map

cast = resampler.resample_uv(uv_data=src_uv, raycast=True)  # along dst's normals
assert np.allclose(cast.points, built.points)

blank        = dst_grid.copy()
blank.points = np.zeros_like(blank.points)  # UV mode never reads them
round_trip   = MeshDataResampler(src_grid, blank, src_uv=src_uv, dst_uv=built)
back         = round_trip.resample_mesh(mode=ResampleMode.UV)
assert np.allclose(back.points, dst_grid.points)
```

```python
from cgmath.geometry import MeshData, UVData
from cgmath.geometry.resample import MeshDataResampler

# a tube unwrapped flat: one shell, cut down one side (the cut's column twice)
sides, rings = 12, 4
angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
quad   = lambda r, k, w, n: [r * w + k, r * w + (k + 1) % n, (r + 1) * w + (k + 1) % n, (r + 1) * w + k]
tube = MeshData(
    points  = np.array([[np.cos(a), y, np.sin(a)] for y in range(rings + 1) for a in angles]),
    indices = np.ravel([quad(r, k, sides, sides) for r in range(rings) for k in range(sides)]),
    counts  = np.full(rings * sides, 4),
)
tube_uv = UVData(
    points  = np.array([[k / sides, y / rings] for y in range(rings + 1) for k in range(sides + 1)]),
    indices = np.ravel([quad(r, k, sides + 1, sides + 1) for r in range(rings) for k in range(sides)]),
    counts  = np.full(rings * sides, 4),
)
turned        = tube.copy()  # wider, turned: its faces straddle the cut
turned.points = tube.points @ np.array([[np.cos(0.1), 0, -np.sin(0.1)], [0, 1, 0], [np.sin(0.1), 0, np.cos(0.1)]]) * [1.05, 1, 1.05]

resampler = MeshDataResampler(tube, turned, src_uv=tube_uv)
split     = resampler.resample_uv()                  # split_cuts=True
whole     = resampler.resample_uv(split_cuts=False)  # the whole shell, as before
widest    = lambda uv: np.ptp(uv.points[uv.geometry][..., 0], axis=1).max()
print(round(widest(split), 3), round(widest(whole), 3))  # 0.083 0.917: a face's width, and across the atlas
print(split.point_count - turned.point_count)            # 5: the cut's column of vertices holds two UVs
```

---

## Robust skin weight transfer

*Weight inpainting*: match each
target vertex to the closest point on the source surface, reject matches that
are too far or whose normals disagree, then solve for the unmatched vertices
and smooth the seam.

### `robust_skinweights_transfer_bilinear` — quad-native

No triangulation, no third-party dependency. Returns a raw weights array.

```python
from cgmath.geometry.robust_skinweights_transfer_bilinear import (
    find_matches_closest_surface,
    robust_skinweights_transfer_bilinear,
    RobustBilinearSkinTransferOptions,
)

weights = robust_skinweights_transfer_bilinear(src_grid, ramp_skin, dst_grid)
print(weights.shape)
assert np.allclose(weights.sum(axis=1), 1.0)
```

Options:

| Field | Default | Meaning |
|---|---|---|
| `max_influences` | `4` | Only applied by the resampler, not by the function. |
| `search_radius` | `0.05` | Fraction of the **target** bounding-box diagonal. |
| `normal_threshold` | `30` | Degrees; matches beyond this are rejected. |
| `inpaint_iterations` | `10` | Diffusion passes over the unmatched vertices. |
| `smooth_iterations` | `10` | Blur passes over the inpainted region. `0` disables. |
| `smooth_strength` | `0.1` | Per-iteration blend toward the neighbour average. |

```python
options = RobustBilinearSkinTransferOptions(search_radius=0.1, smooth_iterations=0)
print(robust_skinweights_transfer_bilinear(src_grid, ramp_skin, dst_grid, options).shape)
```

Reuse a projection you already own instead of paying for it twice:

```python
cached = src_grid.sample(dst_grid)
same = robust_skinweights_transfer_bilinear(
    src_grid, ramp_skin, dst_grid, sample_data=cached
)
assert np.array_equal(same, weights)
```

`find_matches_closest_surface` is the matching stage on its own — useful to
see *which* vertices the search radius and normal threshold rejected.

```python
matched, raw = find_matches_closest_surface(cached, dst_grid, ramp_skin.weights, 1.0, 30.0)
print(matched.all(), raw.shape)                  # True -- coincident surfaces

flipped         = cached.copy()
flipped.normals = -dst_grid.get_vertex_normals(angle_weighted=True, area_weighted=False)
opposed, _ = find_matches_closest_surface(flipped, dst_grid, ramp_skin.weights, 1.0, 30.0)
print(opposed.any())                             # False -- normals disagree, all rejected
```

Errors it raises:

```python
far_away = quad_grid(5, 5, spacing=1.0, z=100.0)
try:
    robust_skinweights_transfer_bilinear(src_grid, ramp_skin, far_away)
except ValueError as err:
    print("out of range ->", err)

pentagon = MeshData(
    indices = np.arange(5, dtype=np.int32),
    counts  = np.array([5], dtype=np.int32),
    points  = np.array([[0.0, 0, 0], [1, 0, 0], [1.5, 1, 0], [0.5, 1.5, 0], [-0.5, 1, 0]]),
)
try:
    robust_skinweights_transfer_bilinear(
        pentagon, SkinData(weights=np.ones((5, 1)), influences=["a"]), dst_grid
    )
except NotImplementedError as err:
    print("n-gons ->", err)
```

It also raises `ValueError` if either mesh has unreferenced vertices — the
output row order would silently stop matching the input.

### Which one do I want?

| Situation | Use |
|---|---|
| Same topology family, dense correspondence, just need it fast | `MeshDataResampler` + `ResampleMode.SPATIAL` |
| Meshes share a UV layout | `MeshDataResampler` + `ResampleMode.UV` |
| Different topology, gaps/holes/clothing that misses the body | `ResampleMode.ROBUST_BILINEAR` |

The plain `SPATIAL`/`UV` modes interpolate weights for *every* target vertex,
including ones that project nowhere sensible. `ROBUST_BILINEAR` rejects those
and solves for them instead — that is the whole difference. Going through the
resampler also gets you the cached projection, `max_influences` capping and
`CompactSkinData` handling for free:

```python
robust = MeshDataResampler(src_grid, dst_grid).resample_skin_weights(
    ramp_skin,
    mode    = ResampleMode.ROBUST_BILINEAR,
    options = RobustBilinearSkinTransferOptions(max_influences=2),
)
print(robust.weights.shape, robust.get_max_influences())
```
