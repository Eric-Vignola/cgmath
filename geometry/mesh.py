from __future__ import annotations

import copy
import hashlib
import io
import locale
import os
import re
import struct
import warnings
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from functools import lru_cache
from typing import Any, List, NamedTuple, Optional, Tuple, Union

import numpy as np

# usd
try:
    from cgmath.formats.usd.prim import iter_prims
    from cgmath.formats.usd.stage import open_stage
except ImportError:
    iter_prims = None
    open_stage = None


# opencv
try:
    import cv2
except ImportError:
    cv2 = None

# PIL
try:
    from PIL import Image, ImageOps
except ImportError:
    Image    = None
    ImageOps = None

# trimesh
try:
    import trimesh
except ImportError:
    trimesh = None


from cgmath.data import (
    _call_route,
    _file_mode,
    _NoRoute,
    _write_whole,
    Array,
    Data,
    DataList,
    ImmutableArray as numpy_array,
)
from cgmath.formats._fbx_io import load_sdk
from cgmath.formats.glb import _trimesh_scene
from cgmath.geometry._bilinear_surface import integrate, sample
from cgmath.geometry.utils import (
    average_points,
    bilinear_vectors,
    blur,
    build_tri_expand_map,
    build_uv_to_normal_map,
    compare_normals,
    composite_lines,
    composite_polygons,
    composite_sprite,
    composite_sprite_aa,
    composite_sprites,
    compute_centroids,
    compute_e2v_e2f,
    compute_neighbor_distances,
    compute_neighbors,
    compute_topological_neighborhood,
    compute_v2x,
    indices_replace,
    matrix_row_combine,
    matrix_row_overlaps,
    matrix_to_stream,
    point_row_overlaps,
    pxr,
    quad_match_greedy,
    raster_circle,
    raster_line,
    raster_polygon,
    raster_polyline,
    rebuild_indices,
    shared_edges_test,
    split_at_hard_edges,
    stream_to_matrix,
    subdivide_catmull_clark,
)
from cgmath.geometry.utils.main import _padded_table
from cgmath.geometry._one_mesh import OneMeshList
from cgmath.hierarchy import ShapeData
from cgmath.transforms import euler_to_matrix
from scipy.ndimage import convolve
from scipy.spatial import QhullError, cKDTree

# autodesk fbx sdk, None without it, or for a module named fbx that is not it
fbx = load_sdk()

MESH_PRIM_TYPE = "Mesh"
UV_ATTR_PREFIX = "primvars:st"

EPSILON = np.finfo(np.float32).eps


def _usd_value(attr: Any, empty: Any = None) -> Any:
    """
    A USD attribute's value: its default, else its first time sample (an
    animated cache keeps only samples), else ``empty``.
    """
    if not attr:
        return empty
    value = attr.Get()
    if value is None and attr.GetNumTimeSamples():
        value = attr.Get(pxr().Usd.TimeCode.EarliestTime())
    return empty if value is None else value


class AreaMethod(Enum):
    ADAPTIVE    = "adaptive"    # adaptive refinement (auto-converges to tolerance)
    QUADRATURE  = "quadrature"  # n*n midpoint rule (configurable precision)
    GAUSS       = "gauss"       # 2x2 Gaussian quadrature (4 samples, fast)
    PLANAR      = "planar"
    TRIANGULATE = "triangulate"


class SampleMethod(Enum):
    BILINEAR = "bilinear"  # flat bilinear patches (default)
    BEZIER   = "bezier"    # PN Quad bicubic Bezier patches (uses vertex normals)
    GREGORY  = "gregory"   # Gregory patches on the same edge curves: neighbours share one tangent plane along an edge


# the methods whose patches the vertex normals curve
_CURVED_SAMPLE_METHODS = (SampleMethod.BEZIER, SampleMethod.GREGORY)


class SubdivisionMethod(Enum):
    """what :meth:`MeshData.subdivide`'s steps count, and where it places the points it makes"""

    CATMULL_CLARK     = "catmull-clark"      # steps passes, toward the Catmull-Clark limit surface (default)
    CATMULL_CLARK_FIT = "catmull-clark-fit"  # CATMULL_CLARK's passes, through the points given: the points moved first
    BILINEAR          = "bilinear"           # one pass, each edge cut steps times, on the patches SampleMethod.BILINEAR samples
    BEZIER            = "bezier"             # cut as BILINEAR, on the PN Quad bicubic patches SampleMethod.BEZIER samples
    GREGORY           = "gregory"            # cut as BILINEAR, on the Gregory patches SampleMethod.GREGORY samples

    @classmethod
    def _missing_(cls, value):
        # "Catmull_Clark", "catmull clark": the value in any case, spelled with "_" or " " for its "-"
        if isinstance(value, str):
            spelled = value.strip().lower().replace("_", "-").replace(" ", "-")
            for member in cls:
                if member.value == spelled:
                    return member
        return None


class TriangulateMethod(Enum):
    FAST    = "fast"     # maya like
    TRINITY = "trinity"  # mirrored shortest face area
    EVEN    = "even"     # edge 0-2
    ODD     = "odd"      # edge 1-3


@dataclass
class TriangulateRules:
    """Bundled triangulation rules for tri, quad, and n-gon faces.

    Attributes:
        rules: Per-face int array -- ``-1`` = already a triangle,
            ``0`` = split edge 0-2, ``1`` = split edge 1-3 (quads only).
        ngon_tris: Mapping of n-gon face index -> ``(T, 3)`` int array of
            **local** vertex indices (0 to ``n-1`` within the face).  Local
            indices make the triangulation topology-only and valid for any
            data sharing the same face layout (positions, UVs, etc.).
            Empty ``{}`` when no n-gons exist.
    """

    rules:     np.ndarray
    ngon_tris: dict


def _read_rgb_flipped(fname: str) -> np.ndarray:
    """
    an image file read with PIL as cv2.imread(fname) reads it, in RGB and
    upside down as the render buffer holds pictures:
    (H, W, 3) uint8, alpha dropped, gray in all three channels, 16-bit gray
    cut to its high byte, the EXIF orientation applied
    """
    with Image.open(fname) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode.startswith("I;16"):
            gray = (np.asarray(image) >> 8).astype(np.uint8)
            rgb  = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            rgb = np.asarray(image.convert("RGB"))

    return rgb[::-1].copy()


class Axis(Enum):
    X = "x"
    Y = "y"
    Z = "z"

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str):
            lower_value = value.lower()
            for member in cls:
                if member.value == lower_value:
                    return member
        return None


def _require_no_ngons(method_name: str, counts: np.ndarray) -> None:
    """Raise if mesh contains n-gon faces (count > 4)."""
    if np.any(counts > 4):
        raise NotImplementedError(
            f"{method_name}() does not support n-gon faces (count > 4). "
            f"Triangulate first via get_triangulate_rules() + triangulate()."
        )


# ------------------------------- Subdivision -------------------------------- #

# the methods that make Catmull-Clark's passes: the same faces and hard
# edges, and the same blend for a record that follows the mesh (a skin's
# weights). The fit moves the mesh's points alone.
_CATMULL_CLARK_METHODS = (SubdivisionMethod.CATMULL_CLARK, SubdivisionMethod.CATMULL_CLARK_FIT)

# the methods that cut as BILINEAR and place the points on patches the vertex normals curve
_CURVED_SUBDIVISION_METHODS = (SubdivisionMethod.BEZIER, SubdivisionMethod.GREGORY)

# the methods where a point made is no fixed blend of the mesh's points:
# the curved patches bend by the vertex normals, and the fit's points come
# from a solve, or the loop where it fails, that the points given decide. A
# record that moves the points (a blend shape target) follows them by
# subdividing the mesh and the moved mesh.
_UNBLENDED_SUBDIVISION_METHODS = _CURVED_SUBDIVISION_METHODS + (SubdivisionMethod.CATMULL_CLARK_FIT,)


def _subdivision_method(method, counts, keep_borders: bool = False, keep_edges: bool = False) -> SubdivisionMethod:
    """
    ``method`` as a SubdivisionMethod, refused where the mesh of ``counts``
    or the options given can not take it: the part of
    :func:`_subdivision_call` that needs no more of the mesh than its
    ``counts``. The mesh's subdivide and the subdivide of each record that
    follows it (a skin, blend shape targets, materials) call
    :func:`_subdivision_call`, so they refuse alike, before anything
    changes, and a record called before its mesh is never left split by a
    call the mesh then refuses.
    """
    method = SubdivisionMethod(method)
    counts = np.asarray(counts)
    if method in _CATMULL_CLARK_METHODS:
        if method == SubdivisionMethod.CATMULL_CLARK_FIT and keep_edges:
            raise ValueError(
                f"subdivide(method={method.value!r}) takes no keep_edges: keep_edges leaves every corner where it "
                "is, so there is nothing to fit"
            )
        _require_no_ngons("subdivide", counts)
        return method

    given = [name for name, value in (("keep_borders", keep_borders), ("keep_edges", keep_edges)) if value]
    if given:
        raise ValueError(
            f"subdivide(method={method.value!r}) takes no {', '.join(given)}: Catmull-Clark's options; the "
            f"{method.value} patches pass through the mesh's points as they are"
        )
    if method in _CURVED_SUBDIVISION_METHODS and np.any(counts > 4):
        raise NotImplementedError(
            f"subdivide(method={method.value!r}) does not support n-gon faces (count > 4): a "
            f"{method.value.capitalize()} patch is a triangle's or "
            "a quad's. Triangulate first via get_triangulate_rules() + triangulate(), or subdivide with "
            "method='bilinear', which fans an n-gon about its centroid."
        )
    return method


def _subdivision_call(
    mesh,
    steps,
    method,
    keep_borders: bool = False,
    keep_edges:   bool = False,
    hard_edges:   bool = False,
) -> tuple:
    """
    ``(method, sharp)``: ``method`` as a SubdivisionMethod, refused where
    ``mesh.subdivide(steps, method, keep_borders, keep_edges,
    hard_edges=hard_edges)`` refuses the call: as
    :func:`_subdivision_method` refuses it, and with RuntimeError for a
    pair of the mesh's ``hard_edges`` that is no edge of it, by every
    method, wherever a pass reads them (``steps`` above 0 and
    ``hard_edges`` True). ``sharp``: the edges a first Catmull-Clark pass
    keeps sharp, by number (:func:`_sharp_edge_ids`), as that check finds
    them; None at ``steps`` 0. The mesh's subdivide and that of each record
    that follows it call this first, so they refuse alike, with the mesh's
    error, before anything changes.
    """
    method = _subdivision_method(method, mesh.counts, keep_borders, keep_edges)
    sharp  = _sharp_edge_ids(mesh, hard_edges) if steps > 0 else None
    return method, sharp


def _subdivide_rows(
    mesh,
    rows,
    steps:        int,
    method,
    keep_borders: bool = False,
    keep_edges:   bool = False,
    hard_edges:   bool = False,
) -> np.ndarray:
    """
    ``rows``, a row a point of ``mesh`` (weights, offsets), subdivided as
    ``mesh.subdivide(steps, method, keep_borders, keep_edges, hard_edges)``
    subdivides its points: a point made gets the blend of the rows of the
    points it is made from. Catmull-Clark blends them as it blends the
    points, its hard edges kept sharp alike, and so does its fit, which
    moves the mesh's points, not the rows. Bilinear and Bezier blend them
    as the bilinear patches blend the points, at the place on the face the
    point is made at: a row has no normal to curve by. Refused where the
    mesh refuses the call (:func:`_subdivision_call`), before any row is
    made.
    """
    # Catmull-Clark checks the copy its passes walk, whose edges the first
    # pass reads next: the edges of the mesh are not found twice
    proxy = mesh.copy() if SubdivisionMethod(method) in _CATMULL_CLARK_METHODS else mesh
    method, sharp = _subdivision_call(proxy, steps, method, keep_borders, keep_edges, hard_edges)
    if method not in _CATMULL_CLARK_METHODS:
        if int(steps) < 1:
            return rows
        weights = _cut_faces(mesh, steps)[2]
        return np.asarray(weights @ np.asarray(rows, dtype=np.float64))

    for left in range(int(steps) - 1, -1, -1):
        rows, _, _ = subdivide_catmull_clark(
            rows,
            proxy.indices,
            proxy.counts,
            proxy.f2v,
            proxy.f2e,
            proxy.e2v,
            proxy.e2f,
            proxy.v2f,
            proxy.v2e,
            keep_borders = keep_borders,
            keep_edges   = keep_edges,
            hard_edges   = sharp,
        )
        # the proxy only walks the topology forward, its hard edges with it:
        # where its points go is not read
        proxy.subdivide(1, keep_edges=True, hard_edges=hard_edges)
        sharp = _sharp_edge_ids(proxy, hard_edges) if left else None
    return rows


def _sharp_edge_ids(mesh, hard_edges: bool = True) -> np.ndarray | None:
    """
    the edges of ``mesh.e2v`` a Catmull-Clark pass keeps sharp: its
    ``hard_edges`` by edge number, or None for none (the field None, or
    ``hard_edges`` False). RuntimeError for a pair that is no edge of the
    mesh.
    """
    if not hard_edges or mesh.hard_edges is None:
        return None
    return _hard_edge_ids(mesh, mesh.hard_edges)


def _hard_edge_halves(pairs: np.ndarray, ids: np.ndarray, count: int) -> np.ndarray:
    """
    the hard edges after a Catmull-Clark pass: hard edge ``ids[k]``, the
    pair ``pairs[k]``, is cut at point ``count + ids[k]`` (``count`` the
    points before the pass), each half a hard edge
    """
    pairs  = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    middle = count + np.asarray(ids, dtype=np.int64)
    halves = np.concatenate([np.stack([pairs[:, 0], middle], axis=1), np.stack([middle, pairs[:, 1]], axis=1)])
    return halves.astype(np.int32)


def _fit_rows(mesh, steps: int, keep_borders: bool = False, hard_edges: bool = True) -> tuple:
    """
    ``(rows, held)``: where each point of ``mesh`` is after
    ``mesh.subdivide(steps, keep_borders=keep_borders,
    hard_edges=hard_edges)`` (Catmull-Clark), a blend of its points, as a
    sparse (n, n) matrix: the first n rows of ``_subdivide_rows(mesh,
    np.eye(n), steps, ...)``, worked out about each vertex from the mesh's
    own faces, never from the subdivided mesh's. ``held`` False: the passes
    after the first do not keep the faces about some vertex as they were (a
    face holding a vertex twice, an edge of more than two faces, a face with
    holes, a point no face holds), and its row is not to be trusted.
    RuntimeError for a hard edge that is no edge of the mesh.
    """
    from scipy.sparse import csr_matrix, identity

    from cgmath.geometry.utils._numba._subdivide import _vertex_row_sizes, _vertex_rows

    count = int(mesh.point_count)
    if int(steps) < 1:
        return identity(count, format="csr"), True

    # a mesh with no edge of two faces holds e2f one face wide: the rows
    # read two, the second -1
    f2v  = np.ascontiguousarray(mesh.f2v, dtype=np.int32)
    f2e  = np.ascontiguousarray(mesh.f2e, dtype=np.int32)
    e2v  = np.ascontiguousarray(mesh.e2v, dtype=np.int32)
    e2f  = np.ascontiguousarray(_padded_table(mesh.e2f, columns=2)[:, :2])
    v2f  = np.ascontiguousarray(mesh.v2f, dtype=np.int32)
    v2e  = np.ascontiguousarray(mesh.v2e, dtype=np.int32)
    hard = np.zeros(e2v.shape[0], dtype=np.bool_)
    ids  = _sharp_edge_ids(mesh, hard_edges)
    if ids is not None:
        hard[np.asarray(ids, dtype=np.int64)] = True

    sizes  = _vertex_row_sizes(f2v, e2v, e2f, v2f, v2e, count)
    starts = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(sizes, out=starts[1:])
    cols    = np.empty(starts[-1], dtype=np.int64)
    weights = np.empty(starts[-1], dtype=np.float64)
    held    = np.zeros(count, dtype=np.bool_)
    _vertex_rows(int(steps), starts, f2v, f2e, e2v, e2f, v2f, v2e, hard, bool(keep_borders), cols, weights, held)

    rows = np.repeat(np.arange(count, dtype=np.int64), sizes)
    kept = weights != 0.0
    return csr_matrix((weights[kept], (rows[kept], cols[kept])), shape=(count, count)), bool(held.all())


def _fit_by_one_solve(mesh, points: np.ndarray, steps: int, keep_borders: bool, hard_edges: bool, tolerance: float):
    """
    A copy of ``mesh`` subdivided (Catmull-Clark, ``steps`` passes) from
    the points that land on ``points``: the blend :func:`_fit_rows` gives,
    solved for them in one go. None where that fails: the blend can not be
    trusted or has no one answer, the answer is not finite, or the copy
    passes farther than ``tolerance`` from ``points``, measured as the loop
    of ``subdivide(method="catmull-clark-fit")`` measures it.
    """
    from scipy.sparse.linalg import splu

    if len(points) == 0:
        return None
    proxy = mesh.copy()
    blend, held = _fit_rows(proxy, steps, keep_borders, hard_edges)
    if not held:
        return None
    try:
        # one factorization for every coordinate; the order that keeps it
        # smallest on a mesh's blend, whose rows and columns name the same
        # points
        fitted = splu(blend.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(np.asarray(points, dtype=np.float64))
    except RuntimeError:  # exactly singular
        return None
    if not np.isfinite(fitted).all():
        return None

    # in rows, as the kernels are compiled for: the solve gives columns
    proxy.points = np.ascontiguousarray(fitted)
    proxy.subdivide(steps, keep_borders=keep_borders, hard_edges=hard_edges)
    delta = points - proxy.points[: points.shape[0]]
    peak  = (np.einsum("...i,...i", delta, delta) ** 0.5).max()
    return proxy if peak <= tolerance else None


# --- the cuts BILINEAR and BEZIER make ---
#
# They cut each edge of a face ``cuts`` times in one pass, so each side of
# a face holds cuts + 1 segments: a quad becomes a grid of (cuts + 1)^2
# quads, a triangle (cuts + 1)^2 triangles (cuts lines across it parallel
# to each side) and an n-gon of k corners a fan of k triangles about its
# centroid, each cut as a triangle. A face cut into quads alone has an
# even number of segments around it (four sides a quad, each inner side
# counted twice), and a triangle's 3 (cuts + 1) is odd at even cuts: so a
# triangle is cut into triangles, at every count alike, and an n-gon too.
#
# The mesh's points keep their numbers; the cuts of the edges come after
# them, edge by edge in the order of their lower then higher point, each
# edge's from its lower point; then the points of each face's own, face by
# face. The faces made of a face come where it was.


class _FaceCut(NamedTuple):
    """the cut of one face of k corners, a node a point it holds"""

    kind:     np.ndarray  # a node: 0 a corner of the face, 1 a cut of one of its edges, 2 a point of its own
    key:      np.ndarray  # the corner, the edge (by its first corner) or the number of the point of its own
    step:     np.ndarray  # a cut: the segments between it and the edge's first corner
    weights:  np.ndarray  # (nodes, k): how much of each corner of the face a node is
    uv:       np.ndarray  # (nodes, 2): where a node is on the face's patch
    children: np.ndarray  # (faces made, corners): the nodes each face made holds
    own:      int         # the points of its own the face makes


@lru_cache(maxsize=None)
def _quad_cut(segments: int) -> _FaceCut:
    """a quad's grid: node (a, b) at (u, v) = (a, b) / segments, a along its first edge, b along its last reversed"""
    m      = segments
    nodes  = [(a, b) for b in range(m + 1) for a in range(m + 1)]
    corner = {(0, 0): 0, (m, 0): 1, (m, m): 2, (0, m): 3}
    rows   = []
    own    = 0
    for a, b in nodes:
        if (a, b) in corner:
            rows.append((0, corner[(a, b)], 0))
        elif b == 0:
            rows.append((1, 0, a))
        elif a == m:
            rows.append((1, 1, b))
        elif b == m:
            rows.append((1, 2, m - a))
        elif a == 0:
            rows.append((1, 3, m - b))
        else:
            rows.append((2, own, 0))
            own += 1

    kind, key, step = (np.array(column, dtype=np.int64) for column in zip(*rows))
    u, v     = (np.array(column, dtype=np.float64) / m for column in zip(*nodes))
    weights = np.stack([(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v], axis=1)
    node    = {place: number for number, place in enumerate(nodes)}
    children = [
        (node[(a, b)], node[(a + 1, b)], node[(a + 1, b + 1)], node[(a, b + 1)]) for b in range(m) for a in range(m)
    ]
    return _FaceCut(kind, key, step, weights, np.stack([u, v], axis=1), np.array(children, dtype=np.int64), own)


@lru_cache(maxsize=None)
def _triangle_cut(segments: int) -> _FaceCut:
    """
    a triangle's: node (i, j) at barycentric ((m - i - j), i, j) / m, i
    toward its second corner and j its third, cut into m^2 triangles row by
    row, each row's alternately up and down
    """
    m      = segments
    nodes  = [(i, j) for j in range(m + 1) for i in range(m + 1 - j)]
    corner = {(0, 0): 0, (m, 0): 1, (0, m): 2}
    rows   = []
    own    = 0
    for i, j in nodes:
        if (i, j) in corner:
            rows.append((0, corner[(i, j)], 0))
        elif j == 0:
            rows.append((1, 0, i))
        elif i + j == m:
            rows.append((1, 1, j))
        elif i == 0:
            rows.append((1, 2, m - j))
        else:
            rows.append((2, own, 0))
            own += 1

    kind, key, step = (np.array(column, dtype=np.int64) for column in zip(*rows))
    i, j    = (np.array(column, dtype=np.float64) for column in zip(*nodes))
    weights = np.stack([(m - i - j) / m, i / m, j / m], axis=1)

    # a triangle's patch is a quad's whose last corner is its third (the
    # sampler's), so barycentric (a, b, c) is at u = b / (1 - c), v = c;
    # c = 1 is the third corner, at any u
    rest     = 1.0 - weights[:, 2]
    across   = np.divide(weights[:, 1], rest, out=np.zeros_like(rest), where=rest > 0.0)
    uv       = np.stack([np.clip(across, 0.0, 1.0), weights[:, 2]], axis=1)

    node     = {place: number for number, place in enumerate(nodes)}
    children = []
    for j in range(m):
        for i in range(m - j):
            children.append((node[(i, j)], node[(i + 1, j)], node[(i, j + 1)]))
            if i + j < m - 1:
                children.append((node[(i + 1, j)], node[(i + 1, j + 1)], node[(i, j + 1)]))
    return _FaceCut(kind, key, step, weights, uv, np.array(children, dtype=np.int64), own)


@lru_cache(maxsize=None)
def _fan_cut(corners: int, segments: int) -> _FaceCut:
    """
    an n-gon's: the triangle (corner t, corner t + 1, centroid) for each t,
    each cut as a triangle; the points of its own are its centroid, the cuts
    of each spoke from corner t to it and the points of each triangle's own
    """
    k, m     = corners, segments
    triangle = _triangle_cut(m)
    spokes   = 1                # spoke t's cuts, from corner t, are the points 1 + t (m - 1) on
    inner    = 1 + k * (m - 1)  # triangle t's own, from inner + t * triangle.own on
    kinds, keys, steps, weights, children = [], [], [], [], []
    for t in range(k):
        after = (t + 1) % k
        kind  = triangle.kind.copy()
        key   = triangle.key.copy()
        step  = triangle.step.copy()

        corner              = triangle.kind == 0
        key[corner]         = np.array([t, after, 0])[triangle.key[corner]]
        kind[corner]        = np.array([0, 0, 2])[triangle.key[corner]]
        side                = triangle.kind == 1
        toward              = side & (triangle.key == 1)  # corner t + 1 to the centroid: spoke t + 1, from its corner
        back                = side & (triangle.key == 2)  # the centroid to corner t: spoke t, from the centroid
        key[side]           = t
        kind[toward]        = 2
        key[toward]         = spokes + after * (m - 1) + triangle.step[toward] - 1
        kind[back]          = 2
        key[back]           = spokes + t * (m - 1) + (m - triangle.step[back]) - 1
        step[toward | back] = 0
        own                 = triangle.kind == 2
        key[own]            = inner + t * triangle.own + triangle.key[own]

        weight = np.repeat(triangle.weights[:, 2:] / k, k, axis=1)
        weight[:, t]     += triangle.weights[:, 0]
        weight[:, after] += triangle.weights[:, 1]

        kinds.append(kind)
        keys.append(key)
        steps.append(step)
        weights.append(weight)
        children.append(triangle.children + t * triangle.kind.size)

    nodes = sum(kind.size for kind in kinds)
    return _FaceCut(
        np.concatenate(kinds),
        np.concatenate(keys),
        np.concatenate(steps),
        np.concatenate(weights),
        np.full((nodes, 2), np.nan),  # no patch: Bezier refuses n-gons
        np.concatenate(children),
        inner + k * triangle.own,
    )


def _face_cut(corners: int, segments: int) -> _FaceCut:
    if corners == 4:
        return _quad_cut(segments)
    if corners == 3:
        return _triangle_cut(segments)
    return _fan_cut(corners, segments)


def _cut_pieces(counts, cuts: int) -> np.ndarray:
    """the faces each face of ``counts`` makes, its edges cut ``cuts`` times"""
    counts = np.asarray(counts, dtype=np.int64)
    return np.where((counts == 3) | (counts == 4), 1, counts) * (int(cuts) + 1) ** 2


def _cut_faces(mesh, cuts: int) -> tuple:
    """
    ``(indices, counts, weights, face, uv)``: the faces of ``mesh`` with
    each edge cut ``cuts`` times; ``weights``, a sparse (points after,
    points before), how much of each point of ``mesh`` each point after is,
    its rows blending the corners of the face it is made on as that face's
    bilinear patch blends them (a corner of a triangle, a flat patch, as its
    barycentric coordinates); ``face`` and ``uv``, for each point made, the
    face of ``mesh`` it is made on and where on its patch. A cut on an edge
    is made once, on one of the edge's faces.
    """
    from scipy.sparse import csr_matrix

    m       = int(cuts) + 1
    cut     = m - 1
    indices = np.asarray(mesh.indices, dtype=np.int64)
    counts  = np.asarray(mesh.counts, dtype=np.int64)
    before  = int(mesh.point_count)
    start   = np.cumsum(counts) - counts

    # each corner's edge to the next corner, an edge by its two points
    face   = np.repeat(np.arange(counts.size), counts)
    local  = np.arange(indices.size) - start[face]
    after  = indices[start[face] + (local + 1) % np.maximum(counts[face], 1)]
    lower  = np.minimum(indices, after)
    higher = np.maximum(indices, after)
    edges, edge_of = np.unique(lower * max(before, 1) + higher, return_inverse=True)
    forward = indices <= after
    own     = np.zeros(counts.size, dtype=np.int64)
    for k in np.unique(counts).tolist():
        own[counts == k] = _face_cut(int(k), m).own
    own_at  = before + edges.size * cut + np.cumsum(own) - own
    points  = before + edges.size * cut + int(own.sum())

    pieces  = _cut_pieces(counts, cuts)
    sides   = np.where(counts == 4, 4, 3)
    segment = pieces * sides
    written = np.cumsum(segment) - segment
    held    = np.empty(int(segment.sum()), dtype=np.int64)

    # each face's nodes as the points they are, its faces made written where it was
    groups = []
    for k in np.unique(counts).tolist():
        plan  = _face_cut(int(k), m)
        faces = np.flatnonzero(counts == k)
        first = start[faces][:, None]
        point = np.empty((faces.size, plan.kind.size), dtype=np.int64)

        corner           = plan.kind == 0
        point[:, corner] = indices[first + plan.key[corner]]
        side             = plan.kind == 1
        at               = first + plan.key[side]
        step             = plan.step[side]
        point[:, side]   = before + edge_of[at] * cut + np.where(forward[at], step - 1, m - 1 - step)
        mine             = plan.kind == 2
        point[:, mine]   = own_at[faces][:, None] + plan.key[mine]

        held[written[faces][:, None] + np.arange(plan.children.size)] = point[:, plan.children.reshape(-1)]
        groups.append((plan, faces, point))

    # each point made from the first node that is it
    made   = [point[:, plan.kind != 0].reshape(-1) for plan, _, point in groups]
    chosen = np.zeros(sum(part.size for part in made), dtype=bool)
    if chosen.size:
        chosen[np.unique(np.concatenate(made), return_index=True)[1]] = True

    rows    = [np.arange(before)]
    columns = [np.arange(before)]
    values  = [np.ones(before)]
    face_of = np.zeros(points - before, dtype=np.int64)
    uv      = np.zeros((points - before, 2))
    offset  = 0
    for (plan, faces, point), part in zip(groups, made):
        nodes = np.flatnonzero(plan.kind != 0)
        pick  = chosen[offset : offset + part.size].reshape(faces.size, nodes.size)
        offset += part.size
        row, node  = np.nonzero(pick)
        node  = nodes[node]
        which = point[row, node]
        k     = plan.weights.shape[1]
        rows.append(np.repeat(which, k))
        columns.append(indices[start[faces[row]][:, None] + np.arange(k)].reshape(-1))
        values.append(plan.weights[node].reshape(-1))
        face_of[which - before] = faces[row]
        uv[which - before]      = plan.uv[node]

    rows, columns, values = (np.concatenate(part) for part in (rows, columns, values))
    keep    = values != 0.0
    weights = csr_matrix((values[keep], (rows[keep], columns[keep])), shape=(points, before))
    return held, np.repeat(sides, pieces), weights, face_of, uv


def _bezier_points(mesh, weights, face, uv, method=SubdivisionMethod.BEZIER, hard_edges: bool = True) -> np.ndarray:
    """
    the points of :func:`_cut_faces`, each point made placed on the PN Quad
    bicubic Bezier patch of the face it is made on, where it is on it, or on
    the face's Gregory patch for ``method`` GREGORY, the patches folded
    along the mesh's hard edges unless ``hard_edges`` is False; the mesh's
    own points stay where they are
    """
    from cgmath.geometry._bilinear_surface import _quad_geometry
    from cgmath.geometry.utils._numba._bilinear import _bezier_evaluate_folded
    from cgmath.geometry.utils.main import bezier_evaluate

    points = np.asarray(weights @ np.asarray(mesh.points, dtype=np.float64))
    if face.size:
        # the normals the sampler curves the patches by (MeshData.sample)
        folded = mesh._patch_normals() if hard_edges else None
        if folded is None:
            normals = mesh.get_vertex_normals(angle_weighted=True, area_weighted=False)
            points[mesh.point_count :] = bezier_evaluate(
                mesh.points, normals, _quad_geometry(mesh.geometry)[face], uv, method=SubdivisionMethod(method).value
            )
        else:
            # each point's patch from its face's row of normals
            points[mesh.point_count :] = _bezier_evaluate_folded(
                np.asarray(mesh.points, dtype=np.float64),
                folded,
                np.asarray(face, dtype=np.int64),
                _quad_geometry(mesh.geometry)[face],
                np.asarray(uv, dtype=np.float64),
                SubdivisionMethod(method) == SubdivisionMethod.GREGORY,
            )
    points[: mesh.point_count] = np.asarray(mesh.points, dtype=np.float64)
    return points


def _cut_hard_edges(mesh, cuts: int) -> np.ndarray:
    """
    the mesh's ``hard_edges`` after :func:`_cut_faces` cuts each edge
    ``cuts`` times: each hard edge the ``cuts + 1`` pieces it is cut into,
    from its lower point to its higher, its cuts numbered as
    :func:`_cut_faces` numbers them. Each pair is an edge of the mesh:
    :func:`_subdivision_call` refuses the call before, where one is not.
    """
    pairs   = np.asarray(mesh.hard_edges, dtype=np.int64).reshape(-1, 2)
    cut     = int(cuts)
    before  = int(mesh.point_count)
    indices = np.asarray(mesh.indices, dtype=np.int64)
    counts  = np.asarray(mesh.counts, dtype=np.int64)
    start   = np.cumsum(counts) - counts

    # the edges as _cut_faces numbers them: by their lower, then higher point
    face  = np.repeat(np.arange(counts.size), counts)
    local = np.arange(indices.size) - start[face]
    after = indices[start[face] + (local + 1) % np.maximum(counts[face], 1)]
    span  = max(before, 1)
    edges = np.unique(np.minimum(indices, after) * span + np.maximum(indices, after))
    edge  = np.searchsorted(edges, pairs[:, 0] * span + pairs[:, 1])

    # each hard edge's points in a row, its cuts from its lower point
    chain          = np.empty((len(pairs), cut + 2), dtype=np.int64)
    chain[:, 0]    = pairs[:, 0]
    chain[:, 1:-1] = before + edge[:, None] * cut + np.arange(cut)
    chain[:, -1]   = pairs[:, 1]
    return np.stack([chain[:, :-1], chain[:, 1:]], axis=2).reshape(-1, 2).astype(np.int32)


# the edge control point of a patch each of the 8 normals after its corners'
# is for (the builders' order): the corner it is next to, and the side it is
# on as a slot of f2e, a quad's then a triangle's (-1: a triangle's side of
# no length, from its third corner to itself)
_FOLD_NEAR      = np.array([0, 1, 3, 2, 0, 3, 1, 2])
_FOLD_QUAD_SIDE = np.array([0, 0, 2, 2, 3, 3, 1, 1])
_FOLD_TRI_SIDE  = np.array([0, 0, -1, -1, 2, 2, 1, 1])


def _fold_normals(mesh) -> np.ndarray:
    """
    The 12 normals a face that fold its curved patch along the mesh's
    ``hard_edges``, (faces, 12, 3), as the patch builders read them. First
    the normal of each of its 4 corners (a triangle's fourth is its third):
    the normal of its group, the corners around a vertex that no hard edge
    parts, summed with the weights the patches take (corner angle, no area)
    at unit length. Then, for each of its 8 edge control points, the normal
    the face across that side has at the vertex the point is next to: on a
    soft edge the face's own, on a hard edge the other face's, and the
    face's own where no face is across. A row holds what its face's patch
    needs, so a few faces of the mesh, taken with their rows, make the
    patches the whole mesh makes. RuntimeError for a pair of
    ``hard_edges`` that is no edge of the mesh.
    """
    counts  = np.asarray(mesh.counts, dtype=np.int64)
    indices = np.asarray(mesh.indices, dtype=np.int64)
    starts  = np.cumsum(counts) - counts
    faces   = np.arange(counts.size)

    groups, count = mesh._get_hard_groups()
    groups = np.asarray(groups, dtype=np.int64)
    summed = np.zeros((count, 3))
    np.add.at(summed, groups, mesh._get_weighted_corner_normals(True, False))
    with np.errstate(divide="ignore", invalid="ignore"):
        summed /= np.linalg.norm(summed, axis=1)[:, None]
    corner = summed[groups]

    # each patch corner's face corner; and each edge point's, the corner
    # of the face across at the same vertex
    at     = starts[:, None] + np.minimum(np.arange(4), counts[:, None] - 1)
    side   = np.where(counts[:, None] == 3, _FOLD_TRI_SIDE, _FOLD_QUAD_SIDE)
    near   = at[:, _FOLD_NEAR]
    vertex = indices[near]
    f2v    = np.asarray(mesh.f2v, dtype=np.int64)
    f2e    = np.asarray(mesh.f2e, dtype=np.int64)
    e2f    = _padded_table(mesh.e2f, columns=2).astype(np.int64)  # one face wide where no edge has two
    edge   = f2e[faces[:, None], np.maximum(side, 0)]
    across = np.where(e2f[edge, 0] == faces[:, None], e2f[edge, 1], e2f[edge, 0])
    found  = (side >= 0) & (across >= 0)
    across = np.where(found, across, 0)
    match = f2v[across] == vertex[:, :, None]
    found &= match.any(axis=2)
    other = np.where(found, starts[across] + match.argmax(axis=2), near)

    rows        = np.empty((counts.size, 12, 3))
    rows[:, :4] = corner[at]
    rows[:, 4:] = corner[other]
    return rows


def _newell_normals(
    points:    np.ndarray,
    indices:   np.ndarray,
    counts:    np.ndarray,
    normalize: bool       = True,
) -> np.ndarray:
    """Compute face normals via vectorized Newell's method.

    Works uniformly for triangles, quads, and n-gons. Uses
    ``np.bincount`` for efficient per-face accumulation without loops.

    Newell's method computes the normal of a planar polygon by summing
    cross-product contributions from consecutive edge pairs::

        N_x += (y_i - y_{i+1}) * (z_i + z_{i+1})
        N_y += (z_i - z_{i+1}) * (x_i + x_{i+1})
        N_z += (x_i - x_{i+1}) * (y_i + y_{i+1})

    Args:
        points: ``(V, 3)`` vertex positions.
        indices: Flat face-vertex index stream (length = sum of counts).
        counts: Per-face vertex count array ``(F,)``.
        normalize: If True (default), return unit normals.

    Returns:
        ``(F, 3)`` face normal array.
    """
    n_faces = counts.size

    # face boundary offsets
    offsets    = np.empty(n_faces + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    # face id for each vertex in the flat stream
    face_ids = np.repeat(np.arange(n_faces, dtype=np.intp), counts)

    # next vertex index in stream, wrapping at face boundaries
    next_idx                  = np.arange(indices.size, dtype=np.intp) + 1
    next_idx[offsets[1:] - 1] = offsets[:-1]

    # gather current and next vertex positions
    curr = points[indices]
    nxt  = points[indices[next_idx]]

    # Newell cross-product terms
    dx = curr[:, 0] - nxt[:, 0]
    dy = curr[:, 1] - nxt[:, 1]
    dz = curr[:, 2] - nxt[:, 2]
    sx = curr[:, 0] + nxt[:, 0]
    sy = curr[:, 1] + nxt[:, 1]
    sz = curr[:, 2] + nxt[:, 2]

    # accumulate per face via bincount (buffered, fast)
    normals       = np.empty((n_faces, 3), dtype=np.float64)
    normals[:, 0] = np.bincount(face_ids, weights=dy * sz, minlength=n_faces)
    normals[:, 1] = np.bincount(face_ids, weights=dz * sx, minlength=n_faces)
    normals[:, 2] = np.bincount(face_ids, weights=dx * sy, minlength=n_faces)

    if normalize:
        normals = _unit_newell(normals)

    return normals


def _unit_newell(vectors: np.ndarray) -> np.ndarray:
    """
    Newell vectors at unit length: the face normals. A face with no area
    keeps its zero vector.
    """
    magnitudes                                         = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    magnitudes[magnitudes < np.finfo(np.float64).tiny] = 1.0
    return vectors / magnitudes[:, None]


def _simple_loops(loop) -> list:
    """
    a polygon loop of vertex ids as the simple loops it is made of: a corner
    that repeats the one before it (an edge of length 0) is dropped, and a
    loop that comes back through one vertex is split there into two loops
    """
    loop = [v for i, v in enumerate(loop) if v != loop[i - 1]]

    # walk the loop: coming back to a vertex of the path closes the corners
    # walked since as a loop, and the path goes on from that vertex
    loops, path, seen = [], [], {}
    for v in loop:
        j = seen.get(v)
        if j is None:
            seen[v] = len(path)
            path.append(v)
            continue

        loops.append(path[j:])
        for u in path[j + 1 :]:
            del seen[u]
        del path[j + 1 :]

    return loops + [path]


def _loop_senses(points, loops, loop_tris) -> list:
    """
    the sign each simple loop of one face counts its area with, so that the
    face measures the region its loops enclose (the nonzero winding rule):
    a loop inside no other adds (+1: a bowtie, a figure 8, whichever way its
    lobes turn), a loop inside another wound against it is a hole in it (-1:
    a keyhole, a hole touching a corner), and one inside another wound with
    it encloses nothing more (0). The loops are taken to meet at vertices,
    not to cross. loop_tris holds each loop's triangles (vertex ids), empty
    when its points lie on one line.
    """
    if points.shape[1] < 3:
        # newell needs three components: a uv map's points are 2d
        padded                       = np.zeros((points.shape[0], 3))
        padded[:, : points.shape[1]] = points
        points                       = padded

    # each loop turns as the largest one does (+1) or against it (-1)
    windings = _newell_normals(
        points,
        np.concatenate(loops),
        np.array([len(loop) for loop in loops]),
        normalize = False,
    )
    largest = windings[np.argmax(np.einsum("ij,ij->i", windings, windings))]
    turns   = np.where(windings @ largest < 0, -1, 1)

    # the loops seen down the largest one's normal: each loop's area, and a
    # point inside it, the centre of its largest triangle
    flat   = points[:, np.argsort(np.abs(largest))[:2]]
    areas  = np.zeros(len(loops))
    middle = np.zeros((len(loops), 2))
    for k, tris in enumerate(loop_tris):
        if len(tris):
            a, b, c = flat[tris[:, 0]], flat[tris[:, 1]], flat[tris[:, 2]]
            doubled   = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
            areas[k]  = doubled.sum()
            middle[k] = (a + b + c)[np.argmax(doubled)] / 3

    # largest first: a loop's parent is the last loop before it to hold its
    # point, and the winding number inside it is its parent's plus its turn
    order       = np.argsort(-areas, kind="stable")
    rank        = np.empty(len(loops), dtype=np.intp)
    rank[order] = np.arange(len(loops))
    edge_loop   = np.repeat(np.arange(len(loops)), [len(loop) for loop in loops])
    tails       = flat[np.concatenate(loops)]
    heads       = flat[np.concatenate([np.roll(loop, -1) for loop in loops])]

    inside = np.zeros(len(loops), dtype=np.intp)
    senses = np.zeros(len(loops))
    for k in order:
        outside = 0
        if areas[k] > 0:
            # the edges of the loops before it that a ray from its point to +x
            # crosses: a loop crossed an odd number of times holds the point
            x, y = middle[k]
            crossed = np.flatnonzero((rank[edge_loop] < rank[k]) & ((tails[:, 1] > y) != (heads[:, 1] > y)))
            t       = (y - tails[crossed, 1]) / (heads[crossed, 1] - tails[crossed, 1])
            crossed = crossed[x < tails[crossed, 0] + t * (heads[crossed, 0] - tails[crossed, 0])]
            holders = np.flatnonzero(np.bincount(edge_loop[crossed], minlength=len(loops)) % 2)
            if holders.size:
                outside = inside[holders[np.argmax(rank[holders])]]

        inside[k] = outside + turns[k]
        senses[k] = float(inside[k] != 0) - float(outside != 0)

    return senses.tolist()


@dataclass(repr=False, eq=False)
class MeshData(ShapeData):
    """
    Polygonal descriptor representing an object with edges, faces and vertices.

    A shape: it holds no transform of its own. ``parent_uuid`` names the
    ``TransformData`` it sits under, which places it (:class:`ShapeData`);
    the points are in that transform's space, or the world's with none.

    ``normals`` are the shading normals the mesh stores: one a vertex, one a
    face corner, or the ones ``normal_indices`` name a corner each. A mesh
    that stores none (``normals`` None) is shaded by the normals Maya derives
    from its points, every edge soft unless it holds ``hard_edges``.
    ``normal_indices`` name stored normals only: held with no ``normals``
    they are refused, a ValueError, where the normals are read.
    ``get_face_vertex_normals()`` gives the normal of every corner, stored or
    derived.

    ``hard_edges`` are the edges the derived normals break at, a pair of
    vertices each: the corners around a vertex that no hard edge parts
    shade with one normal. The mesh holds each pair lower vertex first, the
    rows in order, each once, and assigning puts them so; None: every edge
    is soft. They change no shading while the mesh stores ``normals``. They
    also fold the surface ``sample`` and ``raycast`` work on, fully sharp,
    whether the mesh stores ``normals`` or not, and the surface
    ``subdivide`` works on when asked (``hard_edges=True``); each method's
    ``hard_edges=False``, ``subdivide``'s default, gives the surface of a
    mesh holding none. Any edge can be hard, a border edge too; a pair that
    is no edge of the mesh raises when the normals or that surface are first
    read. An operation that keeps faces (``delete_faces``, ``detach_faces``,
    ``triangulate``, ``merge``, ``from_faces``, ``from_vertices``,
    ``union``, ``difference``) keeps the hard edges that are still edges;
    ``subdivide`` keeps each as the edges it is cut into with
    ``hard_edges=True``, and drops them all by default; ``quadrangulate``,
    which rebuilds the faces, drops them all.

    ``colors`` are RGBA in 0..1, one a vertex, or the ones ``color_indices``
    name a corner each (a colour a corner: ``color_indices = arange``), as
    ``normals`` and ``normal_indices`` work. An operation that keeps face
    corners (``delete_faces``,
    ``detach_faces``, ``triangulate``, ``merge``) keeps their colours; one
    that rebuilds faces (``subdivide``, ``quadrangulate``, ``union``,
    ``difference``) drops them, as it drops the normals.
    """

    EQUALITY_TEST_IGNORE = ShapeData.EQUALITY_TEST_IGNORE + ["name"]

    indices:        Array(np.int32, "N")
    counts:         Array(np.int32, "N")
    points:         Array(np.float64, "N", 3)
    name:           Optional[str] = None
    hole_faces:     Optional[Array(np.int32, "N")] = None
    hole_counts:    Optional[Array(np.int32, "N")] = None
    hole_indices:   Optional[Array(np.int32, "N")] = None
    normals:        Optional[Array(np.float64, "N", 3)] = None
    normal_indices: Optional[Array(np.int32, "N")] = None
    colors:         Optional[Array(np.float64, "N", 4)] = None
    color_indices:  Optional[Array(np.int32, "N")] = None
    hard_edges:     Optional[Array(np.int32, "N", 2)] = None

    # --- cached attributes --- #
    _f2v = None  # faces to vertices
    _v2f = None  # vertices to faces
    _f2e = None  # faces to edges
    _v2e = None  # vertices to edges
    _e2f = None  # edges to faces
    _e2v = None  # edges to vertices

    _ue2f              = None  # unique edges to faces
    _ue2v              = None  # unique edges to vertices
    _f2ue              = None  # faces to unique edges
    _v2ue              = None  # vertices to unique edges
    _unique_edge_pairs = None  # unique edge pairs
    _unique_edges      = None  # unique edges

    _non_manifold_vertices = None  # non-manifold vertices
    _lamina_faces          = None  # lamina faces

    _border_vertices    = None  # vertex indices on an opened border
    _border_edges       = None  # edge indices on an opened border
    _border_faces       = None  # face indices on an opened border
    _overlap_vertices   = None  # overlapping vertex indices

    _face_normals       = None  # face normals
    _face_vertex_angles = None  # face-vertex angles

    _edge_lengths = None  # edge lengths
    _edge_normals = None  # edge normals

    _hard_groups  = None  # the corner groups hard_edges part, and how many

    _patch_normal_rows = None  # the 12 normals a face that fold the curved patches along hard_edges

    _triangles         = None  # faces identified as triangles
    _quads             = None  # faces identified as quads
    _ngons             = None  # faces identified as ngons (tsk tsk)
    _degenerate_faces  = None  # faces too short, or repeating a vertex
    _valence           = None  # valence per vertex
    _valid             = None  # topology validity

    # neighbors
    _v2ev = None  # vert to edge vertices
    _v2fv = None  # vert to face vertices
    _e2ve = None  # edge to vert edges
    _e2fe = None  # edge to face vertices
    _f2vf = None  # face to vert faces
    _f2ef = None  # face to edge faces

    # shells
    _shell_points = None  # shell points indices
    _shell_faces  = None  # shell faces indices
    _shell_edges  = None  # shell edges indices

    # raycast acceleration (lazily built BVH per topology)
    _bvh_bilinear = None  # BVH over per-face vertex AABBs (for bilinear raycast)
    _bvh_bezier   = None  # BVH over PN-Quad bicubic Bezier control-point AABBs
    _bvh_gregory  = None  # BVH over the Gregory patches' control-point AABBs

    # the private state an instance holds beside its fields: the caches above
    _STATE = (
        "_f2v", "_v2f", "_f2e", "_v2e", "_e2f", "_e2v",
        "_ue2f", "_ue2v", "_f2ue", "_v2ue", "_unique_edge_pairs", "_unique_edges",
        "_non_manifold_vertices", "_lamina_faces",
        "_border_vertices", "_border_edges", "_border_faces", "_overlap_vertices",
        "_face_normals", "_face_vertex_angles",
        "_edge_lengths", "_edge_normals",
        "_hard_groups", "_patch_normal_rows",
        "_triangles", "_quads", "_ngons", "_degenerate_faces", "_valence", "_valid",
        "_v2ev", "_v2fv", "_e2ve", "_e2fe", "_f2vf", "_f2ef",
        "_shell_points", "_shell_faces", "_shell_edges",
        "_bvh_bilinear", "_bvh_bezier", "_bvh_gregory",
    )

    # the caches a write of each field leaves stale (__setattr__): a write of
    # the points, those worked out of the points, their values or how many
    # there are; a write of the faces, every one; a write of hard_edges,
    # those that fold along them. No cache reads the stored normals.
    _STALE_AFTER = {
        "points": frozenset((
            "_face_normals", "_face_vertex_angles", "_edge_lengths", "_edge_normals",
            "_overlap_vertices", "_patch_normal_rows", "_degenerate_faces", "_valid", "_shell_points",
            "_bvh_bilinear", "_bvh_bezier", "_bvh_gregory",
        )),
        "hard_edges": frozenset(("_hard_groups", "_patch_normal_rows", "_bvh_bezier", "_bvh_gregory")),
        **dict.fromkeys(("indices", "counts", "hole_faces", "hole_counts", "hole_indices"), frozenset(_STATE)),
    }

    def __setattr__(self, name: str, value) -> None:
        """
        A write of ``points`` drops what was worked out of the points before
        it: the face normals, the corner angles, the edge lengths and
        normals, the overlapping vertices, the normals that fold the curved
        patches along ``hard_edges``, what reads how many points there are
        (``valid``, the degenerate faces, the shells as points) and the BVHs
        ``raycast`` casts through. So ``get_face_normals()``,
        ``get_vertex_normals()``, ``sample`` and ``raycast`` answer for the
        new points. A write of the faces (``indices``, ``counts``, the hole
        fields) drops every cache. A write inside the array
        (``mesh.points[:, 1] += 5``) is not seen: pass the normals' getters
        ``force=True`` after one, or assign the array back
        (``mesh.points = mesh.points``), which drops the BVHs too.

        A write of ``hard_edges`` is held in one form: each pair lower
        vertex first, the rows in order, each once, None for no pair. The
        array given is left as it is, and the corner groups worked out of
        the pairs before it are dropped, with the normals that fold the
        curved patches along them and the BEZIER and GREGORY BVHs built over
        those patches. A write of the stored ``normals`` drops nothing: no
        cache reads them.
        """
        super().__setattr__(name, value)
        stale = self._STALE_AFTER.get(name)
        if stale is None:
            return
        if name == "hard_edges":
            pairs = self.__dict__.get("hard_edges")
            if pairs is not None:
                object.__setattr__(self, "hard_edges", _canonical_pairs(pairs))
        for cache in stale.intersection(self.__dict__):
            object.__setattr__(self, cache, None)

    def _compute_edges(self):
        # compute e2v and e2f
        self._ue2v, self._ue2f = compute_e2v_e2f(self.indices, self.counts)

        # a face with holes: each of its loops closes on itself, where the
        # kernel closes the whole face as one loop
        if self.hole_faces is not None:
            next_corner, _ = self._get_corner_loops()
            self._ue2v[:, 1] = self.indices[next_corner]

        # derive f2e from e2f
        self._f2ue = stream_to_matrix(np.arange(self._ue2f.size), self.counts)

        # derive e2f from e2v
        edges, e0, e1 = matrix_row_overlaps(self._ue2v, exact=False)
        self._unique_edges      = edges
        self._unique_edge_pairs = np.array([e0, e1]).T

        self._ue2f = matrix_row_combine(self._ue2f, e0, e1)
        self._ue2f = matrix_row_combine(self._ue2f, e1, e0)
        self._e2f  = self._ue2f[edges]
        self._e2v  = self._ue2v[edges]
        self._f2e  = indices_replace(self._f2ue, e0, e1, collapse=True)

    @property
    def area(self):
        return np.sum(self.get_face_areas())

    @property
    def f2v(self):
        # face to vertices
        if self._f2v is None:
            self._f2v = stream_to_matrix(self.indices, self.counts)
        return self._f2v

    @property
    def v2f(self):
        # vertices to faces: a row for each point up to the last one a face
        # holds, a point no face holds all -1
        if self._v2f is None:
            unique, unique_counts = np.unique(self.indices, return_counts=True)
            self._v2f = compute_v2x(self.f2v, (_rows_up_to(unique), unique_counts.max()))
        return self._v2f

    @property
    def f2e(self):
        # faces to edges
        if self._f2e is None:
            self._compute_edges()
        return self._f2e

    @property
    def f2ue(self):
        # faces to unique edges
        if self._f2ue is None:
            self._compute_edges()
        return self._f2ue

    @property
    def ue2f(self):
        # unique edges to faces
        if self._ue2f is None:
            self._compute_edges()
        return self._ue2f

    @property
    def ue2v(self):
        # unique edges to vertices
        if self._ue2v is None:
            self._compute_edges()
        return self._ue2v

    @property
    def ue(self):
        # unique edge indices
        if self._unique_edges is None:
            self._compute_edges()
        return self._unique_edges

    @property
    def uep(self):
        # unique edge index pairs
        if self._unique_edge_pairs is None:
            self._compute_edges()
        return self._unique_edge_pairs

    @property
    def v2e(self):
        # vertices to edges, a row a point as v2f has them
        if self._v2e is None:
            unique, unique_counts = np.unique(self.e2v, return_counts=True)
            self._v2e = compute_v2x(self.e2v, (_rows_up_to(unique), unique_counts.max()))
        return self._v2e

    @property
    def v2ue(self):
        # vertices to unique edges, a row a point as v2f has them
        if self._v2ue is None:
            unique, unique_counts = np.unique(self.ue2v, return_counts=True)
            self._v2ue = compute_v2x(self.ue2v, (_rows_up_to(unique), unique_counts.max()))
        return self._v2ue

    @property
    def e2f(self):
        # edges to faces
        if self._e2f is None:
            self._compute_edges()
        return self._e2f

    @property
    def e2v(self):
        # edges to vertices
        if self._e2v is None:
            self._compute_edges()
        return self._e2v

    def faces_to_vertices(self, faces: np.ndarray) -> np.ndarray:
        """returns the vertices for a given set of faces"""
        indices = np.unique(self.f2v[faces])
        return indices[indices >= 0]

    def edges_to_vertices(self, edges: np.ndarray) -> np.ndarray:
        """returns the vertices for a given set of edges"""
        return np.unique(self.e2v[edges])

    def edges_to_vertex_pairs(self, edges: np.ndarray) -> np.ndarray:
        """returns the vertex pairs for a given set of edges"""

        # return vertices sorted low-high
        pairs = np.sort(self.e2v[edges], axis=1)
        return pairs.ravel()

    def vertices_to_faces(self, verts: np.ndarray) -> np.ndarray:
        """returns the vertices for a given set of faces"""
        indices = np.unique(self.v2f[verts])
        return indices[indices >= 0]

    def vertices_to_edges(self, verts: np.ndarray) -> np.ndarray:
        """returns the edges for a given set of vertices"""

        edges = np.unique(self.v2e[verts])
        return edges[edges >= 0]

    def vertex_pairs_to_edges(self, verts: np.ndarray) -> np.ndarray:
        """returns the edges for a given set of vertex pairs"""

        verts = np.asarray(verts, dtype="int")
        verts = verts.reshape(-1, 2)       # reshape [0,1,1,2] --> [[0,1],[1,2]]
        verts = np.sort(verts, axis=1)     # sort low-high (in case unsorted)
        edges = np.sort(self.e2v, axis=1)  # sort low-high

        # find the matching pairs
        tree = cKDTree(edges)
        d, idx = tree.query(verts)

        # pairs which are not found will have a distance > 0
        test = np.where(d > 0)[0]
        if test.size > 0:
            raise RuntimeError(f"{repr(verts[test])} are not valid vertex pairs!")

        return idx

    @property
    def valid(self):
        # validity test:
        # all indices are used and within range (0 to npoints-1)
        # all polygon counts sum up to point size
        # every face is a polygon, or absent -- a count of zero is a UVData
        # hole and stays legal
        if self._valid is None:
            if self.indices.size == 0:
                self._valid = self.points.shape[0] == 0
            else:
                unique_idx = np.unique(self.indices)
                self._valid = np.all(
                    [
                        unique_idx[0] == 0,
                        unique_idx[-1] == self.points.shape[0] - 1,
                        unique_idx.size == self.points.shape[0],
                        np.sum(self.counts) == self.indices.size,
                        self.get_degenerate_faces().size == 0,
                    ]
                )
        return self._valid

    @property
    def triangles(self):
        """returns the triangle count for the mesh"""
        return self.get_triangles().size

    @property
    def quads(self):
        """returns the quad count for the mesh"""
        return self.get_quads().size

    @property
    def ngons(self):
        """returns the ngon count for the mesh"""
        return self.get_ngons().size

    @property
    def has_degenerate_faces(self):
        """returns True if any face cannot be a polygon"""
        return self.get_degenerate_faces().size > 0

    @property
    def valence(self):
        """returns the max valence for the mesh vertices"""
        return self.get_valence().max()

    @property
    def point_count(self):
        """returns the mesh's vertex count"""
        return self.points.shape[0]

    @property
    def face_count(self):
        """returns the mesh's face count"""
        return self.counts.size

    @property
    def edge_count(self):
        """returns the mesh's face count"""
        return self.e2v.shape[0]

    @property
    def open(self):
        """returns True if mesh has border edges"""
        return len(self.get_border_vertices()) > 0

    @property
    def closed(self):
        """returns True if mesh has no border edges"""
        return not self.open

    @property
    def geometry(self):
        """returns what you'd consider the geometric construct"""
        return self.f2v

    @property
    def topology_hash(self) -> str:
        """
        The signature of the mesh's structure: a 32-character hex digest of
        its vertex count, its faces (``counts`` and ``indices``) and its hole
        streams, in that order, each behind its length. Two meshes with the
        same value share their vertex numbering and face order, so data that
        follows a mesh (weights, targets, UV sets, colours, materials) fits
        either; the points, the name, the uuids, the normals, the colours and
        the UV sets play no part. Stable across sessions and machines: blake2b
        over little-endian int32 bytes behind a version prefix. Computed on
        each call, so a stream written in place is seen.
        """
        digest = hashlib.blake2b(b"cgmath.topology.1", digest_size=16)
        digest.update(struct.pack("<q", int(self.point_count)))
        for stream in (self.counts, self.indices, self.hole_faces, self.hole_counts, self.hole_indices):
            held = b"" if stream is None else np.ascontiguousarray(stream, dtype="<i4").tobytes()
            digest.update(struct.pack("<q", len(held)))
            digest.update(held)
        return digest.hexdigest()

    @property
    def points4(self):
        """returns self.points as a 4d sequence for matrix math purposes"""
        points                            = np.zeros((self.points.shape[0], 4))
        points[:, : self.points.shape[1]] = self.points
        points[:, -1]                     = 1
        return points

    def get_triangles(self):
        """returns the face indices that are triangles"""
        if self._triangles is None:
            self._triangles = np.where(self.counts == 3)[0]
        return self._triangles

    def get_quads(self):
        """returns the face indices that are quads"""
        if self._quads is None:
            self._quads = np.where(self.counts == 4)[0]
        return self._quads

    def get_ngons(self):
        """returns the face ngon count"""
        if self._ngons is None:
            self._ngons = np.where(self.counts > 4)[0]
        return self._ngons

    def get_degenerate_faces(self):
        """returns the face indices that cannot be a polygon

        A face qualifies by holding fewer than three vertices, or by naming
        the same vertex more than once -- a triangle written as a quad by
        repeating a vertex still encloses area, so get_zero_area_faces will
        not see it. A count of zero is a hole, which UVData uses
        deliberately and fill_holes repairs, so it is not reported here.
        """
        if self._degenerate_faces is None:
            geometry = self.geometry
            sentinel = self.points.shape[0]
            ordered  = np.sort(np.where(geometry >= 0, geometry, sentinel), axis=1)

            repeated = np.zeros(self.counts.shape, dtype=bool)
            if ordered.shape[1] > 1:
                repeated = (
                    (np.diff(ordered, axis=1) == 0) & (ordered[:, :-1] < sentinel)
                ).any(axis=1)

            self._degenerate_faces = np.where(
                (self.counts > 0) & ((self.counts < 3) | repeated)
            )[0]
        return self._degenerate_faces

    def get_valence(self):
        """returns the number of edges connected to a vertex"""
        if self._valence is None:
            self._valence = np.sum(self.v2e >= 0, axis=1)
        return self._valence

    # ------------------------------ GEOMETRY TESTS ------------------------------ #

    def get_unused_points(self):
        """returns indices of unused points"""
        unique_idx = np.unique(self.indices)
        return np.setdiff1d(np.arange(self.points.shape[0]), unique_idx)

    def get_zero_area_faces(self, tolerance=1e-12):
        """returns the face indices enclosing no area

        Catches what a vertex count cannot: collinear points and coincident
        points. Note that a face repeating a vertex is only caught here when
        the repeat cancels, so get_degenerate_faces covers that case.

        Args:
            tolerance: Faces at or below this area count as empty.
        """
        faces = np.where(self.counts > 0)[0]
        if faces.size == 0:
            return np.array([], dtype=int)

        points = self.points
        if points.shape[1] < 3:
            # newell needs three components, and a uv plane's shoelace area
            # is exactly the term the padding leaves behind
            padded                       = np.zeros((points.shape[0], 3))
            padded[:, : points.shape[1]] = points
            points                       = padded

        # _newell_normals miscomputes the face preceding a zero count, and a
        # hole contributes no entries to the stream, so dropping holes from
        # counts alone leaves indices already correct
        normals = _newell_normals(
            points, self.indices, self.counts[faces], normalize=False
        )
        return faces[np.linalg.norm(normals, axis=1) * 0.5 <= tolerance]

    def get_lamina_faces(self):
        """returns lamina faces"""
        if self._lamina_faces is None:
            self._lamina_faces = matrix_row_overlaps(self.f2v, exact=False)[1]

        return self._lamina_faces

    def get_non_manifold_vertices(self):
        """returns non-manifold vertices"""

        if self._non_manifold_vertices is None:
            # winding order test
            a    = self.ue2v[self.uep[:, 0]]
            b    = self.ue2v[self.uep[:, 1]]
            mask = np.where((a == b).all(axis=1))[0]
            winding_order_test = np.concatenate(
                [self.ue2v[self.uep[:, 0][mask]], self.ue2v[self.uep[:, 1][mask]]]
            )

            # shared edge test
            mask             = np.sum(self.e2f >= 0, axis=1) > 2
            shared_edge_test = self.e2v[mask]

            # shared vertex test
            indices = np.where(np.sum(self.v2f >= 0, axis=1) > 1)[0]
            edges   = self.f2e[self.v2f[indices]]
            if edges.size > 0:
                edges              = edges.reshape(edges.shape[0], -1)
                shared_vertex_test = indices[shared_edges_test(edges)]
            else:
                shared_vertex_test = []

            # disconnected fan test
            disconnected_fan_test = np.array([], dtype="int")
            for border in self.get_border_edges():
                vertices = self.e2v[border]
                vertices, counts = np.unique(vertices, return_counts=True)
                vertices = vertices[counts > 2]
                disconnected_fan_test = np.concatenate(
                    [disconnected_fan_test, vertices]
                )

            self._non_manifold_vertices = np.concatenate(
                [
                    winding_order_test.ravel(),
                    shared_edge_test.ravel(),
                    shared_vertex_test,
                    disconnected_fan_test,
                ]
            )

            self._non_manifold_vertices = np.unique(self._non_manifold_vertices)

        return self._non_manifold_vertices

    # -------------------------------- NEIGHBORS --------------------------------- #
    def get_face_vertex_geodesic_neighborhood(
        self,
        n:              int        | None = None,
        max_distance:   float      | None = None,
        indices:        np.ndarray | None = None,
        distance_format                   = "sparse",
    ):
        """
        Compute the topological face vertex neighborhood with distances using Dijkstra's algorithm

        Args:
            n: Number of hops to grow the neighborhood. If None, explores all reachable vertices.
            max_distance: Maximum cumulative distance threshold. If None, no distance limit.
            indices: Vertex indices to compute neighborhoods for. If None, computes for all vertices.
            distance_format: Output format for distances. "sparse", "dense", or "shortest".
        """

        # get connectivity matrix and sample distances
        conn_matrix    = self.get_face_vertex_neighbors()
        conn_distances = compute_neighbor_distances(conn_matrix, self.points)

        # return the desired data
        return compute_topological_neighborhood(
            conn_matrix,
            num_hops        = n,
            indices         = indices,
            distances       = conn_distances,
            max_distance    = max_distance,
            distance_format = distance_format,
        )

    def get_edge_vertex_geodesic_neighborhood(
        self,
        n:              int        | None = None,
        max_distance:   float      | None = None,
        indices:        np.ndarray | None = None,
        distance_format                   = "sparse",
    ):
        """
        Compute the topological edge vertex neighborhood with distances using Dijkstra's algorithm

        Args:
            n: Number of hops to grow the neighborhood. If None, explores all reachable vertices.
            max_distance: Maximum cumulative distance threshold. If None, no distance limit.
            indices: Vertex indices to compute neighborhoods for. If None, computes for all vertices.
            distance_format: Output format for distances. "sparse", "dense", or "shortest".
        """
        # get connectivity matrix and sample distances
        conn_matrix    = self.get_edge_vertex_neighbors()
        conn_distances = compute_neighbor_distances(conn_matrix, self.points)

        # return the desired data
        return compute_topological_neighborhood(
            conn_matrix,
            num_hops        = n,
            indices         = indices,
            distances       = conn_distances,
            max_distance    = max_distance,
            distance_format = distance_format,
        )

    def get_face_edge_geodesic_neighborhood(
        self,
        n:              int        | None = None,
        max_distance:   float      | None = None,
        indices:        np.ndarray | None = None,
        distance_format                   = "sparse",
    ):
        """
        Compute the topological face edge neighborhood with distances using Dijkstra's algorithm

        Args:
            n: Number of hops to grow the neighborhood. If None, explores all reachable edges.
            max_distance: Maximum cumulative distance threshold. If None, no distance limit.
            indices: Edge indices to compute neighborhoods for. If None, computes for all edges.
            distance_format: Output format for distances. "sparse", "dense", or "shortest".
        """
        # get connectivity matrix and sample distances
        conn_matrix    = self.get_face_edge_neighbors()
        edge_centers   = self.points[self.e2v].mean(axis=1)
        conn_distances = compute_neighbor_distances(conn_matrix, edge_centers)

        # return the desired data
        return compute_topological_neighborhood(
            conn_matrix,
            num_hops        = n,
            indices         = indices,
            distances       = conn_distances,
            max_distance    = max_distance,
            distance_format = distance_format,
        )

    def get_vertex_edge_geodesic_neighborhood(
        self,
        n:              int        | None = None,
        max_distance:   float      | None = None,
        indices:        np.ndarray | None = None,
        distance_format                   = "sparse",
    ):
        """
        Compute the topological vertex edge neighborhood with distances using Dijkstra's algorithm

        Args:
            n: Number of hops to grow the neighborhood. If None, explores all reachable edges.
            max_distance: Maximum cumulative distance threshold. If None, no distance limit.
            indices: Edge indices to compute neighborhoods for. If None, computes for all edges.
            distance_format: Output format for distances. "sparse", "dense", or "shortest".
        """
        # get connectivity matrix and sample distances
        conn_matrix    = self.get_vertex_edge_neighbors()
        edge_centers   = self.points[self.e2v].mean(axis=1)
        conn_distances = compute_neighbor_distances(conn_matrix, edge_centers)

        # return the desired data
        return compute_topological_neighborhood(
            conn_matrix,
            num_hops        = n,
            indices         = indices,
            distances       = conn_distances,
            max_distance    = max_distance,
            distance_format = distance_format,
        )

    def get_vertex_face_geodesic_neighborhood(
        self,
        n:              int        | None = None,
        max_distance:   float      | None = None,
        indices:        np.ndarray | None = None,
        distance_format                   = "sparse",
    ):
        """
        Compute the topological vertex face neighborhood with distances using Dijkstra's algorithm

        Args:
            n: Number of hops to grow the neighborhood. If None, explores all reachable faces.
            max_distance: Maximum cumulative distance threshold. If None, no distance limit.
            indices: Face indices to compute neighborhoods for. If None, computes for all faces.
            distance_format: Output format for distances. "sparse", "dense", or "shortest".
        """
        # get connectivity matrix and sample distances
        conn_matrix    = self.get_vertex_face_neighbors()
        face_centroids = compute_centroids(self.points, self.f2v)
        conn_distances = compute_neighbor_distances(conn_matrix, face_centroids)

        # return the desired data
        return compute_topological_neighborhood(
            conn_matrix,
            num_hops        = n,
            indices         = indices,
            distances       = conn_distances,
            max_distance    = max_distance,
            distance_format = distance_format,
        )

    def get_edge_face_geodesic_neighborhood(
        self,
        n:              int        | None = None,
        max_distance:   float      | None = None,
        indices:        np.ndarray | None = None,
        distance_format                   = "sparse",
    ):
        """
        Compute the topological edge face neighborhood with distances using Dijkstra's algorithm

        Args:
            n: Number of hops to grow the neighborhood. If None, explores all reachable faces.
            max_distance: Maximum cumulative distance threshold. If None, no distance limit.
            indices: Face indices to compute neighborhoods for. If None, computes for all faces.
            distance_format: Output format for distances. "sparse", "dense", or "shortest".
        """
        # get connectivity matrix and sample distances
        conn_matrix    = self.get_edge_face_neighbors()
        face_centroids = compute_centroids(self.points, self.f2v)
        conn_distances = compute_neighbor_distances(conn_matrix, face_centroids)

        # return the desired data
        return compute_topological_neighborhood(
            conn_matrix,
            num_hops        = n,
            indices         = indices,
            distances       = conn_distances,
            max_distance    = max_distance,
            distance_format = distance_format,
        )

    def get_edge_vertex_neighbors(self, n: int = 0) -> np.ndarray:
        """return a matrix of vertices neighboring connected edges to vertices"""
        if n == 0:
            if self._v2ev is None:
                self._v2ev = compute_neighbors(self.v2e, self.e2v, n=n)
            return self._v2ev
        return compute_neighbors(self.v2e, self.e2v, n=n)

    def get_face_vertex_neighbors(self, n: int = 0) -> np.ndarray:
        """return a matrix of vertices neighboring connected faces to vertices"""
        if n == 0:
            if self._v2fv is None:
                self._v2fv = compute_neighbors(self.v2f, self.f2v, n=n)
            return self._v2fv
        return compute_neighbors(self.v2f, self.f2v, n=n)

    def get_vertex_edge_neighbors(self, n: int = 0) -> np.ndarray:
        """return a matrix of edges neighboring connected vertices to edges"""
        if n == 0:
            if self._e2ve is None:
                self._e2ve = compute_neighbors(self.e2v, self.v2e, n=n)
            return self._e2ve
        return compute_neighbors(self.e2v, self.v2e, n=n)

    def get_face_edge_neighbors(self, n: int = 0) -> np.ndarray:
        """return a matrix of edges neighboring connected faces to edges"""
        if n == 0:
            if self._e2fe is None:
                self._e2fe = compute_neighbors(self.e2f, self.f2e, n=n)
            return self._e2fe
        return compute_neighbors(self.e2f, self.f2e, n=n)

    def get_vertex_face_neighbors(self, n: int = 0) -> np.ndarray:
        """return a matrix of faces neighboring connected vertices to faces"""
        if n == 0:
            if self._f2vf is None:
                self._f2vf = compute_neighbors(self.f2v, self.v2f, n=n)
            return self._f2vf
        return compute_neighbors(self.f2v, self.v2f, n=n)

    def get_edge_face_neighbors(self, n: int = 0) -> np.ndarray:
        """return a matrix of faces neighboring connected edges to faces"""
        if n == 0:
            if self._f2ef is None:
                self._f2ef = compute_neighbors(self.f2e, self.e2f, n=n)
            return self._f2ef
        return compute_neighbors(self.f2e, self.e2f, n=n)

    def _shrink_indices(
        self, indices: np.ndarray, neighbors: np.ndarray, borders: np.ndarray, n=1
    ):
        """shrinks indices by n steps"""
        indices = np.asarray(indices, dtype=int)

        while n > 0 and indices.size > 0:
            n -= 1
            expanded = neighbors[indices]
            mask     = np.isin(expanded, indices) | (expanded == -1)
            indices  = indices[np.all(mask, axis=1)]

            # remove borders (happens only once)
            if borders is not None:
                indices = np.setdiff1d(indices, borders)
                borders = None

        return indices

    def shrink_face_vertex_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """shrinks face vertex indices by n steps"""
        neighbors = self.get_face_vertex_neighbors()
        borders   = self.get_border_vertices(flatten=True)
        return self._shrink_indices(indices, neighbors, borders, n=n)

    def shrink_edge_vertex_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """shrinks edge vertex indices by n steps"""
        neighbors = self.get_edge_vertex_neighbors()
        borders   = self.get_border_vertices(flatten=True)
        return self._shrink_indices(indices, neighbors, borders, n=n)

    def shrink_face_edge_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """shrinks face edge indices by n steps"""
        neighbors = self.get_face_edge_neighbors()
        borders   = self.get_border_edges(flatten=True)
        return self._shrink_indices(indices, neighbors, borders, n=n)

    def shrink_vertex_edge_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """shrinks vertex edge indices by n steps"""
        neighbors = self.get_vertex_edge_neighbors()
        borders   = self.get_border_edges(flatten=True)
        return self._shrink_indices(indices, neighbors, borders, n=n)

    def shrink_vertex_face_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """shrinks vertex face indices by n steps"""
        neighbors = self.get_vertex_face_neighbors()
        borders   = self.get_border_faces(flatten=True)
        return self._shrink_indices(indices, neighbors, borders, n=n)

    def shrink_edge_face_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """shrinks vertex face indices by n steps"""
        neighbors = self.get_edge_face_neighbors()
        borders   = self.get_border_faces(flatten=True)
        return self._shrink_indices(indices, neighbors, borders, n=n)

    def _grow_indices(self, indices: np.ndarray, neighbors: np.ndarray, n=1):
        """grows indices by n steps"""
        indices = np.asarray(indices, dtype=int)
        while n > 0 and indices.size > 0 and neighbors.size > neighbors.shape[0]:
            n -= 1
            grown   = np.concatenate([indices, neighbors[indices].ravel()])
            grown   = grown[grown >= 0]  # remove -1's
            indices = np.unique(grown)

        return indices

    def grow_face_vertex_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """grows face vertex indices by n steps"""
        neighbors = self.get_face_vertex_neighbors()
        return self._grow_indices(indices, neighbors, n=n)

    def grow_edge_vertex_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """grows edge vertex indices by n steps"""
        neighbors = self.get_edge_vertex_neighbors()
        return self._grow_indices(indices, neighbors, n=n)

    def grow_vertex_edge_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """grows vertex edge indices by n steps"""
        neighbors = self.get_vertex_edge_neighbors()
        return self._grow_indices(indices, neighbors, n=n)

    def grow_face_edge_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """grows face edge indices by n steps"""
        neighbors = self.get_face_edge_neighbors()
        return self._grow_indices(indices, neighbors, n=n)

    def grow_edge_face_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """grows edge face indices by n steps"""
        neighbors = self.get_edge_face_neighbors()
        return self._grow_indices(indices, neighbors, n=n)

    def grow_vertex_face_indices(self, indices: np.ndarray, n: int = 1) -> np.ndarray:
        """grows vertex face indices by n steps"""
        neighbors = self.get_vertex_face_neighbors()
        return self._grow_indices(indices, neighbors, n=n)

    # --------------------------------- CLUSTERS --------------------------------- #
    @staticmethod
    def _compute_clusters(
        indices: np.ndarray, neighbors: np.ndarray
    ) -> List[np.ndarray]:
        def dfs(node, component):
            stack = [node]
            while stack:
                current = stack.pop()
                if current not in visited:
                    visited.add(current)
                    component.append(current)

                    # add neighbors that are in the cluster and not visited
                    for neighbor in neighbors[current]:
                        if (
                            neighbor > -1
                            and neighbor in cluster_set
                            and neighbor not in visited
                        ):
                            stack.append(neighbor)

        # find all connected indices
        cluster     = np.unique(indices)
        cluster     = cluster[cluster > -1]  # remove -1's
        cluster_set = set(cluster)
        visited     = set()
        components  = []
        for node in cluster:
            if node not in visited:
                component = []
                dfs(node, component)
                components.append(np.sort(component))

        return components

    def get_face_vertex_clusters(self, indices: np.ndarray) -> List[np.ndarray]:
        """convert face vertex indices to clusters"""
        neighbors = self.get_face_vertex_neighbors()
        return self._compute_clusters(indices, neighbors)

    def get_edge_vertex_clusters(self, indices: np.ndarray) -> List[np.ndarray]:
        """convert edge vertex indices to clusters"""
        neighbors = self.get_edge_vertex_neighbors()
        return self._compute_clusters(indices, neighbors)

    def get_vertex_edge_clusters(self, indices: np.ndarray) -> List[np.ndarray]:
        """convert vertex edge indices to clusters"""
        neighbors = self.get_vertex_edge_neighbors()
        return self._compute_clusters(indices, neighbors)

    def get_face_edge_clusters(self, indices: np.ndarray) -> List[np.ndarray]:
        """convert face edge indices to clusters"""
        neighbors = self.get_face_edge_neighbors()
        return self._compute_clusters(indices, neighbors)

    def get_edge_face_clusters(self, indices: np.ndarray) -> List[np.ndarray]:
        """convert edge face indices to clusters"""
        neighbors = self.get_edge_face_neighbors()
        return self._compute_clusters(indices, neighbors)

    def get_vertex_face_clusters(self, indices: np.ndarray) -> List[np.ndarray]:
        """convert vertex face indices to clusters"""
        neighbors = self.get_vertex_face_neighbors()
        return self._compute_clusters(indices, neighbors)

    @property
    def shell_edges(self):
        """returns the shells as edge indices"""
        if self._shell_edges is None:
            indices           = np.arange(self.edge_count)
            self._shell_edges = self.get_face_edge_clusters(indices)

        return self._shell_edges

    @property
    def shell_points(self):
        """returns the shells as point indices"""
        if self._shell_points is None:
            indices            = np.arange(self.point_count)
            self._shell_points = self.get_face_vertex_clusters(indices)

        return self._shell_points

    @property
    def shell_faces(self):
        """returns the shells as face indices"""
        if self._shell_faces is None:
            indices           = np.arange(self.face_count)
            self._shell_faces = self.get_vertex_face_clusters(indices)

        return self._shell_faces

    @property
    def shell_count(self):
        """returns the number of shells"""
        return len(self.shell_faces)

    # --------------------------------- BORDERS ---------------------------------- #

    def _compute_borders(self):
        """computes polygon borders"""
        if self._e2v is None:
            self._compute_edges()

        # build border data
        counts       = np.sum(self.e2f >= 0, axis=1) == 1
        edge_indices = np.where(counts)[0]
        edge_borders = self.e2v[edge_indices]

        # start marching
        self._border_vertices = []
        self._border_edges    = []

        while edge_borders.shape[0] > 0:
            vertices     = edge_borders[0]
            edges        = [edge_indices[0]]
            edge_borders = edge_borders[1:]
            edge_indices = edge_indices[1:]

            while edge_borders.shape[0] > 0:
                mask      = np.isin(edge_borders, vertices)
                mask_rows = np.sum(mask, axis=1) > 0
                if np.any(mask_rows):
                    new_vertices = edge_borders[mask_rows][~mask[mask_rows]]
                    new_edges    = edge_indices[mask_rows]
                    vertices     = np.unique(np.concatenate((new_vertices, vertices)))
                    edges        = np.unique(np.concatenate((new_edges, edges)))
                else:
                    break

                edge_borders = edge_borders[~mask_rows]
                edge_indices = edge_indices[~mask_rows]

            # append to loops, int32 as the mesh's own indices
            self._border_vertices.append(np.asarray(vertices, dtype=np.int32))
            self._border_edges.append(np.asarray(edges, dtype=np.int32))

            # sort by size
            self._border_edges    = sorted(self._border_edges, key=len)
            self._border_vertices = sorted(self._border_vertices, key=len)

    @staticmethod
    def _flatten_borders(loops):
        """every index in the border loops, as one array: empty with no border"""
        if len(loops) == 0:
            return np.empty(0, dtype=np.int32)
        if len(loops) == 1:
            return loops[0]
        return np.unique(np.concatenate(loops))

    def get_border_vertices(self, flatten=False):
        """
        returns all border vertices as int32 arrays, one per border loop, or
        one array of them all when flatten is True (empty on a closed mesh)
        """

        if self._border_vertices is None:
            self._compute_borders()

        if flatten:
            return self._flatten_borders(self._border_vertices)

        return self._border_vertices

    def get_border_edges(self, flatten=False):
        """
        returns all border edges as int32 arrays, one per border loop, or one
        array of them all when flatten is True (empty on a closed mesh)
        """

        if self._border_edges is None:
            self._compute_borders()

        if flatten:
            return self._flatten_borders(self._border_edges)

        return self._border_edges

    def get_border_faces(self, flatten=False):
        """
        returns all border faces as int32 arrays, one per border loop, or one
        array of them all when flatten is True (empty on a closed mesh)
        """
        if self._border_faces is None:
            self._compute_borders()
            self._border_faces = []
            for vertices in self.get_border_vertices():
                faces = np.any(np.isin(self.f2v, vertices), axis=1)
                self._border_faces.append(np.where(faces)[0].astype(np.int32))

        if flatten:
            return self._flatten_borders(self._border_faces)

        return self._border_faces

    def get_overlap_vertices(self, tolerance=1e-6):
        """returns overlapping pairs of vertices"""
        if self._overlap_vertices is None:
            tree                   = cKDTree(self.points)
            duplicates             = tree.query_pairs(r=tolerance, output_type="ndarray")
            self._overlap_vertices = duplicates

        return self._overlap_vertices

    def get_face_areas(
        self,
        method:    AreaMethod | str = AreaMethod.GAUSS,
        samples:   int              = 10,
        tolerance: float            = 1e-4,
    ):
        """
        returns a face area approximation. Triangles and quads are measured
        by the given method; an n-gon, which has no patch to integrate, is
        measured as the triangles it triangulates into, whatever the method.
        A repeated corner (an edge of length 0) is dropped first, and an n-gon
        that comes back through one vertex is measured as the region the
        loops it makes there enclose: a loop beside another adds to it (a
        bowtie, a figure 8, whichever way each lobe turns), a loop inside
        another wound against it is a hole and is taken off (a keyhole, a
        hole touching a corner), and one wound with it adds nothing, its
        region enclosed already. An n-gon whose points lie on one line cannot
        be triangulated: its area is 0, as a flat triangle's or quad's is.
        AreaMethod.TRIANGULATE measures the triangles triangulate() makes of
        the whole mesh, so it raises on most of these: where triangulate()
        raises (points on one line, a repeated corner, many faces that come
        back through a vertex) and on an n-gon it makes no triangle of (a
        loop walked twice). The triangles it does make of such a face need
        not cover the region above; they are what it measures. A quad the
        triangulate rules leave whole (neither diagonal makes two triangles
        facing one way, of like size: a bowtie, a quad with an edge next to
        nothing) is measured whole, by 2x2 Gauss.
        """
        method = AreaMethod(method)

        # n-gons measured apart, every other face as asked
        ngons = self.counts > 4
        if np.any(ngons) and method != AreaMethod.TRIANGULATE:
            areas  = self._get_ngon_areas()
            others = ~ngons
            if np.any(others):
                faces = type(self)(
                    indices = self.indices[np.repeat(others, self.counts)],
                    counts  = self.counts[others],
                    points  = self.points,
                )
                areas[others] = faces.get_face_areas(
                    method    = method,
                    samples   = samples,
                    tolerance = tolerance,
                )
            return areas

        if method in (AreaMethod.ADAPTIVE, AreaMethod.QUADRATURE, AreaMethod.GAUSS):
            return integrate(
                self.points,
                self.geometry,
                samples   = samples,
                method    = method.value,
                tolerance = tolerance,
            )

        elif method == AreaMethod.PLANAR:
            # split the mesh into individual faces
            indices = np.arange(self.counts.sum())
            points  = self.points[self.geometry[self.geometry >= 0]]
            planar  = MeshData(indices=indices, points=points, counts=self.counts)

            # return planar areas
            uv = np.ones((planar.face_count, 2)) * 0.5
            U, V = bilinear_vectors(planar.points, planar.geometry, uv)
            N = np.cross(U, V)
            N /= (np.einsum("...i,...i", N, N) ** 0.5)[:, None]
            N = np.repeat(N, planar.counts, axis=0)

            p = (
                planar.points[planar.geometry]
                - planar.points[planar.geometry][:, 0, None]
            )
            p             = p[planar.geometry >= 0]
            d             = np.einsum("...i,...i", p, N)
            planar.points = planar.points - N * d[:, None]

            return planar.get_face_areas(
                samples   = samples,
                method    = AreaMethod.GAUSS,
                tolerance = tolerance,
            )

        elif method == AreaMethod.TRIANGULATE:
            # return areas as triangulated faces
            copy  = self.copy()
            rules = self.get_triangulate_rules(method="fast")

            # an n-gon the triangulator makes no triangle of stays whole in
            # the copy: it has no triangles to measure
            whole = [face_id for face_id, local_tris in rules.ngon_tris.items() if len(local_tris) == 0]
            if whole:
                raise NotImplementedError(
                    f"AreaMethod.TRIANGULATE: triangulate() makes no triangle of n-gon faces {whole}. "
                    "Measure them with another AreaMethod."
                )

            copy.triangulate(rules=rules)  # preserve_order=True keeps face order
            tri_areas = copy.get_face_areas(
                samples   = samples,
                method    = AreaMethod.GAUSS,
                tolerance = tolerance,
            )

            # map the copy's face areas back to the faces they came from: a
            # triangle is one face there, a quad two where its rule splits it
            # and one where the rules leave it whole (-1: neither diagonal
            # makes two triangles facing one way, of like size), an n-gon
            # len(ngon_tris[face_id]).
            quads                   = self.counts == 4
            split_ids               = np.where(quads & (rules.rules >= 0))[0]
            whole_ids               = np.where((self.counts == 3) | (quads & (rules.rules < 0)))[0]
            out_per_face            = np.ones(self.counts.size, dtype=np.intp)
            out_per_face[split_ids] = 2
            for face_id, local_tris in rules.ngon_tris.items():
                out_per_face[face_id] = len(local_tris)

            out_offsets    = np.empty(self.counts.size + 1, dtype=np.intp)
            out_offsets[0] = 0
            np.cumsum(out_per_face, out=out_offsets[1:])

            triangulated_areas            = np.zeros(self.counts.size, dtype=tri_areas.dtype)
            triangulated_areas[whole_ids] = tri_areas[out_offsets[whole_ids]]
            triangulated_areas[split_ids] = (
                tri_areas[out_offsets[split_ids]] + tri_areas[out_offsets[split_ids] + 1]
            )
            for face_id, local_tris in rules.ngon_tris.items():
                start                       = out_offsets[face_id]
                n_tris                      = len(local_tris)
                triangulated_areas[face_id] = tri_areas[start : start + n_tris].sum()

            return triangulated_areas

        else:
            raise ValueError(f"Unknown area method: {method}")

    def _get_ngon_areas(self) -> np.ndarray:
        """
        per face, an n-gon's area as the sum of the triangles it triangulates
        into (2x2 Gauss, as AreaMethod.TRIANGULATE measures them), 0 elsewhere
        and on an n-gon whose points lie on one line (no triangle to measure).
        Its outer loop and holes are made simple loops first (_simple_loops):
        when that leaves one outer loop and no vertex twice, the face is one
        triangulation with its holes cut out, else each loop is measured
        alone, the holes' areas taken off and the outer loops' counted as the
        region they enclose (_loop_senses): a loop inside another wound
        against it is a hole in it too (a keyhole, a hole touching a corner).
        """
        from cgmath.geometry._cdt import triangulate_ngon

        face_holes = self._get_face_holes()
        starts     = np.cumsum(self.counts) - self.counts
        tris       = [np.empty((0, 3), dtype=np.int32)]
        owner      = [np.empty(0, dtype=np.intp)]
        signs      = [np.empty(0)]
        for face_id in np.flatnonzero(self.counts > 4):
            face_verts = self.indices[starts[face_id] : starts[face_id] + self.counts[face_id]]
            holes      = face_holes.get(int(face_id), [])

            # the outer loop is every corner that is on no hole
            outer = face_verts
            if holes:
                outer = face_verts[~np.isin(face_verts, np.concatenate(holes))]

            outers = [loop for loop in _simple_loops(list(outer)) if len(loop) > 2]
            if not outers:
                continue

            inners = [loop for hole in holes for loop in _simple_loops(list(hole)) if len(loop) > 2]
            ids    = [v for loop in outers + inners for v in loop]
            if len(outers) == 1 and len(set(ids)) == len(ids):
                pieces = [(outers[0], inners)]
            else:
                pieces = [(loop, []) for loop in outers + inners]

            face_tris = []
            for loop, cut in pieces:
                try:
                    local_tris = triangulate_ngon(self.points, loop, cut or None)
                except QhullError:
                    local_tris = np.empty((0, 3), dtype=np.intp)  # its points on one line, or all on one spot

                # local ids count the loop's corners, then each hole's
                loop_verts = np.array(loop + [v for hole in cut for v in hole])
                face_tris.append(loop_verts[local_tris])

            # measured loop by loop, the holes are taken off and the outer
            # loops count as the region they enclose
            senses = [1.0]
            if len(pieces) > 1:
                senses = _loop_senses(self.points, outers, face_tris[: len(outers)]) + [-1.0] * len(inners)

            for face_tri, sense in zip(face_tris, senses):
                if sense:
                    tris.append(face_tri)
                    owner.append(np.full(len(face_tri), face_id, dtype=np.intp))
                    signs.append(np.full(len(face_tri), sense))

        tris = np.concatenate(tris)
        if tris.size == 0:
            return np.zeros(self.counts.size)

        tri_areas = integrate(self.points, tris, method="gauss") * np.concatenate(signs)
        return np.bincount(np.concatenate(owner), weights=tri_areas, minlength=self.counts.size)

    def _get_face_holes(self) -> dict:
        """
        each n-gon's hole loops from the hole metadata, {face id: [vertex ids
        of a hole, ...]}. A hole counts only on an n-gon that lists all its
        vertices, so metadata naming a face that is gone or is a triangle or
        quad is ignored. Metadata that names another n-gon holding all of the
        hole's vertices cannot be told from a real hole.
        """
        face_holes = {}
        if self.hole_faces is None or self.hole_counts is None or self.hole_indices is None:
            return face_holes

        starts     = np.cumsum(self.counts) - self.counts
        hole_loops = np.split(self.hole_indices, np.cumsum(self.hole_counts)[:-1])
        for face_id, hole in zip(self.hole_faces, hole_loops):
            face_id = int(face_id)
            if not 0 <= face_id < self.counts.size or self.counts[face_id] <= 4:
                continue
            face_verts = self.indices[starts[face_id] : starts[face_id] + self.counts[face_id]]
            if np.all(np.isin(hole, face_verts)):
                face_holes.setdefault(face_id, []).append(hole)

        return face_holes

    def _get_corner_loops(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        each corner's next and previous corner in the index stream, around
        the loop it is on: its face or, on an n-gon with holes
        (``hole_faces``), that face's outer loop or one of its hole loops
        """
        # wrapping around its face (a hole, a count of 0, has no corner)
        starts = np.cumsum(self.counts) - self.counts
        faces  = np.flatnonzero(self.counts)
        first  = starts[faces]
        last   = first + self.counts[faces] - 1
        corner = np.arange(self.indices.size)

        next_corner        = corner + 1
        next_corner[last]  = first
        prev_corner        = corner - 1
        prev_corner[first] = last

        # a face with holes lists its outer loop, then each hole loop: each
        # loop wraps on itself, not over the bridge to the next loop
        for face_id, holes in self._get_face_holes().items():
            face_corners = corner[starts[face_id] : starts[face_id] + self.counts[face_id]]
            face_verts   = self.indices[face_corners]
            outer        = np.ones(face_corners.size, dtype=bool)
            loops        = []
            for hole in holes:
                in_hole = np.isin(face_verts, hole)
                outer &= ~in_hole
                loops.append(face_corners[in_hole])
            loops.append(face_corners[outer])

            for loop in loops:
                next_corner[loop] = np.roll(loop, -1)
                prev_corner[loop] = np.roll(loop, 1)

        return next_corner, prev_corner

    def _get_hard_groups(self) -> Tuple[np.ndarray, int]:
        """
        the group each face corner shades with under ``hard_edges``, the
        corners around a vertex that no hard edge parts, and how many groups
        there are; kept until the faces or ``hard_edges`` change.
        RuntimeError for a pair that is no edge of the mesh.
        """
        if self._hard_groups is None:
            ids               = _hard_edge_ids(self, self.hard_edges)
            self._hard_groups = split_at_hard_edges(self.indices, self.counts, self.e2v, self.e2f, ids)
        return self._hard_groups

    def _patch_normals(self) -> np.ndarray | None:
        """
        the 12 normals a face that fold the curved patches (BEZIER,
        GREGORY) along ``hard_edges``, (faces, 12, 3) (:func:`_fold_normals`);
        the first 4 a face, its corner normals, also give the normal a hit
        returns, with every method (:meth:`_hit_normals`). None for a mesh
        holding no hard edge. Kept until the points, the faces or
        ``hard_edges`` change; a write inside the points array
        (``mesh.points[:, 1] += 5``) is not seen, by these nor by the BVHs
        built over the patches. The normals the mesh stores are not read.
        RuntimeError for a pair that is no edge of the mesh.
        """
        if self.hard_edges is None:
            return None
        if self._patch_normal_rows is None:
            self._patch_normal_rows = _fold_normals(self)
        return self._patch_normal_rows

    def _curve_normals(self, hard_edges: bool = True) -> np.ndarray:
        """
        the normals the curved patches are built from: with ``hard_edges``
        and a mesh holding some, the 12 normals a face that fold them along
        its hard edges (:meth:`_patch_normals`); else a normal a vertex,
        ``get_vertex_normals(angle_weighted=True, area_weighted=False)``
        """
        rows = self._patch_normals() if hard_edges else None
        if rows is None:
            return self.get_vertex_normals(angle_weighted=True, area_weighted=False)
        return rows

    def _hit_normals(self, hard_edges: bool = True) -> Tuple[np.ndarray | None, np.ndarray | None]:
        """
        the normals ``sample`` and ``raycast`` blend a hit's normal from, as
        (a normal a vertex, 12 a face): with ``hard_edges`` and a mesh
        holding some, (None, :meth:`_patch_normals`), a hit blending its own
        face's 4 corner normals, rows 0..3, so it never leans across a hard
        edge; else (``get_vertex_normals(angle_weighted=True,
        area_weighted=False)``, None). (None, None) for a 2D mesh.
        RuntimeError for a pair of ``hard_edges`` that is no edge of the
        mesh.
        """
        if self.points.shape[1] <= 2:
            return None, None
        rows = self._patch_normals() if hard_edges else None
        if rows is None:
            return self.get_vertex_normals(angle_weighted=True, area_weighted=False), None
        return None, rows

    # --- normals

    def get_face_normals(self, force: bool = False) -> np.ndarray:
        """Returns the face normals. Computes it if not already computed.

        Uses vectorized Newell's method, which works uniformly for
        triangles, quads, and n-gons.

        Kept until ``points`` is assigned (``mesh.points = moved``). A write
        inside the array (``mesh.points[:, 1] += 5``) is not seen: pass
        ``force=True`` after one, or assign the array back (``mesh.points =
        mesh.points``), which also drops the BVHs ``raycast`` keeps.

        Args:
            force: If True, force recomputes the normals.
        """
        if self._face_normals is None or force:
            self._face_normals = _newell_normals(self.points, self.indices, self.counts)
        return self._face_normals

    def get_face_vertex_angles(self, force: bool = False) -> np.ndarray:
        """Compute vertex angles in radians as a per face per vertex array
        matching `self.indices`. Each corner's angle lies between the edges
        to its previous and next corner, on triangles, quads and n-gons alike.
        On an n-gon with holes (``hole_faces``) the outer loop and each hole
        loop wrap on themselves: a square hole's corners are 90 degrees.

        Kept until ``points`` is assigned (``mesh.points = moved``). A write
        inside the array (``mesh.points[:, 1] += 5``) is not seen: pass
        ``force=True`` after one, or assign the array back (``mesh.points =
        mesh.points``), which also drops the BVHs ``raycast`` keeps.

        Args:
            force: If True, force recomputes the face vertex angles.
        """
        if self._face_vertex_angles is not None and not force:
            return self._face_vertex_angles

        # each corner's next and previous corner, around its own loop
        next_corner, prev_corner = self._get_corner_loops()

        # the edge leaving each corner
        edges = self.points[self.indices[next_corner]] - self.points[self.indices]

        # compute each edge length (einsum is ~10x faster than np.linalg.norm)
        with np.errstate(divide="ignore", invalid="ignore"):
            lengths = np.einsum("...i,...i", edges, edges) ** 0.5

            # normalize each edge
            edges /= lengths[:, None]

            # dot the edge leaving each corner with the reversed edge arriving
            # at it (einsum is ~10x faster than np.dot)
            dots = np.einsum("ij,ij->i", edges, 0 - edges[prev_corner])

            self._face_vertex_angles = np.arccos(dots)

        return self._face_vertex_angles

    def get_closest_points(
        self, points: np.ndarray, k: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the distances and indices of the closest points to the given points.

        Args:
            points: A list of points to compute the closest points to.
            k: the number of closest points to find for each input point.

        Returns:
            The closest distances and points to the given points.
        """
        tree = cKDTree(self.points)
        return tree.query(points, k)

    def get_vertex_normals(
        self,
        angle_weighted: bool              = True,
        area_weighted:  bool              = True,
        force:          bool              = False,
        _areas:         np.ndarray | None = None,
    ) -> np.ndarray:
        """Computes vertex normals from face normals, on triangles, quads and
        n-gons alike.

        With both weights on (the default) this is the normal Maya derives
        for a vertex with no hard edge around it: the sum, over the corners
        that meet at the vertex, of the face's Newell vector times the
        corner's angle, at unit length. A face's Newell vector is its normal,
        as long as twice the area of the face's outline seen along that
        normal.

        That area is not ``get_face_areas()``'s. On a flat face the two
        agree; on a bent quad ``get_face_areas()`` measures the surface (2x2
        Gauss), which is larger, and a normal weighted by it is not Maya's.

        For reference, how maya calculates vertex normals:
        https://www.autodesk.com/support/technical/article/caas/sfdcarticles/sfdcarticles/How-Maya-computes-face-normals.html

        The corner angles it reads, and with ``area_weighted=False`` the face
        normals, are kept until ``points`` is assigned (``mesh.points =
        moved``). A write inside the array (``mesh.points[:, 1] += 5``) is
        not seen: pass ``force=True`` after one, or assign the array back
        (``mesh.points = mesh.points``), which also drops the BVHs
        ``raycast`` keeps.

        Args:
            angle_weighted: If True, multiply vertex-face angles to each face-vertex normal.
            area_weighted: If True, each face counts by the length of its
                Newell vector: twice the area of its outline seen along its
                normal.
            force: If True, force recomputes all necessary data.

        Returns:
            The vertex normal array.
        """
        return self.sum_vertex_normals(
            self._get_weighted_corner_normals(angle_weighted, area_weighted, force, _areas)
        )

    def _get_weighted_corner_normals(
        self,
        angle_weighted: bool,
        area_weighted:  bool,
        force:          bool              = False,
        _areas:         np.ndarray | None = None,
    ) -> np.ndarray:
        """
        each corner's share of a derived normal, one row a corner of
        ``indices``: its face's normal, weighted. With ``area_weighted`` it
        is the face's Newell vector, the face normal as long as twice the
        area of the face's outline seen along it (Maya's weight), or with
        ``_areas`` the unit face normal times the caller's weight for the
        face. With ``angle_weighted`` it is multiplied by the corner's angle.
        Keeps the unit face normals when none is kept, or on ``force``.
        """
        if area_weighted and _areas is None:
            vectors = _newell_normals(self.points, self.indices, self.counts, normalize=False)
            if self._face_normals is None or force:
                self._face_normals = _unit_newell(vectors)
            corner_normals = np.repeat(vectors, self.counts, axis=0)
        else:
            corner_normals = np.repeat(self.get_face_normals(force=force), self.counts, axis=0)
            if area_weighted:
                corner_normals *= np.repeat(_areas, self.counts, axis=0)[:, None]

        if angle_weighted:
            corner_normals *= self.get_face_vertex_angles(force=force)[:, None]

        return corner_normals

    def sum_vertex_normals(self, face_vertex_normals: np.ndarray) -> np.ndarray:
        """Given a face-vertex normal array, sums the normals at of each unique
        vertex indices. This converts face-vertex normals to vertex normals.

        The result holds a row a point, by point number; a point no face
        uses gets no normal, its row NaN.
        """
        # sum all the vectors at the given indices
        summed_normals = np.zeros((self.point_count, face_vertex_normals.shape[1]))
        np.add.at(summed_normals, self.indices, face_vertex_normals)

        # normalize
        magnitudes = np.einsum("...i,...i", summed_normals, summed_normals) ** 0.5
        return summed_normals / magnitudes[:, None]

    # --- shading normals (face-varying, user-facing) ---

    def set_normals(
        self,
        hard_edge_angle: float      | None = None,
        hard_edges:      np.ndarray | None = None,
        angle_weighted:  bool              = True,
        area_weighted:   bool              = True,
    ) -> None:
        """Compute and store face-varying shading normals, on triangles, quads
        and n-gons alike.

        These are independent from the geometric normals returned by
        ``get_vertex_normals()`` and ``get_face_normals()``.

        With no hard edge the normals are stored one a vertex and
        ``normal_indices`` is ``None``; with some they are stored one a group
        of corners, ``normal_indices`` naming the one of each corner.

        With neither argument the hard edges are the mesh's own
        ``hard_edges``, so the normals stored are the ones the mesh shades
        by already. An argument speaks ahead of the field
        (``hard_edges=[]``: every edge soft). The field is read, never
        written, and the stored normals speak ahead of it from then on.

        Args:
            hard_edge_angle: Angle threshold in degrees for auto-detecting
                hard edges.  If ``None`` and *hard_edges* is also ``None``,
                the hard edges are the mesh's own ``hard_edges`` (all edges
                smooth when it holds none).
            hard_edges: The edges to treat as hard, ``(n, 2)``: a pair of
                vertices an edge, either vertex first. Read ahead of
                *hard_edge_angle* and of the mesh's own. The pairs of edge
                ids are ``mesh.e2v[ids]``.
            angle_weighted: Weight by face-vertex corner angle (Maya default).
            area_weighted: Weight each face by the length of its Newell
                vector, as ``get_vertex_normals()`` does (Maya default).
                With both weights on, the normals are the ones Maya derives
                for the same hard edges.

        Raises:
            ValueError: *hard_edges* is not ``(n, 2)``.
            RuntimeError: A pair of *hard_edges*, or of the mesh's own, is
                no edge of the mesh.
        """
        edges = None
        if hard_edges is not None:
            pairs = np.asarray(hard_edges)
            if pairs.size and (pairs.ndim != 2 or pairs.shape[1] != 2):
                raise ValueError(
                    f"set_normals: hard_edges is a pair of vertices an edge, (n, 2), not {pairs.shape}; "
                    "the pairs of edge ids are mesh.e2v[ids]"
                )
            edges = _hard_edge_ids(self, pairs.reshape(-1, 2))
        elif hard_edge_angle is not None:
            edges = _detect_hard_edges(self, hard_edge_angle)
        elif self.hard_edges is not None:
            edges = _hard_edge_ids(self, self.hard_edges)

        if edges is None or edges.size == 0:
            self.normals = self.get_vertex_normals(
                angle_weighted = angle_weighted,
                area_weighted  = area_weighted,
            )
            self.normal_indices = None
        else:
            self.normal_indices, num_normals = split_at_hard_edges(
                self.indices, self.counts, self.e2v, self.e2f, edges
            )
            self.normals = _compute_shading_normals(
                self,
                self.normal_indices,
                num_normals,
                angle_weighted = angle_weighted,
                area_weighted  = area_weighted,
            )

    def recompute_normals(
        self,
        angle_weighted: bool = True,
        area_weighted:  bool = True,
    ) -> None:
        """Recompute shading normals from current positions.

        Preserves the existing face-varying topology (hard edge splitting).
        Only updates the normal vectors.  Call this after deforming
        ``self.points`` (e.g. via morph targets or skin weights).

        Raises ``RuntimeError`` if normals have not been set.
        """
        if self.normals is None:
            raise RuntimeError("No normals to recompute. Call set_normals() first.")

        if self.normal_indices is None:
            self.normals = self.get_vertex_normals(
                angle_weighted = angle_weighted,
                area_weighted  = area_weighted,
                force          = True,
            )
        else:
            self.normals = _compute_shading_normals(
                self,
                self.normal_indices,
                self.normals.shape[0],
                angle_weighted = angle_weighted,
                area_weighted  = area_weighted,
            )

    def get_face_vertex_normals(self, force: bool = False) -> np.ndarray:
        """The shading normal of every face corner, one row a corner of
        ``indices``, whatever the mesh stores.

        Stored ``normals`` are returned as held: the one each corner names
        through ``normal_indices``, else its vertex's (one normal a vertex)
        or its own (one a corner).

        A mesh that stores none gets the normals Maya derives from its
        points: the sum, over the corners of a group, of the face's Newell
        vector times the corner's angle, at unit length (see
        :meth:`get_vertex_normals`). The groups are the ones ``hard_edges``
        part, the corners around a vertex that no hard edge parts; with
        ``hard_edges`` None every edge is soft and a group is a vertex's
        corners.
        A group whose faces have no area gets +Y.

        The corner angles the derived normals read are kept until ``points``
        is assigned (``mesh.points = moved``). A write inside the array
        (``mesh.points[:, 1] += 5``) is not seen: pass ``force=True`` after
        one, or assign the array back (``mesh.points = mesh.points``), which
        also drops the BVHs ``raycast`` keeps.

        Args:
            force: If True, force recomputes all necessary data.

        Returns:
            The ``(indices.size, 3)`` normals, an array of its own.

        Raises:
            ValueError: The stored normals fit neither the vertices nor the
                face corners, ``normal_indices`` does not fit the corners, or
                the mesh holds ``normal_indices`` and no ``normals``.
            RuntimeError: A pair of ``hard_edges`` is no edge of the mesh.
        """
        normals, ids = _corner_normals(self, always=True, force=force)
        return normals[ids]

    def get_tangent_space(
        self,
        uvdata: "UVData",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute MikkTSpace tangent vectors.

        Uses the normals ``get_face_vertex_normals()`` gives: the stored
        ``self.normals``, otherwise the ones derived from the points, broken
        at its ``hard_edges`` when it holds them.

        The output is indexed by ``uvdata.indices`` (face-varying,
        matching UV topology).

        Args:
            uvdata: UV map providing texture coordinates.

        Returns:
            tangents:   (num_uv_verts, 4) xyz = tangent, w = bitangent sign.
            bitangents: (num_uv_verts, 3) reconstructed bitangents.
        """
        from cgmath.geometry.utils._numba._tangent_space import (
            _compute_mikktspace_triangles,
        )

        _require_no_ngons("get_tangent_space", self.counts)

        # resolve normals: stored, or derived from the points
        shading_normals, nrm_indices = _corner_normals(self, always=True)

        # triangulate if needed
        tri_mesh        = self
        tri_uv          = uvdata
        tri_nrm_indices = nrm_indices

        has_quads = np.any(self.counts == 4)
        if has_quads:
            tri_mesh   = self.copy()
            tri_uv     = uvdata.copy()

            rules      = self.get_triangulate_rules(method="fast")
            expand_map = build_tri_expand_map(self.counts, rules.rules)

            tri_mesh.triangulate(rules=rules)
            tri_uv.triangulate(rules=rules)

            tri_nrm_indices = nrm_indices[expand_map]

        # Numba kernel: per-triangle tangent + bitangent
        face_T, face_B = _compute_mikktspace_triangles(
            tri_mesh.points,
            tri_mesh.geometry,
            tri_uv.points,
            tri_uv.geometry,
        )

        # angle-weighted accumulation to UV vertices
        face_vertex_angles = tri_mesh.get_face_vertex_angles()
        num_uv_verts       = tri_uv.point_count

        fv_T = np.repeat(face_T, tri_mesh.counts, axis=0)
        fv_B = np.repeat(face_B, tri_mesh.counts, axis=0)
        fv_T *= face_vertex_angles[:, None]
        fv_B *= face_vertex_angles[:, None]

        summed_T = np.zeros((num_uv_verts, 3))
        summed_B = np.zeros((num_uv_verts, 3))
        np.add.at(summed_T, tri_uv.indices, fv_T)
        np.add.at(summed_B, tri_uv.indices, fv_B)

        # resolve normals at UV vertices
        uv_to_nrm = build_uv_to_normal_map(
            tri_uv.indices,
            tri_nrm_indices,
            num_uv_verts,
        )
        N = shading_normals[uv_to_nrm]

        # Gram-Schmidt orthonormalization
        with np.errstate(divide="ignore", invalid="ignore"):
            dot_NT = np.einsum("ij,ij->i", N, summed_T)
            T      = summed_T - N * dot_NT[:, None]
            mag_T  = np.einsum("ij,ij->i", T, T) ** 0.5
            T /= mag_T[:, None]

            # Independently project accumulated B onto tangent plane
            dot_NB = np.einsum("ij,ij->i", N, summed_B)
            B      = summed_B - N * dot_NB[:, None]
            mag_B  = np.einsum("ij,ij->i", B, B) ** 0.5
            B /= mag_B[:, None]

            # Determine bitangent sign from UV triangle orientation
            # (matching MikkTSpace reference), not from accumulated B.
            geom      = tri_uv.geometry
            ds1       = tri_uv.points[geom[:, 1], 0] - tri_uv.points[geom[:, 0], 0]
            dt1       = tri_uv.points[geom[:, 1], 1] - tri_uv.points[geom[:, 0], 1]
            ds2       = tri_uv.points[geom[:, 2], 0] - tri_uv.points[geom[:, 0], 0]
            dt2       = tri_uv.points[geom[:, 2], 1] - tri_uv.points[geom[:, 0], 1]
            face_det  = ds1 * dt2 - ds2 * dt1
            face_sign = np.where(face_det > 0, 1.0, -1.0)

            # Propagate per-face sign to UV vertices via majority vote.
            fv_sign     = np.repeat(face_sign, tri_mesh.counts)
            uv_sign_sum = np.zeros(num_uv_verts)
            np.add.at(uv_sign_sum, tri_uv.indices, fv_sign)
            sign            = np.sign(uv_sign_sum)
            sign[sign == 0] = -1.0

            bitangents = B

        # handle degenerates -- preserve UV-determinant sign
        degenerate_T                            = ~np.isfinite(T).all(axis=1)
        degenerate_B                            = ~np.isfinite(bitangents).all(axis=1)
        T[degenerate_T]                         = [1, 0, 0]
        bitangents[degenerate_T | degenerate_B] = [0, 1, 0]

        tangents = np.column_stack([T, sign])
        return tangents, bitangents

    def get_edge_lengths(self) -> np.ndarray:
        """Returns the edge lengths."""
        if self._edge_lengths is None:
            points             = self.points
            edge_pairs         = self.e2v
            point_a_idxs       = edge_pairs[:, 0]
            point_b_idxs       = edge_pairs[:, 1]
            points_a           = points[point_a_idxs]
            points_b           = points[point_b_idxs]
            edges              = points_b - points_a
            self._edge_lengths = np.einsum("...i,...i", edges, edges) ** 0.5
        return self._edge_lengths

    def get_edge_normals(self) -> np.ndarray:
        if self._edge_normals is None:
            edge_face_pairs = self.e2f
            edges           = self.edge_count

            self._edge_normals = np.ndarray((edges, 3))

            areas   = self.get_face_areas()
            normals = self.get_face_normals()

            face_a  = edge_face_pairs[:, 0]
            face_b  = edge_face_pairs[:, 1]

            area_a                 = areas[face_a]
            area_b                 = areas[face_b]
            area_a[face_a == -1]   = 0  # set to 0 if no face is assigned
            area_b[face_b == -1]   = 0  # set to 0 if no face is assigned
            area_sum               = area_a + area_b

            weight_a               = area_a / area_sum
            weight_b               = area_b / area_sum
            normal_a               = normals[face_a]
            normal_b               = normals[face_b]
            normal_a[face_a == -1] = 0  # set to [0,0,0] if no face is assigned
            normal_b[face_b == -1] = 0  # set to [0,0,0] if no face is assigned

            self._edge_normals = (normal_a * weight_a[:, None]) + (
                normal_b * weight_b[:, None]
            )
            self._edge_normals = (
                self._edge_normals / np.linalg.norm(self._edge_normals, axis=1)[:, None]
            )

        return self._edge_normals

    # --- edit mesh

    def delete_faces(self, faces, exclude=False):
        """
        deletes faces at given face indices. The hole metadata (hole_faces)
        of the faces kept is renumbered with them; a deleted face's holes go.
        The hard edges that are still edges stay hard.
        """
        hard      = self.hard_edges
        old_count = self.point_count

        # find the reverse mapping and delete everyghing not in faces
        if not exclude:
            arange = np.arange(self.counts.size)
            faces  = np.setdiff1d(arange, faces)
        else:
            faces = np.unique(faces)
            faces = faces[(faces >= 0) & (faces < self.face_count)]

        f2v  = self.f2v[faces]
        idx  = np.unique(f2v)
        kept = idx[idx >= 0]

        # the colours follow the vertices and the corners kept
        colors, color_ids, per_vertex = _color_form(self)
        corners = np.flatnonzero(np.repeat(np.isin(np.arange(self.counts.size), faces), self.counts))

        # a kept face's holes, renumbered as the faces and points kept are
        if self.hole_faces is not None and self.hole_counts is not None and self.hole_indices is not None:
            # each hole's slice of hole_indices, cut as np.split cuts them and
            # paired with hole_faces as zip pairs them
            size   = self.hole_indices.size
            cuts   = np.clip(np.cumsum(self.hole_counts, dtype=np.intp)[:-1], 0, size)
            firsts = np.concatenate([[0], cuts]).astype(np.intp)
            lasts  = np.maximum(np.concatenate([cuts, [size]]), firsts).astype(np.intp)
            pairs  = min(self.hole_faces.size, firsts.size)

            # a hole stays when its face and all its corners do
            lost = np.concatenate([[0], np.cumsum(~np.isin(self.hole_indices, kept))])
            keep = np.isin(self.hole_faces[:pairs], faces)
            keep &= lost[lasts[:pairs]] == lost[firsts[:pairs]]

            # the corners of the holes kept, slice after slice
            firsts  = firsts[:pairs][keep]
            counts  = lasts[:pairs][keep] - firsts
            corners = np.arange(counts.sum()) + np.repeat(firsts - (np.cumsum(counts) - counts), counts)

            self.hole_faces   = np.searchsorted(faces, self.hole_faces[:pairs][keep])
            self.hole_counts  = counts
            self.hole_indices = np.searchsorted(kept, self.hole_indices[corners])

        self.reset_cached_data()
        self.counts = self.counts[faces]
        self.points = self.points[kept]
        _, self.indices = np.unique(f2v[f2v >= 0], return_inverse=True)

        # reset components
        self.reset_cached_data()
        self.normals        = None
        self.normal_indices = None
        self.colors, self.color_indices = _mapped_colors(colors, color_ids, per_vertex, kept, corners)
        self.hard_edges = _mapped_hard_edges(self, hard, _new_vertex_of(old_count, kept))

    def __iadd__(self, other):
        """inplace add of two MeshData objects"""

        # combine
        if isinstance(other, MeshData):
            self.union(other)

        # morph target
        elif all(hasattr(other, x) for x in ["indices", "offsets"]):
            self.points[other.indices] += other.offsets

        # assume arithmetic offset of points
        else:
            self.points += other

        return self

    def __add__(self, other):
        """addition of two MeshData objects"""
        new = self.copy()
        return new.__iadd__(other)

    def __radd__(self, other):
        """
        right-hand side addition of two MeshData objects
        allows to use builtin sum()
        """
        if other == 0:
            return self
        return self.__add__(other)

    def __isub__(self, other):
        """inplace Streams of two MeshData objects"""

        # difference
        if isinstance(other, MeshData):
            self.difference(other)

        # morph target
        elif all(hasattr(other, x) for x in ["indices", "offsets"]):
            self.points[other.indices] -= other.offsets

        # assume arithmetic offset of points
        else:
            self.points -= other

        return self

    def __sub__(self, other):
        """subtraction of two MeshData objects"""
        new = self.copy()
        return new.__isub__(other)

    def __rsub__(self, other):
        """
        right-hand side subtraction of two MeshData objects
        """
        if other == 0:
            return self
        return self.__sub__(other)

    def __imul__(self, other):
        """inplace multiplication of two MeshData objects"""

        # assume arithmetic multiplication
        self.points *= other

        return self

    def __mul__(self, other):
        """multiplication of two MeshData objects"""
        new = self.copy()
        return new.__imul__(other)

    def __rmul__(self, other):
        """
        right-hand side multiplication of two MeshData objects
        """
        return self.__mul__(other)

    def union(self, *args):
        """
        combines faces of given Mesh objects to self (this is not a boolean);
        the points are taken as they are, in one space; the hard edges of
        every mesh stay hard
        """
        points = self.points
        hard   = [] if self.hard_edges is None else [np.asarray(self.hard_edges, dtype=np.int64)]
        for obj in args:
            if obj.hard_edges is not None:
                hard.append(np.asarray(obj.hard_edges, dtype=np.int64) + points.shape[0])
            self.indices = np.concatenate([self.indices, obj.indices + points.shape[0]])
            self.counts  = np.concatenate([self.counts, obj.counts])
            points       = np.concatenate([points, obj.points])
        self.points = points

        # reset components
        self.reset_cached_data()
        self.normals        = None
        self.normal_indices = None
        self.colors         = None
        self.color_indices  = None
        self.hard_edges     = np.concatenate(hard) if hard else None

    def difference(self, *args, tolerance=1e-6):
        """removes overlapping faces of given Mesh objects from self (this is not
        a boolean); the hard edges that are still edges stay hard"""
        source = self

        # find matching vertices for each obj to remove
        matched_indices = []
        for obj in args:
            tree = cKDTree(obj.points)

            distances, idx = tree.query(source.points)
            indices = np.where(distances <= tolerance)[0]
            matched_indices.append(indices)

        # use the matched data to extract a negative of self
        vertices = np.unique(matched_indices)
        if vertices.size:
            source = source.from_vertices(vertices, contained=True, exclude=True)

            self.indices = source.indices
            self.counts  = source.counts
            self.points  = source.points

            # reset components
            self.reset_cached_data()
            self.normals        = None
            self.normal_indices = None
            self.colors         = None
            self.color_indices  = None
            self.hard_edges     = source.hard_edges

    def detach_faces(self, indices=None):
        """detaches faces; the colours stay on their corners, and the hard
        edges of the faces left attached stay hard"""

        # the corners keep their order either way: colours held one a vertex
        # follow the points, the others stay as they are
        colors, _, per_vertex = _color_form(self)

        # a detached face shares no edge: nothing is left to be hard on it
        hard = None

        if indices is None:
            # make each face its own island
            self.points = self.points[self.indices]
            if per_vertex:
                self.colors = colors[self.indices]
            self.indices = np.arange(self.indices.size, dtype=np.int32)

        else:
            # keep indices in range
            indices = np.unique(indices)
            indices = indices[(indices >= 0) & (indices < self.face_count)]

            # if we're given the whole thing, just do a full detach
            if indices[0] == 0 and indices[-1] == self.face_count - 1:
                return self.detach_faces(indices=None)

            # find the points and geometry on a fully detached mesh
            new_faces = self.copy()
            new_faces.detach_faces()

            geometry   = new_faces.geometry[indices]
            new_idx    = np.unique(geometry)
            new_idx    = new_idx[new_idx >= 0]
            new_points = new_faces.points[new_idx]

            # cleanup existing points by using the existing `from_faces` method
            new_self = self.from_faces(indices, exclude=True)

            # the faces left attached keep new_self's numbering, and with it
            # the hard edges it kept
            hard = new_self.hard_edges

            # use the cleaned up mesh to establish the point offset
            point_offset = np.arange(new_idx.size) + new_self.points.shape[0]
            new_geometry = indices_replace(geometry, new_idx, point_offset)

            # combined the new points and geometry to self
            mask          = np.zeros(self.face_count, dtype=bool)
            mask[indices] = True

            self.geometry[~mask] = new_self.geometry
            self.geometry[mask]  = new_geometry

            self.points = np.concatenate([new_self.points, new_points])
            self.indices, self.counts = matrix_to_stream(self.geometry)
            if per_vertex:
                # new_self and new_faces carried theirs, one a vertex
                self.colors = np.concatenate([new_self.colors, new_faces.colors[new_idx]])

        # reset cached geometry
        self.reset_cached_data()
        self.normals        = None
        self.normal_indices = None
        self.hard_edges     = hard

    def merge(self):
        """merges overlapping points; the colours follow the points and the
        faces kept, and the hard edges that are still edges stay hard"""
        colors, color_ids, per_vertex = _color_form(self)
        positions = np.arange(self.indices.size)
        hard      = self.hard_edges
        old_count = self.point_count
        old       = np.array(self.indices)

        # combine points and their indices
        indices, v0, v1 = point_row_overlaps(self.points, tolerance=1e-6)
        self.indices = indices_replace(self.indices, v0, v1, collapse=True)
        self.points  = self.points[indices]

        # the new vertex of each old one, as the corners now name it
        new_of      = np.full(old_count, -1, dtype=np.int64)
        new_of[old] = self.indices

        # remove overlapping faces
        matrix  = stream_to_matrix(self.indices, self.counts)
        faces   = matrix_row_overlaps(matrix, exact=False)[0]
        corners = matrix_to_stream(stream_to_matrix(positions, self.counts)[faces])[0]
        self.indices, self.counts = matrix_to_stream(matrix[faces])

        # reset components
        self.reset_cached_data()
        self.normals        = None
        self.normal_indices = None
        self.colors, self.color_indices = _mapped_colors(colors, color_ids, per_vertex, indices, corners)
        self.hard_edges = _mapped_hard_edges(self, hard, new_of)

    def contains_vertices(self, vertices, contained=True, exclude=False):
        """returns the mesh's faces which contains the given vertex indices"""

        vertices = np.asarray(vertices)

        if contained:
            vertices = np.concatenate([vertices, [-1]])
            match = np.all(np.isin(self.f2v, vertices), axis=1)
        else:
            vertices = vertices[vertices >= 0]
            match = np.any(np.isin(self.f2v, vertices), axis=1)

        # reverse matched faces if excluding
        if exclude:
            return np.where(~match)[0]

        return np.where(match)[0]

    def get_subset_rules(self, vertices, exclude=False, min_count=3):
        """returns the local vertex slots each face keeps for a vertex subset

        Where contains_vertices is all or nothing per face, this keeps the
        selected vertices of a partially selected face and drops the rest, so
        a quad missing one vertex survives as a triangle.

        Args:
            vertices: Vertex indices to keep. Generated from self.geometry, so
                on a UVData these are uv point indices.
            exclude: Keep everything except the given vertices.
            min_count: Faces left holding fewer slots than this are dropped.

        Returns:
            An ``(num_faces, max(counts))`` array of the local vertex slots
            each face keeps, in source order, ``-1`` padded. A row of all
            ``-1`` drops the face. Slots are face local, so the same rules
            apply to a :class:`MeshData` and to its corresponding
            :class:`UVData` even though their indices differ across UV seams.
        """
        geometry = self.geometry
        vertices = np.unique(np.atleast_1d(np.asarray(vertices)))

        keep = np.isin(geometry, vertices)
        if exclude:
            keep = ~keep
        keep &= geometry >= 0

        # a face keeping fewer slots than min_count is dropped entirely
        keep[keep.sum(axis=1) < min_count] = False

        # a stable sort moves the kept slots to the front while holding their
        # source order, which is what preserves the winding
        rules = np.argsort(~keep, axis=1, kind="stable")
        slot  = np.arange(geometry.shape[1])
        return np.where(slot < keep.sum(axis=1)[:, None], rules, -1).astype(
            geometry.dtype
        )

    def rules_to_vertices(self, rules):
        """returns the vertices a set of subset rules keeps

        These are the source vertices from_vertices carries into the new
        mesh, ascending, so slot i of the result is vertex i of that mesh.
        """
        rules = np.asarray(rules)
        kept  = rules >= 0
        stream = np.take_along_axis(self.geometry, np.where(kept, rules, 0), axis=1)[
            kept
        ]
        return np.unique(stream)

    def from_vertices(self, vertices, contained=True, exclude=False):
        """rebuilds a new mesh from given vertex indices

        Args:
            vertices: A vertex index, a 1d sequence of them, or a 2d array of
                subset rules from get_subset_rules. The flat forms take whole
                faces, as they always have; rules keep part of a face, so a
                quad missing one vertex comes back as a triangle.
            contained: Faces must lie entirely inside the selection rather
                than merely touch it. Not accepted alongside rules.
            exclude: Rebuild from the faces the selection did not match. Not
                accepted alongside rules.
        """
        vertices = np.asarray(vertices)

        if vertices.ndim > 1:
            if not contained or exclude:
                raise ValueError(
                    "contained and exclude do not apply to subset rules, "
                    "which already describe exactly what is kept"
                )
            return self._from_rules(vertices)

        faces = self.contains_vertices(np.unique(vertices), contained=contained)
        return self.from_faces(faces, exclude=exclude)

    def from_faces(self, faces, exclude=False):
        """rebuilds a new mesh from given face indices"""
        new = self.copy()
        new.delete_faces(faces, exclude=(not exclude))
        return new

    def _from_rules(self, rules):
        """rebuilds a new mesh from get_subset_rules output"""
        rules  = np.asarray(rules)
        counts = self.counts
        width  = int(counts.max()) if counts.size else 0

        if rules.shape != (counts.size, width):
            raise ValueError(
                f"Subset rules must be shaped {(counts.size, width)} to match "
                f"this topology, got {tuple(rules.shape)}"
            )

        kept = rules >= 0

        # Face local slots are what let one set of rules drive a MeshData and
        # its UVData. This is the check that catches rules built against faces
        # of a different size -- without it the two results silently stop
        # being parallel instead of failing.
        if np.any(kept & (rules >= counts[:, None])):
            raise ValueError(
                "Subset rules select vertex slots this topology does not have"
            )

        # width is one past the largest legal slot, so it cannot collide
        ordered = np.sort(np.where(kept, rules, width), axis=1)
        if np.any((np.diff(ordered, axis=1) == 0) & (ordered[:, :-1] < width)):
            raise ValueError("Subset rules select the same vertex slot twice")

        slots  = np.where(kept, rules, 0)
        stream = np.take_along_axis(self.geometry, slots, axis=1)[kept]
        surviving, indices = np.unique(stream, return_inverse=True)
        # the corners kept, gathered as the vertices are: the colours follow
        corners = np.take_along_axis(stream_to_matrix(np.arange(self.indices.size), counts), slots, axis=1)[kept]
        colors, color_ids, per_vertex = _color_form(self)

        new         = self.copy()
        new.counts  = kept.sum(axis=1)[kept.any(axis=1)].astype(counts.dtype)
        new.points  = self.points[surviving]
        new.indices = indices
        # as delete_faces: a per face vertex normal cannot outlive a change to
        # how many vertices the face has
        new.normals        = None
        new.normal_indices = None
        new.colors, new.color_indices = _mapped_colors(colors, color_ids, per_vertex, surviving, corners)
        new.reset_cached_data()
        new.hard_edges = _mapped_hard_edges(new, self.hard_edges, _new_vertex_of(self.point_count, surviving))
        return new

    def sample(
        self,
        obj:                 Union["MeshData", np.ndarray],
        method:              SampleMethod | str            = SampleMethod.BILINEAR,
        iteration_count:     int                           = 100,
        iteration_tolerance: float                         = 1e-8,
        hard_edges:          bool                          = True,
    ):
        """a humble saddle surface sampler

        BILINEAR gives each face's exact closest point: the closest of its
        corners, its edges' closest points and the points inside where the
        distance stops changing, all solved for. BEZIER and GREGORY run Newton
        from two starts and check the boundary curves, corners included. A query on
        a vertex, within a millionth of the shortest edge of the faces
        around it, gets that vertex at its real distance.

        Each query's normal is 1.0 long, with every method, as a raycast
        hit's is: the normals at its face's corners, blended by its
        weights, brought to unit length. A blend of no length stays zero,
        and a 2D mesh (a UV map) has no normals: zero, and no query
        occluded.

        Args:
            obj: query points or MeshData whose vertices are used as query points.
            method: SampleMethod.BILINEAR (flat patches), SampleMethod.BEZIER
                    (PN Quad bicubic Bezier patches using vertex normals for
                    higher accuracy on smooth meshes) or SampleMethod.GREGORY
                    (Gregory patches on the Bezier patches' edge curves:
                    two faces share one tangent plane all along the edge
                    they share, where two Bezier patches meet at an angle).
            iteration_count: max Newton iterations, for either method.
            iteration_tolerance: Newton, and the root solve behind the exact
                    closest point, stop once a step moves (u, v) less than
                    this, a fraction of the face, so it means the same on a
                    face of any size.
            hard_edges: True folds BEZIER and GREGORY along the mesh's
                    ``hard_edges``, fully sharp: a face takes one normal a
                    corner, the normal of the corners around a vertex that
                    no hard edge parts (corner angle weights, no area), and
                    the two faces of a hard edge build one curve and fold
                    along it. The curve leaves each vertex along the line
                    their tangent planes share where the fold is clear (the
                    normals 30 degrees apart or more) and the edge runs
                    along that line (30 degrees from it or less), in the
                    plane of the two normals' mean where the fold is slight
                    or the edge leaves the line (60 degrees or more),
                    smoothly between: a nearly flat hard edge moves as
                    little as its points. A cube with every edge hard is
                    the flat cube. The normal returned folds too, with every
                    method, BILINEAR included: it blends, by the query's
                    weights, the 4 corner normals of its own face (those
                    above), at unit length, so it never leans across a hard
                    edge, and the occluded flag is made from it. On the cube
                    every normal is its face's. The normals the mesh stores
                    are not read. False: the patches and the normals of a
                    mesh holding none (each vertex's normal, blended by the
                    weights, at unit length). BILINEAR's points are the
                    same either way. A pair of
                    ``hard_edges`` that is no edge of the mesh raises
                    RuntimeError.
        """
        _require_no_ngons("sample", self.counts)
        method = SampleMethod(method)

        if isinstance(obj, MeshData):
            points = np.copy(obj.points)
        else:
            points = np.asarray(obj)

        # gather normals if this is a 3D mesh (not a 2D UV map): with hard
        # edges, each face's corner normals, which both curve the patches and
        # give a query its normal; else a normal a vertex
        normals, folded = self._hit_normals(hard_edges)

        # the curved patches, folded along the hard edges
        surface_normals = None
        if method in _CURVED_SAMPLE_METHODS and self.points.shape[1] > 2:
            surface_normals = normals if folded is None else folded

        return sample(
            points,
            self.points,
            self.geometry,
            normals             = normals,
            surface_normals     = surface_normals,
            iteration_count     = iteration_count,
            iteration_tolerance = iteration_tolerance,
            method=method,
            corner_normals=folded,
        )

    # Skip BVH for tiny meshes - building + traversal overhead would cost
    # more than the brute-force linear scan saves.
    _BVH_MIN_FACES = 64

    @property
    def bvh_bilinear(self):
        """Lazily-built BVH over per-face vertex AABBs.

        Used to accelerate :meth:`raycast` with ``method="bilinear"``.
        Returns ``None`` for small meshes (<= 64 faces) where the BVH
        traversal overhead exceeds the brute-force scan cost. A write of
        ``points`` or of the faces drops it; a write inside the points
        array (``mesh.points[:, 1] += 5``) is not seen.
        """
        if self._bvh_bilinear is not None:
            return self._bvh_bilinear
        if self.face_count <= self._BVH_MIN_FACES or self.points.shape[1] != 3:
            return None

        from cgmath.geometry.utils._numba._bilinear import _compute_face_aabbs
        from cgmath.geometry.utils._numba._bvh import build_bvh

        geom = np.asarray(self.geometry, dtype=np.int32)
        if geom.shape[1] < 4:
            pad                     = np.full((geom.shape[0], 4), -1, dtype=np.int32)
            pad[:, : geom.shape[1]] = geom
            geom                    = pad
        pts = np.ascontiguousarray(self.points, dtype=np.float64)
        aabb_min, aabb_max = _compute_face_aabbs(geom, pts)
        self._bvh_bilinear = build_bvh(aabb_min, aabb_max, leaf_size=8)
        return self._bvh_bilinear

    @property
    def bvh_bezier(self):
        """Lazily-built BVH over PN-Quad bicubic Bezier control-point AABBs.

        Used to accelerate :meth:`raycast` with ``method="bezier"``.
        Returns ``None`` for small meshes (<= 64 faces).  Cached
        independently from :attr:`bvh_bilinear` because the per-face
        bounds differ (Bezier uses control points, not vertices). The
        patches are folded along the mesh's ``hard_edges`` when it holds
        them, as ``raycast`` casts on them; a write of ``points``, of the
        faces or of ``hard_edges`` drops it. A write inside the points
        array (``mesh.points[:, 1] += 5``) is not seen.
        """
        if self._bvh_bezier is None:
            self._bvh_bezier = self._build_patch_bvh(False)
        return self._bvh_bezier

    @property
    def bvh_gregory(self):
        """Lazily-built BVH over the Gregory patches' control-point AABBs.

        Used to accelerate :meth:`raycast` with ``method="gregory"``.
        Returns ``None`` for small meshes (<= 64 faces).  Cached apart
        from :attr:`bvh_bezier`: a Gregory patch has 20 control points,
        whose box is not the Bezier patch's. The patches are folded along
        the mesh's ``hard_edges`` when it holds them, as ``raycast`` casts
        on them; a write of ``points``, of the faces or of ``hard_edges``
        drops it. A write inside the points array
        (``mesh.points[:, 1] += 5``) is not seen.
        """
        if self._bvh_gregory is None:
            self._bvh_gregory = self._build_patch_bvh(True)
        return self._bvh_gregory

    def _patch_bvh(self, gregory: bool, hard_edges: bool = True):
        """
        the BVH ``raycast`` takes on the curved patches: :attr:`bvh_gregory`
        or :attr:`bvh_bezier`; with ``hard_edges`` False on a mesh holding
        some, one over the patches no hard edge folds, built for the call
        and not kept (None for a mesh too small for one)
        """
        if hard_edges or self.hard_edges is None:
            return self.bvh_gregory if gregory else self.bvh_bezier
        return self._build_patch_bvh(gregory, False)

    def _build_patch_bvh(self, gregory: bool, hard_edges: bool = True):
        """a BVH over the control-point AABBs of the curved patches,
        folded along the hard edges unless ``hard_edges`` is False
        (:meth:`_curve_normals`); None for a mesh of 64 faces or fewer, or
        one that is not 3D"""
        if self.face_count <= self._BVH_MIN_FACES or self.points.shape[1] != 3:
            return None

        from cgmath.geometry.utils._numba._bilinear import _compute_bezier_face_aabbs
        from cgmath.geometry.utils._numba._bvh import build_bvh
        from cgmath.geometry.utils.main import _patch_control_points

        geom = np.asarray(self.geometry, dtype=np.int32)
        if geom.shape[1] < 4:
            pad                     = np.full((geom.shape[0], 4), -1, dtype=np.int32)
            pad[:, : geom.shape[1]] = geom
            geom                    = pad
        pts     = np.ascontiguousarray(self.points, dtype=np.float64)
        normals = np.ascontiguousarray(self._curve_normals(hard_edges), dtype=np.float64)
        cps     = _patch_control_points(geom, pts, normals, gregory)
        aabb_min, aabb_max = _compute_bezier_face_aabbs(cps)
        return build_bvh(aabb_min, aabb_max, leaf_size=8)

    def raycast(
        self,
        origins:      MeshData     | np.ndarray,
        directions:   np.ndarray   | None       = None,
        method:       SampleMethod | str        = SampleMethod.BILINEAR,
        forward_only: bool                      = True,
        twosided:     bool                      = True,
        hard_edges:   bool                      = True,
    ) -> "RaycastData":
        """ray-mesh intersection on bilinear, bicubic Bezier or Gregory patches

        Args:
            origins: ray origins or MeshData whose vertices are used as origins.
            directions: ray directions. If None and origins is MeshData, uses
                        origin vertex normals. Any length: a distance is
                        measured along the unit ray, and a projection is
                        the point hit.
            method: SampleMethod.BILINEAR (flat patches), SampleMethod.BEZIER
                    (PN Quad bicubic Bezier patches using vertex normals for
                    higher accuracy on smooth meshes) or SampleMethod.GREGORY
                    (Gregory patches on the Bezier patches' edge curves:
                    two faces share one tangent plane all along the edge
                    they share, where two Bezier patches meet at an angle).
            forward_only: if False, also cast backward and keep the closer hit;
                          a backward hit's projection is the point hit, and
                          its distance is positive like a forward one's. Its
                          occluded flag stays relative to the direction
                          given: a ray and its reverse report opposite flags.
            twosided: when False, back-face hits are rejected.
            hard_edges: True folds BEZIER and GREGORY along the mesh's
                        ``hard_edges``, as :meth:`sample` does, and the
                        normal returned with a hit with them, BILINEAR
                        included: it blends the 4 corner normals of the
                        face hit, never leaning across a hard edge, and the
                        occluded flag is made from it. False casts on the
                        patches of a mesh holding none and returns its
                        normals (each vertex's, blended). BILINEAR's hits
                        are the same either way.

        Implementation note: for meshes larger than 64 faces, a per-method
        BVH is lazily built (see :attr:`bvh_bilinear` / :attr:`bvh_bezier`)
        and reused across calls, giving 10-30x speedup vs the brute-force
        per-face scan.  The BVH is invalidated automatically by
        :meth:`reset_cached_data` (called from :meth:`triangulate`,
        :meth:`quadrangulate`, :meth:`subdivide`, etc.) and by a write of
        ``points``, of the faces or, for BEZIER and GREGORY, of
        ``hard_edges``. A write inside the points array
        (``mesh.points[:, 1] += 5``) is not seen: assign the array back
        (``mesh.points = mesh.points``) after one.
        """
        from cgmath.geometry._bilinear_surface import raycast as _raycast

        _require_no_ngons("raycast", self.counts)
        method = SampleMethod(method)

        # gather normals if this is a 3D mesh: with hard edges, each face's
        # corner normals, which both curve the patches and give a hit its
        # normal; else a normal a vertex
        normals, folded = self._hit_normals(hard_edges)

        # the curved patches, folded along the hard edges
        surface_normals = None
        if method in _CURVED_SAMPLE_METHODS and self.points.shape[1] > 2:
            surface_normals = normals if folded is None else folded

        # if origin is a MeshData obj, use the points as origin
        if isinstance(origins, MeshData):
            o = np.copy(origins.points)
        else:
            o = np.asarray(origins)

        # if directions is None and origin is MeshData, use origin vertex normals
        if directions is None and isinstance(origins, MeshData):
            d = origins.get_vertex_normals()

        # if directions is MeshData, us direction vertex normals
        elif isinstance(directions, MeshData):
            d = directions.get_vertex_normals()

        # if directions is a single vector, tile it to match origin
        else:
            d = np.asarray(directions)
            if d.ndim == 1:
                d = np.tile(d, (o.shape[0], 1))

        # Pick the matching cached BVH (or None - falls back to brute force).
        if surface_normals is None:
            bvh = self.bvh_bilinear
        else:
            bvh = self._patch_bvh(method == SampleMethod.GREGORY, hard_edges)

        return _raycast(
            self.points,
            self.points,
            self.geometry,
            o,
            d,
            normals         = normals,
            surface_normals = surface_normals,
            forward_only    = forward_only,
            twosided        = twosided,
            bvh             = bvh,
            method          = method,
            corner_normals  = folded,
        )

    def get_extent(self, per_face: bool = False) -> Tuple[np.ndarray]:
        """Returns 2 tuples that represents the extent of this mesh."""

        # return the global bbx
        if not per_face:
            return self.points.min(axis=0), self.points.max(axis=0)

        # return the bbx of each face
        indexed_points                       = self.points[self.geometry]
        indexed_points[indexed_points == -1] = np.nan

        min_coords = np.nanmin(indexed_points, axis=1)
        max_coords = np.nanmax(indexed_points, axis=1)
        return min_coords, max_coords

    def apply_morph_target(self, target_data) -> None:
        """Applies a morph target to this mesh.

        Args:
            target_data: A morph target data object.
        """
        self.points[target_data.indices] += target_data.offsets

    # --------------------------------- SYMMETRY --------------------------------- #

    def get_asymmetric_points(
        self,
        pivot:     float              = 0.0,
        axis:      int                = 0,
        tolerance: Union[None, float] = None,
    ):
        """returns the vertex indices that fail the symmetry test"""

        # set a default tolerance using the max deviation
        if tolerance is None:
            tolerance = self.get_symmetry_deviation(pivot=pivot, axis=axis)[0]

        d = self.get_symmetry_map(pivot=pivot, axis=axis)[0]
        return np.where(d > tolerance)[0]

    def get_center_points(
        self,
        pivot:     float              = 0.0,
        axis:      int                = 0,
        tolerance: Union[None, float] = None,
    ) -> np.ndarray:
        """
        returns the indices of the center points
        """

        # set a default tolerance using the max deviation
        if tolerance is None:
            tolerance = self.get_symmetry_deviation(pivot=pivot, axis=axis)[-1]

        indices = np.abs(self.points[:, axis] - pivot) <= tolerance
        return np.where(indices)[0]

    @staticmethod
    def _get_symmetry_map(points: np.ndarray, pivot: float = 0.0, axis: int = 0):
        """returns the symmetric mapping for each vertex"""
        source_points = points.copy()
        source_points[:, axis] -= pivot
        mirror_points = source_points.copy()
        mirror_points[:, axis] *= -1

        # find closest point against mirror image
        tree = cKDTree(source_points)
        return tree.query(mirror_points)

    def get_symmetry_map(
        self, pivot: float = 0.0, axis: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """returns the symmetric mapping for each vertex"""
        return self._get_symmetry_map(self.points, pivot=pivot, axis=axis)

    def get_symmetry_deviation(self, pivot: float = 0.0, axis: int = 0) -> np.ndarray:
        """returns the min/max distance in the symmetry mapping"""
        d = self.get_symmetry_map(pivot=pivot, axis=axis)[0]
        return np.array([d.min(), d.max()])

    def fix_symmetry(
        self,
        pivot:     float              = 0.0,
        axis:      int                = 0,
        side:      float              = 1.0,
        tolerance: Union[None, float] = None,
        force:     bool               = False,
    ) -> bool:
        """fixes the mesh point symmetry, return True/False if the result is symmetrical"""

        # TODO: Make a separate MeshSymmetryData object to store symmetry and then use it to mirror points.

        # --- BOTH SIDES SPLIT THE DIFFERENCE SYMMETRY --- #
        # if side == 0, we try split the difference and fix symmetry on both sides
        if side == 0:
            positive_side = self.copy()
            negative_side = self.copy()
            test0 = positive_side.fix_symmetry(
                pivot=pivot, axis=axis, tolerance=tolerance, force=force, side=-1
            )
            test1 = negative_side.fix_symmetry(
                pivot=pivot, axis=axis, tolerance=tolerance, force=force, side=1
            )

            if force or (test0 and test1):
                self.points = (positive_side.points + negative_side.points) * 0.5

                return True
            return False

        # --- SIDE SPECIFIED SYMMETRY --- #

        # set a default tolerance using the max deviation
        if tolerance is None:
            tolerance = self.get_symmetry_deviation(pivot=pivot, axis=axis)[-1]

        # get points
        duplicate = self.copy()

        source_points = duplicate.points.copy()
        source_points[:, axis] -= pivot
        mirror_points = source_points.copy()
        mirror_points[:, axis] *= -1

        # find closest point against mirror image
        tree = cKDTree(source_points)
        _, indices = tree.query(mirror_points)

        # fix centerline
        center                      = np.where(np.abs(source_points[:, axis]) <= tolerance)
        source_points[center, axis] = 0.0

        # set positive side to match negative
        if side >= 0.0:
            match_indices = np.where(source_points[:, axis] < -tolerance)

        # set negative side to match negative
        else:
            match_indices = np.where(source_points[:, axis] > tolerance)

        source_points[match_indices] = mirror_points[indices[match_indices]]

        # do a final symmetry test with zero tolerance for error, about 0:
        # the points are still taken from the pivot
        duplicate.points = source_points
        if force or duplicate.symmetrical(
            pivot     = 0.0,
            axis      = axis,
            tolerance = EPSILON,
        ):
            source_points[:, axis] += pivot
            self.points = source_points
            return True

        return False

    def symmetrical(
        self,
        pivot:         float = 0.0,
        axis:          int   = 0,
        tolerance:     float = 1e-6,
        check_topology       = True,
        check_normals        = True,
    ) -> bool:
        # get symmetry mapping
        distances, mi = self.get_symmetry_map(pivot=pivot, axis=axis)

        # are all indices used?
        if np.unique(mi).size != self.point_count:
            return False

        # are all distances are within tolerance?
        if not np.all(distances <= tolerance):
            return False

        # --- topology check --- #

        if not check_topology:
            return True

        # make sure mirrored vertices are connected to the same face indices
        source_neighbors = self.get_face_vertex_neighbors()
        source_neighbors = np.sort(source_neighbors, axis=1)
        mirror_neighbors = indices_replace(
            source_neighbors[mi], np.arange(self.point_count), mi
        )
        mirror_neighbors = np.sort(mirror_neighbors, axis=1)
        if not np.allclose(source_neighbors, mirror_neighbors):
            return False

        # test that the normals are pointing the right way
        if not check_normals:
            return True

        _require_no_ngons("symmetrical", self.counts)
        uv = np.ones((self.face_count, 2)) * 0.5
        U, V = bilinear_vectors(self.points, self.geometry, uv)

        # sum all the face normals
        source_normals                 = np.cross(U, V)  # compute normal
        source_normals                 = source_normals[self.v2f]
        source_normals[self.v2f == -1] = 0
        source_normals                 = np.sum(source_normals, axis=1)

        # gather the mirror normals
        mirror_normals = source_normals[mi]
        mirror_normals[:, axis] *= -1

        # will return True if this mesh is reasonably symmetrical
        delta = source_normals - mirror_normals
        return np.all(np.einsum("...i,...i", delta, delta) <= tolerance)

    # ------------------------------ OBJ interface ------------------------------- #
    @classmethod
    def load_obj(cls, filename: str) -> "MeshData":
        """a basic obj file reader to MeshData"""

        filename    = os.path.expanduser(filename)
        points      = []
        normals     = []
        vert_ids    = []
        normal_ids  = []
        vert_counts = []
        name        = None

        with _open_obj(filename) as f:
            for line in f.readlines():
                if line.startswith("g "):
                    tokens = line.split()
                    name   = tokens[1] if len(tokens) > 1 else None
                    if name == "default":
                        name = None

                elif line.startswith("vn "):
                    normals.append([float(x) for x in line.split()[1:4]])

                elif line.startswith("v "):
                    # x y z, then an optional w or vertex colour: kept out
                    points.append([float(x) for x in line.split()[1:4]])

                elif line.startswith("f "):
                    tokens       = line.split()[1:]
                    face_verts   = []
                    face_normals = []
                    for tok in tokens:
                        parts = tok.split("/")
                        face_verts.append(int(parts[0]))
                        if len(parts) >= 3 and parts[2]:
                            face_normals.append(int(parts[2]))
                    vert_ids.extend(face_verts)
                    normal_ids.extend(face_normals)
                    vert_counts.append(len(face_verts))

        points      = np.array(points, dtype=np.float64)
        vert_ids    = np.array(vert_ids, dtype=np.int32) - 1
        vert_counts = np.array(vert_counts, dtype=np.int32)

        # re-insert the term "Shape" back into the name
        if name is not None:
            match = re.search(r"\d+$", name)
            if match:
                index = match.start()
                name  = f"{name[:index]}Shape{name[index:]}"
            else:
                name = f"{name}Shape"

        mesh = cls(points=points, indices=vert_ids, counts=vert_counts, name=name)

        if normals:
            mesh.normals = np.array(normals, dtype=np.float64)
            if normal_ids:
                mesh.normal_indices = np.array(normal_ids, dtype=np.int32) - 1

        return mesh

    def save_obj(self, filename: str) -> str:
        """
        Writes the mesh as an obj file: its points, its faces and, when it
        has them, its normals as ``vn`` lines, each face corner naming its
        own, through ``normal_indices`` or, without them, its vertex's (one
        normal a vertex) or its own (one a corner). A mesh that stores no
        normals and holds ``hard_edges`` writes the normals derived between
        them (:meth:`get_face_vertex_normals`); one that holds neither
        writes none. The group is the mesh's
        name without its ``Shape`` suffix, which :meth:`load_obj` puts back.

        An obj keeps only that: the matrix, the holes and a UV set (a
        UVData of its own, which :func:`save_obj` writes beside the mesh)
        are not written; save an npz, json or pkl to keep everything. Read
        back, normals one a vertex come back face-varying, ``normal_indices``
        the mesh's own ``indices``. Returns the file's path.

        Raises:
            ValueError: The normals fit neither the vertices nor the face
                corners, or ``normal_indices`` does not fit them, before
                anything is written.
        """
        normals, normal_ids = _corner_normals(self)
        return _write_obj(
            filename,
            self.name,
            self.points,
            self.counts,
            self.indices,
            normals    = normals,
            normal_ids = normal_ids,
        )

    # ----------------------------------- GLB ------------------------------------ #

    # TODO scale_factor is prolly not the best name, think of a better way to handle unit conversions
    @classmethod
    def load_glb(
        cls,
        filename:     str,
        scale_factor: float      = 100.0,
        name:         str | None = None,
    ) -> "MeshData":
        """returns a single MeshData from a glb (first mesh if name is None)"""
        meshes = MeshList.load_glb(filename, scale_factor)
        if not meshes:
            raise RuntimeError("No meshes found in glb file")
        if name is None:
            return meshes[0]
        mesh = meshes.get(name)
        if mesh is None:
            raise ValueError(f"Mesh '{name}' not found; available: {meshes.name}")
        return mesh

    # ----------------------------------- FBX ------------------------------------ #

    @classmethod
    def load_fbx(cls, filename: str, name: str | None = None, verbose: bool = True) -> "MeshData":
        """the first mesh of an fbx file, or the one named ``name``, as
        :func:`cgmath.formats.load_fbx` reads it, the nodes and the meshes
        alone read: in Maya's Y-up and cm, its ``parent_uuid`` naming its
        node in the file's hierarchy, which this does not return.
        RuntimeError for a file with no mesh, ValueError for a name no mesh
        has; ``verbose`` False silences the read's warnings.
        """
        from cgmath.formats._load import load_only

        return _fbx_select(load_only(filename, meshes=True, verbose=verbose), name)

    def save_fbx(self, filename: str, as_ascii: bool = False) -> None:
        """writes the mesh to an fbx file, binary unless ``as_ascii``

        The mesh as the shape of one root node at identity, named after it,
        holding its points as they are, its faces in their order (ngons
        kept) and its normals as it holds them, in Maya's Y-up and cm;
        ``parent_uuid`` names no node of the file. ``cgmath.formats.load_fbx``
        reads it back on that node, equal but for normals Maya would derive
        from the points: those the read does not store, keeping the edges
        they break at in ``hard_edges``. See
        :func:`cgmath.formats.save_fbx`.
        """
        from cgmath.formats import save_fbx

        save_fbx(filename, meshes=self, as_ascii=as_ascii)

    @classmethod
    def load_usd(cls, filename: str, name: str | None = None) -> "MeshData":
        """returns a single MeshData from a usd file (the first mesh prim if name is None)"""
        meshes = MeshList.load_usd(filename)
        if not meshes:
            raise RuntimeError("No mesh prims found in usd file")
        if name is None:
            return meshes[0]
        mesh = meshes.get(name)
        if mesh is None:
            raise ValueError(f"Mesh '{name}' not found; available: {meshes.name}")
        return mesh

    # ------------------------------ USD interface ------------------------------- #

    @classmethod
    def from_prim(cls, prim: Any) -> "MeshData":
        """Construct a data object from a mesh prim.

        Args:
            prim: A prim to read the data from.

        Returns:
            A MeshData object.
        """
        mesh_api    = pxr().UsdGeom.Mesh(prim)
        vert_counts = np.array(_usd_value(mesh_api.GetFaceVertexCountsAttr(), []))
        vert_ids    = np.array(_usd_value(mesh_api.GetFaceVertexIndicesAttr(), []))
        points      = np.array(_usd_value(mesh_api.GetPointsAttr(), []))
        name        = prim.GetName()

        # read shading normals
        normals        = None
        normal_indices = None
        normals_attr   = prim.GetAttribute("primvars:normals")
        if normals_attr and normals_attr.HasValue():
            normals  = np.array(_usd_value(normals_attr))
            idx_attr = prim.GetAttribute("primvars:normals:indices")
            if idx_attr and idx_attr.HasValue():
                normal_indices = np.array(_usd_value(idx_attr), dtype=np.int32)

        return cls(
            points         = points,
            indices        = vert_ids,
            counts         = vert_counts,
            name           = name,
            normals        = normals,
            normal_indices = normal_indices,
        )

    def to_prim(self, prim: Any) -> None:
        """Streams data into a prim."""
        if not prim.GetTypeName():
            prim.SetTypeName(MESH_PRIM_TYPE)

        min_bbx, max_bbx = self.get_extent()
        mesh_api = pxr().UsdGeom.Mesh(prim)
        mesh_api.CreateFaceVertexCountsAttr().Set(self.counts)
        mesh_api.CreateFaceVertexIndicesAttr().Set(self.indices)
        mesh_api.CreatePointsAttr().Set(self.points)
        mesh_api.CreateExtentAttr().Set((min_bbx.tolist(), max_bbx.tolist()))

        # write shading normals: the stored ones as held, or with none
        # stored and hard_edges held, the derived ones
        normals        = self.normals
        normal_indices = self.normal_indices
        if normals is None:
            normals, normal_indices = _corner_normals(self)
        if normals is not None:
            Sdf = pxr().Sdf
            attr = prim.CreateAttribute(
                "primvars:normals",
                Sdf.ValueTypeNames.Normal3fArray,
                False,
                Sdf.VariabilityVarying,
            )
            attr.Set(normals)
            attr.SetMetadata("interpolation", "faceVarying")

            if normal_indices is not None:
                idx_attr = prim.CreateAttribute(
                    "primvars:normals:indices",
                    Sdf.ValueTypeNames.IntArray,
                    False,
                    Sdf.VariabilityVarying,
                )
                idx_attr.Set(normal_indices)

    # ------------------------------ TRIANGULATION

    def get_triangulate_rules(
        self,
        method:     TriangulateMethod | str = TriangulateMethod.FAST,
        invert:     bool                    = False,
        ngons_only: bool                    = False,
    ) -> TriangulateRules:
        """generates triangulation rules according to specified method

        Args:
            method: Quad triangulation method (ignored when ``ngons_only=True``).
            invert: Flip quad split rules (0<->1). Has no effect on n-gons.
            ngons_only: When True, only triangulate n-gon faces (count > 4).
                Quads and triangles are left untouched (all rules stay ``-1``).
        """

        method            = TriangulateMethod(method)
        triangulate_rules = np.ones(self.counts.size, dtype=int) * -1

        # separate existing quads and triangles
        quad_ids  = np.where(self.counts == 4)[0]
        ngon_tris = {}

        if quad_ids.size > 0 and not ngons_only:
            quads  = self.geometry[quad_ids]
            arange = np.arange(quads.shape[0])[:, None]

            # make sure points are 3d (in case of uv triangulation)
            if self.points.shape[1] == 3:
                points = self.points
            else:
                points                            = np.zeros((self.points.shape[0], 3))
                points[:, : self.points.shape[1]] = self.points

            if method == TriangulateMethod.FAST:
                vtx = points[quads]

                # Squared diagonal lengths
                d02       = vtx[:, 0] - vtx[:, 2]
                d13       = vtx[:, 1] - vtx[:, 3]
                length_02 = np.einsum("...i,...i", d02, d02)
                length_13 = np.einsum("...i,...i", d13, d13)

                # Fudge factor: makes split 0-2 slightly preferred for exact ties
                fudge     = 0.999
                prefer_02 = length_02 < fudge * length_13

                # --- Split 0-2: triangles (1,2,0) and (0,2,3) ---
                n02_a        = np.cross(vtx[:, 2] - vtx[:, 1], vtx[:, 0] - vtx[:, 1])
                n02_b        = np.cross(vtx[:, 2] - vtx[:, 0], vtx[:, 3] - vtx[:, 0])
                agree_02     = np.einsum("ij,ij->i", n02_a, n02_b) > 0
                area_02_a    = np.einsum("...i,...i", n02_a, n02_a)
                area_02_b    = np.einsum("...i,...i", n02_b, n02_b)
                balance_02   = (area_02_a < 7 * area_02_b) & (area_02_b < 7 * area_02_a)
                can_split_02 = agree_02 & balance_02

                # --- Split 1-3: triangles (0,1,3) and (3,1,2) ---
                n13_a        = np.cross(vtx[:, 1] - vtx[:, 0], vtx[:, 3] - vtx[:, 0])
                n13_b        = np.cross(vtx[:, 1] - vtx[:, 3], vtx[:, 2] - vtx[:, 3])
                agree_13     = np.einsum("ij,ij->i", n13_a, n13_b) > 0
                area_13_a    = np.einsum("...i,...i", n13_a, n13_a)
                area_13_b    = np.einsum("...i,...i", n13_b, n13_b)
                balance_13   = (area_13_a < 7 * area_13_b) & (area_13_b < 7 * area_13_a)
                can_split_13 = agree_13 & balance_13

                # Decision: try preferred diagonal first, fall back to other, else -1
                rules                            = np.full(quads.shape[0], -1, dtype=int)
                rules[prefer_02 & can_split_02]  = 0
                rules[~prefer_02 & can_split_13] = 1

                # Fallback: if preferred failed, try the other diagonal
                fallback_02        = prefer_02 & ~can_split_02 & can_split_13
                fallback_13        = ~prefer_02 & ~can_split_13 & can_split_02
                rules[fallback_02] = 1
                rules[fallback_13] = 0

            elif method == TriangulateMethod.TRINITY:

                def tri_area(tri):
                    v0 = tri[:, 0] - tri[:, 1]
                    v1 = tri[:, 2] - tri[:, 1]
                    n  = np.cross(v0, v1)
                    return np.einsum("...i,...i", n, n)

                def double_minimum(t0, t1):
                    a0 = tri_area(t0)
                    a1 = tri_area(t1)
                    return np.minimum(a0, a1)

                # compute vertex and face centroid symmetry maps
                bc = points[quads].mean(axis=1)
                _, sym_fid = self._get_symmetry_map(bc)
                _, sym_vid = self.get_symmetry_map()

                # compute face minimum area under rule 0 (even, split vertex 0-2)
                t0    = points[quads[:, [0, 1, 2]]]
                t1    = points[quads[:, [0, 2, 3]]]
                area0 = double_minimum(t0, t1)

                t0    = points[quads[:, [1, 2, 3]]]
                t1    = points[quads[:, [1, 3, 0]]]
                area1 = double_minimum(t0, t1)

                # compute general splitting rules
                edge_indices = np.array([[0, 2], [1, 3]])
                rules        = np.where(area0 <= area1, 1, 0)
                edge_rules   = quads[arange, edge_indices[rules]]

                # check faces visited second
                verify = np.where(arange.ravel() > sym_fid)[0]

                # flip the rule when edges differ
                test0 = sym_vid[edge_rules[verify].ravel()]
                test0 = np.sort(test0.reshape(verify.size, 2), axis=1)
                test1 = np.sort(edge_rules[sym_fid[verify]], axis=1)
                flip  = ~np.all(test0 == test1, axis=1)

                rules[verify[flip]] = (rules[verify[flip]] + 1) % 2

            elif method == TriangulateMethod.EVEN:
                rules = np.zeros(quad_ids.size, dtype=int)

            elif method == TriangulateMethod.ODD:
                rules = np.ones(quad_ids.size, dtype=int)

            else:
                raise NotImplementedError(
                    "Must specify a supported triangulation method."
                )

            # invert the rules if requested (only affects quads)
            if invert:
                rules = np.where(rules == 0, 1, 0)

            triangulate_rules[quad_ids] = rules

        # --- N-gon CDT processing ---
        ngon_ids = np.where(self.counts > 4)[0]
        if ngon_ids.size > 0:
            from cgmath.geometry._cdt import triangulate_ngon

            # Build per-face hole mapping if hole metadata is available
            face_holes = {}
            if (
                self.hole_faces is not None
                and self.hole_counts is not None
                and self.hole_indices is not None
            ):
                hole_offset = 0
                for i, face_id in enumerate(self.hole_faces):
                    count = self.hole_counts[i]
                    hole_verts = list(
                        self.hole_indices[hole_offset : hole_offset + count]
                    )
                    hole_offset += count
                    face_holes.setdefault(face_id, []).append(hole_verts)

            pts = self.points
            for face_id in ngon_ids:
                face_verts = self.geometry[face_id]
                face_verts = face_verts[face_verts >= 0]

                holes = face_holes.get(int(face_id), None)
                if holes:
                    hole_set = set()
                    for h in holes:
                        hole_set.update(h)
                    outer      = [v for v in face_verts if v not in hole_set]
                    local_tris = triangulate_ngon(pts, outer, holes)
                else:
                    local_tris = triangulate_ngon(pts, face_verts)

                ngon_tris[int(face_id)] = local_tris

        return TriangulateRules(rules=triangulate_rules, ngon_tris=ngon_tris)

    def triangulate(
        self,
        rules:          Union[np.ndarray, TriangulateRules],
        preserve_order: bool                                = True,
    ) -> None:
        """
        triangulates the mesh according to the given method.
        if no method given, will used TriangulateMethod.FAST
        RULES : np.array([...], dtype=int) 0 = use even division (edge[0,2]),
                                           1 = use odd division (edge[1,3])

        Args:
            rules: Per-face triangulation rules.  Accepts a plain ndarray
                (backward-compatible, quads only) or a :class:`TriangulateRules`
                instance (quads + n-gons).
            preserve_order: If True (default), keep triangulated faces in
                the same relative order as the original faces (each quad is
                replaced in-place by its two triangles).  When False, groups
                all original triangles first, then all quad-derived triangles,
                which is faster but changes face ordering.
        """

        # Unpack TriangulateRules or use plain ndarray
        if isinstance(rules, TriangulateRules):
            ngon_tris = rules.ngon_tris
            rules     = rules.rules
        else:
            ngon_tris = {}

        # separate existing quads, triangles, and ngons
        tri_ids  = np.where(self.counts == 3)[0]
        quad_ids = np.where(self.counts == 4)[0]

        # filter quads to only those with an actual split rule (0 or 1)
        if quad_ids.size > 0:
            quad_rules_all = rules[quad_ids]
            active_mask    = quad_rules_all >= 0
            quad_ids       = quad_ids[active_mask]

        if quad_ids.size == 0 and not ngon_tris:
            return None

        # Every new corner is a (face, slot) of the mesh as it is: the vertex
        # ids and the per corner colours are gathered from the same pairs.
        # --- Quad triangulation: the slots of each quad's two triangles ---
        # Maya winding order:
        #   rule=0 (split 0-2): tri1 = (1,2,0), tri2 = (0,2,3)
        #   rule=1 (split 1-3): tri1 = (0,1,3), tri2 = (3,1,2)
        quad_tri_map = {}
        if quad_ids.size > 0:
            quad_rules = rules[quad_ids]
            slots_a    = np.array([[1, 2, 0], [0, 1, 3]])[quad_rules]
            slots_b    = np.array([[0, 2, 3], [3, 1, 2]])[quad_rules]
            for i, qi in enumerate(quad_ids.tolist()):
                quad_tri_map[qi] = (slots_a[i], slots_b[i])

        # --- N-gon triangulation: local indices are the slots ---
        ngon_set = {face_id for face_id, local_tris in ngon_tris.items() if len(local_tris) > 0}

        def whole(fi):
            count = int(self.counts[fi])
            new_counts.append(count)
            faces.extend([fi] * count)
            slots.extend(range(count))

        def triangles(fi, tris):
            for tri in tris:
                new_counts.append(3)
                faces.extend([fi] * 3)
                slots.extend(int(x) for x in tri)

        faces, slots, new_counts = [], [], []
        if preserve_order:
            for fi in range(self.counts.size):
                if fi in quad_tri_map:
                    triangles(fi, quad_tri_map[fi])
                elif fi in ngon_set:
                    triangles(fi, np.asarray(ngon_tris[fi]).reshape(-1, 3))
                else:
                    whole(fi)
        else:
            # untouched faces first, then the quads' triangles, then the n-gons'
            for fi in sorted(set(range(self.counts.size)) - set(quad_tri_map) - ngon_set):
                whole(fi)
            for qi in quad_ids.tolist():
                triangles(qi, quad_tri_map[qi])
            for face_id, local_tris in ngon_tris.items():
                if len(local_tris) > 0:
                    triangles(face_id, np.asarray(local_tris).reshape(-1, 3))

        faces   = np.asarray(faces, dtype=np.intp)
        slots   = np.asarray(slots, dtype=np.intp)
        corners = (np.cumsum(self.counts) - self.counts)[faces] + slots  # the old corner of each new one
        colors, color_ids, per_vertex = _color_form(self)

        self.indices = self.geometry[faces, slots].astype(np.int32)
        self.counts  = np.array(new_counts, dtype=np.int32)

        # clear hole metadata -- mesh is now all triangles
        self.hole_faces   = None
        self.hole_counts  = None
        self.hole_indices = None

        # reset cached data
        self.reset_cached_data()
        self.normals        = None
        self.normal_indices = None
        if not per_vertex:  # the points are as they were: colours one a vertex stay
            self.colors, self.color_indices = _mapped_colors(colors, color_ids, per_vertex, None, corners)
        # every edge is still one: the hard ones stay hard
        self.hard_edges = _mapped_hard_edges(self, self.hard_edges)

    # ------------------------------ QUADRANGULATION

    def get_quadrangulate_rules(
        self,
        planarity_weight:  float = 1.0,
        squareness_weight: float = 0.5,
        diagonal_weight:   float = 0.5,
        min_score:         float = 0.0,
        require_convex:    bool  = True,
    ) -> np.ndarray:
        """Identifies pairs of triangles to merge back into quads.  This is
        the inverse of :meth:`triangulate`.

        Solves the problem as a maximum-weight matching on the triangle dual
        graph: nodes = triangles, candidate edges = interior unique edges
        between two triangles, weight = quality of the resulting quad.  A
        greedy matching (O(E log E)) is used.

        Quad quality combines four geometric tests:

        * planarity            : dihedral across the candidate edge
        * squareness           : how close the four corners are to 90 deg
        * diagonal-dominance   : the removed edge should be longer than the
          sides (a true quad diagonal is longer than its sides)
        * convexity            : the merged quadrilateral must be convex
          when projected onto its average plane (hard reject)

        Args:
            planarity_weight:  Weight for the dihedral term.
            squareness_weight: Weight for the corner-angle term.
            diagonal_weight:   Weight for the diagonal-dominance term.
            min_score:         Discard candidates scoring below this.
            require_convex:    Reject merges that produce a concave quad.

        Returns:
            An ``(N, 4)`` int array; each row is
            ``(fa, fb, oa_slot, ob_slot)``:

            * ``fa``, ``fb``     : face indices of the two triangles to merge
            * ``oa_slot``        : local vertex slot (0, 1 or 2) of the
              "opposite" vertex in triangle ``fa`` (the vertex NOT on the
              shared edge).
            * ``ob_slot``        : same for triangle ``fb``.

            Slots are local to each face's vertex list, so the same rules
            can be applied to a :class:`MeshData` and to a corresponding
            :class:`UVData` with the same face topology.  May be empty.
        """

        score, fa, fb, cand = _score_quad_candidates(
            self,
            planarity_weight  = planarity_weight,
            squareness_weight = squareness_weight,
            diagonal_weight   = diagonal_weight,
            min_score         = min_score,
            require_convex    = require_convex,
        )
        if cand.size == 0:
            return np.empty((0, 4), dtype=int)

        pick   = quad_match_greedy(score, fa, fb, self.counts.size)
        chosen = cand[pick]
        if chosen.size == 0:
            return np.empty((0, 4), dtype=int)

        fa = self.ue2f[chosen, 0]
        fb = self.ue2f[chosen, 1]
        va = self.ue2v[chosen, 0]
        vb = self.ue2v[chosen, 1]

        tri_a = self.f2v[fa]
        tri_b = self.f2v[fb]
        # Opposite-vertex slot = the (single) True position in each row's
        # mask.  ``argmax`` returns the first index of the max value, which
        # is the True position when only one True exists.
        mask_a  = (tri_a != va[:, None]) & (tri_a != vb[:, None]) & (tri_a >= 0)
        mask_b  = (tri_b != va[:, None]) & (tri_b != vb[:, None]) & (tri_b >= 0)
        oa_slot = np.argmax(mask_a, axis=1)
        ob_slot = np.argmax(mask_b, axis=1)

        return np.column_stack([fa, fb, oa_slot, ob_slot]).astype(int)

    def quadrangulate(self, rules: np.ndarray | None = None) -> None:
        """Merges pairs of triangles into quads, in-place.

        Effectively the inverse of :meth:`triangulate`.  Triangles that
        cannot be paired are left untouched, as are any pre-existing quads
        or n-gons.  N-gon hole metadata (``hole_faces``) is remapped to the
        new face indices so that holes still reference their owners after
        the merge.

        Args:
            rules: ``(N, 4)`` int array of ``(fa, fb, oa_slot, ob_slot)``
                tuples produced by :meth:`get_quadrangulate_rules`.  When
                ``None`` (default), :meth:`get_quadrangulate_rules` is
                called with default arguments.

        Note:
            The rule format is purely face-local, so the same ``rules``
            array can be applied to a :class:`MeshData` and to its
            corresponding :class:`UVData` (which share face topology but
            may have different vertex indices due to UV seams).
        """

        if rules is None:
            rules = self.get_quadrangulate_rules()

        rules = np.asarray(rules, dtype=int).reshape(-1, 4)
        if rules.size == 0:
            return None

        # partner[face]      -> the face it merges with, or -1 if unmerged.
        # rule_for_face[fa]  -> rules-array row index where this face is fa.
        n_faces       = self.counts.size
        partner       = np.full(n_faces, -1, dtype=int)
        rule_for_face = np.full(n_faces, -1, dtype=int)
        for i in range(rules.shape[0]):
            fa_i                = int(rules[i, 0])
            fb_i                = int(rules[i, 1])
            partner[fa_i]       = fb_i
            partner[fb_i]       = fa_i
            rule_for_face[fa_i] = i

        new_indices: List[int] = []
        new_counts:  List[int] = []
        consumed = np.zeros(n_faces, dtype=bool)
        # Track where each old face ends up in the output - needed to
        # remap n-gon ``hole_faces`` after the merge shifts face indices.
        # Both triangles of a merged pair map to the new quad's index.
        new_face_id = np.full(n_faces, -1, dtype=int)
        out_idx     = 0

        for f in range(n_faces):
            if consumed[f]:
                continue
            p = partner[f]
            if p == -1:
                # unmerged face: copy as-is
                verts = self.f2v[f]
                verts = verts[verts >= 0]
                new_indices.extend(int(v) for v in verts)
                new_counts.append(int(self.counts[f]))
                new_face_id[f] = out_idx
                out_idx += 1
                consumed[f] = True
                continue

            # Determine which face is the rule's "fa" (only one of {f, p}).
            if rule_for_face[f] >= 0:
                fa, fb, ri = f, p, rule_for_face[f]
            else:
                fa, fb, ri = p, f, rule_for_face[p]

            oa_slot = int(rules[ri, 2])
            ob_slot = int(rules[ri, 3])

            tri_a   = self.f2v[fa]
            tri_a   = tri_a[tri_a >= 0]
            tri_b   = self.f2v[fb]
            tri_b   = tri_b[tri_b >= 0]

            oa = int(tri_a[oa_slot])
            va = int(tri_a[(oa_slot + 1) % 3])
            vb = int(tri_a[(oa_slot + 2) % 3])
            ob = int(tri_b[ob_slot])

            # ``[oa, va, ob, vb]`` is a cyclic rotation of the original
            # quad's winding (inherited from fa), so no normal-based flip
            # is needed - and the algorithm now works for 2D UV points too.
            new_indices.extend([oa, va, ob, vb])
            new_counts.append(4)
            new_face_id[fa] = out_idx
            new_face_id[fb] = out_idx
            out_idx += 1
            consumed[f] = True
            consumed[p] = True

        self.indices = np.array(new_indices, dtype=np.int32)
        self.counts  = np.array(new_counts, dtype=np.int32)

        # Remap n-gon ``hole_faces`` because merging shifts later face
        # indices.  N-gons are never selected as merge candidates, so every
        # entry must resolve to a non-negative new id.
        if self.hole_faces is not None and self.hole_faces.size > 0:
            remapped = new_face_id[self.hole_faces]
            if np.any(remapped < 0):
                raise RuntimeError(
                    "quadrangulate: hole_faces references a face that was "
                    "consumed by a merge - this should not happen because "
                    "n-gons are not eligible for merging."
                )
            self.hole_faces = remapped

        # reset cached data - topology has changed
        self.reset_cached_data()
        self.normals        = None
        self.normal_indices = None
        self.colors         = None
        self.color_indices  = None
        self.hard_edges     = None

    # ---------------------------------- SMOOTH ---------------------------------- #
    def smooth(
        self,
        neighbors:     np.ndarray | None       = None,
        indices:       np.ndarray | None       = None,
        iterations:    int        | np.ndarray = 1,
        receptions:    float      | np.ndarray = 0.5,
        contributions: float      | np.ndarray = 1.0,
    ):
        # get neighbors
        if neighbors is None:
            neighbors = self.get_edge_vertex_neighbors()

        # if indices None, smooth the whole mesh
        if indices is not None:
            if isinstance(iterations, int):
                iterations = np.ones(neighbors.shape[0], dtype=int) * iterations
            else:
                iterations = np.unique(iterations).astype(int)

            mask             = np.ones(neighbors.shape[0], dtype=bool)
            mask[indices]    = False
            iterations[mask] = 0

        # blur the points
        self.points = blur(
            self.points,
            neighbors,
            iterations    = iterations,
            receptions    = receptions,
            contributions = contributions,
        )

    # -------------------------------- Subdivision ------------------------------- #
    # https://en.wikipedia.org/wiki/Catmull%E2%80%93Clark_subdivision_surface

    def subdivide(
        self,
        steps:        int                     = 1,
        method:       SubdivisionMethod | str = SubdivisionMethod.CATMULL_CLARK,
        keep_borders: bool                    = False,
        keep_edges:   bool                    = False,
        tolerance:    float                   = 0.001,
        iterations:   int                     = 10000,
        damping:      float                   = 0.5,
        hard_edges:   bool                    = False,
    ) -> None:
        """
        Subdivides the faces in place. The mesh's own points keep their
        numbers, the points made come after them, and the faces made of a
        face come where it was. ``method`` says what ``steps`` counts and
        where the points go:

        - ``CATMULL_CLARK`` (the default): ``steps`` passes, each splitting
          a face of n corners into n quads at the middle of the face and of
          each edge, the points toward the Catmull-Clark limit surface, which
          moves the mesh's own points too. ``keep_borders`` leaves the points
          of the open borders where they are; ``keep_edges`` leaves every
          corner where it is and puts each middle at the average of what it
          splits. Refuses n-gons.
        - ``CATMULL_CLARK_FIT``: the passes of ``CATMULL_CLARK``, the mesh's
          points first moved so that, after the ``steps`` passes, each is
          back where it was given: the subdivided mesh passes through the
          points given (see below). The faces and the hard edges are
          ``CATMULL_CLARK``'s, and ``keep_borders`` works as there. Refuses
          ``keep_edges``, which leaves every corner where it is, so there is
          nothing to fit, and n-gons.
        - ``BILINEAR``: one pass, each edge cut ``steps`` times, evenly, so
          each side of a face holds ``steps + 1`` segments: a quad becomes
          ``(steps + 1) ** 2`` quads, cut by ``steps`` lines each way; a
          triangle ``(steps + 1) ** 2`` triangles, cut by ``steps`` lines
          parallel to each side; an n-gon a fan of triangles about its
          centroid, one a side, each cut as a triangle. (A triangle can not be
          cut into quads alone at an even ``steps``: so at none.) The points
          are on the mesh's bilinear patches, the surface
          ``sample(method="bilinear")`` finds points on, a triangle's flat.
          A face's cut is the same on a second call, so two calls of 1 make
          the points one call of 3 makes, faces numbered apart.
        - ``BEZIER``: cut as ``BILINEAR`` cuts, each point made then on the
          mesh's PN Quad bicubic Bezier patches, where it is on the face:
          the surface ``sample(method="bezier", hard_edges=hard_edges)``
          finds points on, curved by the vertex normals of the mesh before
          the edit and, with ``hard_edges=True``, folded along its hard
          edges. The mesh's own
          points stay, and a point on an edge is on the curve the edge's
          faces share. A triangle's patch is a quad's whose last corner is
          its third, as the sampler has it. A second call curves new patches
          by the subdivided mesh's normals, so a denser cut of the one
          surface is one call with a larger ``steps``. Refuses n-gons. A mesh
          that is not 3D (a UV set) has no normals to curve by and is cut as
          ``BILINEAR``.
        - ``GREGORY``: as ``BEZIER``, each point made on the mesh's Gregory
          patches, the surface ``sample(method="gregory")`` finds points on.
          The edges' curves are the Bezier patches', so a point made on an
          edge is where ``BEZIER`` makes it; inside a face the patch is
          another, made so that two faces share one tangent plane all along
          the edge they share. Where ``BEZIER`` leaves a ridge along the
          edges of a coarse mesh, ``GREGORY`` leaves none.

        ``keep_borders`` and ``keep_edges`` are Catmull-Clark's, refused
        with the others. The normals and colours are dropped. A skin, blend
        shape targets and materials of the mesh follow by the same call,
        with the mesh first and before this one (``skin.subdivide(mesh,
        steps, method=...)``); a UV set of the mesh by its own ``subdivide``
        with the same ``method``. Under ``CATMULL_CLARK_FIT`` a skin's
        weights are blended as ``CATMULL_CLARK`` blends them (the fit moves
        the points, not the weights), and a target is the moved mesh
        subdivided less the mesh subdivided.

        ``CATMULL_CLARK_FIT`` finds its points in one solve. Where each of
        the mesh's points lands after the passes is a fixed blend of its
        points, set by the faces, ``keep_borders`` and the hard edges alone,
        so the points that land on the ones given are a single answer, found
        at once: the subdivided mesh's own points are the points given, to
        rounding. (It holds them after these ``steps`` passes, not on the
        limit surface.) ``tolerance``, ``iterations`` and ``damping`` belong
        to ``CATMULL_CLARK_FIT`` alone, are not read by any other method,
        and are read only when that solve fails: faces it can not follow
        past the first pass (a face holding a point twice, an edge of three
        faces), no single answer, or a subdivided mesh farther than
        ``tolerance`` from a point given. The mesh is then fitted step by
        step from the points given, as before: its points moved ``damping``
        of the way each time, ``iterations`` times at most, until the
        subdivided mesh passes within ``tolerance`` of the points given or
        comes no closer.

        ``hard_edges`` (False) subdivides as a mesh holding none and drops
        the mesh's ``hard_edges``. ``hard_edges=True`` keeps them sharp,
        fully, and keeps them. Catmull-Clark, fitted or not, gives a hard
        edge the rules an open border has: the point made on it is its
        middle; a vertex on two sharp edges (hard, or an open border) moves
        along them alone, 3/4 of itself and 1/8 of each neighbour on them,
        one on three or more stays, one on a single hard edge moves as on
        none; each hard edge is then the two halves it is cut into, so the
        next pass keeps the fold. ``BEZIER`` and ``GREGORY`` place their
        points on the patches folded along the hard edges (see
        :meth:`sample`), ``BILINEAR`` where it always does, and each hard
        edge is then the ``steps + 1`` edges it is cut into. A skin's
        weights and blend shape targets follow by the same rule, their own
        ``hard_edges`` given as this one is; materials take it too, their
        faces the same either way.
        """
        method, sharp = _subdivision_call(self, steps, method, keep_borders, keep_edges, hard_edges)
        # the fit: subdivide the points that land on the mesh's points, so the
        # subdivided mesh passes through the points given; found in one solve
        if method == SubdivisionMethod.CATMULL_CLARK_FIT:
            points = self.points.copy()  # original points
            solved = _fit_by_one_solve(self, points, steps, keep_borders, hard_edges, tolerance)
            if solved is not None:
                proxy = solved
            else:
                # the solve failed: use an iterative fit algorithm so the subd
                # surface passes through the source mesh coefficients (points)
                max_peak = np.inf  # max peak set to infinity

                for _ in range(iterations):
                    # copy self as a proxy and subdivide
                    proxy = self.copy()
                    proxy.subdivide(steps, keep_borders=keep_borders, hard_edges=hard_edges)

                    # compute the delta between original points and subd
                    delta = points - proxy.points[: points.shape[0]]
                    mag   = np.einsum("...i,...i", delta, delta) ** 0.5
                    peak  = mag.max()

                    # stop if tolerance is met or no longer converging
                    if peak < tolerance or peak >= max_peak:
                        break

                    # set the new peak and apply displacement to points
                    max_peak = peak
                    self.points += delta * damping

            self.points  = proxy.points
            self.indices = proxy.indices
            self.counts  = proxy.counts
            self.reset_cached_data()
            self.normals        = None
            self.normal_indices = None
            self.colors         = None
            self.color_indices  = None
            self.hard_edges     = proxy.hard_edges  # the halves of each, or None with hard_edges False

        # one pass of cuts: on the bilinear patches, or the Bezier ones
        elif method not in _CATMULL_CLARK_METHODS:
            pairs = self.hard_edges if hard_edges else None
            if steps > 0:
                # each hard edge the steps + 1 pieces it is cut into
                pieces = None if pairs is None else _cut_hard_edges(self, steps)
                indices, counts, weights, face, uv = _cut_faces(self, steps)
                if method in _CURVED_SUBDIVISION_METHODS and self.points.shape[1] == 3:
                    points = _bezier_points(self, weights, face, uv, method, hard_edges)
                else:
                    points = np.asarray(weights @ np.asarray(self.points, dtype=np.float64))
                self.points  = points
                self.indices = indices.astype(np.asarray(self.indices).dtype)
                self.counts  = counts.astype(np.asarray(self.counts).dtype)
                self.reset_cached_data()
                pairs = pieces

            self.normals        = None
            self.normal_indices = None
            self.colors         = None
            self.color_indices  = None
            self.hard_edges     = pairs

        # Catmull-Clark steps
        else:
            while steps > 0:
                steps -= 1
                count = self.point_count
                new_points, new_indices, new_counts = subdivide_catmull_clark(
                    self.points,
                    self.indices,
                    self.counts,
                    self.f2v,
                    self.f2e,
                    self.e2v,
                    self.e2f,
                    self.v2f,
                    self.v2e,
                    keep_borders = keep_borders,
                    keep_edges   = keep_edges,
                    hard_edges   = sharp,
                )
                pairs = self.hard_edges

                self.points  = new_points
                self.indices = new_indices
                self.counts  = new_counts
                self.reset_cached_data()
                if sharp is not None:
                    # each hard edge is the two halves it is cut into
                    self.hard_edges = _hard_edge_halves(pairs, sharp, count)

                # the next pass's, by their numbers on the mesh just made; the
                # first pass's are the ones the check found
                sharp = _sharp_edge_ids(self, hard_edges) if steps > 0 else None

            self.normals        = None
            self.normal_indices = None
            self.colors         = None
            self.color_indices  = None
            if not hard_edges:
                self.hard_edges = None

    def get_correspondence(self, mesh: "MeshData") -> None:
        """computes the point correspondence between MeshData objects"""

        if isinstance(mesh, MeshData):
            if mesh.counts.size == self.counts.size:
                indices = np.unique(self.indices)
                rows, cols = np.where(np.isin(self.geometry, indices))
                indices[self.geometry[rows, cols]] = mesh.geometry[rows, cols]

                return indices

            raise ValueError("MeshData objects must have the same topology.")

        raise TypeError(f"MeshData object expected. Got {type(mesh)}.")

    def to_uvdata(
        self,
        name:          str | None = None,
        axis:          str | Axis = Axis.Y,
        maintain_ratio            = False,
        swap_uvs                  = False,
    ) -> UVData:
        """
        creates an orthogonal projection of the mesh as a UVData object, with
        its own copy of the mesh's indices and counts
        """

        # if swap_uvs is True, swap the desired uv axes
        uv_axes = [0, 1]
        if swap_uvs:
            uv_axes = [1, 0]

        # project along an axis relevant
        points = np.zeros((self.point_count, 2))
        axis   = Axis(axis)
        if axis == Axis.X:
            points[:, uv_axes[0] - 1] = self.points[:, 1].copy()
            points[:, uv_axes[1] - 1] = self.points[:, 2].copy()
        elif axis == Axis.Y:
            points[:, uv_axes[0]] = self.points[:, 0].copy()
            points[:, uv_axes[1]] = self.points[:, 2].copy()
        elif axis == Axis.Z:
            points[:, uv_axes[0]] = self.points[:, 0].copy()
            points[:, uv_axes[1]] = self.points[:, 1].copy()
        else:
            raise ValueError("Invalid projection axis.")

        # create the UVData object
        uvdata = UVData(points=points, indices=self.indices.copy(), counts=self.counts.copy())

        # normalize the UVData object, if requested conserve spatial ratio
        bbx_min, bbx_max = uvdata.get_extent()
        delta = bbx_max - bbx_min
        uvdata.normalize()

        if maintain_ratio:
            if delta[0] >= delta[1]:
                delta /= delta[0]
                offset = (1 - delta[1]) / 2
                uvdata.points[:, 1] *= delta[1]
                uvdata.points[:, 1] += offset
            else:
                delta /= delta[1]
                offset = (1 - delta[0]) / 2
                uvdata.points[:, 0] *= delta[0]
                uvdata.points[:, 0] += offset

        # give it a name if specified
        if name is not None:
            uvdata.name = name

        return uvdata


@dataclass(repr=False, eq=False)
class UVData(MeshData):
    """
    UV map topology treated as a Mesh object for resampling purposes
    """

    points: Array(np.float64, "N", 2)
    name:   str = "map1"

    # render settings, under the resolution and antialias properties: saved
    # with the uvs, but two uv maps that only render differently are equal
    _resolution: Array(np.int32, 2) = numpy_array(np.array([2048, 2048], dtype=np.int32))
    _antialias:  bool = False

    # the uuid of the mesh the set maps, which save_fbx pairs it with; a UV
    # set sits under no transform, so its parent_uuid stays None
    mesh_uuid: Optional[str] = None

    EQUALITY_TEST_IGNORE = ShapeData.EQUALITY_TEST_IGNORE + ["name", "mesh_uuid", "_resolution", "_antialias"]
    NAMESPACED_FIELDS    = ("name",)

    # --- cached attributes --- #
    _buffer = None  # render buffer

    # buffer pixel counters
    _pixel_counts   = None
    _pixel_overlaps = None
    _pixel_ratios   = None

    # the private state an instance holds beside its fields and MeshData's:
    # the caches above
    _STATE = ("_buffer", "_pixel_counts", "_pixel_overlaps", "_pixel_ratios")

    def union(self, *args):
        """combines faces of given Mesh objects to self (this is not a boolean)"""
        for obj in args:
            self.indices = np.concatenate(
                [self.indices, obj.indices + self.point_count]
            )
            self.points = np.concatenate([self.points, obj.points])
            self.counts = np.concatenate([self.counts, obj.counts])

        # reset cached data
        self.reset_cached_data()

    def difference(self, *args, tolerance=1e-6):
        """removes overlapping faces of given Mesh objects from self (this is not a boolean)"""

        new = self.copy()
        for obj in args:
            tree = cKDTree(new.points)
            distances, idx = tree.query(obj.points)
            vertices = np.unique(idx[distances <= tolerance])

            if vertices.size:
                new = new.from_vertices(vertices, contained=True, exclude=True)

        self.indices = new.indices
        self.counts  = new.counts
        self.points  = new.points

        # reset components
        self.reset_cached_data()

    def symmetrical(
        self,
        pivot:         float = 0.0,
        axis:          int   = 0,
        tolerance:     float = 1e-6,
        check_topology       = True,
    ):
        """uv symmetry with pivot default to 0.5 in u"""
        return super().symmetrical(
            pivot          = pivot,
            axis           = axis,
            tolerance      = tolerance,
            check_topology = True,
            check_normals  = False,
        )

    def normalize(self, bbx_min=(0.0, 0.0), bbx_max=(1.0, 1.0), tolerance=1e-6):
        """brings UV maps within frame range (default 0-1)"""

        # find the uv offset and scale ratios
        uv_min    = self.points.min(axis=0)
        uv_max    = self.points.max(axis=0)
        uv_scale  = uv_max - uv_min
        bbx_min   = np.asarray(bbx_min)
        bbx_max   = np.asarray(bbx_max)
        bbx_scale = bbx_max - bbx_min

        # create a mask to handle div by zero when uv_scale is 0
        mask      = uv_scale > tolerance
        uv_border = np.where(self.points == uv_max)

        # move to 0,0
        self.points[:, mask] -= uv_min[mask]

        # normalize
        self.points[:, mask] *= bbx_scale[mask] / uv_scale[mask]

        # fix zero scale points which should be at 1.0
        self.points[:, ~mask] %= 1.0
        self.points[uv_border] = bbx_max[uv_border[1]]

        # offset to frame_min
        self.points += bbx_min

    def pack(self, resolution=1024, padding=2, rotations=4):
        """
        Pack UV islands into [0,1]^2 using rasterized bitmap skyline algorithm.

        Parameters
        ----------
        resolution : int
            Bitmap resolution (pixels per UV unit). Higher = more precise.
        padding : int
            Pixel padding between islands.
        rotations : int
            Number of rotation candidates in [0deg, 180deg). Set 1 to disable.
        """
        from cgmath.geometry.pack import pack_islands

        pack_islands(self, resolution=resolution, padding=padding, rotations=rotations)

    # ------------------------------ RASTERIZATION ------------------------------- #

    @property
    def antialias(self):
        return self._antialias

    @antialias.setter
    def antialias(self, antialias: bool = False):
        self._antialias = bool(antialias)

    @property
    def resolution(self) -> np.ndarray:
        return self._resolution

    @resolution.setter
    def resolution(self, resolution: Tuple[int, int]) -> None:
        """sets the render buffer resolution"""
        if isinstance(resolution, int):
            resolution = np.array([resolution, resolution], dtype=np.int32)
        else:
            resolution = np.array(resolution, dtype=np.int32)

        if not np.allclose(self._resolution, resolution):
            self._resolution = resolution
            self._buffer     = None

    @property
    def buffer(self) -> None:
        """returns the render buffer"""
        if self._buffer is None:
            self._buffer = np.zeros(
                (self._resolution[1], self._resolution[0], 3), np.uint8
            )

        return self._buffer

    @buffer.setter
    def buffer(self, buffer) -> None:
        """sets _buffer"""
        self._buffer = np.asarray(buffer, dtype=np.uint8)
        self._resolution = np.array(
            [self._buffer.shape[1], self._buffer.shape[0]], dtype=np.int32
        )

    def buffer_from_file(self, fname: str) -> None:
        """loads an image to the render buffer from a file"""

        fname = os.path.expanduser(fname)

        if Image is not None:
            self.buffer = _read_rgb_flipped(fname)
        elif cv2 is not None:
            buffer      = cv2.imread(fname)
            buffer      = cv2.flip(buffer, 0)
            self.buffer = cv2.cvtColor(buffer, cv2.COLOR_RGB2BGR)
        else:
            raise RuntimeError(
                "pillow or opencv required to load image to buffer, neither found"
            )

    def clear_buffer(self, color: Tuple[int, int, int] = (0, 0, 0)) -> None:
        """clears the render buffer"""
        self.buffer[:] = color

    def _process_draw_arguments(
        self,
        count:        int,
        indices:      None   | np.ndarray           = None,
        color:        None   | Tuple[int, int, int] = None,
        invert:       bool                          = False,
        mask:         UVData | np.ndarray | None    = None,
        clear_buffer: bool                          = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocessor for common draw arguments
        """

        # if no indices given, default to all faces
        if indices is None:
            if invert:
                return
            indices = np.arange(count)
        else:
            indices = np.array(indices)

        # if invert is True, invert the face selection
        if invert:
            negative          = np.ones(count, dtype=bool)
            negative[indices] = False
            indices           = np.where(negative)[0]

        # the colour: None for the encoded indices; else one colour of 3
        # values or more for every item, or rows of them repeated over the
        # items; or, a numpy array, a row of 3 values or more for each item
        # drawn, in the order drawn. The draws read 3 values per item,
        # unchecked: any other colour raises here, before anything is drawn,
        # resized, reset or cleared
        if color is None:
            color = self.encode_rgb(indices)

        elif not isinstance(color, np.ndarray):
            # the shape of the array numpy makes of it, as np.tile makes it,
            # not an object's own .shape
            shape = np.asarray(color).shape
            if len(shape) not in (1, 2) or shape[-1] < 3:
                raise ValueError(
                    "color must be one colour of 3 values or more (RGB), or rows "
                    f"of them, not shape {shape}"
                )
            color = np.tile(color, (indices.size, 1))

        else:
            # a boolean mask draws the items it selects
            drawn = int(np.count_nonzero(indices)) if indices.dtype == bool else indices.size
            if color.ndim != 2 or color.shape[1] < 3 or color.shape[0] < drawn:
                hint = "; pass one colour for all as a tuple" if color.ndim < 2 else ""
                raise ValueError(
                    "color, a numpy array, must hold a row of 3 values or more "
                    f"(RGB) for each of the {drawn} items drawn, not shape "
                    f"{color.shape}{hint}"
                )
            color = np.array(color, dtype=np.intp)

        # overlap mask
        # if we're given a mask, make sure the resolution matches
        if mask is not None:
            if isinstance(mask, UVData):
                mask = mask.buffer.copy()
            elif isinstance(mask, np.ndarray):
                mask = mask.copy()

            rez = mask.shape[:2][::-1]
            if not np.allclose(self.resolution, rez):
                self.resolution = rez

        # reset the buffer pixel counters
        self._pixel_counts   = np.zeros(count, dtype=int)
        self._pixel_overlaps = np.zeros(count, dtype=int)
        self._pixel_ratios   = np.zeros(count, dtype=float)

        # clear buffer
        if clear_buffer:
            self.clear_buffer()

        return indices, color, mask

    @property
    def pixel_counts(self):
        return self._pixel_counts

    @property
    def pixel_overlaps(self):
        return self._pixel_overlaps

    @property
    def pixel_ratios(self):
        return self._pixel_ratios

    def _overlap_indices(self, mask, tolerance: float) -> np.ndarray | None:
        """if a mask was given, the indices whose overlap ratio passes tolerance"""
        if mask is not None:
            tolerance = max(0, min(tolerance, 1))
            if tolerance == 0.0:
                ratios = self.pixel_ratios > 0.0
            else:
                ratios = self.pixel_ratios >= tolerance

            return np.where(ratios)[0]

    def _batch_arguments(self, count: int, indices, color, mask) -> tuple | None:
        """
        The draw arguments as the one-call draws (composite_polygons, _lines,
        _sprites) take them: each index as a position in the pixel counters,
        a uint8 colour row per index, the mask as uint8, and the buffer. None
        when the per-item loop has to run instead: an argument it would take
        its own way, an error part way included, or nothing to draw (the loop
        then leaves the buffer as it is, unmade if it was)
        """
        indices = np.asarray(indices)
        colors  = np.asarray(color)
        if (
            indices.ndim != 1
            or indices.size == 0
            or indices.dtype.kind not in "iu"
            or colors.ndim != 2
            or colors.shape[0] < indices.shape[0]
            or colors.shape[1] < 3
        ):
            return None

        buffer = self.buffer
        if buffer.ndim != 3 or buffer.shape[2] < 3:
            return None
        if mask is not None:
            mask = np.asarray(mask, dtype=np.uint8)
            if mask.ndim != 3 or mask.shape[:2] != buffer.shape[:2]:
                return None

        positions = np.where(indices < 0, indices + count, indices)
        colors    = np.asarray(colors[: indices.shape[0]], dtype=np.uint8)
        return positions, colors, mask, buffer

    @staticmethod
    def _hole_contours(vertex_indices, indices, hole_vi_map) -> tuple | None:
        """
        The contours of the faces with holes as composite_polygons takes
        them, split as draw_faces' loop splits them: the outer contour is the
        face's points in no hole, each hole's its points in that hole, in the
        face's order. None if one is empty: the loop then draws the faces
        """
        slot             = np.full(len(indices), -1, dtype=np.int64)
        slot_contours    = [0]
        contour_starts   = [0]
        contour_vertices = []

        keys = np.fromiter(hole_vi_map, dtype=np.int64, count=len(hole_vi_map))
        for i in np.flatnonzero(np.isin(indices, keys)):
            face_vi = vertex_indices[i]
            face_vi = face_vi[face_vi >= 0]
            if face_vi.shape[0] < 3:
                continue

            hole_sets    = hole_vi_map[int(indices[i])]
            all_hole_vis = set().union(*hole_sets)
            contours     = [[int(v) for v in face_vi if int(v) not in all_hole_vis]]
            contours += [[int(v) for v in face_vi if int(v) in hvs] for hvs in hole_sets]
            if any(len(c) == 0 for c in contours):
                return None

            slot[i] = len(slot_contours) - 1
            for c in contours:
                contour_vertices.extend(c)
                contour_starts.append(len(contour_vertices))
            slot_contours.append(len(contour_starts) - 1)

        return slot, slot_contours, contour_starts, contour_vertices

    def draw_mask(
        self,
        indices: None | np.ndarray = None,
        invert:  bool              = False,
        contour: bool              = False,
    ) -> None:
        """draws a white mask"""

        # always clear the buffer when drawing a mask
        self.clear_buffer()
        self.draw_faces(indices=indices, invert=invert, color=(255, 255, 255))

        if not contour and indices is not None:
            self.draw_faces(
                indices      = indices,
                invert       = (not invert),
                color        = (0, 0, 0),
                clear_buffer = False,
            )

    def draw_faces(
        self,
        mask:         UVData               | np.ndarray | None = None,
        indices:      None                 | np.ndarray        = None,
        invert:       bool                                     = False,
        color:        Tuple[int, int, int] | np.ndarray | None = (255, 255, 255),
        tolerance:    float                                    = 0.0,
        clear_buffer: bool                                     = False,
    ) -> np.ndarray | None:
        """draws faces"""

        # preprocess common arguments
        indices, color, mask = self._process_draw_arguments(
            count        = self.counts.size,
            indices      = indices,
            color        = color,
            invert       = invert,
            mask         = mask,
            clear_buffer = clear_buffer,
        )

        # build hole lookup if hole metadata is present
        hole_vi_map = {}
        if (
            self.hole_faces is not None
            and self.hole_counts is not None
            and self.hole_indices is not None
            and len(self.hole_faces) > 0
        ):
            offset = 0
            for hi in range(len(self.hole_faces)):
                fi  = int(self.hole_faces[hi])
                hc  = int(self.hole_counts[hi])
                hvs = set(int(v) for v in self.hole_indices[offset : offset + hc])
                hole_vi_map.setdefault(fi, []).append(hvs)
                offset += hc

        # define the polygons
        vertex_indices = self.f2v[indices]
        points         = np.round(self.points * (self.resolution - 1)).astype(int)

        # one numba call fills every face as cv2.fillPoly would, with
        # antialiasing outlines it as cv2.polylines would, and composites it:
        # the pixels and counts of the loop below without its Python steps
        # per face
        if isinstance(self.antialias, bool):
            batch = self._batch_arguments(self.counts.size, indices, color, mask)
            holes = None
            if batch is not None and hole_vi_map:
                holes = self._hole_contours(vertex_indices, indices, hole_vi_map)
                if holes is None:
                    batch = None

            # an index past the points raises in the loop's gather below
            if batch is not None and vertex_indices.size and (
                vertex_indices.max() >= len(points) or vertex_indices.min() < -len(points)
            ):
                batch = None

            if batch is not None:
                positions, colors, mask, buffer = batch
                composite_polygons(
                    points,
                    vertex_indices,
                    holes,
                    buffer,
                    mask,
                    colors,
                    positions,
                    self._pixel_counts,
                    self._pixel_overlaps,
                    self._pixel_ratios,
                    antialias = self.antialias,
                )
                return self._overlap_indices(mask, tolerance)

        polygons = points[vertex_indices]
        for i, p in enumerate(polygons):
            face_vi = vertex_indices[i]
            valid   = face_vi >= 0
            face_vi = face_vi[valid]
            p       = p[valid]

            # skip degenerate polygons
            if p.shape[0] < 3:
                continue

            # define the sprite buffer
            bbx_min, bbx_max = p.min(axis=0), p.max(axis=0)
            bbx = bbx_max - bbx_min + 1
            p   = p - bbx_min

            sprite = np.zeros((bbx[1], bbx[0]), dtype=np.uint8)

            # split outer/hole contours if this face has holes
            face_idx       = indices[i]
            has_face_holes = face_idx in hole_vi_map
            if has_face_holes:
                all_hole_vis = set()
                for hvs in hole_vi_map[face_idx]:
                    all_hole_vis.update(hvs)
                outer_mask    = np.array([int(v) not in all_hole_vis for v in face_vi])
                outer_p       = p[outer_mask]
                hole_contours = []
                for hvs in hole_vi_map[face_idx]:
                    hmask = np.array([int(v) in hvs for v in face_vi])
                    hole_contours.append(p[hmask])

            # fill the face as cv2.fillPoly would, its holes cut out; with
            # antialiasing, outline it as cv2.polylines would
            contours = [outer_p] + hole_contours if has_face_holes else [p]
            raster_polygon(sprite, contours)
            if self.antialias:
                sprite_aa = np.zeros((bbx[1], bbx[0]), dtype=np.uint8)
                for c in contours:
                    raster_polyline(sprite_aa, c, antialias=self.antialias is True)
                composite_sprite_aa(sprite_aa, sprite)

            # composite the sprite
            count, overlap, ratio = composite_sprite(
                sprite, self.buffer, mask, bbx_min, color[i]
            )
            self._pixel_counts[indices[i]]   = count
            self._pixel_overlaps[indices[i]] = overlap
            self._pixel_ratios[indices[i]]   = ratio

        # if a mask was given, return the overlap ratios
        return self._overlap_indices(mask, tolerance)

    def draw_edges(
        self,
        mask:         UVData               | np.ndarray | None = None,
        indices:      None                 | np.ndarray        = None,
        invert:       bool                                     = False,
        color:        Tuple[int, int, int] | np.ndarray | None = (255, 255, 255),
        thickness:    int                                      = 1,
        tolerance:    float                                    = 0.0,
        clear_buffer: bool                                     = False,
    ) -> np.ndarray | None:
        """draws edges"""

        # preprocess common arguments
        indices, color, mask = self._process_draw_arguments(
            count        = self.e2v.shape[0],
            indices      = indices,
            color        = color,
            invert       = invert,
            mask         = mask,
            clear_buffer = clear_buffer,
        )

        # define the edges
        vertex_indices = self.e2v[indices]
        edges          = self.points[vertex_indices]
        edges          = np.round(edges * (self.resolution - 1)).astype(int)

        # one numba call draws every edge as cv2.line would and composites
        # it, the pixels and counts of the loop below without its Python
        # steps per edge
        if (
            isinstance(thickness, (int, np.integer))
            and not isinstance(thickness, bool)
            and 1 <= thickness <= 32767
            and edges.ndim == 3
            and edges.shape[1:] == (2, 2)
        ):
            batch = self._batch_arguments(self.e2v.shape[0], indices, color, mask)
            if batch is not None:
                positions, colors, mask, buffer = batch
                composite_lines(
                    edges,
                    buffer,
                    mask,
                    colors,
                    positions,
                    self._pixel_counts,
                    self._pixel_overlaps,
                    self._pixel_ratios,
                    thickness = int(thickness),
                    antialias = self.antialias is True,
                )
                return self._overlap_indices(mask, tolerance)

        for i, p in enumerate(edges):
            # define the sprite buffer
            bbx_min, bbx_max = p.min(axis=0), p.max(axis=0)
            bbx_min -= thickness - 1
            bbx_max += thickness - 1
            bbx = bbx_max - bbx_min + 1
            p   = p - bbx_min

            sprite = np.zeros((bbx[1], bbx[0]), dtype=np.uint8)

            # draw the edge as cv2.line would
            raster_line(sprite, p[0], p[1], thickness, antialias=self.antialias is True)

            # composite the sprite
            count, overlap, ratio = composite_sprite(
                sprite, self.buffer, mask, bbx_min, color[i]
            )
            self._pixel_counts[indices[i]]   = count
            self._pixel_overlaps[indices[i]] = overlap
            self._pixel_ratios[indices[i]]   = ratio

        # if a mask was given, return the overlap ratios
        return self._overlap_indices(mask, tolerance)

    def draw_points(
        self,
        mask:         UVData               | np.ndarray | None = None,
        indices:      None                 | np.ndarray        = None,
        invert:       bool                                     = False,
        color:        Tuple[int, int, int] | np.ndarray | None = (255, 255, 255),
        radius:       int                                      = 1,
        tolerance:    float                                    = 0.0,
        clear_buffer: bool                                     = False,
    ) -> np.ndarray | None:
        # preprocess common arguments
        indices, color, mask = self._process_draw_arguments(
            count        = self.points.shape[0],
            indices      = indices,
            color        = color,
            invert       = invert,
            mask         = mask,
            clear_buffer = clear_buffer,
        )

        # define the points
        points = self.points[indices]
        points = np.round(points * (self.resolution - 1)).astype(int)

        # define the sprite buffer and draw the sprite
        diameter = 2 * radius - 1
        center   = (radius - 1, radius - 1)
        sprite   = np.zeros((diameter, diameter), dtype=np.uint8)

        # draw the dot as cv2.circle would
        raster_circle(sprite, center, radius - 1, antialias=self.antialias is True)

        # copy the sprite over points: one numba call composites it at every
        # point, as the loop below does one point at a time
        if points.ndim == 2 and points.shape[1] == 2:
            batch = self._batch_arguments(self.points.shape[0], indices, color, mask)
            if batch is not None:
                positions, colors, mask, buffer = batch
                composite_sprites(
                    sprite,
                    points - radius + 1,
                    buffer,
                    mask,
                    colors,
                    positions,
                    self._pixel_counts,
                    self._pixel_overlaps,
                    self._pixel_ratios,
                )
                return self._overlap_indices(mask, tolerance)

        for i, p in enumerate(points):
            # composite the sprite
            count, overlap, ratio = composite_sprite(
                sprite, self.buffer, mask, p - radius + 1, color[i]
            )
            self._pixel_counts[indices[i]]   = count
            self._pixel_overlaps[indices[i]] = overlap
            self._pixel_ratios[indices[i]]   = ratio

        # if a mask was given, return the overlap ratios
        return self._overlap_indices(mask, tolerance)

    def to_image(self) -> Image:
        """creates a PIL Image object"""
        if Image is None:
            raise RuntimeError("PIL required to generate PIL.Image data")

        image = Image.fromarray(self.buffer)
        return ImageOps.flip(image)

    def imwrite(self, fname: str) -> str:
        """writes a png file"""

        fname = os.path.expanduser(fname)
        if not fname.lower().endswith(".png"):
            fname += ".png"
        img = self.to_image()
        img.save(fname)

        return fname

    def imshow(self) -> None:
        """shows the image in a window"""
        if cv2 is None:
            raise RuntimeError("opencv required to show images")

        buffer = cv2.flip(self.buffer, 0)
        buffer = cv2.cvtColor(buffer, cv2.COLOR_BGR2RGB)
        cv2.imshow(self.name, buffer)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def get_overlap_faces(
        self,
        uvdata:     "UVData",
        indices:    Union[None, np.ndarray] = None,
        resolution: int                     = 2048,
        tolerance:  float                   = 0.0,
    ):
        """
        returns the self overlapping face indices over the given UVData object,
        both rasterized at the given resolution. Neither UVData is changed:
        each is drawn on a shallow copy with its own resolution and buffer.
        """

        # issue a deprecation warning
        text = """
        Method `get_overlap_faces` is being deprecated.
        To compute a face overlap do the following:

        # rasterize the mask
        uv_mask.draw_mask(indices=indices)
        overlap = uv_target.draw_faces(mask=uv_mask, tolerance=0.5)
        """
        warnings.warn(text, DeprecationWarning)

        # rasterize the mask
        mask            = copy.copy(uvdata)
        mask.resolution = resolution
        mask.draw_mask(indices=indices)

        # rasterize the faces
        target            = copy.copy(self)
        target.resolution = resolution
        return target.draw_faces(mask=mask, tolerance=tolerance)

    # -------------------------------- IMAGE I/O --------------------------------- #

    def get_minimum_resolution(self, pixels: int = 3) -> np.ndarray:
        """returns the minumum resolution to fit n pixels in a given bounding box"""

        min_bbx, max_bbx = self.get_extent(per_face=True)
        bbx = max_bbx - min_bbx
        x   = int(np.ceil(pixels / bbx[:, 0].min()))
        y   = int(np.ceil(pixels / bbx[:, 1].min()))

        x   = max([x, 1])
        y   = max([y, 1])

        return np.array((x, y))

    @staticmethod
    def _erode(image: Any, steps: int = 1, kernel: np.ndarray | int = 1) -> Any:
        """erodes (shrinks) image bordering black pixels"""

        # if given PIL image, convert to np.ndarray (convert back to PIL later)
        if image is None:
            raise ValueError("image must be np.ndarray or Image, got None.")

        is_array = isinstance(image, np.ndarray)
        if not is_array:
            if Image is None:
                raise RuntimeError("PIL required to handle PIL.Image data")
            image = np.array(image)

        # generate the kernel if given as an integer (star shaped)
        if isinstance(kernel, int):
            size   = kernel
            size   = (size + 1) * 2 - 1
            kernel = np.zeros((size, size), dtype=int)
            center_index                       = size // 2
            kernel[center_index, center_index] = 0
            kernel[center_index, :]            = 1
            kernel[:, center_index]            = 1

        # convolve the image with the kernel
        for _ in range(steps):
            # create a convolution mask for non black pixels
            mask      = np.any(image != [0, 0, 0], axis=-1).astype(int)
            convolved = convolve(mask, kernel, mode="constant", cval=0.0)
            eroded    = convolved == np.sum(kernel)

            eroded_image         = np.zeros_like(image)
            eroded_image[eroded] = image[eroded]
            image                = eroded_image

        if not is_array:
            return Image.fromarray(image)

        return image

    def erode(self, steps: int = 1, kernel: np.ndarray | int = 1) -> None:
        """erodes (shrinks) the buffer's bordering black pixels"""
        self.buffer = self._erode(self.buffer, steps=steps, kernel=kernel)

    @staticmethod
    def _convolve(image: Any, steps: int = 1, kernel: np.ndarray | int = 1) -> Any:
        """convolves (grows) an image over black pixels"""

        # if given PIL image, convert to np.ndarray (convert back to PIL later)
        if image is None:
            raise ValueError("image must be np.ndarray or Image, got None.")

        is_array = isinstance(image, np.ndarray)
        if not is_array:
            if Image is None:
                raise RuntimeError("PIL required to handle PIL.Image data")
            image = np.array(image)

        # generate the kernel if given as an integer (doughnut shaped)
        if isinstance(kernel, int):
            size   = kernel
            size   = (size + 1) * 2 - 1
            kernel = np.ones((size, size), dtype=int)
            center_index                       = size // 2
            kernel[center_index, center_index] = 0

        # convolve the image with the kernel
        for _ in range(steps):
            # create a convolution mask for non black pixels
            mask      = np.any(image != [0, 0, 0], axis=-1).astype(int)
            convolved = convolve(mask, kernel, mode="constant", cval=0.0)

            # identify black and non-black pixels
            black     = np.all(image == [0, 0, 0], axis=-1)
            non_black = np.any(image != [0, 0, 0], axis=-1)

            # find black pixels that are neighboring non-black pixels
            indices      = np.where((black) & (convolved != 0))
            black_pixels = np.array(indices).T
            if black_pixels.size == 0:
                break
            non_black_pixels = np.array(np.where(non_black)).T

            # use a kd tree to find the closest non black value
            tree = cKDTree(non_black_pixels)
            _, idx = tree.query(black_pixels)

            # set the closest indices back into the array
            image[indices] = image[
                non_black_pixels[idx][:, 0], non_black_pixels[idx][:, 1]
            ]

        if not is_array:
            return Image.fromarray(image)

        return image

    def convolve(self, steps: int = 1, kernel: np.ndarray | int = 1) -> None:
        """convolves (grows) the buffer over black pixels"""
        self.buffer = self._convolve(self.buffer, steps=steps, kernel=kernel)

    @staticmethod
    def encode_rgb(i: int | np.ndarray) -> Tuple[int, int, int] | np.ndarray:
        max_index = 256**3 - 2
        i         = np.asarray(i)
        if np.any(i > max_index):
            raise RuntimeError(f"Exceeded max integer {max_index}")

        r = ((i + 1) // (256 * 256)) % 256
        g = ((i + 1) // 256) % 256
        b = (i + 1) % 256

        return np.column_stack((r, g, b)).astype(np.intp)

    @staticmethod
    def decode_rgb(rgb: Tuple[int, int, int] | np.ndarray) -> int | np.ndarray:
        rgb = np.asarray(rgb, dtype=int)
        if rgb.ndim == 1:
            rgb = rgb[None, :]

        if np.any(np.sum(rgb == 0, axis=1) == 3):
            raise RuntimeError("Cannot decode rgb 0,0,0")

        return rgb[:, 0] * 256**2 + rgb[:, 1] * 256 + rgb[:, 2] - 1

    # ------------------------------ HOLE PATCHING ------------------------------- #

    @property
    def has_holes(self) -> bool:
        """returns True if the UVData has holes"""
        return self.get_holes().size > 0

    def get_holes(self) -> np.ndarray:
        """returns the missing face indices (aka holes)"""
        return np.where(self.counts == 0)[0]

    def fill_holes(self, counts: np.ndarray) -> bool:
        """fills empty faces with the expected face counts and default uvs"""

        indices = self.get_holes()
        if indices.size == 0:
            return True

        # make a geometry buffer
        geometry = self.geometry.copy()

        # for each polygon type (tri, quad, n5, n6, etc...)
        if self.geometry.size:
            offset_uv, _ = self.get_extent()
        else:
            offset_uv = np.zeros(2)

        for i, n in enumerate(np.unique(counts[counts > 0])):
            missing = np.where(counts[indices] == n)[0]

            # do we have any holes for this polygon type?
            if missing.size > 0:
                # expand geometry buffer if needed
                if geometry.shape[1] < n:
                    buffer                         = np.ones((geometry.shape[0], n), dtype=np.int32) * -1
                    buffer[:, : geometry.shape[1]] = geometry
                    geometry                       = buffer

                # generate a nice shape outside of 0-1 range to avoid overlap
                angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
                if n == 3:
                    angles *= np.pi / 2
                elif n == 4:
                    angles *= np.pi / 4

                x     = 0.5 + 0.5 * np.cos(angles) - (i + 1) + offset_uv[0]
                y     = 0.5 + 0.5 * np.sin(angles) + offset_uv[1] - 1
                shape = np.column_stack((x, y))

                # append indices and new points
                tiles                          = np.tile(shape, (missing.size, 1))
                new_indices                    = np.arange(n * missing.size) + self.points.shape[0]
                geometry[indices[missing], :n] = new_indices.reshape(missing.size, n)

                self.points = np.concatenate((self.points, tiles))

        # update self counts and indices
        self.indices, self.counts = matrix_to_stream(geometry)
        self.reset_cached_data()

        # return True if uv face counts match expected counts
        return np.allclose(self.counts, counts)

    def patch_holes(self, uv_data: "UVData") -> bool:
        """combines the given UVData object into this one"""

        if not self.has_holes:
            raise RuntimeError("No holes to patch")

        # make sure the two objects complete each other with no overlap
        test = (self.counts > 0).astype(int) + (uv_data.counts > 0).astype(int)
        if np.any(test > 1):
            return False

        # find the holes to patch
        geometry        = self.geometry.copy()
        points          = self.points.copy()
        missing_indices = self.get_holes()

        # isolate the corresponding geometry patch
        missing_geometry = uv_data.geometry[missing_indices]
        mask             = missing_geometry == -1

        # offset the missing geometry indices by point count
        missing_geometry += points.shape[0]
        missing_geometry[mask] = -1

        # insert the missing geometry back into the original
        geometry[missing_indices] = missing_geometry

        # concatenate the points
        self.points = np.concatenate([points, uv_data.points])
        self.indices, self.counts = matrix_to_stream(geometry)

        self.reset_cached_data()

        return True

    # MeshData's obj writer writes 3D points: a UV set is written beside its
    # mesh by save_obj(), or saved as npz / json / pkl
    save_obj = _NoRoute(
        "MeshData's obj writer writes 3D points, a UVData's are 2D: "
        "cgmath.geometry.mesh.save_obj writes a UV set beside its mesh"
    )
    save_fbx = _NoRoute("MeshData's fbx writer writes a mesh, a UVData is a UV set")

    # ----------------------------------- GLB ------------------------------------ #

    @classmethod
    def load_glb(
        cls, filename: str, name: str | None = None, channel: int = 0
    ) -> "UVData":
        """returns a single UV channel from a glb (first mesh / channel 0 by default)"""
        return _one_uv_channel(UVList.load_glb(filename, name=name), channel)

    @classmethod
    def load_obj(
        cls, filename: str, name: str | None = None, channel: int = 0
    ) -> "UVData":
        """returns a single UV channel from an obj (first mesh / channel 0 by default)"""
        return _one_uv_channel(UVList.load_obj(filename, name=name), channel)

    @classmethod
    def load_usd(
        cls, filename: str, name: str | None = None, channel: int = 0
    ) -> "UVData":
        """returns a single UV channel from a usd file (first mesh prim / channel 0 by default)"""
        return _one_uv_channel(UVList.load_usd(filename, name=name), channel)

    # ----------------------------------- FBX ------------------------------------ #

    @classmethod
    def load_fbx(
        cls, filename: str, name: str | None = None, channel: int = 0, verbose: bool = True
    ) -> "UVData":
        """returns a single UV channel from an fbx file (first mesh / channel
        0 by default), as :meth:`UVList.load_fbx` reads them"""
        uv_list = UVList.load_fbx(filename, name=name, verbose=verbose)
        if channel >= len(uv_list):
            raise IndexError(
                f"UV channel {channel} not found; mesh has {len(uv_list)} channel(s)"
            )
        return uv_list[channel]

    # --------------------------------- USD I/O ---------------------------------- #

    @classmethod
    def from_prim(cls, prim: Any) -> List["UVData"]:
        """Construct a list of data objects from a mesh prim."""

        def iter_uv_attrs() -> Tuple[Any]:
            """Iterats UV attribute pairs in a mesh prim."""
            for attr in prim.GetAuthoredAttributes():
                attr_name = attr.GetName()
                if attr_name.startswith(UV_ATTR_PREFIX):
                    i = attr_name.replace(UV_ATTR_PREFIX, "")
                    if not i or i.isdigit():
                        id_attr_name = f"{attr_name}:indices"
                        yield attr, prim.GetAttribute(id_attr_name)

        mesh_api    = pxr().UsdGeom.Mesh(prim)
        vert_counts = _usd_value(mesh_api.GetFaceVertexCountsAttr(), [])

        data_list   = []
        for i, (uv_attr, uv_ids_attr) in enumerate(iter_uv_attrs()):
            custom_data = uv_attr.GetCustomDataByKey("Maya") or {}
            uv_set      = custom_data.get("name", f"uv_set{i}")
            uv_ids      = _usd_value(uv_ids_attr)
            points      = np.array(_usd_value(uv_attr, []), dtype=np.float64)
            if points.ndim == 2 and points.shape[1] > 2:
                points = points[:, :2]  # a texCoord3f: u and v, w is not a uv

            # rare case where indices are not indexed, assume mesh is facetted
            # TODO change iter_uv_attrs to test if primvar "IsIndexed"
            if uv_ids is None:
                uv_ids = np.arange(points.shape[0], dtype=np.int32)

            data = cls(
                name    = uv_set,
                indices = np.array(uv_ids),
                counts  = np.array(vert_counts),
                points  = points,
            )
            data_list.append(data)

        return UVList(data_list)

    def to_prim(self, uv_set_id: int, prim: Any) -> None:
        """Writes UV data into a mesh prim.

        Args:
            uv_set_id: An uv set index to write the UV data under.
            prim: A mesh prim to write the UV data to.
        """
        Sdf      = pxr().Sdf
        var_name = UV_ATTR_PREFIX if uv_set_id == 0 else f"{UV_ATTR_PREFIX}{uv_set_id}"
        attr = prim.CreateAttribute(
            var_name,
            Sdf.ValueTypeNames.TexCoord2fArray,
            False,
            Sdf.VariabilityVarying,
        )
        attr.Set(self.points)
        attr.SetCustomDataByKey("Maya", {"name": self.name})
        attr.SetMetadata("interpolation", "faceVarying")
        attr = prim.CreateAttribute(
            f"{var_name}:indices",
            Sdf.ValueTypeNames.IntArray,
            False,
            Sdf.VariabilityVarying,
        )
        attr.Set(self.indices)


class MeshList(DataList[MeshData]):
    @classmethod
    def load_fbx(cls, filename: str, verbose: bool = True) -> "MeshList":
        """every mesh of an fbx file, as :func:`cgmath.formats.load_fbx`
        reads them, the nodes and the meshes alone read
        (:meth:`MeshData.load_fbx`); empty for a file with none"""
        from cgmath.formats._load import load_only

        return load_only(filename, meshes=True, verbose=verbose).meshes or cls()

    def save_fbx(self, filename: str, as_ascii: bool = False) -> None:
        """writes every mesh to one fbx file, binary unless ``as_ascii``: each
        the shape of a root node at identity named after it, as
        :meth:`MeshData.save_fbx` writes one, in the list's order. See
        :func:`cgmath.formats.save_fbx`."""
        from cgmath.formats import save_fbx

        save_fbx(filename, meshes=self, as_ascii=as_ascii)

    @classmethod
    def load_glb(cls, filename: str, scale_factor: float = 100.0) -> "MeshList":
        """loads all meshes from a glb file into a MeshList"""
        return cls([mesh_data for mesh_data, _ in load_glb(filename, scale_factor)])

    @classmethod
    def load_obj(cls, filename: str) -> "MeshList":
        """loads all meshes (groups) from an obj file into a MeshList"""
        return cls([mesh_data for mesh_data, _ in load_obj(filename)])

    @classmethod
    def load_usd(cls, filename: str) -> "MeshList":
        """loads all mesh prims from a usd file into a MeshList"""
        return cls([mesh_data for mesh_data, _ in load_usd(filename)])

    # --------- vectorized properties and methods --------- #
    def merge(self):
        """applies merge to all elements"""
        [x.merge() for x in self]

    def fix_symmetry(
        self,
        pivot:     float              = 0.0,
        axis:      int                = 0,
        side:      float              = 1.0,
        combined:  bool               = True,
        tolerance: Union[None, float] = None,
    ) -> np.ndarray:
        """
        attempts a symmetry fix on each element or combined.
        returns a bool array indicating success per mesh.
        """

        # combined symmetry
        if combined:
            face_counts = np.array([x.face_count for x in self])
            face_sums   = np.cumsum(face_counts)
            face_sums   = np.insert(face_sums, 0, 0)
            face_starts = face_sums[:-1]
            face_ends   = face_sums[1:]

            obj = self[0].copy()
            obj.union(*self[1:])

            if obj.fix_symmetry(pivot=pivot, axis=axis, side=side, tolerance=tolerance):
                for i in range(face_starts.size):
                    indices        = np.arange(face_starts[i], face_ends[i])
                    self[i].points = obj.from_faces(indices).points

                return np.ones(face_counts.size, dtype=bool)
            else:
                return np.zeros(face_counts.size, dtype=bool)

        # individual symmetry
        result = []
        for obj in self:
            result.append(
                obj.fix_symmetry(pivot=pivot, axis=axis, side=side, tolerance=tolerance)
            )

        return np.array(result)


class UVList(OneMeshList, MeshList, DataList[UVData]):
    """A list of :class:`UVData`, as a file holds its UV sets, or one mesh's
    alone (``mesh_uuid``, :class:`~cgmath.geometry._one_mesh.OneMeshList`)."""

    save_fbx = _NoRoute("MeshList's fbx writer writes meshes, a UVList holds UV sets")

    @classmethod
    def load_fbx(cls, filename: str, name: str | None = None, verbose: bool = True) -> "UVList":
        """the UV sets of the first mesh of an fbx file, or of the mesh named
        ``name`` (:meth:`MeshData.load_fbx`), as :func:`cgmath.formats.load_fbx`
        reads them, the nodes, meshes and UV sets alone read; empty for a
        mesh with none"""
        from cgmath.formats._load import load_only

        held = load_only(filename, meshes=True, uvs=True, verbose=verbose)
        mesh = _fbx_select(held, name)
        return cls([uv for uv in held.uvs or [] if uv.mesh_uuid == mesh.uuid])

    @classmethod
    def load_glb(cls, filename: str, name: str | None = None) -> "UVList":
        """loads all UV channels for one mesh from a glb file (first mesh if name is None)"""
        return _one_uv_list(load_glb(filename), name, "glb")

    @classmethod
    def load_obj(cls, filename: str, name: str | None = None) -> "UVList":
        """loads all UV channels for one mesh from an obj file (first mesh if name is None)"""
        return _one_uv_list(load_obj(filename), name, "obj")

    @classmethod
    def load_usd(cls, filename: str, name: str | None = None) -> "UVList":
        """loads all UV channels for one mesh prim from a usd file (first if name is None)"""
        return _one_uv_list(load_usd(filename), name, "usd")

    # --------- vectorized properties and methods --------- #

    def get_minimum_resolution(self):
        """computes the minimum resolution for the entire list"""
        resolutons = [[1, 1]]
        for obj in self:
            r = obj.get_minimum_resolution()
            resolutons.append(r)
        return np.max(resolutons, axis=0)

    def fix_symmetry(
        self,
        pivot:     float              = 0.5,
        axis:      int                = 0,
        side:      float              = 1.0,
        combined:  bool               = True,
        tolerance: Union[None, float] = None,
    ) -> np.ndarray:
        return super().fix_symmetry(
            pivot     = pivot,
            axis      = axis,
            side      = side,
            combined  = combined,
            tolerance = tolerance,
        )

    def triangulate(self, rules: Union[np.ndarray, TriangulateRules]) -> None:
        """applies the triangulation rules to all UVData in a UVList"""
        for obj in self:
            obj.triangulate(rules=rules)

    def from_vertices(self, *args, **kwarg) -> "UVList":
        """returns a new UVList object from the given vertex indices or rules"""
        new = []
        for obj in self:
            new.append(obj.from_vertices(*args, **kwarg))
        return self.__class__(new)

    def from_faces(self, *args, **kwarg) -> "UVList":
        """returns a new UVList object from the given face indices"""
        new = []
        for obj in self:
            new.append(obj.from_faces(*args, **kwarg))
        return self.__class__(new)

    # ------------------------------- UV PACKING --------------------------------- #
    def pack(self, resolution=1024, padding=2, rotations=4):
        [
            x.pack(resolution=resolution, padding=padding, rotations=rotations)
            for x in self
        ]

    # ------------------------------ HOLE PATCHING ------------------------------- #

    @property
    def has_holes(self) -> np.ndarray:
        """returns True/False for each UVData if it has holes"""
        return np.array([x.has_holes for x in self])

    def fill_holes(self, counts: np.ndarray) -> np.ndarray:
        """fills empty faces with the expected face counts and default uvs"""
        return np.array([x.fill_holes(counts) for x in self])

    def merge_seams(self):
        """merges the UV seams"""
        [x.merge() for x in self]

    def defrag(self, keep_order: bool = True) -> None:
        """recombined fragmented UVData objects into complete UVData objects"""

        # only proceed if UVData is fragmented
        if np.any(self.has_holes):
            # build the uv hole puzzle pieces
            puzzle = np.zeros((len(self), self[0].counts.size), dtype=bool)
            for i, obj in enumerate(self):
                puzzle[i] = obj.counts > 0

            # solve the puzzle by finding combinations of rows leave no holes once combined
            solution  = []
            used_rows = set()

            while True:
                # find all the unused puzzle rows
                unused_rows = [i for i in range(len(self)) if i not in used_rows]

                # break if all the puzzle pieces were used
                if not unused_rows:
                    break

                # try to find combinations of rows that sum to num_cols
                found = False
                for r in range(1, len(unused_rows) + 1):
                    for combo in combinations(unused_rows, r):
                        if np.all(np.sum(puzzle[list(combo)], axis=0) == 1):
                            solution.append(list(combo))
                            used_rows.update(combo)
                            found = True
                            break

                    # stop combinations if a solution was found
                    if found:
                        break

                # break if no more solutions exist
                if not found:
                    break

            # add any remaining rows that couldn't be combined
            remaining_rows = [i for i in unused_rows if i not in used_rows]
            for row in remaining_rows:
                solution.append([row])

            # sort the solution to maintain the original order
            if keep_order:
                solution.sort(key=lambda x: x[0])

            # use the solution to patch the UVData objects
            new_list = []
            for combo in solution:
                new_list.append(self[combo[0]].copy())

                for i in combo[1:]:
                    new_list[-1].patch_holes(self[i])

            # replace the old list with the new
            self[:] = new_list


# ------------------------------------ UTILS ------------------------------------- #
def _one_uv_list(data: list, name: str | None, kind: str) -> "UVList":
    """the UV channels of the first ``(MeshData, UVList)`` pair, or of the mesh named ``name``"""
    if not data:
        raise RuntimeError(f"No meshes found in {kind} file")
    if name is None:
        return data[0][1]
    for mesh_data, uv_list in data:
        if mesh_data.name == name:
            return uv_list
    available = [m.name for m, _ in data]
    raise ValueError(f"Mesh '{name}' not found; available: {available}")


def _one_uv_channel(uv_list: "UVList", channel: int) -> "UVData":
    """UV channel ``channel`` of one mesh's ``UVList``"""
    if channel >= len(uv_list):
        raise IndexError(
            f"UV channel {channel} not found; mesh has {len(uv_list)} channel(s)"
        )
    return uv_list[channel]


def load(filename: str, mode: str | None = None, **kwargs) -> list:
    """
    The file's meshes with their UVs, as ``(MeshData, UVList)`` pairs:
    ``load_fbx`` / ``load_glb`` / ``load_obj`` / ``load_usd``, picked by
    ``mode`` or by the file, given ``kwargs``, which one it does not take
    refuses before the file is read. Assets only: cgmath's own npz / json /
    pickle raise ValueError here. Load one with the class it holds,
    ``MeshData.load()`` for a mesh, ``UVData.load()`` for UVs, or with
    ``Data.load()``, which gives back whatever class the file holds.
    """
    filename = os.path.expanduser(filename)
    mode     = _file_mode(filename, mode)

    readers  = {"fbx": load_fbx, "glb": load_glb, "obj": load_obj, "usd": load_usd}
    if mode not in readers:
        raise ValueError(f"mesh.load reads fbx, glb, obj and usd files, not {mode or 'one without an extension'}: {filename}")
    return _call_route(readers[mode], f"mesh.load_{mode}", filename, kwargs)


def load_usd(filename: str) -> list:
    """loads usd file and returns list of (MeshData, UVList) tuples"""

    if iter_prims is None:
        raise ImportError("pxr is not installed")

    file_path = os.path.expanduser(filename)
    stage     = open_stage(file_path, no_cache=True)

    data = []
    for prim in iter_prims(stage, "Mesh"):
        mesh_data    = MeshData.from_prim(prim)
        uv_data_list = UVData.from_prim(prim)
        data.append((mesh_data, uv_data_list))

    return data


def load_glb(filename: str, scale_factor: float = 100.0) -> list:
    """loads glb file and returns list of (MeshData, UVList) tuples"""

    if trimesh is None:
        raise ImportError("trimesh is not installed")

    file_path = os.path.expanduser(filename)

    # trimesh picks its reader by the extension; the first bytes name it
    # instead, under any name, a glb under a .gltf name too: gltf when they
    # start a json, else glb, so a file that is neither is no glb, and a
    # gltf trimesh cannot read gets json's own error
    scene = _trimesh_scene(file_path)

    data  = []
    for name, geometry in scene.geometry.items():
        points  = np.array(geometry.vertices, dtype=np.float64) * scale_factor
        indices = np.array(geometry.faces, dtype=np.int32)
        counts  = np.full(indices.shape[0], 3, dtype=np.int32)

        mesh_data = MeshData(
            points  = points,
            indices = indices.ravel(),
            counts  = counts,
            name    = name,
        )

        # the file's COLOR_0 as trimesh holds it, one a vertex: a textured
        # mesh keeps it as its "color" vertex attribute, as the file has it;
        # a plain one as its vertex colours, RGBA bytes (a float colour
        # quantised to 8 bits); trimesh's own defaults, for a mesh with no
        # colours, have no kind
        visual = geometry.visual
        held   = getattr(visual, "vertex_attributes", {}).get("color")
        if held is None and getattr(visual, "kind", None) == "vertex":
            held = visual.vertex_colors
        if held is not None:
            held = np.asarray(held)
            if held.dtype.kind in "ui":
                held = held / float(np.iinfo(held.dtype).max)
            colors = np.asarray(held, dtype=np.float64)
            if colors.shape[1] == 3:
                colors = np.column_stack([colors, np.ones(len(colors))])
            mesh_data.colors = colors[:, :4]

        uv_data_list = []
        # trimesh returns TextureVisuals (.uv) for textured meshes and
        # ColorVisuals (no .uv) for vertex-colored / material-less meshes.
        # Use getattr so the absent attribute is treated the same as no UVs.
        uv_attr = getattr(geometry.visual, "uv", None)
        if uv_attr is not None:
            # the UVs take their own topology arrays, as every other reader's do
            uv_points = np.array(uv_attr)
            uv_data = UVData(
                points  = uv_points,
                indices = indices.ravel().copy(),
                counts  = counts.copy(),
            )
            uv_data_list.append(uv_data)

        data.append((mesh_data, UVList(uv_data_list)))

    return data


def load_obj(filename: str) -> list:
    """loads obj file and returns list of (MeshData, UVList) tuples"""

    file_path = os.path.expanduser(filename)

    # global accumulators (obj indices are global across the whole file)
    all_points  = []
    all_uvs     = []
    all_normals = []

    # per-group accumulators
    groups  = []
    current = None

    def _new_group(name):
        g = {
            "name":        name,
            "vert_ids":    [],
            "uv_ids":      [],
            "normal_ids":  [],
            "vert_counts": [],
        }
        groups.append(g)
        return g

    with _open_obj(file_path) as f:
        for line in f.readlines():
            if line.startswith("g "):
                tokens = line.split()
                name   = tokens[1] if len(tokens) > 1 else None
                if name == "default":
                    name = None
                current = _new_group(name)

            elif line.startswith("vn "):
                all_normals.append([float(x) for x in line.split()[1:4]])

            elif line.startswith("vt "):
                # u [v [w]]: v defaults to 0, w is not kept
                uv = [float(x) for x in line.split()[1:3]]
                all_uvs.append(uv + [0.0] * (2 - len(uv)))

            elif line.startswith("v "):
                # x y z, then an optional w or vertex colour: kept out
                all_points.append([float(x) for x in line.split()[1:4]])

            elif line.startswith("f "):
                if current is None:
                    current = _new_group(None)

                tokens       = line.split()[1:]
                face_verts   = []
                face_uvs     = []
                face_normals = []
                for tok in tokens:
                    parts = tok.split("/")
                    face_verts.append(int(parts[0]))
                    if len(parts) >= 2 and parts[1]:
                        face_uvs.append(int(parts[1]))
                    if len(parts) >= 3 and parts[2]:
                        face_normals.append(int(parts[2]))
                current["vert_ids"].extend(face_verts)
                current["uv_ids"].extend(face_uvs)
                current["normal_ids"].extend(face_normals)
                current["vert_counts"].append(len(face_verts))

    all_points  = np.array(all_points, dtype=np.float64)
    all_uvs     = np.array(all_uvs, dtype=np.float64) if all_uvs else None
    all_normals = np.array(all_normals, dtype=np.float64) if all_normals else None

    data = []
    for group in groups:
        if not group["vert_ids"]:
            continue

        vert_ids    = np.array(group["vert_ids"], dtype=np.int32) - 1
        vert_counts = np.array(group["vert_counts"], dtype=np.int32)

        # de-duplicate global points to a per-mesh point set
        used_points, point_remap = np.unique(vert_ids, return_inverse=True)
        mesh_points = all_points[used_points]

        # re-insert "Shape" marker, matching MeshData.load_obj behavior
        name = group["name"]
        if name is not None:
            match = re.search(r"\d+$", name)
            if match:
                index = match.start()
                name  = f"{name[:index]}Shape{name[index:]}"
            else:
                name = f"{name}Shape"

        mesh_data = MeshData(
            points  = mesh_points,
            indices = point_remap.astype(np.int32),
            counts  = vert_counts,
            name    = name,
        )

        if all_normals is not None and group["normal_ids"]:
            normal_ids = np.array(group["normal_ids"], dtype=np.int32) - 1
            used_normals, normal_remap = np.unique(normal_ids, return_inverse=True)
            mesh_data.normals        = all_normals[used_normals]
            mesh_data.normal_indices = normal_remap.astype(np.int32)

        uv_data_list = []
        if all_uvs is not None and group["uv_ids"]:
            uv_ids = np.array(group["uv_ids"], dtype=np.int32) - 1
            used_uvs, uv_remap = np.unique(uv_ids, return_inverse=True)
            uv_points = all_uvs[used_uvs]
            uv_data = UVData(
                points  = uv_points,
                indices = uv_remap.astype(np.int32),
                counts  = vert_counts.copy(),
            )
            uv_data_list.append(uv_data)

        data.append((mesh_data, UVList(uv_data_list)))

    return data


def _open_obj(filename: str) -> io.StringIO:
    """
    The obj file's text, read as utf-8, which cgmath writes, else as the
    locale's codepage, which cgmath wrote before (cp1252 on Windows), else
    as latin-1, which takes any byte; its line endings read as ``\\n``.
    """
    with open(filename, "rb") as f:
        data = f.read()
    for encoding in ("utf-8", locale.getpreferredencoding(False)):
        try:
            return io.StringIO(data.decode(encoding), newline=None)
        except (UnicodeDecodeError, LookupError):
            pass
    return io.StringIO(data.decode("latin-1"), newline=None)


def _obj_group(name: str | None) -> str | None:
    """the obj group a mesh's name writes as: without its ``Shape`` suffix, which the readers put back"""
    if name is not None and re.search("Shape[0-9]*$", name):
        return "".join(name.rpartition("Shape")[::2])
    return name


def _corner_normals(mesh: "MeshData", always: bool = False, force: bool = False) -> tuple:
    """
    ``(normals, ids)``: the mesh's normals and the one each face corner
    names, through ``normal_indices``, else its vertex's (one normal a
    vertex) or its own (one a corner). A mesh that stores none and holds
    ``hard_edges`` gives the normals Maya derives between them, a normal a
    group of corners, the corners around a vertex that no hard edge parts.
    One that stores none and holds no ``hard_edges`` gives ``(None, None)``,
    or with ``always`` the derived normals of its vertices, every edge soft.
    ``force`` recomputes what the derived normals read. ValueError for
    normals or ``normal_indices`` that fit none of these, and for
    ``normal_indices`` held with no ``normals``; RuntimeError for a pair of
    ``hard_edges`` that is no edge of the mesh.
    """
    indices = np.asarray(mesh.indices)
    label   = f"mesh {mesh.name!r}" if mesh.name else "the mesh"
    ids     = None
    if mesh.normal_indices is not None:
        if mesh.normals is None:
            raise ValueError(
                f"{label} holds normal_indices and no normals: they name stored normals. "
                "The edges its derived normals break at go in hard_edges, a pair of vertices each"
            )
        ids = np.asarray(mesh.normal_indices)
        if ids.size != indices.size:
            raise ValueError(
                f"{label} has {ids.size} normal_indices for its {indices.size} face corners"
            )

    if mesh.normals is None:
        if mesh.hard_edges is not None:
            ids, count = mesh._get_hard_groups()
        elif not always:
            return None, None
        else:
            ids, count = indices, mesh.point_count
        return _compute_shading_normals(mesh, ids, count, True, True, force=force), ids

    normals = np.asarray(mesh.normals, dtype=np.float64)
    if ids is None and normals.shape[0] == mesh.point_count:
        ids = indices
    elif ids is None and normals.shape[0] == indices.size:
        ids = np.arange(indices.size)
    elif ids is None:
        raise ValueError(
            f"{label} holds {normals.shape[0]} normals, which fit neither its "
            f"{mesh.point_count} vertices nor its {indices.size} face corners, "
            "and has no normal_indices"
        )
    if ids.size and (ids.min() < 0 or ids.max() >= normals.shape[0]):
        raise ValueError(f"{label}'s normal_indices name normals it does not hold ({normals.shape[0]})")
    return normals, ids


def _rows_up_to(ids: np.ndarray) -> int:
    """
    the rows of a vertex table for ``ids``, the vertices held, sorted, each
    once (-1 none): one for each number up to the last held, so a vertex
    numbered past the count of the ones held (a point no face holds before
    it) still has its row
    """
    held = ids[ids >= 0]
    return int(held[-1]) + 1 if held.size else 0


def _canonical_pairs(pairs: np.ndarray) -> np.ndarray | None:
    """
    ``hard_edges`` as a mesh holds them, an array of its own: each pair
    lower vertex first, the rows in order, each once; None for no pair
    """
    pairs = np.sort(pairs, axis=1)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    if len(pairs) > 1:
        keep     = np.ones(len(pairs), dtype=bool)
        keep[1:] = (pairs[1:] != pairs[:-1]).any(axis=1)
        pairs    = pairs[keep]
    return pairs if len(pairs) else None


def _pair_edges(mesh: "MeshData", pairs) -> tuple:
    """
    ``(ids, found)``: the edge of ``mesh.e2v`` each vertex pair names,
    either vertex first, and whether it names one; an id is only to be read
    where it does
    """
    pairs = np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1)
    none  = np.zeros(len(pairs), dtype=np.int64), np.zeros(len(pairs), dtype=bool)
    if not pairs.size or not mesh.indices.size:  # no face: no edge table to ask
        return none
    edges = np.sort(np.asarray(mesh.e2v, dtype=np.int64).reshape(-1, 2), axis=1)
    if not edges.size:
        return none

    # a pair as one number, the lower vertex its high digits
    span   = max(int(pairs.max()), int(edges.max())) + 1
    keys   = edges[:, 0] * span + edges[:, 1]
    wanted = pairs[:, 0] * span + pairs[:, 1]
    order  = np.argsort(keys, kind="stable")
    ids    = order[np.minimum(np.searchsorted(keys[order], wanted), len(order) - 1)]
    return ids, (keys[ids] == wanted) & (pairs[:, 0] >= 0)


def _hard_edge_ids(mesh: "MeshData", pairs) -> np.ndarray:
    """the edge of ``mesh.e2v`` each vertex pair names, either vertex first;
    RuntimeError, naming up to five, for pairs that are no edge of the mesh"""
    ids, found = _pair_edges(mesh, pairs)
    if not found.all():
        missing = np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1)[~found]
        label   = f"mesh {mesh.name!r}" if mesh.name else "the mesh"
        shown   = ", ".join(f"({a}, {b})" for a, b in missing[:5].tolist())
        more    = ", ..." if len(missing) > 5 else ""
        raise RuntimeError(
            f"{label}'s hard_edges names {len(missing)} vertex pair(s) "
            f"that are no edge of it: {shown}{more}"
        )
    return ids


def _new_vertex_of(count: int, kept) -> np.ndarray:
    """the new vertex of each of ``count`` old ones when ``kept`` are the
    old ones kept, in their new order; -1 for one that is gone"""
    kept         = np.asarray(kept, dtype=np.intp)
    new_of       = np.full(count, -1, dtype=np.int64)
    new_of[kept] = np.arange(kept.size)
    return new_of


def _mapped_hard_edges(mesh: "MeshData", pairs, new_of=None) -> np.ndarray | None:
    """
    ``hard_edges`` after an operation on a mesh that held ``pairs``: each
    pair renumbered by ``new_of``, the new vertex of each old one (-1: gone;
    None: the vertices as they were), and kept when it is an edge of
    ``mesh``, the mesh after the operation. None without pairs.
    """
    if pairs is None:
        return None
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if new_of is not None:
        new_of = np.asarray(new_of, dtype=np.int64)
        pairs  = pairs[((pairs >= 0) & (pairs < new_of.size)).all(axis=1)]
        pairs  = new_of[pairs]
    pairs = pairs[_pair_edges(mesh, pairs)[1]]
    return pairs.astype(np.int32) if len(pairs) else None


def _corner_colors(mesh: "MeshData") -> tuple:
    """
    ``(colors, ids)``: the mesh's RGBA colours and the one each face corner
    names, through ``color_indices``, else its vertex's (one colour a
    vertex; a colour a corner names its corners, ``arange``, so that a mesh
    with as many corners as vertices stays unambiguous); ``(None, None)``
    without colours. ValueError for colours that fit neither.
    """
    if mesh.colors is None:
        return None, None

    colors  = np.asarray(mesh.colors, dtype=np.float64)
    indices = np.asarray(mesh.indices)
    label   = f"mesh {mesh.name!r}" if mesh.name else "the mesh"
    if mesh.color_indices is not None:
        ids = np.asarray(mesh.color_indices)
        if ids.size != indices.size:
            raise ValueError(f"{label} has {ids.size} color_indices for its {indices.size} face corners")
    elif colors.shape[0] == mesh.point_count:
        ids = indices
    else:
        raise ValueError(
            f"{label} holds {colors.shape[0]} colors for its {mesh.point_count} vertices and has no "
            "color_indices; a colour a face corner names its corners"
        )
    if ids.size and (ids.min() < 0 or ids.max() >= colors.shape[0]):
        raise ValueError(f"{label}'s color_indices name colors it does not hold ({colors.shape[0]})")
    return colors, ids


def _color_form(mesh: "MeshData") -> tuple:
    """``(colors, ids, per_vertex)``: :func:`_corner_colors` and whether the
    colours are held one a vertex, which an operation keeps by mapping the
    vertices, the other forms by mapping the corners"""
    colors, ids = _corner_colors(mesh)
    return colors, ids, colors is not None and mesh.color_indices is None


def _mapped_colors(colors, ids, per_vertex: bool, vertices, corners) -> tuple:
    """
    ``(colors, color_indices)`` after an operation on a mesh whose colours
    :func:`_color_form` gave as ``colors``, ``ids`` and ``per_vertex``:
    colours one a vertex follow ``vertices``, the old vertex of each new one
    (None: the points as they were); the others follow ``corners``, the old
    corner of each new one (None: the corners as they were), compacted to
    the colours still named. ``(None, None)`` without colours.
    """
    if colors is None:
        return None, None
    if per_vertex:
        return (colors if vertices is None else colors[np.asarray(vertices, dtype=np.intp)]), None
    if corners is not None:
        ids = ids[np.asarray(corners, dtype=np.intp)]
    unique, inverse = np.unique(ids, return_inverse=True)
    return colors[unique], inverse.astype(np.int32)


def _write_obj(
    filename:   str,
    name:       str        | None,
    points:     np.ndarray,
    counts:     np.ndarray,
    indices:    np.ndarray,
    uvs:        np.ndarray | None = None,
    uv_ids:     np.ndarray | None = None,
    normals:    np.ndarray | None = None,
    normal_ids: np.ndarray | None = None,
) -> str:
    """
    One mesh as an obj file, written whole, utf-8 and LF: its group, its
    points, the UVs and normals given, and its faces, each corner naming its
    point, UV and normal; the file's path
    """
    filename = os.path.expanduser(filename)
    group    = _obj_group(name)
    lines    = ["# OBJ file"] + ([f"g {group}"] if group is not None else []) + ["s 1"]
    lines += [f"v {x} {y} {z}" for x, y, z in np.asarray(points, dtype=np.float64).tolist()]
    if uvs is not None:
        lines += [f"vt {u} {v}" for u, v in np.asarray(uvs, dtype=np.float64)[:, :2].tolist()]
    if normals is not None:
        lines += [f"vn {x} {y} {z}" for x, y, z in np.asarray(normals, dtype=np.float64).tolist()]

    corners = [str(i) for i in (np.asarray(indices) + 1).tolist()]
    if uv_ids is not None and normal_ids is not None:
        corners = [
            f"{v}/{t}/{n}"
            for v, t, n in zip(corners, (np.asarray(uv_ids) + 1).tolist(), (np.asarray(normal_ids) + 1).tolist())
        ]
    elif uv_ids is not None:
        corners = [f"{v}/{t}" for v, t in zip(corners, (np.asarray(uv_ids) + 1).tolist())]
    elif normal_ids is not None:
        corners = [f"{v}//{n}" for v, n in zip(corners, (np.asarray(normal_ids) + 1).tolist())]

    counts = np.asarray(counts).tolist()
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int).tolist() if counts else []
    lines += ["f " + " ".join(corners[start:start + count]) for start, count in zip(starts, counts)]

    text = ("\n".join(lines) + "\n\n").encode("utf-8")
    _write_whole(filename, lambda f: f.write(text))
    return filename


def save_obj(file_path: str, data: list) -> None:
    """writes a valid obj file from a list of (MeshData, UVList) tuples"""

    file_path = os.path.expanduser(file_path)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# OBJ file\n")

        mesh_offset = 0
        uv_offset   = 0
        for mesh_data, uv_data_list in data:
            name = mesh_data.name
            if name is not None:
                if bool(re.search("Shape[0-9]*$", name)):
                    name = "".join(name.rpartition("Shape")[::2])

                f.write(f"g {name}\n")

            # vertices
            f.write("s 1\n")
            for p in mesh_data.points:
                f.write(f"v {p[0]} {p[1]} {p[2]}\n")

            # uvs (assume only one uv set)
            for p in uv_data_list[0].points:
                f.write(f"vt {p[0]} {p[1]}\n")

            # faces
            for i, c in enumerate(mesh_data.counts):
                mesh_faces = [
                    str(x + mesh_offset)
                    for x in (mesh_data.geometry[i, :c] + 1).tolist()
                ]
                uv_faces = [
                    str(x + uv_offset)
                    for x in (uv_data_list[0].geometry[i, :c] + 1).tolist()
                ]
                vals = " ".join(f"{a}/{b}" for a, b in zip(mesh_faces, uv_faces))
                f.write(f"f {vals}\n")

            mesh_offset += mesh_data.points.shape[0]
            uv_offset   += uv_data_list[0].points.shape[0]

        f.write("\n")


def _fbx_control_points(mesh) -> np.ndarray:
    n      = mesh.GetControlPointsCount()
    points = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        cp           = mesh.GetControlPointAt(i)
        points[i, 0] = cp[0]
        points[i, 1] = cp[1]
        points[i, 2] = cp[2]
    return points


def _fbx_polygon_streams(mesh) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (indices, counts) -- flat face-vertex stream + per-face vertex count."""
    n_polys = mesh.GetPolygonCount()
    counts  = np.empty(n_polys, dtype=np.int32)
    for i in range(n_polys):
        counts[i] = mesh.GetPolygonSize(i)

    indices = np.empty(int(counts.sum()), dtype=np.int32)
    offset  = 0
    for face_i in range(n_polys):
        sz = int(counts[face_i])
        for v in range(sz):
            indices[offset + v] = mesh.GetPolygonVertex(face_i, v)
        offset += sz
    return indices, counts


def _fbx_direct_array_to_ndarray(direct_array, dim: int) -> np.ndarray:
    """Copy an FbxLayerElementArray of FbxVector{2,3,4} into an (N, dim) ndarray."""
    n   = direct_array.GetCount()
    out = np.empty((n, dim), dtype=np.float64)
    for i in range(n):
        v = direct_array.GetAt(i)
        for d in range(dim):
            out[i, d] = v[d]
    return out


def _fbx_face_varying_indices(mesh, layer_element, counts: np.ndarray) -> np.ndarray:
    """Project an FBX layer element's mapping/reference modes into a face-varying
    index stream compatible with MeshData (length = sum(counts), each entry indexes
    the layer element's direct array)."""

    mapping     = layer_element.GetMappingMode()
    reference   = layer_element.GetReferenceMode()
    index_array = layer_element.GetIndexArray()

    EMap = fbx.FbxLayerElement.EMappingMode
    ERef = fbx.FbxLayerElement.EReferenceMode

    total   = int(counts.sum())
    indices = np.empty(total, dtype=np.int32)

    if mapping == EMap.eByPolygonVertex:
        if reference == ERef.eIndexToDirect:
            for i in range(total):
                indices[i] = index_array.GetAt(i)
        elif reference == ERef.eDirect:
            for i in range(total):
                indices[i] = i
        else:
            raise NotImplementedError(
                f"Unsupported FBX reference mode for ByPolygonVertex: {reference}"
            )

    elif mapping == EMap.eByControlPoint:
        n_polys = mesh.GetPolygonCount()
        offset  = 0
        for face_i in range(n_polys):
            sz = int(counts[face_i])
            for v in range(sz):
                cp = mesh.GetPolygonVertex(face_i, v)
                if reference == ERef.eIndexToDirect:
                    indices[offset + v] = index_array.GetAt(cp)
                elif reference == ERef.eDirect:
                    indices[offset + v] = cp
                else:
                    raise NotImplementedError(
                        f"Unsupported FBX reference mode for ByControlPoint: {reference}"
                    )
            offset += sz

    # one value per face, on each of its corners, as the mapping says (Maya
    # reads one indexed by face so, a direct one as by control point)
    elif mapping == EMap.eByPolygon:
        faces = np.repeat(np.arange(len(counts)), counts)
        if reference == ERef.eIndexToDirect:
            lookup  = np.array([index_array.GetAt(i) for i in range(index_array.GetCount())], dtype=np.int32)
            indices = lookup[faces]
        elif reference == ERef.eDirect:
            indices = faces.astype(np.int32)
        else:
            raise NotImplementedError(
                f"Unsupported FBX reference mode for ByPolygon: {reference}"
            )

    # one value for the whole mesh, on every corner
    elif mapping == EMap.eAllSame:
        if reference == ERef.eIndexToDirect:
            indices[:] = index_array.GetAt(0)
        elif reference == ERef.eDirect:
            indices[:] = 0
        else:
            raise NotImplementedError(
                f"Unsupported FBX reference mode for AllSame: {reference}"
            )

    else:
        raise NotImplementedError(f"Unsupported FBX mapping mode: {mapping}")

    return indices


def load_fbx(filename: str, verbose: bool = True) -> list:
    """the meshes of an fbx file with their UV sets, ``[(MeshData, UVList)]``
    in the file's order, as :func:`cgmath.formats.load_fbx` reads them, the
    nodes, meshes and UV sets alone read: in Maya's Y-up and cm, each mesh's
    ``parent_uuid`` naming its node in the file's hierarchy, which this does
    not return (the mesh itself holds its own points, its node's placement
    left to the node), each set naming its mesh by uuid, a mesh with no set
    holding an empty UVList; ``verbose`` False silences the read's
    warnings."""
    from cgmath.formats._load import load_only

    return _fbx_pairs(load_only(filename, meshes=True, uvs=True, verbose=verbose))


def _fbx_pairs(contents) -> list:
    """``[(MeshData, UVList)]`` of what ``cgmath.formats.load_fbx`` read"""
    sets = {}
    for uv in contents.uvs or []:
        sets.setdefault(uv.mesh_uuid, []).append(uv)
    return [(mesh, UVList(sets.get(mesh.uuid, []), mesh_uuid=mesh.uuid)) for mesh in contents.meshes or []]


def _fbx_select(contents, name: str | None, meshes=None, what: str = "Mesh"):
    """the first of ``meshes`` (``contents.meshes`` by default), or the one
    named ``name``: a mesh's own name, or its node's (Maya's FBXExport
    leaves every FbxMesh unnamed, so a mesh goes by its node). RuntimeError
    for none, ValueError naming the meshes there are, each by its own name,
    else its node's"""
    if meshes is None:
        meshes = contents.meshes
    if not meshes:
        raise RuntimeError(f"No {'meshes' if what == 'Mesh' else 'skinned meshes'} found in FBX file")
    if name is None:
        return meshes[0]
    nodes = contents.hierarchy
    if nodes is None and contents.clip is not None and len(contents.clip):
        nodes = contents.clip.active
    available = []
    for mesh in meshes:
        node = mesh.transform(nodes) if nodes is not None else None
        held = node.name if node is not None else None
        if name in (mesh.name, held):
            return mesh
        available.append(mesh.name if mesh.name is not None else held)
    raise ValueError(f"{what} '{name}' not found; available: {available}")


# --------------------------------- NORMAL HELPERS ---------------------------------- #


def _detect_hard_edges(mesh, angle_deg):
    """Return edge indices where adjacent face-normal angle exceeds threshold."""
    face_normals = mesh.get_face_normals()
    e2f          = mesh.e2f

    # e2f is as wide as the most faces an edge has: one column when no edge
    # is shared (an unwelded mesh), more than two when one is non-manifold
    if e2f.shape[1] < 2:
        return np.empty(0, dtype=np.int32)

    valid     = (e2f[:, 0] >= 0) & (e2f[:, 1] >= 0)
    valid_idx = np.where(valid)[0]

    n0 = face_normals[e2f[valid_idx, 0]]
    n1 = face_normals[e2f[valid_idx, 1]]

    dot    = np.einsum("ij,ij->i", n0, n1)
    dot    = np.clip(dot, -1.0, 1.0)
    angles = np.degrees(np.arccos(dot))

    return valid_idx[angles > angle_deg]


def _compute_shading_normals(
    mesh, normal_indices, num_normals, angle_weighted, area_weighted, force=True
):
    """
    Accumulate face normals into face-varying normal slots, weighted as
    ``get_vertex_normals()`` weighs them: with both weights on, Maya's
    normal for each slot. A slot whose faces have no area gets +Y.
    ``force`` recomputes the face normals and corner angles the mesh keeps.
    """
    fv_normals = mesh._get_weighted_corner_normals(angle_weighted, area_weighted, force=force)

    summed = np.zeros((num_normals, 3))
    np.add.at(summed, normal_indices, fv_normals)

    with np.errstate(divide="ignore", invalid="ignore"):
        mag     = np.einsum("...i,...i", summed, summed) ** 0.5
        normals = summed / mag[:, None]

    degenerate          = ~np.isfinite(normals).all(axis=1)
    normals[degenerate] = [0, 1, 0]

    return normals


def _unit_normals(v: np.ndarray) -> np.ndarray:
    """``v`` at unit length, as :func:`_l2_normalize` makes it, but for a
    row already unit to within 8 ulps, kept as it is: so a normal read,
    saved and read again reads the same"""
    n    = np.linalg.norm(v, axis=-1, keepdims=True)
    keep = np.abs(n - 1.0) <= 8.0 * np.finfo(np.float64).eps
    return np.where(keep, v, v / np.where(n > 0, n, 1.0))


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    """Per-row L2 normalization with a divide-by-zero guard."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def _cross_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-row scalar 2D cross product (z-component of the 3D cross).

    Inputs are ``(N, 2)`` arrays; returns an ``(N,)`` array of signed
    scalars.  Used in the convexity check for 2D meshes (``UVData``).
    """
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _score_quad_candidates(
    mesh:              MeshData,
    planarity_weight:  float,
    squareness_weight: float,
    diagonal_weight:   float,
    min_score:         float,
    require_convex:    bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-edge quad-merge scoring used by ``MeshData.get_quadrangulate_rules``.

    Returns a tuple ``(score, fa, fb, cand)`` where ``cand`` are the indices
    of candidate unique edges (interior edges between two triangles), ``fa``
    and ``fb`` are the two triangles incident to each candidate, and
    ``score`` is the per-candidate quality.  Edges that cannot be merged
    (border, n-gon neighbor, non-manifold, concave) receive ``-np.inf``.
    """

    counts = mesh.counts
    ue2f   = mesh.ue2f
    ue2v   = mesh.ue2v
    f2v    = mesh.f2v
    points = mesh.points

    # No interior edges at all (e.g. a single isolated face or a pure quad
    # mesh with no shared edges) - bail out before touching the second
    # column of ``ue2f``.
    if ue2f.shape[1] < 2:
        empty_cand = np.empty(0, dtype=int)
        return np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int), empty_cand

    # 2D meshes (e.g. ``UVData``) cannot have meaningful face normals or
    # dihedrals - everything is on a single plane by construction.  We skip
    # the planarity term and use a 2D scalar cross product for convexity.
    is_2d        = points.shape[1] == 2
    face_normals = None if is_2d else mesh.get_face_normals()

    # Manifold gating: exactly 2 incident faces, both triangles.  ``ue2f``
    # rows can have more than 2 slots when the mesh is non-manifold; we
    # require exactly two non-negative entries to keep the merge well-defined.
    n_face_per_edge = np.sum(ue2f >= 0, axis=1)
    manifold        = n_face_per_edge == 2
    fa_all          = ue2f[:, 0]
    fb_all          = ue2f[:, 1]

    both_tri = np.zeros(ue2f.shape[0], dtype=bool)
    both_tri[manifold] = (counts[fa_all[manifold]] == 3) & (
        counts[fb_all[manifold]] == 3
    )
    cand = np.where(both_tri)[0]
    if cand.size == 0:
        return np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int), cand

    fa = fa_all[cand]
    fb = fb_all[cand]
    va = ue2v[cand, 0]
    vb = ue2v[cand, 1]

    # For each triangle, find the vertex NOT on the shared edge.  ``f2v`` may
    # be padded with -1, so we mask out negatives in addition to {va, vb}.
    tri_a  = f2v[fa]
    tri_b  = f2v[fb]
    mask_a = (tri_a != va[:, None]) & (tri_a != vb[:, None]) & (tri_a >= 0)
    mask_b = (tri_b != va[:, None]) & (tri_b != vb[:, None]) & (tri_b >= 0)
    oa     = tri_a[mask_a].reshape(-1)
    ob     = tri_b[mask_b].reshape(-1)

    # Quad winding: va -> oa -> vb -> ob.  By construction the removed edge
    # (va, vb) is one of the quad's two diagonals.
    quad = np.stack([va, oa, vb, ob], axis=1)
    p    = points[quad]  # (N, 4, 2 or 3)

    # 1. planarity (dihedral) - 1.0 for 2D since 2D is always coplanar
    if is_2d:
        planarity = np.ones(cand.size, dtype=float)
    else:
        planarity = np.einsum("ij,ij->i", face_normals[fa], face_normals[fb])
        planarity = (planarity + 1.0) * 0.5

    # 2. squareness - 1 when all four corners are 90 deg, 0 when degenerate
    e0  = _l2_normalize(p[:, 1] - p[:, 0])
    e1  = _l2_normalize(p[:, 2] - p[:, 1])
    e2_ = _l2_normalize(p[:, 3] - p[:, 2])
    e3  = _l2_normalize(p[:, 0] - p[:, 3])
    cos_corners = np.stack(
        [
            np.einsum("ij,ij->i", -e3, e0),
            np.einsum("ij,ij->i", -e0, e1),
            np.einsum("ij,ij->i", -e1, e2_),
            np.einsum("ij,ij->i", -e2_, e3),
        ],
        axis=1,
    )
    squareness = 1.0 - np.abs(cos_corners).mean(axis=1)

    # 3. diagonal-dominance and balance
    L_rm  = np.linalg.norm(points[vb] - points[va], axis=1)
    L_alt = np.linalg.norm(points[ob] - points[oa], axis=1)
    L_side = np.stack(
        [np.linalg.norm(p[:, (i + 1) % 4] - p[:, i], axis=1) for i in range(4)],
        axis=1,
    ).mean(axis=1)
    diag_dom     = np.tanh(L_rm / (L_side + EPSILON) - 1.0) * 0.5 + 0.5
    diag_balance = np.minimum(L_rm, L_alt) / (np.maximum(L_rm, L_alt) + EPSILON)
    diag_score   = diag_dom * diag_balance

    # 4. convexity - in 3D, sign of cross product . averaged face normal
    #               in 2D, sign of the scalar 2D cross product
    if is_2d:
        signs = np.stack(
            [
                _cross_2d(
                    p[:, (i + 1) % 4] - p[:, i],
                    p[:, (i + 2) % 4] - p[:, (i + 1) % 4],
                )
                for i in range(4)
            ],
            axis=1,
        )
    else:
        n_avg = _l2_normalize(face_normals[fa] + face_normals[fb])
        signs = np.stack(
            [
                np.einsum(
                    "ij,ij->i",
                    np.cross(
                        p[:, (i + 1) % 4] - p[:, i],
                        p[:, (i + 2) % 4] - p[:, (i + 1) % 4],
                    ),
                    n_avg,
                )
                for i in range(4)
            ],
            axis=1,
        )
    convex = (signs > 0).all(axis=1) | (signs < 0).all(axis=1)

    score = (
        planarity_weight * planarity
        + squareness_weight * squareness
        + diagonal_weight * diag_score
    )
    if require_convex:
        score = np.where(convex, score, -np.inf)
    score = np.where(score >= min_score, score, -np.inf)

    return score, fa, fb, cand