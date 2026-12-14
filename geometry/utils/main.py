"""
Optimized version of main.py with Numba-accelerated implementations.

This module provides the same API as main.py but uses parallel Numba kernels
for improved performance on large datasets.
"""

from __future__ import annotations

import importlib
import numbers

import numpy as np


# --------------------- PXR and Numba module management ---------------------- #


# --- USD --- #
try:
    import pxr as _pxr
except ImportError:
    _pxr = None

# the USD modules pxr() hands out: a bare "import pxr" carries none of them,
# so pxr() imports them when first called, not when this module loads
_PXR_MODULES = ("Sdf", "Usd", "UsdGeom", "UsdSkel")


def pxr():
    """
    Returns the pxr module (USD), its Sdf, Usd, UsdGeom and UsdSkel modules
    imported, or raises an ImportError
    """
    if _pxr is None:
        raise ImportError("USD not found.")
    for name in _PXR_MODULES:
        importlib.import_module(f"pxr.{name}")
    return _pxr


# -------------------------------- Utilities --------------------------------- #


def matrix_index_lookup(matrix, indices):
    # get the first occurrence of each index in matrix
    from cgmath.geometry.utils._numba._topology import _matrix_index_lookup

    matrix  = np.asarray(matrix, dtype=np.int32)
    indices = np.asarray(indices, dtype=np.int32)
    return _matrix_index_lookup(matrix, indices)


def matrix_row_overlaps(matrix, exact=True, sort_indices=False):
    """Optimized: uses Numba hash-based row comparison."""
    if matrix is None or not matrix.shape[0]:
        return matrix

    from cgmath.geometry.utils._numba._main import matrix_row_overlaps_fast

    return matrix_row_overlaps_fast(matrix, exact=exact, sort_indices=sort_indices)


def point_row_overlaps(matrix, tolerance=1e-6):
    """
    Optimized: uses Numba for parallel pair processing.

    Returns relevant mapping data where matrix rows are identical.
    """
    if matrix is None or not matrix.shape[0]:
        return matrix

    from cgmath.geometry.utils._numba._main import point_row_overlaps_fast

    return point_row_overlaps_fast(matrix, tolerance=tolerance)


def matrix_to_stream(matrix):
    """converts matrix to index stream, skips over -1 pads"""
    matrix  = np.asarray(matrix)
    counts  = np.sum(matrix >= 0, axis=1)
    indices = matrix.ravel()
    indices = indices[indices >= 0]

    return indices, counts


def stream_to_matrix(values, counts):
    """Optimized: uses parallel Numba kernel for scatter operation."""
    from cgmath.geometry.utils._numba._main import stream_to_matrix_fast

    return stream_to_matrix_fast(values, counts)


def indices_replace(matrix, from_indices, to_indices, collapse=False):
    """Optimized: uses parallel Numba kernel with binary search."""
    from cgmath.geometry.utils._numba._main import indices_replace_fast

    return indices_replace_fast(matrix, from_indices, to_indices, collapse=collapse)


def average_points(points, geometry):
    """Optimized: uses parallel Numba kernel for averaging."""
    from cgmath.geometry.utils._numba._main import average_points_fast

    return average_points_fast(points, geometry)


def matrix_row_combine(matrix, from_rows, to_rows):
    """
    creates a new resized matrix where elements of `from_rows`
    are uniquely appended to destinaton elements `to_rows`
    """
    from cgmath.geometry.utils._numba._topology import _matrix_row_combine

    matrix    = np.asarray(matrix,    dtype=np.int32)
    from_rows = np.asarray(from_rows, dtype=np.int32)
    to_rows   = np.asarray(to_rows,   dtype=np.int32)
    return _matrix_row_combine(matrix, from_rows, to_rows)


# --------------------------------- MeshData --------------------------------- #


def compute_neighbors(i2x, x2i, n: int = 0):
    """builds vertex neighbors given v2x and x2v matrices"""
    from cgmath.geometry.utils._numba._topology import _compute_neighbors

    i2x       = np.asarray(i2x, dtype=np.int32)
    x2i       = np.asarray(x2i, dtype=np.int32)
    neighbors = _compute_neighbors(i2x, x2i)

    # optionally grow the neighbors n times
    if n > 0:
        neighbors = grow_neighbors(neighbors, n=n)

    return neighbors


def compute_neighbor_distances(
    neighbors: np.ndarray,
    points:    np.ndarray,
) -> np.ndarray:
    """Compute Euclidean distances for each edge in the neighbor matrix.

    Args:
        neighbors: Connectivity matrix (N, W) with -1 as sentinel.
        points: Point positions (N, D).

    Returns:
        Distance matrix (N, W) with -1.0 as sentinel for missing neighbors.
    """
    from cgmath.geometry.utils._numba._connectivity import _compute_neighbor_distances

    neighbors = np.asarray(neighbors, dtype=np.int32)
    points    = np.asarray(points, dtype=np.float64)
    return _compute_neighbor_distances(neighbors, points)


def minimize_neighbor_distances(
    neighborhood:       np.ndarray,
    neighborhood_dists: np.ndarray,
    num_vertices:       int,
) -> np.ndarray:
    """Find the shortest distance to each unique vertex index across all rows.

    Uses a parallel min-reduction pattern where each thread writes the minimum
    distance for vertex indices it encounters.

    Parameters
    ----------
    neighborhood : np.ndarray
        Neighborhood indices of shape (num_indices, max_neighbors).
        Padded with -1 for invalid entries.
    neighborhood_dists : np.ndarray
        Corresponding distances of shape (num_indices, max_neighbors).
        Padded with -1.0 for invalid entries.
    num_vertices : int
        Total number of vertices (determines output array size).

    Returns
    -------
    np.ndarray
        Minimum distance per vertex index, shape (num_vertices,) with dtype float32.
        Vertices not referenced in neighborhood will have value inf.
    """
    from cgmath.geometry.utils._numba._connectivity import _minimize_neighbor_distances

    neighborhood       = np.asarray(neighborhood, dtype=np.int32)
    neighborhood_dists = np.asarray(neighborhood_dists, dtype=np.float32)
    return _minimize_neighbor_distances(neighborhood, neighborhood_dists, num_vertices)


def compute_topological_neighborhood(
    connectivity,
    num_hops        = None,
    indices         = None,
    distances       = None,
    max_distance    = None,
    distance_format = "sparse",
):
    """
    Compute the topological neighborhood of vertices within num_hops. (Dijkstra's algorithm)

    Uses parallel processing with Numba for high performance.

    Parameters
    ----------
    connectivity : np.ndarray
        Connectivity matrix of shape (n, m) with dtype np.int32.
        Padded with -1 for vertices with fewer than m neighbors.
    num_hops : int, optional
        Number of hops to grow the neighborhood.
        If None, explores all reachable vertices (equivalent to num_vertices - 1).
    indices : np.ndarray, optional
        Vertex indices to compute neighborhoods for.
        If None, computes for all vertices.
    distances : np.ndarray, optional
        Distance matrix of shape (n, m) with dtype np.float32.
        Same shape as connectivity, with -1 for padding.
        If provided, returns shortest path distances to each neighbor.
    max_distance : float, optional
        Maximum cumulative distance threshold. Neighbors beyond this distance
        are excluded from results entirely.
        Only used when distances is provided. Default is None (no limit).
    distance_format : str, optional
        Output format for distances when distances is provided. Options:
        - "shortest": distances as a 1-D array of shape (num_vertices,)
          containing the shortest distance to each vertex across all rows,
          computed via minimize_neighbor_distances().
        - "sparse": (default) distances as fixed-width arrays padded with -1.0.
        - "dense": distances as a dense matrix of shape
          (len(indices), num_vertices) with 0's for self-distance and inf
          for unreachable vertices.

    Returns
    -------
    np.ndarray or tuple of np.ndarray
        If distances is None: neighborhood indices array
            Shape (len(indices), max_neighbors) or (n, max_neighbors)
        If distances provided: (neighborhood, distances) tuple
            Neighborhood is always the sparse indices array.
            Distances format depends on dist_format.

    Notes
    -----
    The max_distance parameter uses cumulative shortest path distance from
    the source vertices. This matches Dijkstra's algorithm semantics.
    """

    from cgmath.geometry.utils._numba._connectivity import (
        _compute_topological_neighborhood,
        _compute_topological_neighborhood_with_distances,
        _convert_to_dense_format,
    )

    connectivity = np.asarray(connectivity, dtype=np.int32)
    num_vertices = connectivity.shape[0]

    if num_hops is None or num_hops == -1:
        num_hops = num_vertices - 1
    if indices is None:
        indices = np.arange(num_vertices, dtype=np.int32)
    else:
        indices = np.asarray(indices, dtype=np.int32)

    if distance_format not in ("sparse", "dense", "shortest"):
        raise ValueError(
            f"distance_format must be 'sparse', 'dense', or 'shortest', got '{distance_format}'"
        )

    if distance_format in ("dense", "shortest") and distances is None:
        raise ValueError(
            f"distance_format='{distance_format}' requires distances to be provided"
        )

    if distances is None:
        return _compute_topological_neighborhood(connectivity, num_hops, indices)
    else:
        distances = np.asarray(distances, dtype=np.float32)
        if max_distance is None:
            max_distance = np.float32(np.inf)
        else:
            max_distance = np.float32(max_distance)

        neighborhood, neighborhood_dists = (
            _compute_topological_neighborhood_with_distances(
                connectivity, distances, num_hops, indices, max_distance
            )
        )

        if distance_format == "dense":
            dense_dists = _convert_to_dense_format(
                indices, neighborhood, neighborhood_dists, len(indices), num_vertices
            )
            return neighborhood, dense_dists

        if distance_format == "shortest":
            minimized_dists = minimize_neighbor_distances(
                neighborhood, neighborhood_dists, num_vertices
            )
            idx = np.unique(neighborhood)
            idx = idx[idx > -1]

            return idx, minimized_dists[idx]

        return neighborhood, neighborhood_dists


def grow_neighbors(
    neighbors: np.ndarray,
    indices:   np.ndarray | None = None,
    n:         int               = 1,
    full_view: bool              = True,
) -> np.ndarray:
    """grows a neighborhood matrix by n iterations

    Args:
        neighbors: Connectivity matrix with -1 as sentinel
        indices: Optional array of vertex indices to process. If None, processes all vertices.
                 Use np.intp dtype for best compatibility.
        n: Number of grow iterations (default 1)
        full_view: If True, returns the full view of the grown neighbors. If False, returns only the indices specified in `indices`.

    Returns:
        Grown connectivity for the specified indices (or all vertices if indices=None)
    """

    from cgmath.geometry.utils._numba._connectivity import (
        _compute_topological_neighborhood,
    )
    from cgmath.geometry.utils._numba._topology import _grow_neighbors

    if n <= 0:
        if indices is None:
            return neighbors.copy()
        else:
            return neighbors[indices].copy()

    # If no indices given, do the whole array
    if indices is None:
        idx = np.arange(neighbors.shape[0], dtype=np.int32)
    else:
        idx = np.asarray(indices, dtype=np.int32)

    dtype = neighbors.dtype
    if neighbors.dtype != np.int32:
        neighbors = neighbors.astype(np.int32)

    # compute the grown neighbors
    if n <= 5:
        matrix = _grow_neighbors(neighbors, idx, n)

    # _compute_topological_neighborhood is a lot faster for n > 5
    else:
        matrix = _compute_topological_neighborhood(neighbors, n, idx)

    # if indices is None, full_view is returned by default
    if indices is None:
        return matrix.astype(dtype)

    # return full view
    if full_view:
        expanded                          = np.full((neighbors.shape[0], matrix.shape[1]), -1, dtype=np.int32)
        expanded[:, : neighbors.shape[1]] = neighbors
        expanded[idx]                     = matrix
        return expanded.astype(dtype)

    # return only the indices specified in `indices`
    return matrix.astype(dtype)


def compute_e2v_e2f(f2v, counts):
    """builds edges_to_vertices and edges_to_faces components"""
    from cgmath.geometry.utils._numba._topology import _compute_e2v_e2f

    f2v    = np.asarray(f2v, dtype=np.int32)
    counts = np.asarray(counts, dtype=np.int32)
    return _compute_e2v_e2f(f2v, counts)


def compute_v2x(f2v, shape):
    """general purpose vertex_to_x builder"""
    from cgmath.geometry.utils._numba._topology import _compute_v2x

    f2v   = np.asarray(f2v, dtype=np.int32)
    shape = np.asarray(shape, dtype=np.int32)
    return _compute_v2x(f2v, shape)


def shared_edges_test(edges):
    """a numba powered test to see if edges are repeated"""
    from cgmath.geometry.utils._numba._topology import _shared_edges_test

    edges = np.asarray(edges, dtype=np.int32)
    edges = edges.reshape(edges.shape[0], -1)
    edges = np.sort(edges, axis=1)
    return np.where(_shared_edges_test(edges))


# ----------------------------- Normals & Tangents --------------------------- #


def split_at_hard_edges(indices, counts, e2v, e2f, hard_edges):
    """Build face-varying normal slot indices via union-find at smooth edges.

    Two face-vertex positions referencing the same mesh vertex are
    merged into the same normal slot when they share a smooth edge.

    Args:
        indices: ``(n_fv,)`` flat face-vertex stream.
        counts:  ``(n_faces,)`` vertex count per face.
        e2v:     ``(n_edges, 2)`` edge -> vertex pair.
        e2f:     ``(n_edges, k)`` edge -> faces (k >= 1; -1 padded).
        hard_edges: ``(n_hard,)`` indices of hard edges (treated as
            discontinuities).

    Returns:
        Tuple ``(normal_indices, num_normals)`` where ``normal_indices``
        is ``(n_fv,)`` with the same dtype as ``indices`` and
        ``num_normals`` is the count of unique normal slots.
    """
    from cgmath.geometry.utils._numba._normals import _split_at_hard_edges

    indices = np.asarray(indices)
    counts  = np.asarray(counts, dtype=np.int32)
    e2v     = np.asarray(e2v,    dtype=np.int32)
    e2f     = np.asarray(e2f,    dtype=np.int32)

    if indices.size == 0:
        return np.zeros(0, dtype=indices.dtype), 0

    # Promote to int32 for the kernel; preserve original dtype on output.
    out_dtype   = indices.dtype
    indices_i32 = indices.astype(np.int32, copy=False)

    hard_mask   = np.zeros(e2f.shape[0], dtype=np.bool_)
    if hard_edges is not None:
        hard_edges = np.asarray(hard_edges, dtype=np.int64)
        if hard_edges.size:
            hard_mask[hard_edges] = True

    roots = _split_at_hard_edges(indices_i32, counts, e2v, e2f, hard_mask)
    _, normal_indices = np.unique(roots, return_inverse=True)
    return normal_indices.astype(out_dtype), int(normal_indices.max() + 1)


def build_uv_to_normal_map(uv_indices, normal_indices, num_uv_verts):
    """Map each UV vertex to a normal slot via face-vertex stream alignment.

    For each UV vertex, picks the normal slot from the FIRST face-vertex
    position that references it (matches the prior loop's "first-write-wins"
    semantics).

    Args:
        uv_indices:     ``(n_fv,)`` UV face-vertex stream.
        normal_indices: ``(n_fv,)`` parallel normal-slot stream.
        num_uv_verts:   total number of UV vertices.

    Returns:
        ``(num_uv_verts,)`` int array -- normal slot per UV vertex.
        Vertices not referenced in ``uv_indices`` get value 0.
    """
    out            = np.zeros(int(num_uv_verts), dtype=int)
    uv_indices     = np.asarray(uv_indices)
    normal_indices = np.asarray(normal_indices)
    if uv_indices.size == 0:
        return out
    # ``return_index`` gives the FIRST occurrence of each unique uv id.
    _, first_pos = np.unique(uv_indices, return_index=True)
    out[uv_indices[first_pos]] = normal_indices[first_pos]
    return out


def build_tri_expand_map(counts, rules):
    """Map original face-vertex stream positions to triangulated positions.

    For tris (count == 3) emits ``[pos, pos+1, pos+2]``.  For quads
    (count == 4) emits two triangles per the per-face split rule.

    Args:
        counts: ``(n_faces,)`` vertex count per face. Must contain only
            3 or 4 (no n-gons).
        rules: ``(n_faces,)`` quad split rule (only consulted when
            count == 4). 0 = split 0-2 diagonal, otherwise split 1-3.

    Returns:
        ``(n_tri_fv,) int64`` mapping each triangulated face-vertex back
        to its original face-vertex position.
    """
    from cgmath.geometry.utils._numba._normals import _build_tri_expand_map

    counts = np.asarray(counts, dtype=np.int32)
    rules  = np.asarray(rules, dtype=np.int32)
    return _build_tri_expand_map(counts, rules)


# ------------------------------- Quadrangulate ------------------------------ #


def quad_match_greedy(score, fa, fb, n_faces):
    """Greedy maximum-weight matching on the triangle dual graph.

    Picks edges in descending score order, marking each incident face
    as used after a pick so it cannot be re-used.  Stops at the first
    non-finite score.

    Args:
        score:   ``(n_cand,)`` per-candidate quality (use ``-inf`` to skip).
        fa:      ``(n_cand,)`` first incident triangle id.
        fb:      ``(n_cand,)`` second incident triangle id.
        n_faces: total number of faces (size of the ``used`` mask).

    Returns:
        ``(n_cand,) bool`` -- True where the candidate edge was chosen.
    """
    from cgmath.geometry.utils._numba._topology import _quad_match_greedy

    score = np.ascontiguousarray(score, dtype=np.float64)
    fa    = np.ascontiguousarray(fa,    dtype=np.int64)
    fb    = np.ascontiguousarray(fb,    dtype=np.int64)
    if score.size == 0:
        return np.zeros(0, dtype=np.bool_)
    return _quad_match_greedy(score, fa, fb, int(n_faces))


# ------------------------- Bilinear Surface Sampler ------------------------- #


def compute_centroids(points, geometry, return_radiuses=False):
    """Optimized: uses parallel Numba kernel for centroid computation."""
    from cgmath.geometry.utils._numba._main import compute_centroids_fast

    return compute_centroids_fast(points, geometry, return_radiuses=return_radiuses)


def compute_samples(values, weights, geometry):
    from cgmath.geometry.utils._numba._bilinear import _compute_samples

    values   = np.asarray(values,   dtype=np.float64)
    weights  = np.asarray(weights,  dtype=np.float64)
    geometry = np.asarray(geometry, dtype=np.int32)
    return _compute_samples(values, weights, geometry)


def remap_indices(vert_indices, uv_indices, distances):
    """returns closest unique corresponding streams of indices"""
    from cgmath.geometry.utils._numba._bilinear import _remap_indices

    vert_indices = np.asarray(vert_indices, dtype=np.int32)
    uv_indices   = np.asarray(uv_indices,   dtype=np.int32)
    distances    = np.asarray(distances,    dtype=np.float64)
    return _remap_indices(vert_indices, uv_indices, distances)


def bilinear_vectors(points, geometry, uv):
    """returns bilinear quad surface vectors at given uvs"""
    from cgmath.geometry.utils._numba._bilinear import _bilinear_vectors

    points   = np.asarray(points,   dtype=np.float64)
    geometry = np.asarray(geometry, dtype=np.int32)
    uv       = np.asarray(uv,       dtype=np.float64)

    return _bilinear_vectors(points, geometry, uv)


def _gregory(method) -> bool:
    """
    True where ``method`` names the Gregory patches, False for the Bezier
    ones, which None means too: a SampleMethod or its value. The two curved
    kinds share their helpers, and this says which one a call is for.
    """
    if method is None:
        return False
    value = str(getattr(method, "value", method)).lower()
    if value == "bezier":
        return False
    if value == "gregory":
        return True
    raise ValueError(f"a curved patch is 'bezier' or 'gregory', not {method!r}")


def _folded(normals, geometry) -> bool:
    """
    True where ``normals`` are the 12 normals a row of ``geometry`` of
    patches folded along hard edges, (rows, 12, 3): a face's 4 corner
    normals, then the normal of the face across each of its 8 edge control
    points at the vertex the point is next to (``MeshData``'s, a row a
    face). False for a normal a vertex, (num_verts, 3). ValueError for 12
    normals a row that are not one row a row of ``geometry``.
    """
    if np.ndim(normals) != 3:
        return False
    shape = np.shape(normals)
    if shape[1:] != (12, 3) or shape[0] != len(geometry):
        raise ValueError(
            f"normals of a folded patch are (rows, 12, 3), one row a row of the {len(geometry)} of geometry, "
            f"not {shape}"
        )
    return True


def _patch_control_points(geometry, points, normals, gregory: bool) -> np.ndarray:
    """
    the control points of the curved patch of each row of ``geometry``
    (4 wide, -1 padded): Bezier, (rows, 4, 4, 3), or with ``gregory``
    Gregory, (rows, 5, 4, 3); ``normals`` a normal a vertex, or the 12
    normals a row of patches folded along hard edges (:func:`_folded`)
    """
    from cgmath.geometry.utils._numba._bilinear import (
        _compute_all_fold_gregory_cps,
        _compute_all_fold_quad_cps,
        _compute_all_gregory_cps,
        _compute_all_pn_quad_cps,
    )

    if _folded(normals, geometry):
        build = _compute_all_fold_gregory_cps if gregory else _compute_all_fold_quad_cps
    else:
        build = _compute_all_gregory_cps if gregory else _compute_all_pn_quad_cps
    return build(geometry, points, normals)


def bezier_vectors(points, normals, geometry, uv, method="bezier"):
    """Returns PN Quad Bezier surface tangent vectors at given UVs.

    For each query, builds a 4x4 bicubic control-point grid from the
    face corner positions and vertex normals (PN Quad scheme), then
    evaluates the partial derivatives dS/du and dS/dv.

    Args:
        points: (num_verts, 3) vertex positions.
        normals: (num_verts, 3) vertex normals; or (num_queries, 12, 3),
            each query's face folded along hard edges: its 4 corner
            normals, then the normal the face across each of its 8 edge
            control points has at the vertex the point is next to.
        geometry: (num_queries, 4) per-query face vertex indices.
        uv: (num_queries, 2) parametric coordinates.
        method: "bezier", or "gregory" for the faces' Gregory patches,
            whose tangent planes neighbours share along an edge.

    Returns:
        U: (num_queries, 3) dS/du tangent vectors.
        V: (num_queries, 3) dS/dv tangent vectors.
    """
    from cgmath.geometry.utils._numba._bilinear import _bezier_vectors, _bezier_vectors_folded

    points   = np.asarray(points,   dtype=np.float64)
    normals  = np.asarray(normals,  dtype=np.float64)
    geometry = np.asarray(geometry, dtype=np.int32)
    uv       = np.asarray(uv,       dtype=np.float64)

    if _folded(normals, geometry):
        rows = np.arange(len(geometry))
        return _bezier_vectors_folded(points, normals, rows, geometry, uv, _gregory(method))
    return _bezier_vectors(points, normals, geometry, uv, _gregory(method))


def bezier_evaluate(points, normals, geometry, uv, method="bezier"):
    """Evaluates PN Quad Bezier surface positions at given UVs.

    For each query, builds a 4x4 bicubic control-point grid from the
    face corner positions and vertex normals (PN Quad scheme), then
    evaluates the surface position S(u, v).

    Args:
        points: (num_verts, 3) vertex positions.
        normals: (num_verts, 3) vertex normals; or (num_queries, 12, 3),
            each query's face folded along hard edges (see
            :func:`bezier_vectors`).
        geometry: (num_queries, 4) per-query face vertex indices.
        uv: (num_queries, 2) parametric coordinates.
        method: "bezier", or "gregory" for the faces' Gregory patches.

    Returns:
        positions: (num_queries, 3) surface positions.
    """
    from cgmath.geometry.utils._numba._bilinear import _bezier_evaluate, _bezier_evaluate_folded

    points   = np.asarray(points,   dtype=np.float64)
    normals  = np.asarray(normals,  dtype=np.float64)
    geometry = np.asarray(geometry, dtype=np.int32)
    uv       = np.asarray(uv,       dtype=np.float64)

    if _folded(normals, geometry):
        rows = np.arange(len(geometry))
        return _bezier_evaluate_folded(points, normals, rows, geometry, uv, _gregory(method))
    return _bezier_evaluate(points, normals, geometry, uv, _gregory(method))


def bilinear_integrate(points, geometry, samples=10, method="gauss", tolerance=1e-4):
    """returns bilinear quad surface areas"""
    from cgmath.geometry.utils._numba._bilinear import (
        _bilinear_integrate_adaptive,
        _bilinear_integrate_gauss,
        _bilinear_integrate_quadrature,
    )

    points   = np.asarray(points, dtype=np.float64)
    geometry = np.asarray(geometry, dtype=np.int32)

    if method == "gauss":
        return _bilinear_integrate_gauss(points, geometry)
    elif method == "quadrature":
        return _bilinear_integrate_quadrature(points, geometry, np.int32(samples))
    elif method == "adaptive":
        return _bilinear_integrate_adaptive(
            points,
            geometry,
            np.int32(samples),
            np.int32(samples * 4),
            np.float64(tolerance),
        )
    else:
        raise ValueError(f"Unknown bilinear integration method: {method}")


def bilinear_sample(
    p,
    points,
    geometry,
    centroids,
    radiuses,
    centroid_distance_tolerance,
    iteration_count     = 100,
    iteration_tolerance = 1e-8,
    uv_border_tolerance = 1e-5,
    normals             = None,
    method              = None,
):
    """returns a bilinear surface sample

    When normals are provided, uses PN Quad bicubic Bezier patches
    for higher accuracy on smooth meshes. Normals should be per-vertex
    unit normals of shape (num_points, 3), or the 12 normals a face of
    patches folded along hard edges, (num_faces, 12, 3) (see
    bezier_evaluate). iteration_count and
    iteration_tolerance stop the solve on either kind of patch.
    ``method`` "gregory" makes the patches the normals curve Gregory
    patches; None and "bezier" leave them Bezier.
    """
    return _seeded_bilinear_sample(
        p,
        points,
        geometry,
        centroids,
        radiuses,
        centroid_distance_tolerance,
        iteration_count     = iteration_count,
        iteration_tolerance = iteration_tolerance,
        uv_border_tolerance = uv_border_tolerance,
        normals             = normals,
        method=method,
    )


def _seeded_bilinear_sample(
    p,
    points,
    geometry,
    centroids,
    radiuses,
    centroid_distance_tolerance,
    seed_faces          = None,
    iteration_count     = 100,
    iteration_tolerance = 1e-8,
    uv_border_tolerance = 1e-5,
    normals             = None,
    method              = None,
):
    """bilinear_sample, solving first, per query, the face seed_faces names

    seed_faces holds one face index per query, or -1 for none. It only
    makes the sample faster: that face's closest point bounds the query's
    distance, so the faces beyond it are skipped. Any face gives the same
    answer; one near the query, such as a face of its nearest vertex (what
    sample() passes), gives it soonest.
    """
    from cgmath.geometry.utils._numba._bilinear import _bilinear_sample

    p         = np.asarray(p,         dtype=np.float64)
    points    = np.asarray(points,    dtype=np.float64)
    geometry  = np.asarray(geometry,  dtype=np.int32)
    centroids = np.asarray(centroids, dtype=np.float64)
    radiuses  = np.asarray(radiuses,  dtype=np.float64)
    centroid_distance_tolerance = np.float64(centroid_distance_tolerance)
    iteration_count             = np.int32(iteration_count)
    iteration_tolerance         = np.float64(iteration_tolerance)
    uv_border_tolerance         = np.float64(uv_border_tolerance)

    # checked before the int32 cast, which would wrap a large index onto a
    # face and truncate a fraction: the solver reads the face unchecked
    if seed_faces is None:
        seed_faces = np.full(p.shape[0], -1, dtype=np.int32)
    else:
        seed_faces = np.asarray(seed_faces)
        if (
            seed_faces.shape != (p.shape[0],)
            or not np.issubdtype(seed_faces.dtype, np.integer)
            or np.any((seed_faces < -1) | (seed_faces >= geometry.shape[0]))
        ):
            raise ValueError("seed_faces needs one face index, or -1, per query")
        seed_faces = seed_faces.astype(np.int32)

    if normals is not None:
        from cgmath.geometry.utils._numba._bilinear import _bezier_sample, _compute_bezier_face_bounds

        # the solver is one for both curved kinds: the control points say which
        normals        = np.asarray(normals, dtype=np.float64)
        control_points = _patch_control_points(geometry, points, normals, _gregory(method))
        bezier_centroids, bezier_radii = _compute_bezier_face_bounds(control_points)

        return _bezier_sample(
            p,
            points,
            geometry,
            control_points,
            bezier_centroids,
            bezier_radii,
            centroid_distance_tolerance,
            seed_faces,
            iteration_count,
            iteration_tolerance,
            uv_border_tolerance,
        )

    return _bilinear_sample(
        p,
        points,
        geometry,
        centroids,
        radiuses,
        centroid_distance_tolerance,
        seed_faces,
        iteration_count,
        iteration_tolerance,
        uv_border_tolerance,
    )


# ------------------------------- NurbsCurveData -------------------------------- #


def compute_basis(u, kv, c, d):
    """
    Computes the B-spline basis matrix.

    Parameters
    ----------
    u : array_like
        Parameter values (n,).
    kv : array_like
        Knot vector (c + d + 1,).
    c : int
        Number of control points.
    d : int
        Degree of the B-spline.

    Returns
    -------
    np.ndarray
        Basis matrix (n, c), float64. Row k holds every basis function
        evaluated at u[k].
    """
    from cgmath.geometry.utils._numba._bspline import _compute_basis

    u  = np.asarray(u, dtype=np.float64)
    kv = np.asarray(kv, dtype=np.float64)
    c  = np.int32(c)
    d  = np.int32(d)

    return _compute_basis(u, kv, c, d)


def ordered_closest_params(points, u, kv, cv, degree, periodic):
    """
    Repairs best-fit parameters: each point's closest spot between its neighbours.

    Parameters
    ----------
    points : array_like
        Fit points (n, dims).
    u : array_like
        Starting native parameters (n,), in order; unwrapped on periodic
        curves (NurbsCurveData._best_fit_params' output). A point only moves to
        a strictly closer spot; one that is not finite stays, as do its
        neighbours.
    kv : array_like
        Knot vector in scipy's layout (c + degree + 1,), never decreasing,
        native range [0, spans]: kv[degree] = 0 and kv[c] = spans
        (NurbsCurveData._kv); else ValueError, as for shapes that do not fit.
    cv : array_like
        Control points the curve evaluates with (c, dims), wrapped on
        periodic curves (NurbsCurveData._cv_f64).
    degree : int
        Degree of the curve, a whole number of 1 or more.
    periodic : bool
        Whether the curve is periodic.

    Returns
    -------
    np.ndarray
        Repaired native parameters (n,), float64. Periodic ones stay
        unwrapped; a point tied with point 0 across the seam takes point 0's
        wrapped value, so the cyclic steps add up to one lap.
    """
    from cgmath.geometry.utils._numba._bspline import _ordered_closest_params

    points = _plain_float64(points)
    u      = _plain_float64(u)
    kv     = _plain_float64(kv)
    cv     = _plain_float64(cv)

    if isinstance(degree, (bool, np.bool_)) or int(degree) != degree:
        raise ValueError(f"degree must be a whole number, got {degree!r}")
    degree   = np.int64(degree)
    periodic = bool(periodic)

    if points.ndim != 2 or points.shape[1] < 1:
        raise ValueError(f"points must be (n, dims), got shape {points.shape}")
    count, dims = points.shape
    if u.shape != (count,):
        raise ValueError(f"u must be ({count},) for {count} points, got {u.shape}")
    if cv.ndim != 2 or cv.shape[1] != dims:
        raise ValueError(f"cv must be (c, {dims}) for {dims}-D points, got {cv.shape}")
    if degree < 1:
        raise ValueError(f"degree must be 1 or more, got {degree}")
    spans = cv.shape[0] - degree
    if spans < 1:
        raise ValueError(
            f"{cv.shape[0]} control points are too few for degree {degree}"
        )
    if kv.shape != (cv.shape[0] + degree + 1,):
        raise ValueError(
            f"kv must be ({cv.shape[0] + degree + 1},) for {cv.shape[0]} control "
            f"points of degree {degree}, got {kv.shape}"
        )
    # Never decreasing (NaN fails it) between finite ends: all finite
    if not (np.all(kv[1:] >= kv[:-1]) and -np.inf < kv[0] and kv[-1] < np.inf):
        raise ValueError("kv must be finite and never decrease")
    if kv[degree] != 0.0 or kv[degree + spans] != spans:
        raise ValueError(
            f"kv must run the native range [0, {spans}] from kv[{degree}] to "
            f"kv[{degree + spans}], got [{kv[degree]}, {kv[degree + spans]}]"
        )

    return _ordered_closest_params(points, u, kv, cv, degree, periodic)


def _plain_float64(array):
    """
    The array as C-ordered, aligned, writable float64, copied only if needed.

    Parameters
    ----------
    array : array_like
        Any array or nested sequence.

    Returns
    -------
    np.ndarray
        The array itself or a copy, float64: the kernel then compiles one
        signature, not one per read-only or unaligned combination.
    """
    array = np.ascontiguousarray(array, dtype=np.float64)
    if not (array.flags.writeable and array.flags.aligned):
        array = array.copy()
    return array


# --------------------------- Subdivision Surface ---------------------------- #
def _padded_table(table, rows: int = 0, columns: int = 0) -> np.ndarray:
    """
    ``table``, a -1 padded int table (``e2f``, ``v2f``, ``v2e``), as int32
    and at least ``rows`` by ``columns``, the rows and columns added all -1;
    the table itself, as int32, where it is that large already. A mesh's
    tables are as wide as it needs: ``e2f`` one face wide where no edge has
    two, ``v2f`` and ``v2e`` a row short for each point after the last one a
    face holds. The kernels read two faces an edge and a row a point, and do
    not check.
    """
    table = np.asarray(table, dtype=np.int32)
    if table.shape[0] >= rows and table.shape[1] >= columns:
        return table
    padded                                     = np.full((max(table.shape[0], rows), max(table.shape[1], columns)), -1, dtype=np.int32)
    padded[: table.shape[0], : table.shape[1]] = table
    return padded


def rebuild_indices(
    new_indices, counts, cumsum, f2v, f2e, e2v, face_offset, edge_offset
):
    """rebuilds the topology inplace"""
    from cgmath.geometry.utils._numba._subdivision import _rebuild_indices

    new_indices = np.asarray(new_indices, dtype=np.int32)
    counts      = np.asarray(counts,      dtype=np.int32)
    cumsum      = np.asarray(cumsum,      dtype=np.int32)
    f2v         = np.asarray(f2v,         dtype=np.int32)
    f2e         = np.asarray(f2e,         dtype=np.int32)
    e2v         = np.asarray(e2v,         dtype=np.int32)
    face_offset = np.int32(face_offset)
    edge_offset = np.int32(edge_offset)

    return _rebuild_indices(
        new_indices, counts, cumsum, f2v, f2e, e2v, face_offset, edge_offset
    )


def subdivide_catmull_clark(
    points,
    indices,
    counts,
    f2v,
    f2e,
    e2v,
    e2f,
    v2f,
    v2e,
    keep_borders = False,
    keep_edges   = False,
    border_verts = None,
    hard_edges   = None,
):
    """
    Perform one step of Catmull-Clark subdivision using optimized Numba kernels.

    Parameters
    ----------
    points : np.ndarray
        Vertex positions (V, 3), float64.
    indices : np.ndarray
        Face vertex indices (flattened), int32.
    counts : np.ndarray
        Number of vertices per face (F,), int32.
    f2v : np.ndarray
        Face-to-vertex connectivity (F, max_verts), int32.
    f2e : np.ndarray
        Face-to-edge connectivity (F, max_edges), int32.
    e2v : np.ndarray
        Edge-to-vertex connectivity (E, 2), int32.
    e2f : np.ndarray
        Edge-to-face connectivity (E, k), int32, -1 padded: ``mesh.e2f``,
        one column wide where no edge has two faces, which reads as every
        edge an open border.
    v2f : np.ndarray
        Vertex-to-face connectivity (V, max_faces), int32. ``mesh.v2f``
        holds no row for a point after the last one a face holds: such a
        point stays where it is.
    v2e : np.ndarray
        Vertex-to-edge connectivity (V, max_edges), int32, as ``v2f``.
    keep_borders : bool
        If True, keep border vertices at original positions.
    keep_edges : bool
        If True, keep all vertices at original positions and use edge midpoints.
    border_verts : np.ndarray or None
        Boolean mask of border vertices (V,). If None, computed internally.
    hard_edges : np.ndarray or None
        The edges kept sharp, by their number in ``e2v``. A hard edge takes
        the rules an open border has: the point made on it is its middle,
        and a vertex on two sharp edges (hard, or an open border) moves
        along them alone, 3/4 of itself and 1/8 of each neighbour on them;
        on three or more it stays. A vertex on one hard edge, or on none,
        moves as with no hard edge. None (or none given): every edge soft,
        today's pass.

    Returns
    -------
    tuple
        (new_points, new_indices, new_counts) for the subdivided mesh.
        Edge ``e`` of ``e2v`` is cut at point ``V + e``, so a hard edge
        ``(a, b)`` becomes ``(a, V + e)`` and ``(V + e, b)``.
    """
    from cgmath.geometry.utils._numba._subdivide import (
        _compute_edge_midpoints,
        _compute_edge_points,
        _compute_face_points,
        _compute_vertex_points,
        _compute_vertex_points_keep_borders,
        _rebuild_subdivision_topology,
        _sharpen_vertex_points,
    )

    points = np.asarray(points, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int32)
    f2v    = np.asarray(f2v,    dtype=np.int32)
    f2e    = np.asarray(f2e,    dtype=np.int32)
    e2v    = np.asarray(e2v,    dtype=np.int32)

    # the kernels read two faces an edge and a row a point, unchecked
    e2f = _padded_table(e2f, columns=2)
    v2f = _padded_table(v2f, rows=points.shape[0])
    v2e = _padded_table(v2e, rows=points.shape[0])

    face_points    = _compute_face_points(points, f2v)
    edge_midpoints = _compute_edge_midpoints(points, e2v)

    if keep_edges:
        edge_points = edge_midpoints
    else:
        edge_points = _compute_edge_points(edge_midpoints, face_points, e2f)

    if keep_edges:
        vertex_points = points.copy()
    elif keep_borders:
        if border_verts is None:
            edge_valence = np.sum(v2e >= 0, axis=1)
            face_valence = np.sum(v2f >= 0, axis=1)
            border_verts = edge_valence != face_valence

        vertex_points = _compute_vertex_points_keep_borders(
            points, face_points, edge_midpoints, v2f, v2e, e2f, border_verts
        )
    else:
        vertex_points = _compute_vertex_points(
            points, face_points, edge_midpoints, v2f, v2e, e2f
        )

    # the hard edges take the open border's rules; keep_edges already gives
    # every edge its middle and every vertex its place
    if hard_edges is not None and not keep_edges:
        hard                                         = np.zeros(e2v.shape[0], dtype=np.bool_)
        hard[np.asarray(hard_edges, dtype=np.int64)] = True
        if hard.any():
            edge_points = np.where(hard[:, None], edge_midpoints, edge_points)
            fixed       = np.zeros(points.shape[0], dtype=np.bool_)
            if keep_borders:
                fixed = np.asarray(border_verts, dtype=np.bool_)
            _sharpen_vertex_points(points, vertex_points, v2e, e2v, e2f, hard, fixed)

    new_points  = np.concatenate([vertex_points, edge_points, face_points])

    n_verts     = vertex_points.shape[0]
    n_edges     = edge_points.shape[0]
    edge_offset = n_verts
    face_offset = n_verts + n_edges

    new_indices, new_counts = _rebuild_subdivision_topology(
        counts, f2v, f2e, e2v, edge_offset, face_offset
    )

    return new_points, new_indices, new_counts


# weights, positive, negative, center, max_inf
def balance_center_weights(
    weights:  np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    center:   np.ndarray,
    max_inf:  int,
):
    """balances the weights of a center vertices up to max_inf"""
    from cgmath.geometry.utils._numba._blur import _balance_center_weights

    weights  = np.asarray(weights,  dtype=np.float64)
    positive = np.asarray(positive, dtype=np.int32)
    negative = np.asarray(negative, dtype=np.int32)
    center   = np.asarray(center,   dtype=np.int32)
    max_inf  = int(max_inf)

    return _balance_center_weights(weights, positive, negative, center, max_inf)


#  ----------------------------------- BLUR ----------------------------------- #
def inpaint(
    indices:       np.ndarray,
    weights:       np.ndarray,
    neighbors:     np.ndarray,
    iterations:    int        | np.ndarray = 9,
    receptions:    float      | np.ndarray = 0.5,
    contributions: float      | np.ndarray = 1.0,
):
    """a blur algorithm with default values tuned to match Maya's delta mush"""

    # indices        1d array of indices to inpaint
    # weights:       2d array of skin weights
    # neighbors:     neighborhood matrix
    # iteration:     per vertex iteration count, if count <= 0 ---> stop blurring this vertex
    # receptions:    multiplyer to the sum of neighberhood weights applied to a target vertex
    # contributions: how much this vertex contributes to the sum calculation (experimental)
    from cgmath.geometry.utils._numba._blur import _inpaint

    if isinstance(iterations, numbers.Real):
        iterations = np.ones(weights.shape[0], dtype=np.int32) * iterations
    else:
        iterations = np.array(iterations, dtype=np.int32)

    if isinstance(receptions, numbers.Real):
        receptions = np.ones(weights.shape[0]) * receptions

    if isinstance(contributions, numbers.Real):
        contributions = np.ones(weights.shape[0]) * contributions

    weights                  = np.asarray(weights,   dtype=np.float64)
    indices                  = np.asarray(indices,   dtype=np.int32)
    neighbors                = np.asarray(neighbors, dtype=np.int32)
    inpaint_indices          = np.ones(weights.shape[0], dtype=np.int32)
    inpaint_indices[indices] = 0

    return _inpaint(
        inpaint_indices, weights, neighbors, iterations, receptions, contributions
    )


def blur(
    weights:       np.ndarray,
    neighbors:     np.ndarray,
    iterations:    int        | np.ndarray = 9,
    receptions:    float      | np.ndarray = 0.5,
    contributions: float      | np.ndarray = 1.0,
):
    """a blur algorithm with default values tuned to match Maya's delta mush"""

    # weights:       2d array of weights to be blurred
    # neighbors:     neighborhood matrix
    # iteration:     per vertex iteration count, if count <= 0 ---> stop blurring this vertex
    # receptions:    multiplyer to the sum of neighberhood weights applied to a target vertex
    # contributions: how much this vertex contributes to the sum calculation (experimental)
    from cgmath.geometry.utils._numba._blur import _blur

    neighbors = np.asarray(neighbors, dtype=np.int32)

    if isinstance(iterations, numbers.Real):
        iterations = np.ones(weights.shape[0], dtype=np.int32) * iterations
    else:
        iterations = np.array(iterations, dtype=np.int32)

    if isinstance(receptions, numbers.Real):
        receptions = np.ones(weights.shape[0]) * receptions

    if isinstance(contributions, numbers.Real):
        contributions = np.ones(weights.shape[0]) * contributions

    # if the weights is 1d array
    if weights.ndim == 1:
        return _blur(
            weights[:, None], neighbors, iterations, receptions, contributions
        ).ravel()

    return _blur(weights, neighbors, iterations, receptions, contributions)


# -------------------------------- DELTA MUSH -------------------------------- #


def encode_local_deltas(
    rest_points:   np.ndarray,
    smooth_points: np.ndarray,
    neighbors:     np.ndarray,
) -> np.ndarray:
    """Encode each rest vertex displacement in its smoothed local tangent frame.

    For every vertex builds an orthonormal frame ``(T, B, N)`` from the
    smoothed neighbour offsets, then projects ``rest - smooth`` into it.

    Args:
        rest_points: ``(N, 3)`` rest positions.
        smooth_points: ``(N, 3)`` smoothed rest positions.
        neighbors: ``(N, K)`` int32 neighbour matrix with ``-1`` padding.

    Returns:
        ``(N, 3)`` per-vertex local-frame deltas.
    """
    from cgmath.geometry.utils._numba._delta_mush import _encode_local_deltas

    rest_points   = np.ascontiguousarray(np.asarray(rest_points, dtype=np.float64))
    smooth_points = np.ascontiguousarray(np.asarray(smooth_points, dtype=np.float64))
    neighbors     = np.ascontiguousarray(np.asarray(neighbors, dtype=np.int32))

    out = np.empty_like(rest_points)
    _encode_local_deltas(rest_points, smooth_points, neighbors, out)
    return out


def decode_local_deltas(
    smooth_points: np.ndarray,
    neighbors:     np.ndarray,
    deltas:        np.ndarray,
) -> np.ndarray:
    """Reconstruct world positions by re-applying stored local deltas.

    Inverse of :func:`encode_local_deltas`. Rebuilds the local tangent
    frame from ``smooth_points`` and applies the stored local delta.

    Args:
        smooth_points: ``(N, 3)`` smoothed deformed positions.
        neighbors: ``(N, K)`` int32 neighbour matrix with ``-1`` padding.
        deltas: ``(N, 3)`` local-frame deltas from :func:`encode_local_deltas`.

    Returns:
        ``(N, 3)`` reconstructed world-space positions.
    """
    from cgmath.geometry.utils._numba._delta_mush import _decode_local_deltas

    smooth_points = np.ascontiguousarray(np.asarray(smooth_points, dtype=np.float64))
    neighbors     = np.ascontiguousarray(np.asarray(neighbors, dtype=np.int32))
    deltas        = np.ascontiguousarray(np.asarray(deltas, dtype=np.float64))

    out = np.empty_like(smooth_points)
    _decode_local_deltas(smooth_points, neighbors, deltas, out)
    return out


def blend_deltas(
    base_points:      np.ndarray,
    deltamush_points: np.ndarray,
    weight:           float,
) -> np.ndarray:
    """Linear blend ``base + weight * (deltamush - base)`` per vertex.

    Args:
        base_points: ``(N, 3)`` original (unfiltered) deformed positions.
        deltamush_points: ``(N, 3)`` reconstructed delta-mushed positions.
        weight: Mush weight in ``[0, 1]``.  ``0`` returns the smoothed
            mesh, ``1`` returns the fully reconstructed mesh.

    Returns:
        ``(N, 3)`` blended positions.
    """
    from cgmath.geometry.utils._numba._delta_mush import _blend_deltas

    base_points = np.ascontiguousarray(np.asarray(base_points, dtype=np.float64))
    deltamush_points = np.ascontiguousarray(
        np.asarray(deltamush_points, dtype=np.float64)
    )

    out = np.empty_like(base_points)
    _blend_deltas(base_points, deltamush_points, float(weight), out)
    return out


# ----------------------- alternative-frame wrappers ------------------------ #


def encode_local_deltas_tbn(
    rest_points:   np.ndarray,
    smooth_points: np.ndarray,
    first_nbrs:    np.ndarray,
) -> np.ndarray:
    """Encode rest displacement in each vertex's first-face TBN frame.

    Builds the per-vertex orthonormal frame ``(T, B, N)`` from the
    smoothed neighbour offsets to the *next* and *previous* vertex of the
    vertex's first face (``cross(next_off, prev_off)`` for ``N``).  This
    deterministic single-frame choice matches Maya's ``deltaMush`` output
    far more closely than the averaged-Laplacian normal of
    :func:`encode_local_deltas`.

    Args:
        rest_points: ``(N, 3)`` rest positions.
        smooth_points: ``(N, 3)`` smoothed rest positions.
        first_nbrs: ``(N, 2)`` int32 ``[next, prev]`` from each vertex's
            first face.  ``-1`` means "no usable face" and the world delta
            is stored verbatim.

    Returns:
        ``(N, 3)`` per-vertex local-frame deltas.
    """
    from cgmath.geometry.utils._numba._delta_mush import _encode_local_deltas_tbn

    rest_points   = np.ascontiguousarray(np.asarray(rest_points, dtype=np.float64))
    smooth_points = np.ascontiguousarray(np.asarray(smooth_points, dtype=np.float64))
    first_nbrs    = np.ascontiguousarray(np.asarray(first_nbrs, dtype=np.int32))

    out = np.empty_like(rest_points)
    _encode_local_deltas_tbn(rest_points, smooth_points, first_nbrs, out)
    return out


def decode_local_deltas_tbn(
    smooth_points: np.ndarray,
    first_nbrs:    np.ndarray,
    deltas:        np.ndarray,
) -> np.ndarray:
    """Reconstruct world positions using first-face TBN frames.

    Inverse of :func:`encode_local_deltas_tbn`.  See its docstring for the
    frame definition.

    Args:
        smooth_points: ``(N, 3)`` smoothed deformed positions.
        first_nbrs: ``(N, 2)`` int32 ``[next, prev]`` per vertex.
        deltas: ``(N, 3)`` local-frame deltas from
            :func:`encode_local_deltas_tbn`.

    Returns:
        ``(N, 3)`` reconstructed world-space positions.
    """
    from cgmath.geometry.utils._numba._delta_mush import _decode_local_deltas_tbn

    smooth_points = np.ascontiguousarray(np.asarray(smooth_points, dtype=np.float64))
    first_nbrs    = np.ascontiguousarray(np.asarray(first_nbrs, dtype=np.int32))
    deltas        = np.ascontiguousarray(np.asarray(deltas, dtype=np.float64))

    out = np.empty_like(smooth_points)
    _decode_local_deltas_tbn(smooth_points, first_nbrs, deltas, out)
    return out


def decode_world_deltas_procrustes(
    smooth_rest:  np.ndarray,
    smooth_def:   np.ndarray,
    neighbors:    np.ndarray,
    world_deltas: np.ndarray,
) -> np.ndarray:
    """Apply per-vertex Procrustes (SVD) rotation to world-space deltas.

    For each vertex, computes the optimal rigid rotation that maps its
    smoothed-rest neighbour offsets onto the smoothed-deformed offsets
    (cross-covariance polar decomposition), then applies that rotation to
    the cached world-space rest delta.

    Args:
        smooth_rest: ``(N, 3)`` smoothed rest positions (cached at bind).
        smooth_def: ``(N, 3)`` smoothed deformed positions.
        neighbors: ``(N, K)`` int32 neighbour matrix with ``-1`` padding.
        world_deltas: ``(N, 3)`` cached ``rest - smooth_rest`` offsets.

    Returns:
        ``(N, 3)`` reconstructed world-space positions.
    """
    from cgmath.geometry.utils._numba._delta_mush import (
        _decode_world_deltas_procrustes,
    )

    smooth_rest  = np.ascontiguousarray(np.asarray(smooth_rest, dtype=np.float64))
    smooth_def   = np.ascontiguousarray(np.asarray(smooth_def, dtype=np.float64))
    neighbors    = np.ascontiguousarray(np.asarray(neighbors, dtype=np.int32))
    world_deltas = np.ascontiguousarray(np.asarray(world_deltas, dtype=np.float64))

    out = np.empty_like(smooth_rest)
    _decode_world_deltas_procrustes(
        smooth_rest, smooth_def, neighbors, world_deltas, out
    )
    return out


def ddm_precompute(
    smooth_points: np.ndarray,
    neighbors:     np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute weighted neighbour offsets for the DDM apply step.

    Used during ``DeltaMushData.bind`` when ``method='DDM'``.

    Args:
        smooth_points: ``(N, 3)`` smoothed rest positions.
        neighbors: ``(N, K)`` int32 neighbour matrix with ``-1`` padding.

    Returns:
        Tuple ``(rest_offsets, rest_weights)`` where ``rest_offsets`` is
        ``(N, K, 3)`` and ``rest_weights`` is ``(N, K)``.  Both are zero
        in padded slots.
    """
    from cgmath.geometry.utils._numba._delta_mush import _ddm_precompute

    smooth_points = np.ascontiguousarray(np.asarray(smooth_points, dtype=np.float64))
    neighbors     = np.ascontiguousarray(np.asarray(neighbors, dtype=np.int32))

    n, k = neighbors.shape
    out_offsets = np.zeros((n, k, 3), dtype=np.float64)
    out_weights = np.zeros((n, k), dtype=np.float64)
    _ddm_precompute(smooth_points, neighbors, out_offsets, out_weights)
    return out_offsets, out_weights


def decode_world_deltas_ddm(
    smooth_def:   np.ndarray,
    neighbors:    np.ndarray,
    rest_offsets: np.ndarray,
    rest_weights: np.ndarray,
    world_deltas: np.ndarray,
) -> np.ndarray:
    """Apply Direct-Delta-Mush per-vertex rotation to world-space deltas.

    Like :func:`decode_world_deltas_procrustes` but uses precomputed
    smoothed-rest neighbour offsets and length-based weights to stabilise
    the local rotation against irregular topology (Le & Lewis 2019).

    Args:
        smooth_def: ``(N, 3)`` smoothed deformed positions.
        neighbors: ``(N, K)`` int32 neighbour matrix with ``-1`` padding.
        rest_offsets: ``(N, K, 3)`` cached offsets (from
            :func:`ddm_precompute`).
        rest_weights: ``(N, K)`` cached weights.
        world_deltas: ``(N, 3)`` cached ``rest - smooth_rest`` offsets.

    Returns:
        ``(N, 3)`` reconstructed world-space positions.
    """
    from cgmath.geometry.utils._numba._delta_mush import _decode_world_deltas_ddm

    smooth_def   = np.ascontiguousarray(np.asarray(smooth_def, dtype=np.float64))
    neighbors    = np.ascontiguousarray(np.asarray(neighbors, dtype=np.int32))
    rest_offsets = np.ascontiguousarray(np.asarray(rest_offsets, dtype=np.float64))
    rest_weights = np.ascontiguousarray(np.asarray(rest_weights, dtype=np.float64))
    world_deltas = np.ascontiguousarray(np.asarray(world_deltas, dtype=np.float64))

    out = np.empty_like(smooth_def)
    _decode_world_deltas_ddm(
        smooth_def, neighbors, rest_offsets, rest_weights, world_deltas, out
    )
    return out


def batch_procrustes_rotations(
    H:        np.ndarray,
    max_iter: int        = 20,
) -> np.ndarray:
    """Per-cluster polar-decomposition rotations from covariance matrices.

    Drop-in replacement for the SVD step in batch Procrustes problems.
    Given the batch of 3x3 covariance matrices ``H = vectors1.T @ vectors0``
    returns the rotation factors of each ``H``.

    Args:
        H: ``(B, 3, 3)`` per-cluster covariance matrices.
        max_iter: Newton iteration cap (typically 12-20 is plenty).

    Returns:
        ``(B, 3, 3)`` rotation matrices.
    """
    from cgmath.geometry.utils._numba._delta_mush import _batch_procrustes_rotations

    H   = np.ascontiguousarray(np.asarray(H, dtype=np.float64))
    out = np.empty_like(H)
    _batch_procrustes_rotations(H, out, int(max_iter))
    return out


# ------------------------------ RASTERIZATION ------------------------------- #

# the kernels of composite_sprite and composite_sprite_aa, imported on their
# first call rather than at each: the draws call them per face, edge or
# point, and with PySide loaded (Maya) shiboken wraps every import statement,
# which then costs more than the kernel
_composite_sprite_kernel    = None
_composite_sprite_aa_kernel = None


def _items(items, ndim: int, name: str) -> np.ndarray:
    """
    the items composite_polygons, composite_lines or composite_sprites draws,
    one per row, as the contiguous int64 their kernels take. They must have
    ndim dimensions: any other shape raises here, naming the shape given (a
    number's is ()), so that the colours are never blamed for it
    """
    items = np.asarray(items, dtype=np.int64)
    if items.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, not shape {items.shape}")
    return np.ascontiguousarray(items)


def _row_colors(colors, count: int) -> np.ndarray:
    """
    colours as composite_polygons, composite_lines and composite_sprites take
    them: a row of 3 values or more for each of count items, as contiguous
    uint8. Their kernels read 3 values from row i for item i, unchecked: a
    shorter row, or a missing one, raises here instead of being read past.
    The shape checked is that of the array numpy makes of colors, which the
    kernels get, not an object's own .shape. It is checked before the
    conversion to uint8, so that a short colour of values past 255 gets this
    error too, not numpy's
    """
    shape = np.asarray(colors).shape
    if len(shape) != 2 or shape[1] < 3 or shape[0] < count:
        raise ValueError(
            f"colors must hold a row of 3 values or more (RGB) for each of the "
            f"{count} items, not shape {shape}"
        )
    return np.ascontiguousarray(colors, dtype=np.uint8)


def composite_sprite(
    sprite: np.ndarray,
    buffer: np.ndarray,
    mask:   np.ndarray | None                 = None,
    offset: np.ndarray | tuple[int, int]      = (0, 0),
    color:  np.ndarray | tuple[int, int, int] = (255, 255, 255),
):
    """composites a sprite to a buffer with offset and computes the overlap to a mask

    color is one colour of 3 values or more, of which the first 3 (RGB) are
    drawn; any other shape raises ValueError
    """
    global _composite_sprite_kernel
    if _composite_sprite_kernel is None:
        from cgmath.geometry.utils._numba._rasterize import (
            _composite_sprite as _composite_sprite_kernel,
        )

    # the kernel reads 3 values of the colour, unchecked: a shorter colour
    # would be read past, so it raises here, as does any other shape. The
    # shape checked is that of the array numpy makes of the colour, which
    # the kernel gets, not an object's own .shape. It is checked before the
    # conversion to uint8, so that a short colour of values past 255 gets
    # this error too, not numpy's
    shape = np.asarray(color).shape
    if len(shape) != 1 or shape[0] < 3:
        raise ValueError(
            f"color must be one colour of 3 values or more (RGB), not shape {shape}"
        )

    sprite = np.asarray(sprite, dtype=np.uint8)
    buffer = np.asarray(buffer, dtype=np.uint8)
    offset = np.asarray(offset, dtype=np.int32)
    color  = np.asarray(color,  dtype=np.uint8)

    # no mask, no overlap to count: the kernel skips the test. The draws
    # composite a sprite per face, edge or point, and a zeroed mask the size
    # of the buffer made for each took most of their time
    if mask is not None:
        mask = np.asarray(mask, dtype=np.uint8)

    return _composite_sprite_kernel(sprite, buffer, mask, offset, color)


def composite_sprite_aa(sprite: np.ndarray, buffer: np.ndarray):
    """composites an antialiased sprite to anothert sprite buffer"""
    global _composite_sprite_aa_kernel
    if _composite_sprite_aa_kernel is None:
        from cgmath.geometry.utils._numba._rasterize import (
            _composite_sprite_aa as _composite_sprite_aa_kernel,
        )

    sprite = np.asarray(sprite, dtype=np.uint8)
    buffer = np.asarray(buffer, dtype=np.uint8)

    _composite_sprite_aa_kernel(sprite, buffer)


def composite_polygons(
    points:         np.ndarray,
    vertex_indices: np.ndarray,
    holes:          tuple      | None,
    buffer:         np.ndarray,
    mask:           np.ndarray | None,
    colors:         np.ndarray,
    indices:        np.ndarray,
    counts:         np.ndarray,
    overlaps:       np.ndarray,
    ratios:         np.ndarray,
    antialias:      bool              = False,
) -> None:
    """
    draws polygons in one numba call: each is filled as cv2.fillPoly fills it
    with LINE_8 in a sprite the size of its bounding box, with antialias
    outlined as cv2.polylines outlines it with LINE_AA and blended as
    composite_sprite_aa blends, then composited as composite_sprite
    composites it, in order

    points: (N, 2) pixel positions. vertex_indices: (F, M) the points of each
    polygon, -1 for none; a polygon of fewer than 3 draws nothing. holes: None,
    or (slot, slot_contours, contour_starts, contour_vertices), the contours of
    the polygons with holes (see _composite_polygons). colors: (F, 3+), row
    i of 3 values or more (RGB) for polygon i; fewer rows, rows of fewer
    values, or vertex_indices of other than 2 dimensions raise ValueError.
    Polygon i writes its pixel count, overlap and overlap ratio at
    indices[i] of counts, overlaps and ratios
    """
    from cgmath.geometry.utils._numba._rasterize import _composite_polygons

    vertex_indices = _items(vertex_indices, 2, "vertex_indices")
    colors         = _row_colors(colors, vertex_indices.shape[0])
    if holes is None:
        holes = (
            np.full(vertex_indices.shape[0], -1, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )

    _composite_polygons(
        np.ascontiguousarray(points, dtype=np.int64),
        vertex_indices,
        *[np.ascontiguousarray(a, dtype=np.int64) for a in holes],
        True if antialias else None,
        buffer,
        None if mask is None else np.asarray(mask, dtype=np.uint8),
        colors,
        np.ascontiguousarray(indices, dtype=np.int64),
        counts,
        overlaps,
        ratios,
    )


def composite_lines(
    edges:     np.ndarray,
    buffer:    np.ndarray,
    mask:      np.ndarray | None,
    colors:    np.ndarray,
    indices:   np.ndarray,
    counts:    np.ndarray,
    overlaps:  np.ndarray,
    ratios:    np.ndarray,
    thickness: int               = 1,
    antialias: bool              = False,
) -> None:
    """
    draws lines in one numba call: each is drawn as cv2.line draws it with
    thickness (1 to 32767) and LINE_8, or LINE_AA with antialias, in a sprite
    the size of its bounding box grown by thickness - 1 on each side, then
    composited as composite_sprite composites it, in order

    edges: (E, 2, 2) the pixel positions of the two ends of each line,
    edges of other than 3 dimensions raising ValueError; the other arguments
    are as composite_polygons takes them
    """
    from cgmath.geometry.utils._numba._rasterize import _composite_lines

    # numba compiles a kernel per kind of line: thin LINE_8 (None, None),
    # thin LINE_AA (None, True), thick (thickness, antialias)
    thickness = _line_thickness(thickness)
    if thickness == 1:
        kind = (None, True if antialias else None)
    else:
        kind = (thickness, bool(antialias))

    edges  = _items(edges, 3, "edges")
    colors = _row_colors(colors, edges.shape[0])

    _composite_lines(
        edges,
        *kind,
        buffer,
        None if mask is None else np.asarray(mask, dtype=np.uint8),
        colors,
        np.ascontiguousarray(indices, dtype=np.int64),
        counts,
        overlaps,
        ratios,
    )


def composite_sprites(
    sprite:   np.ndarray,
    offsets:  np.ndarray,
    buffer:   np.ndarray,
    mask:     np.ndarray | None,
    colors:   np.ndarray,
    indices:  np.ndarray,
    counts:   np.ndarray,
    overlaps: np.ndarray,
    ratios:   np.ndarray,
) -> None:
    """
    composites one sprite at each of offsets (P, 2) as composite_sprite does,
    in order, in one numba call, offsets of other than 2 dimensions raising
    ValueError; the other arguments are as composite_polygons takes them
    """
    from cgmath.geometry.utils._numba._rasterize import _composite_sprites

    offsets = _items(offsets, 2, "offsets")
    colors  = _row_colors(colors, offsets.shape[0])

    _composite_sprites(
        np.ascontiguousarray(sprite, dtype=np.uint8),
        offsets,
        buffer,
        None if mask is None else np.asarray(mask, dtype=np.uint8),
        colors,
        np.ascontiguousarray(indices, dtype=np.int64),
        counts,
        overlaps,
        ratios,
    )


# The raster functions below draw one shape in 255 into a sprite (a 2D uint8
# array, written in place) as OpenCV 5.0 draws it, pixel for pixel, in numba:
# UVData's per-item draws use them where they called cv2.


def _raster_sprite(sprite: np.ndarray) -> np.ndarray:
    """the sprite a raster function draws into: a writable 2D uint8 array"""
    if (
        not isinstance(sprite, np.ndarray)
        or sprite.dtype != np.uint8
        or sprite.ndim != 2
        or not sprite.flags.writeable
    ):
        raise ValueError("the sprite must be a writable 2D uint8 numpy array")
    return sprite


def _raster_int(value, name: str) -> int:
    """an integer argument as cv2 takes one: not a bool, not a float"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}")
    return int(value)


def _line_thickness(thickness) -> int:
    """a line thickness as cv2.line takes it: an integer from 1 to 32767"""
    thickness = _raster_int(thickness, "thickness")
    if not 1 <= thickness <= 32767:
        raise ValueError(f"thickness must be from 1 to 32767, not {thickness}")
    return thickness


def _raster_points(points, sprite: np.ndarray) -> np.ndarray:
    """integer points as (N, 2) int64, each in the sprite"""
    points = np.asarray(points)
    if points.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if points.dtype.kind not in "iu":
        raise TypeError(f"points must be integers, not {points.dtype}")

    points = np.ascontiguousarray(points.reshape(-1, 2), dtype=np.int64)
    if (
        points.min() < 0
        or points[:, 0].max() >= sprite.shape[1]
        or points[:, 1].max() >= sprite.shape[0]
    ):
        raise ValueError("every point must lie in the sprite")
    return points


def raster_polygon(sprite: np.ndarray, contours) -> None:
    """
    fills contours (each (N, 2) integer points, every point in the sprite)
    as cv2.fillPoly(sprite, contours, 255) fills them: LINE_8, even-odd. A
    contour without points raises ValueError, as cv2 raised its error
    """
    from cgmath.geometry.utils._numba._rasterize import _cv_fill_poly

    sprite   = _raster_sprite(sprite)
    contours = [_raster_points(c, sprite) for c in contours]
    if any(c.shape[0] == 0 for c in contours):
        raise ValueError("a contour has no points")
    if not contours:
        return

    starts     = np.zeros(len(contours) + 1, dtype=np.int64)
    starts[1:] = np.cumsum([c.shape[0] for c in contours])
    points     = np.concatenate(contours)
    n          = points.shape[0]
    _cv_fill_poly(
        sprite,
        np.ascontiguousarray(points[:, 0]),
        np.ascontiguousarray(points[:, 1]),
        starts,
        len(contours),
        *[np.empty(n, dtype=np.int64) for _ in range(4)],
        np.empty(n + 1, dtype=np.int64),
        np.empty(n, dtype=np.int64),
    )


def raster_polyline(sprite: np.ndarray, contour, antialias: bool = True) -> None:
    """
    outlines a closed contour ((N, 2) integer points, every point in the
    sprite) as cv2.polylines(sprite, [contour], True, 255, 1, LINE_AA if
    antialias else LINE_8) outlines it
    """
    from cgmath.geometry.utils._numba._rasterize import _cv_polyline

    sprite  = _raster_sprite(sprite)
    contour = _raster_points(contour, sprite)
    _cv_polyline(
        sprite,
        np.ascontiguousarray(contour[:, 0]),
        np.ascontiguousarray(contour[:, 1]),
        contour.shape[0],
        bool(antialias),
    )


def raster_line(sprite: np.ndarray, start, end, thickness: int = 1, antialias: bool = False) -> None:
    """
    draws a line as cv2.line(sprite, start, end, 255, thickness, LINE_AA if
    antialias else LINE_8) draws it: integer ends, both in the sprite (pad
    the sprite by thickness - 1 around a thick line), thickness an integer
    from 1 to 32767 as cv2 takes it
    """
    from cgmath.geometry.utils._numba._rasterize import _cv_any_line

    thickness = _line_thickness(thickness)
    sprite    = _raster_sprite(sprite)
    ends      = _raster_points([start, end], sprite)
    _cv_any_line(sprite, ends[0, 0], ends[0, 1], ends[1, 0], ends[1, 1], thickness, bool(antialias))


def raster_circle(sprite: np.ndarray, center, radius: int, antialias: bool = False) -> None:
    """
    fills a circle as cv2.circle(sprite, center, radius, 255, -1, LINE_AA if
    antialias else LINE_8) fills it: integer centre, anywhere, and radius,
    0 or more
    """
    from cgmath.geometry.utils._numba._rasterize import _cv_circle

    sprite = _raster_sprite(sprite)
    cx, cy = (_raster_int(v, "the centre") for v in center)
    radius = _raster_int(radius, "radius")
    if radius < 0:
        raise ValueError(f"radius must be 0 or more, not {radius}")
    _cv_circle(sprite, cx, cy, radius, bool(antialias))


def compare_normals(normal_a, normal_b):
    """Optimized: uses parallel Numba kernel for angle computation."""
    from cgmath.geometry.utils._numba._main import compare_normals_fast

    return compare_normals_fast(normal_a, normal_b)


def vector_angle_difference(vector_a, vector_b):
    """Optimized: uses parallel Numba kernel for angle computation."""
    from cgmath.geometry.utils._numba._main import vector_angle_difference_fast

    return vector_angle_difference_fast(vector_a, vector_b)


# ---------------------------------- Raycast --------------------------------- #


def bilinear_raycast(points, geometry, origins, directions, twosided=True, bvh=None):
    """Forward-only ray-mesh intersection on bilinear patches.

    Returns (t, uv, face_indices) for the closest forward hit per ray.
    When twosided=False, back-face hits are rejected.

    Args:
        bvh: optional pre-built ``BVHData`` (see
            ``cgmath.geometry.utils._numba._bvh``).  When supplied, the
            BVH-accelerated kernel is used instead of the per-face linear
            scan - typically 10-30x faster on meshes with thousands of
            faces.  When ``None``, the linear-scan kernel is used.
    """
    from cgmath.geometry.utils._numba._bilinear import (
        _compute_face_aabbs,
        _intersect_mesh_parallel,
        _intersect_mesh_parallel_bvh,
    )

    points     = np.ascontiguousarray(points, dtype=np.float64)
    geometry   = np.asarray(geometry, dtype=np.int32)
    origins    = np.ascontiguousarray(origins, dtype=np.float64)
    directions = np.ascontiguousarray(directions, dtype=np.float64)

    # pad geometry to 4-wide if needed
    if geometry.shape[1] > 4:
        raise ValueError("ngons detected")
    elif geometry.shape[1] < 4:
        buffer                         = np.full((geometry.shape[0], 4), -1, dtype=np.int32)
        buffer[:, : geometry.shape[1]] = geometry
        geometry                       = buffer

    # normalize directions
    d_norms    = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / d_norms

    if bvh is not None:
        return _intersect_mesh_parallel_bvh(
            geometry,
            points,
            bvh.node_aabb_min,
            bvh.node_aabb_max,
            bvh.node_left,
            bvh.node_right,
            bvh.node_first,
            bvh.node_count,
            bvh.face_perm,
            origins,
            directions,
            twosided,
        )

    aabb_min, aabb_max = _compute_face_aabbs(geometry, points)
    return _intersect_mesh_parallel(
        geometry, points, aabb_min, aabb_max, origins, directions, twosided
    )


def bezier_raycast(
    points, geometry, normals, origins, directions, twosided=True, bvh=None, method="bezier"
):
    """Forward-only ray-mesh intersection on bicubic Bezier patches (PN Quads).

    When normals are provided, constructs PN Quad bicubic Bezier patches
    for higher accuracy on smooth meshes. Normals should be per-vertex
    unit normals of shape (num_points, 3), or the 12 normals a face of
    patches folded along hard edges, (num_faces, 12, 3) (see
    bezier_evaluate).

    Returns (t, uv, face_indices) for the closest forward hit per ray.
    When twosided=False, back-face hits are rejected.

    Args:
        bvh: optional pre-built ``BVHData`` over the bicubic Bezier
            control-point AABBs.  When supplied, the BVH-accelerated
            kernel is used instead of the per-face linear scan.  When
            ``None``, the linear-scan kernel is used.  Note: the BVH
            must be built over the **control point AABBs**, not the
            input vertex AABBs - see :func:`MeshData.bvh_bezier`.
        method: "bezier", or "gregory" for the faces' Gregory patches,
            whose BVH is :func:`MeshData.bvh_gregory`'s.
    """
    from cgmath.geometry.utils._numba._bilinear import (
        _compute_bezier_face_aabbs,
        _intersect_bezier_mesh_parallel,
        _intersect_bezier_mesh_parallel_bvh,
    )

    points     = np.ascontiguousarray(points, dtype=np.float64)
    geometry   = np.asarray(geometry, dtype=np.int32)
    normals    = np.ascontiguousarray(normals,    dtype=np.float64)
    origins    = np.ascontiguousarray(origins,    dtype=np.float64)
    directions = np.ascontiguousarray(directions, dtype=np.float64)

    # pad geometry to 4-wide if needed
    if geometry.shape[1] > 4:
        raise ValueError("ngons detected")
    elif geometry.shape[1] < 4:
        buffer                         = np.full((geometry.shape[0], 4), -1, dtype=np.int32)
        buffer[:, : geometry.shape[1]] = geometry
        geometry                       = buffer

    # normalize directions
    d_norms    = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / d_norms

    control_points = _patch_control_points(geometry, points, normals, _gregory(method))

    if bvh is not None:
        return _intersect_bezier_mesh_parallel_bvh(
            control_points,
            bvh.node_aabb_min,
            bvh.node_aabb_max,
            bvh.node_left,
            bvh.node_right,
            bvh.node_first,
            bvh.node_count,
            bvh.face_perm,
            origins,
            directions,
            twosided,
        )

    aabb_min, aabb_max = _compute_bezier_face_aabbs(control_points)
    return _intersect_bezier_mesh_parallel(
        control_points, aabb_min, aabb_max, origins, directions, twosided
    )


# ---------------------------- Free-Form Deformation ------------------------- #


def get_cell_corners(lattice: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Gather 8 corners of each hex cell from a structured lattice.

    Args:
        lattice: (lx, ly, lz, 3) control point grid.
        cells:   (N, 3) integer cell indices (i, j, k).

    Returns:
        (N, 8, 3) corner positions.
        Corner order: (0,0,0) (1,0,0) (0,1,0) (1,1,0)
                      (0,0,1) (1,0,1) (0,1,1) (1,1,1)
    """
    i, j, k = cells[:, 0], cells[:, 1], cells[:, 2]
    return np.stack(
        [
            lattice[i, j, k],
            lattice[i + 1, j, k],
            lattice[i, j + 1, k],
            lattice[i + 1, j + 1, k],
            lattice[i, j, k + 1],
            lattice[i + 1, j, k + 1],
            lattice[i, j + 1, k + 1],
            lattice[i + 1, j + 1, k + 1],
        ],
        axis=1,
    )


def trilinear(uvw: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Forward trilinear interpolation.

    Args:
        uvw:     (N, 3) parametric coordinates.
        corners: (N, 8, 3) cell corner positions.

    Returns:
        (N, 3) interpolated positions.
    """
    u, v, w = uvw[:, 0:1], uvw[:, 1:2], uvw[:, 2:3]
    c00 = corners[:, 0] * (1 - u) + corners[:, 1] * u
    c01 = corners[:, 2] * (1 - u) + corners[:, 3] * u
    c10 = corners[:, 4] * (1 - u) + corners[:, 5] * u
    c11 = corners[:, 6] * (1 - u) + corners[:, 7] * u
    c0  = c00 * (1 - v) + c01 * v
    c1  = c10 * (1 - v) + c11 * v
    return c0 * (1 - w) + c1 * w


def trilinear_jacobian(uvw: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Jacobian of the trilinear mapping dP/d(uvw).

    Args:
        uvw:     (N, 3) parametric coordinates.
        corners: (N, 8, 3) cell corner positions.

    Returns:
        (N, 3, 3) Jacobian matrices where J[n, i, j] = dP_i / d_uvw_j.
    """
    u, v, w = uvw[:, 0], uvw[:, 1], uvw[:, 2]

    dN_du = np.stack(
        [
            -(1 - v) * (1 - w),
            (1 - v) * (1 - w),
            -v * (1 - w),
            v * (1 - w),
            -(1 - v) * w,
            (1 - v) * w,
            -v * w,
            v * w,
        ],
        axis=-1,
    )

    dN_dv = np.stack(
        [
            -(1 - u) * (1 - w),
            -u * (1 - w),
            (1 - u) * (1 - w),
            u * (1 - w),
            -(1 - u) * w,
            -u * w,
            (1 - u) * w,
            u * w,
        ],
        axis=-1,
    )

    dN_dw = np.stack(
        [
            -(1 - u) * (1 - v),
            -u * (1 - v),
            -(1 - u) * v,
            -u * v,
            (1 - u) * (1 - v),
            u * (1 - v),
            (1 - u) * v,
            u * v,
        ],
        axis=-1,
    )

    J          = np.empty((len(u), 3, 3))
    J[:, :, 0] = np.einsum("ni,nij->nj", dN_du, corners)
    J[:, :, 1] = np.einsum("ni,nij->nj", dN_dv, corners)
    J[:, :, 2] = np.einsum("ni,nij->nj", dN_dw, corners)
    return J


def inverse_trilinear(
    points:   np.ndarray,
    corners:  np.ndarray,
    uvw_init: np.ndarray | None = None,
    max_iter: int               = 20,
    tol:      float             = 1e-10,
) -> np.ndarray:
    """Newton-Raphson solve for parametric coords.

    Finds uvw such that ``trilinear(uvw, corners) ~= points``.
    Uses a Numba kernel with per-point early termination and
    Cramer's-rule 3x3 solve when available.

    Args:
        points:   (N, 3) target positions.
        corners:  (N, 8, 3) cell corner positions.
        uvw_init: (N, 3) initial guess (defaults to cell centre).
        max_iter: maximum Newton iterations.
        tol:      convergence tolerance.

    Returns:
        (N, 3) parametric coordinates.
    """
    from cgmath.geometry.utils._numba._ffd import _inverse_trilinear

    uvw = uvw_init.copy() if uvw_init is not None else np.full((len(points), 3), 0.5)

    _inverse_trilinear(
        np.ascontiguousarray(points, dtype=np.float64),
        np.ascontiguousarray(corners, dtype=np.float64),
        uvw,
        max_iter,
        tol,
    )
    return uvw


def assign_cells(
    points:   np.ndarray,
    lattice:  np.ndarray,
    max_hops: int        = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """For each point find its containing cell and parametric (u, v, w).

    Strategy:
      1. Bounding-box normalisation -> initial cell guess
      2. Newton refinement
      3. Cell-hopping for any point whose uvw escaped [0, 1]

    Args:
        points:   (N, 3) mesh positions.
        lattice:  (lx, ly, lz, 3) rest lattice.
        max_hops: maximum cell-hop iterations.

    Returns:
        cells (N, 3) int32, uvw (N, 3) float64.
    """
    lx, ly, lz, _ = lattice.shape
    max_cells = np.array([lx - 2, ly - 2, lz - 2], dtype=np.int32)

    flat = lattice.reshape(-1, 3)
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    size               = hi - lo
    size[size < 1e-12] = 1.0

    global_param = (points - lo) / size * (max_cells + 1)
    cells        = np.clip(np.floor(global_param).astype(np.int64), 0, max_cells)
    cells        = cells.astype(np.int32)
    uvw          = np.clip(global_param - cells, 0.0, 1.0)

    corners = get_cell_corners(lattice, cells)
    uvw     = inverse_trilinear(points, corners, uvw)

    for _ in range(max_hops):
        escaped = np.any((uvw < -0.01) | (uvw > 1.01), axis=1)
        if not escaped.any():
            break

        idx = np.where(escaped)[0]
        ec  = cells[idx].copy()
        eu  = uvw[idx]

        for axis in range(3):
            ec[eu[:, axis] < -0.01, axis] -= 1
            ec[eu[:, axis] > 1.01, axis]  += 1

        ec         = np.clip(ec, 0, max_cells)
        cells[idx] = ec

        uvw[idx] = inverse_trilinear(
            points[idx],
            get_cell_corners(lattice, ec),
            np.full((len(idx), 3), 0.5),
        )

    return cells, np.ascontiguousarray(uvw, dtype=np.float64)


def build_lattice_topology(lx: int, ly: int, lz: int) -> tuple[np.ndarray, np.ndarray]:
    """Build quad face indices/counts for a structured (lx, ly, lz) grid.

    Generates all internal and surface quads -- every face of every hex cell.

    Args:
        lx, ly, lz: number of points per axis.

    Returns:
        (indices, counts) suitable for MeshData.  All faces are quads.
    """

    def idx(i, j, k):
        return i * ly * lz + j * lz + k

    faces = []

    # i-j planes (constant k)
    for k in range(lz):
        for i in range(lx - 1):
            for j in range(ly - 1):
                faces.append(
                    [
                        idx(i, j, k),
                        idx(i + 1, j, k),
                        idx(i + 1, j + 1, k),
                        idx(i, j + 1, k),
                    ]
                )

    # i-k planes (constant j)
    for j in range(ly):
        for i in range(lx - 1):
            for k in range(lz - 1):
                faces.append(
                    [
                        idx(i, j, k),
                        idx(i + 1, j, k),
                        idx(i + 1, j, k + 1),
                        idx(i, j, k + 1),
                    ]
                )

    # j-k planes (constant i)
    for i in range(lx):
        for j in range(ly - 1):
            for k in range(lz - 1):
                faces.append(
                    [
                        idx(i, j, k),
                        idx(i, j + 1, k),
                        idx(i, j + 1, k + 1),
                        idx(i, j, k + 1),
                    ]
                )

    indices = np.array(faces, dtype=np.int32).ravel()
    counts  = np.full(len(faces), 4, dtype=np.int32)
    return indices, counts


def bernstein_basis_1d(t: np.ndarray, degree: int) -> np.ndarray:
    """Bernstein polynomial basis weights.

    Args:
        t:      (N,) parameter values (may be outside [0, 1] for extrapolation).
        degree: polynomial degree.

    Returns:
        (N, degree + 1) basis weights.
    """
    d     = degree
    binom = np.ones(d + 1, dtype=np.float64)
    for k in range(1, d + 1):
        binom[k] = binom[k - 1] * (d - k + 1) / k
    i = np.arange(d + 1, dtype=np.float64)
    return binom * t[:, None] ** i * (1.0 - t[:, None]) ** (d - i)


def _bernstein_eval_numpy(
    cells:           np.ndarray,
    uvw:             np.ndarray,
    delta:           np.ndarray,
    local_influence: tuple[int, int, int],
    divisions:       np.ndarray,
) -> np.ndarray:
    """Pure-NumPy Bernstein polynomial FFD evaluation (fallback).

    For each axis the evaluation window spans ``local_influence`` cells
    (clamped to lattice size).  When the window covers the entire lattice
    this reduces to the classic global-Bernstein FFD.

    Args:
        cells:           (N, 3) int cell indices.
        uvw:             (N, 3) float per-cell parametric coords.
        delta:           (lx, ly, lz, 3) displacement field.
        local_influence: (S, T, U) cells of influence per axis.
        divisions:       (3,) int cells per axis.

    Returns:
        (N, 3) displacement vectors.
    """
    lx, ly, lz, _ = delta.shape
    N = len(uvw)

    axis_weights = []
    axis_windows = []

    for axis in range(3):
        n        = min(int(local_influence[axis]), int(divisions[axis]))
        num_cps  = int(divisions[axis]) + 1

        t_global = cells[:, axis].astype(np.float64) + uvw[:, axis]

        window_start = np.clip(
            np.floor(t_global - n * 0.5 + 0.5).astype(int),
            0,
            num_cps - n - 1,
        )

        t_local = (t_global - window_start) / n

        weights = bernstein_basis_1d(t_local, n)
        axis_weights.append(weights)
        axis_windows.append(window_start)

    ws, wt, wu = axis_weights
    win_i, win_j, win_k = axis_windows
    ni, nj, nk = ws.shape[1], wt.shape[1], wu.shape[1]

    result = np.zeros((N, 3))
    for a in range(ni):
        ii = np.clip(win_i + a, 0, lx - 1)
        wa = ws[:, a]
        for b in range(nj):
            jj  = np.clip(win_j + b, 0, ly - 1)
            wab = wa * wt[:, b]
            for c in range(nk):
                kk = np.clip(win_k + c, 0, lz - 1)
                w  = wab * wu[:, c]
                result += w[:, None] * delta[ii, jj, kk]

    return result


def bernstein_eval(
    cells:           np.ndarray,
    uvw:             np.ndarray,
    delta:           np.ndarray,
    local_influence: tuple[int, int, int],
    divisions:       np.ndarray,
) -> np.ndarray:
    """Bernstein polynomial FFD evaluation (Sederberg & Parry formulation).

    Uses a parallel Numba kernel when available, falling back to a pure
    NumPy implementation if the Numba kernel cannot be imported or fails
    to compile.

    Args:
        cells:           (N, 3) int cell indices.
        uvw:             (N, 3) float per-cell parametric coords.
        delta:           (lx, ly, lz, 3) displacement field.
        local_influence: (S, T, U) cells of influence per axis.
        divisions:       (3,) int cells per axis.

    Returns:
        (N, 3) displacement vectors.
    """
    try:
        from cgmath.geometry.utils._numba._ffd import _bernstein_eval

        out = np.empty((len(uvw), 3), dtype=np.float64)
        _bernstein_eval(
            np.ascontiguousarray(cells, dtype=np.int32),
            np.ascontiguousarray(uvw, dtype=np.float64),
            np.ascontiguousarray(delta, dtype=np.float64),
            int(local_influence[0]),
            int(local_influence[1]),
            int(local_influence[2]),
            int(divisions[0]),
            int(divisions[1]),
            int(divisions[2]),
            out,
        )
        return out
    except Exception:
        return _bernstein_eval_numpy(cells, uvw, delta, local_influence, divisions)


# ------------------------- Patch-based relaxation --------------------------- #


def build_vertex_rings(
    indices:     np.ndarray,
    counts:      np.ndarray,
    point_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build winding-ordered 1-ring adjacency for every vertex.

    Unlike ``MeshData.get_edge_vertex_neighbors`` the neighbours come back
    ordered around the vertex, which is what the decal-map
    parameterization needs.  Faces with fewer than three corners are
    ignored.

    Args:
        indices: Flat face-vertex index stream.
        counts: Per-face corner counts.
        point_count: Number of vertices in the mesh.

    Returns:
        Tuple ``(ring, valence, is_boundary)`` where ``ring`` is
        ``(N, K)`` int32 with ``-1`` padding, ``valence`` is ``(N,)``
        int32 and ``is_boundary`` is ``(N,)`` bool -- True for vertices
        whose ring does not close.
    """
    from cgmath.geometry.utils._numba._patch_relax import _chain_vertex_rings

    indices     = np.asarray(indices, dtype=np.int64).ravel()
    counts      = np.asarray(counts, dtype=np.int64).ravel()
    point_count = int(point_count)

    starts = np.zeros(counts.size + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    # per-corner (prev, next) pairs -- each face contributes one ring
    # segment to each of its corners
    corner_face = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
    face_start  = starts[corner_face]
    face_size   = counts[corner_face]
    corner_pos  = np.arange(indices.size, dtype=np.int64) - face_start

    valid = face_size >= 3
    if not np.any(valid):
        return (
            np.full((point_count, 1), -1, dtype=np.int32),
            np.zeros(point_count, dtype=np.int32),
            np.ones(point_count, dtype=np.bool_),
        )

    face_start = face_start[valid]
    face_size  = face_size[valid]
    corner_pos = corner_pos[valid]
    center     = indices[valid]

    prev_v = indices[face_start + (corner_pos - 1) % face_size]
    next_v = indices[face_start + (corner_pos + 1) % face_size]

    # group the pairs by their center vertex (CSR)
    order     = np.argsort(center, kind="stable")
    pair_prev = np.ascontiguousarray(prev_v[order], dtype=np.int32)
    pair_next = np.ascontiguousarray(next_v[order], dtype=np.int32)

    pair_counts  = np.bincount(center, minlength=point_count).astype(np.int64)
    pair_offsets = np.zeros(point_count + 1, dtype=np.int64)
    np.cumsum(pair_counts, out=pair_offsets[1:])

    # an open fan holds one more neighbour than it has segments
    capacity = max(int(pair_counts.max()) + 1, 1)

    ring        = np.full((point_count, capacity), -1, dtype=np.int32)
    valence     = np.zeros(point_count,             dtype=np.int32)
    is_boundary = np.zeros(point_count,             dtype=np.bool_)
    used        = np.zeros((point_count, capacity), dtype=np.bool_)

    _chain_vertex_rings(
        pair_offsets, pair_prev, pair_next, ring, valence, is_boundary, used
    )
    return ring, valence, is_boundary


def compute_decal_maps(
    points:      np.ndarray,
    ring:        np.ndarray,
    valence:     np.ndarray,
    is_boundary: np.ndarray,
    out:         np.ndarray | None = None,
) -> np.ndarray:
    """Flatten each vertex's edge stencil into geodesic polar coordinates.

    Section 2 of "Patch-based Surface Relaxation" (de Goes et al. 2018).
    Edge lengths are preserved and the angles between consecutive edges
    are rescaled to sum to ``2*pi``, or ``pi`` on a boundary half-disk.

    Args:
        points: ``(N, 3)`` positions.
        ring: ``(N, K)`` int32 winding-ordered neighbours, ``-1`` padded.
        valence: ``(N,)`` int32 neighbour counts.
        is_boundary: ``(N,)`` bool open-fan flags.
        out: Optional ``(N, K, 2)`` buffer to write into, letting a
            relaxation loop reuse one allocation.

    Returns:
        ``(N, K, 2)`` decal coordinates, zero in padded slots.
    """
    from cgmath.geometry.utils._numba._patch_relax import _compute_decal_maps

    points      = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
    ring        = np.ascontiguousarray(np.asarray(ring, dtype=np.int32))
    valence     = np.ascontiguousarray(np.asarray(valence, dtype=np.int32))
    is_boundary = np.ascontiguousarray(np.asarray(is_boundary, dtype=np.bool_))

    if out is None:
        out = np.zeros((ring.shape[0], ring.shape[1], 2), dtype=np.float64)

    _compute_decal_maps(points, ring, valence, is_boundary, out)
    return out


def compute_span_weights(
    decals:  np.ndarray,
    valence: np.ndarray,
) -> np.ndarray:
    """Span-aware edge weights from a decal map.

    Section 3 of "Patch-based Surface Relaxation" (de Goes et al. 2018).
    Favours neighbours forming the shorter part of an edge flow that sit
    orthogonal to long spans, so relaxation follows the patch layout
    instead of washing it out the way uniform Laplacian weights do.

    Args:
        decals: ``(N, K, 2)`` decal coordinates.
        valence: ``(N,)`` int32 neighbour counts.

    Returns:
        ``(N, K)`` weights, normalised per stencil and zero in padded slots.
    """
    from cgmath.geometry.utils._numba._patch_relax import _compute_span_weights

    decals  = np.ascontiguousarray(np.asarray(decals, dtype=np.float64))
    valence = np.ascontiguousarray(np.asarray(valence, dtype=np.int32))

    out = np.zeros((decals.shape[0], decals.shape[1]), dtype=np.float64)
    _compute_span_weights(decals, valence, out)
    return out


def patch_relax(
    points:        np.ndarray,
    rest_points:   np.ndarray,
    ring:          np.ndarray,
    valence:       np.ndarray,
    is_boundary:   np.ndarray,
    weights:       np.ndarray,
    rest_vectors:  np.ndarray,
    rest_decals:   np.ndarray,
    iterations:    int               = 30,
    alpha:         float             = 1.0,
    step_size:     float             = 0.5,
    surface_blend: float             = 0.0,
    step_scale:    np.ndarray | None = None,
    polar_iters:   int               = 12,
) -> np.ndarray:
    """Run patch-based surface relaxation on a deformed pose.

    Sections 4 and 5 of "Patch-based Surface Relaxation" (de Goes et al.
    2018).  Jacobi iterations transfer the baseline patch arrangement
    onto the deformed mesh; with *surface_blend* above zero the
    displacement is additionally computed in decal space and lifted back
    onto the surface, which preserves volume.

    Args:
        points: ``(N, 3)`` deformed positions.
        rest_points: ``(N, 3)`` baseline patch layout.
        ring: ``(N, K)`` int32 winding-ordered neighbours.
        valence: ``(N,)`` int32 neighbour counts.
        is_boundary: ``(N,)`` bool open-fan flags.
        weights: ``(N, K)`` rest-based span-aware weights.
        rest_vectors: ``(N, 3)`` weighted baseline offsets.
        rest_decals: ``(N, K, 2)`` baseline decal maps.
        iterations: Number of Jacobi sweeps.
        alpha: Blends the baseline correction against plain relaxation --
            ``0`` is pure span-aware smoothing, ``1`` full restoration.
        step_size: Explicit update fraction; the paper's half step.
        surface_blend: Mix of the surface-constrained result in ``[0, 1]``.
        step_scale: Optional ``(N,)`` per-vertex step multiplier.  ``0``
            pins a vertex, which is how borders and paint masks are
            expressed.
        polar_iters: Newton iterations for the per-vertex rotation fit.

    Returns:
        ``(N, 3)`` relaxed positions.  The input array is not modified.
    """
    from cgmath.geometry.utils._numba._patch_relax import _relax_step

    points       = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
    rest_points  = np.ascontiguousarray(np.asarray(rest_points, dtype=np.float64))
    ring         = np.ascontiguousarray(np.asarray(ring, dtype=np.int32))
    valence      = np.ascontiguousarray(np.asarray(valence, dtype=np.int32))
    is_boundary  = np.ascontiguousarray(np.asarray(is_boundary, dtype=np.bool_))
    weights      = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    rest_vectors = np.ascontiguousarray(np.asarray(rest_vectors, dtype=np.float64))
    rest_decals  = np.ascontiguousarray(np.asarray(rest_decals, dtype=np.float64))

    if step_scale is None:
        step_scale = np.ones(points.shape[0], dtype=np.float64)
    else:
        step_scale = np.ascontiguousarray(np.asarray(step_scale, dtype=np.float64))

    surface_blend = float(np.clip(surface_blend, 0.0, 1.0))
    use_surface   = surface_blend > 1e-6

    src = points.copy()
    dst = np.empty_like(src)

    # only allocated when the surface-constrained regime is active
    posed_decals = (
        np.zeros_like(rest_decals) if use_surface else rest_decals[:1, :1].copy()
    )

    for _ in range(max(int(iterations), 0)):
        if use_surface:
            compute_decal_maps(src, ring, valence, is_boundary, out=posed_decals)

        _relax_step(
            src,
            rest_points,
            ring,
            valence,
            is_boundary,
            weights,
            rest_vectors,
            rest_decals,
            posed_decals,
            step_scale,
            float(alpha),
            float(step_size),
            surface_blend,
            use_surface,
            int(polar_iters),
            dst,
        )
        src, dst = dst, src

    return src