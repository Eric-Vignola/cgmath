"""
Optimized Numba implementations for Catmull-Clark subdivision.

This module provides parallel, JIT-compiled implementations of the
Catmull-Clark subdivision algorithm as described in:
https://en.wikipedia.org/wiki/Catmull%E2%80%93Clark_subdivision_surface

Key optimizations:
- Fully parallel computation of face points, edge points, and vertex points
- Fused border handling directly in the vertex computation
- Pre-computed valence and connectivity counts
- Vectorized topology rebuilding

Algorithm Overview:
1. Face Points: Centroid of each face
2. Edge Points: For interior edges, average of edge midpoint and adjacent face centroids
                For border edges and hard edges, just the edge midpoint
3. Vertex Points: P = (Q + 2*R + (n-3)*S) / n
   - Q = average of adjacent face centroids
   - R = average of adjacent edge midpoints
   - S = original vertex position
   - n = vertex valence (number of adjacent edges)
   A vertex on hard edges takes the border rules (_sharpen_vertex_points)
4. Topology: Each original face with k vertices becomes k quad faces

The kernels read two faces an edge from ``e2f`` and a row a point from
``v2f`` and ``v2e``, and do not check: subdivide_catmull_clark
(geometry/utils/main.py) gives them the tables a mesh holds at that size,
``e2f`` being one face wide where no two faces share an edge.
"""

import numpy as np
from numba import njit, prange


# --------------------------------------------------------------------------- #
#                          Core computation kernels                           #
# --------------------------------------------------------------------------- #


@njit(parallel=True, fastmath=True, cache=True)
def _compute_face_points(points, f2v):
    """
    Compute face centroids (face points) in parallel.

    Parameters
    ----------
    points : np.ndarray
        Vertex positions (V, 3), float64.
    f2v : np.ndarray
        Face-to-vertex connectivity (F, max_verts), int32.
        Padded with -1 for faces with fewer vertices.

    Returns
    -------
    np.ndarray
        Face centroids (F, 3), float64.
    """
    n_faces     = f2v.shape[0]
    n_dims      = points.shape[1]
    max_verts   = f2v.shape[1]

    face_points = np.zeros((n_faces, n_dims), dtype=points.dtype)

    for i in prange(n_faces):
        count = 0
        for d in range(n_dims):
            acc = 0.0
            for j in range(max_verts):
                vi = f2v[i, j]
                if vi >= 0:
                    acc += points[vi, d]
                    if d == 0:
                        count += 1
            face_points[i, d] = acc

        # Divide by count
        if count > 0:
            inv_count = 1.0 / count
            for d in range(n_dims):
                face_points[i, d] *= inv_count

    return face_points


@njit(parallel=True, fastmath=True, cache=True)
def _compute_edge_midpoints(points, e2v):
    """
    Compute edge midpoints in parallel.

    Parameters
    ----------
    points : np.ndarray
        Vertex positions (V, 3), float64.
    e2v : np.ndarray
        Edge-to-vertex connectivity (E, 2), int32.

    Returns
    -------
    np.ndarray
        Edge midpoints (E, 3), float64.
    """
    n_edges        = e2v.shape[0]
    n_dims         = points.shape[1]
    edge_midpoints = np.empty((n_edges, n_dims), dtype=points.dtype)

    for i in prange(n_edges):
        v0 = e2v[i, 0]
        v1 = e2v[i, 1]
        for d in range(n_dims):
            edge_midpoints[i, d] = (points[v0, d] + points[v1, d]) * 0.5

    return edge_midpoints


@njit(parallel=True, fastmath=True, cache=True)
def _compute_edge_points(edge_midpoints, face_points, e2f):
    """
    Compute Catmull-Clark edge points in parallel.

    For interior edges: average of edge midpoint and adjacent face centroids
    For border edges: just the edge midpoint

    Parameters
    ----------
    edge_midpoints : np.ndarray
        Edge midpoint positions (E, 3), float64.
    face_points : np.ndarray
        Face centroid positions (F, 3), float64.
    e2f : np.ndarray
        Edge-to-face connectivity (E, 2), int32.
        Padded with -1 for border edges.

    Returns
    -------
    np.ndarray
        Catmull-Clark edge points (E, 3), float64.
    """
    n_edges     = e2f.shape[0]
    n_dims      = edge_midpoints.shape[1]
    edge_points = np.empty((n_edges, n_dims), dtype=edge_midpoints.dtype)

    for i in prange(n_edges):
        f0 = e2f[i, 0]
        f1 = e2f[i, 1]

        # Count valid faces
        face_count = 0
        if f0 >= 0:
            face_count += 1
        if f1 >= 0:
            face_count += 1

        if face_count == 2:
            # Interior edge: average of midpoint and face centroids
            # edge_point = (midpoint + avg_face_centroids) / 2
            # = (midpoint + (face0 + face1) / 2) / 2
            # = midpoint / 2 + face0 / 4 + face1 / 4
            for d in range(n_dims):
                edge_points[i, d] = (
                    edge_midpoints[i, d] * 0.5
                    + face_points[f0, d] * 0.25
                    + face_points[f1, d] * 0.25
                )
        elif face_count == 1:
            # Border edge: just the midpoint
            for d in range(n_dims):
                edge_points[i, d] = edge_midpoints[i, d]
        else:
            # Isolated edge (shouldn't happen in valid mesh)
            for d in range(n_dims):
                edge_points[i, d] = edge_midpoints[i, d]

    return edge_points


@njit(parallel=True, fastmath=True, cache=True)
def _compute_vertex_points(
    points,
    face_points,
    edge_midpoints,
    v2f,
    v2e,
    e2f,
):
    """
    Compute Catmull-Clark vertex points in parallel.

    Standard formula: P = (Q + 2*R + (n-3)*S) / n
    Where:
    - Q = average of face centroids touching vertex
    - R = average of edge midpoints touching vertex
    - S = original vertex position
    - n = vertex valence

    Border vertices get special treatment:
    - Corner vertices (valence < 3): keep original position
    - Border edge vertices: average of border edge midpoints, blended with S

    Parameters
    ----------
    points : np.ndarray
        Original vertex positions (V, 3), float64.
    face_points : np.ndarray
        Face centroid positions (F, 3), float64.
    edge_midpoints : np.ndarray
        Edge midpoint positions (E, 3), float64.
    v2f : np.ndarray
        Vertex-to-face connectivity (V, max_faces), int32.
    v2e : np.ndarray
        Vertex-to-edge connectivity (V, max_edges), int32.
    e2f : np.ndarray
        Edge-to-face connectivity (E, 2), int32.

    Returns
    -------
    np.ndarray
        New vertex positions (V, 3), float64.
    """
    n_verts    = points.shape[0]
    n_dims     = points.shape[1]
    max_faces  = v2f.shape[1]
    max_edges  = v2e.shape[1]

    new_points = np.empty_like(points)

    for i in prange(n_verts):
        # Count faces and edges
        face_valence = 0
        edge_valence = 0

        for j in range(max_faces):
            if v2f[i, j] >= 0:
                face_valence += 1

        for j in range(max_edges):
            if v2e[i, j] >= 0:
                edge_valence += 1

        # Detect border vertex
        is_border = edge_valence != face_valence
        is_corner = edge_valence < 3

        if is_corner:
            # Corner vertex: keep original position
            for d in range(n_dims):
                new_points[i, d] = points[i, d]

        elif is_border:
            # Border vertex: average of border edge midpoints, blended with S
            # Find border edges (edges with only one face)
            border_count = 0
            border_sum   = np.zeros(n_dims, dtype=points.dtype)

            for j in range(max_edges):
                ei = v2e[i, j]
                if ei >= 0:
                    # Check if this is a border edge
                    f0 = e2f[ei, 0]
                    f1 = e2f[ei, 1]
                    if (f0 < 0) or (f1 < 0):
                        # This is a border edge
                        border_count += 1
                        for d in range(n_dims):
                            border_sum[d] += edge_midpoints[ei, d]

            if border_count > 0:
                inv_border = 1.0 / border_count
                for d in range(n_dims):
                    avg_border       = border_sum[d] * inv_border
                    new_points[i, d] = (points[i, d] + avg_border) * 0.5
            else:
                for d in range(n_dims):
                    new_points[i, d] = points[i, d]

        else:
            # Interior vertex: standard Catmull-Clark formula
            # P = (Q + 2*R + (n-3)*S) / n
            n     = float(edge_valence)
            inv_n = 1.0 / n

            for d in range(n_dims):
                # Q: average of face centroids
                q_sum = 0.0
                for j in range(max_faces):
                    fi = v2f[i, j]
                    if fi >= 0:
                        q_sum += face_points[fi, d]
                Q = q_sum * inv_n

                # R: average of edge midpoints
                r_sum = 0.0
                for j in range(max_edges):
                    ei = v2e[i, j]
                    if ei >= 0:
                        r_sum += edge_midpoints[ei, d]
                R = r_sum * inv_n

                # S: original position
                S = points[i, d]

                # Catmull-Clark formula
                new_points[i, d] = (Q + 2.0 * R + (n - 3.0) * S) * inv_n

    return new_points


@njit(parallel=True, fastmath=True, cache=True)
def _compute_vertex_points_keep_borders(
    points,
    face_points,
    edge_midpoints,
    v2f,
    v2e,
    e2f,
    border_verts,
):
    """
    Compute vertex points with border vertices kept at original positions.

    Parameters
    ----------
    points : np.ndarray
        Original vertex positions (V, 3), float64.
    face_points : np.ndarray
        Face centroid positions (F, 3), float64.
    edge_midpoints : np.ndarray
        Edge midpoint positions (E, 3), float64.
    v2f : np.ndarray
        Vertex-to-face connectivity (V, max_faces), int32.
    v2e : np.ndarray
        Vertex-to-edge connectivity (V, max_edges), int32.
    e2f : np.ndarray
        Edge-to-face connectivity (E, 2), int32.
    border_verts : np.ndarray
        Boolean mask of border vertices (V,), bool.

    Returns
    -------
    np.ndarray
        New vertex positions (V, 3), float64.
    """
    n_verts    = points.shape[0]
    n_dims     = points.shape[1]
    max_faces  = v2f.shape[1]
    max_edges  = v2e.shape[1]

    new_points = np.empty_like(points)

    for i in prange(n_verts):
        if border_verts[i]:
            # Keep border vertex at original position
            for d in range(n_dims):
                new_points[i, d] = points[i, d]
        else:
            # Interior vertex: standard Catmull-Clark formula
            edge_valence = 0
            for j in range(max_edges):
                if v2e[i, j] >= 0:
                    edge_valence += 1

            n     = float(edge_valence)
            inv_n = 1.0 / n if edge_valence > 0 else 0.0

            for d in range(n_dims):
                # Q: average of face centroids
                q_sum      = 0.0
                face_count = 0
                for j in range(max_faces):
                    fi = v2f[i, j]
                    if fi >= 0:
                        q_sum      += face_points[fi, d]
                        face_count += 1
                Q = q_sum * inv_n if face_count > 0 else 0.0

                # R: average of edge midpoints
                r_sum = 0.0
                for j in range(max_edges):
                    ei = v2e[i, j]
                    if ei >= 0:
                        r_sum += edge_midpoints[ei, d]
                R = r_sum * inv_n

                # S: original position
                S = points[i, d]

                # Catmull-Clark formula
                if edge_valence > 0:
                    new_points[i, d] = (Q + 2.0 * R + (n - 3.0) * S) * inv_n
                else:
                    new_points[i, d] = S

    return new_points


@njit(parallel=True, fastmath=True, cache=True)
def _sharpen_vertex_points(points, vertex_points, v2e, e2v, e2f, hard, fixed):
    """
    Correct in place the vertex points of a pass for the hard edges: a hard
    edge takes the rules an open border has. A vertex that no hard edge
    touches keeps the point the pass gave it, and so do a vertex ``fixed``
    holds where it is (keep_borders) and a corner (fewer than 3 edges),
    which stays as today. Any other counts its sharp edges, hard or open
    border: on two it moves along them alone, 3/4 of itself and 1/8 of each
    neighbour on them; on three or more it stays where it is; on one it
    keeps the point the pass gave it.

    Parameters
    ----------
    points : np.ndarray
        Original vertex positions (V, D), float64.
    vertex_points : np.ndarray
        The pass's vertex points (V, D), float64, corrected in place.
    v2e : np.ndarray
        Vertex-to-edge connectivity (V, max_edges), int32.
    e2v : np.ndarray
        Edge-to-vertex connectivity (E, 2), int32.
    e2f : np.ndarray
        Edge-to-face connectivity (E, 2), int32, -1 on an open border.
    hard : np.ndarray
        Boolean mask of the hard edges (E,), bool.
    fixed : np.ndarray
        Boolean mask of the vertices kept where they are (V,), bool.
    """
    n_verts   = points.shape[0]
    n_dims    = points.shape[1]
    max_edges = v2e.shape[1]

    for i in prange(n_verts):
        if fixed[i]:
            continue

        valence = 0
        touched = False
        sharp   = 0
        first   = -1
        second  = -1
        for j in range(max_edges):
            ei = v2e[i, j]
            if ei < 0:
                continue
            valence += 1
            border = e2f[ei, 0] < 0 or e2f[ei, 1] < 0
            if hard[ei]:
                touched = True
            if hard[ei] or border:
                sharp += 1
                other = e2v[ei, 0]
                if other == i:
                    other = e2v[ei, 1]
                if sharp == 1:
                    first = other
                elif sharp == 2:
                    second = other

        if not touched or valence < 3:
            continue
        if sharp == 2:
            for d in range(n_dims):
                vertex_points[i, d] = 0.75 * points[i, d] + 0.125 * (points[first, d] + points[second, d])
        elif sharp > 2:
            for d in range(n_dims):
                vertex_points[i, d] = points[i, d]


# --------------------------------------------------------------------------- #
#                          Topology rebuilding                                #
# --------------------------------------------------------------------------- #


@njit(parallel=True, fastmath=True, cache=True)
def _rebuild_subdivision_topology(counts, f2v, f2e, e2v, edge_offset, face_offset):
    """
    Rebuild topology for Catmull-Clark subdivision in parallel.

    Each original face with k vertices becomes k quad faces.
    Each new quad connects: face_point, edge_point0, vertex, edge_point1

    Parameters
    ----------
    counts : np.ndarray
        Number of vertices per face (F,), int32.
    f2v : np.ndarray
        Face-to-vertex connectivity (F, max_verts), int32.
    f2e : np.ndarray
        Face-to-edge connectivity (F, max_edges), int32.
    e2v : np.ndarray
        Edge-to-vertex connectivity (E, 2), int32.
    edge_offset : int
        Offset to add to edge indices (= original vertex count).
    face_offset : int
        Offset to add to face indices (= original vertex count + edge count).

    Returns
    -------
    tuple
        (new_indices, new_counts) for the subdivided mesh.
    """
    n_faces         = counts.shape[0]
    total_new_faces = np.sum(counts)
    max_verts       = f2v.shape[1]

    # Each new face is a quad (4 vertices)
    new_indices = np.empty(total_new_faces * 4, dtype=np.int32)
    new_counts  = np.full(total_new_faces, 4, dtype=np.int32)

    # Pre-compute face starts for parallel processing
    face_starts = np.zeros(n_faces + 1, dtype=np.int32)
    for i in range(n_faces):
        face_starts[i + 1] = face_starts[i] + counts[i]

    # Process faces in parallel
    for i in prange(n_faces):
        count_i       = counts[i]
        base_face_idx = face_starts[i]
        f             = i + face_offset

        for j in range(count_i):
            v0 = f2v[i, j]
            e0 = f2e[i, j]

            # Find the other vertex on this edge
            v1 = e2v[e0, 0]
            if v0 == v1:
                v1 = e2v[e0, 1]

            # Next edge
            k  = (j + 1) % count_i
            e1 = f2e[i, k]

            # Apply offsets
            e0_idx = e0 + edge_offset
            e1_idx = e1 + edge_offset

            # Write quad: face_point, edge0, vertex, edge1
            out_idx                  = (base_face_idx + j) * 4
            new_indices[out_idx]     = f
            new_indices[out_idx + 1] = e0_idx
            new_indices[out_idx + 2] = v1
            new_indices[out_idx + 3] = e1_idx

    return new_indices, new_counts


# --------------------------------------------------------------------------- #
#                  Where the mesh's own points land, as rows                  #
# --------------------------------------------------------------------------- #
#
# After any number of passes a point of the mesh is a fixed blend of the
# points of its faces: a pass moves it by the vertex rule, reading only the
# points next to it, which the pass before made by the edge and face rules
# from the points of the same faces. So each point's blend is worked out
# about it alone. The first pass reads the points of its faces. Every later
# pass reads the point itself, the points made on its edges (the halves of
# them at it) and the points made on its faces (the corner of each quad a
# face leaves at it opposite the point): the same edges and faces each pass,
# open borders and hard edges as they were, so one small matrix a vertex
# takes a pass to the next.


@njit(cache=True)
def _slot(values, count, value):
    """the place of ``value`` among the first ``count`` of ``values``, or -1"""
    for k in range(count):
        if values[k] == value:
            return k
    return -1


@njit(cache=True)
def _gather_about(v, f2v, e2v, e2f, v2f, v2e, edges, faces, local):
    """
    Vertex ``v``'s edges and faces into ``edges`` and ``faces``, and into
    ``local`` the points they hold, ``v`` first. Returns the counts of the
    three.
    """
    n = 0
    m = 0
    if v < v2e.shape[0]:
        for j in range(v2e.shape[1]):
            if v2e[v, j] >= 0:
                edges[n] = v2e[v, j]
                n += 1
    if v < v2f.shape[0]:
        for j in range(v2f.shape[1]):
            if v2f[v, j] >= 0:
                faces[m] = v2f[v, j]
                m += 1

    size     = 1
    local[0] = v
    for i in range(n):
        e = edges[i]
        for k in range(2):
            p = e2v[e, k]
            if _slot(local, size, p) < 0:
                local[size] = p
                size += 1
        for k in range(2):
            f = e2f[e, k]
            if f < 0:
                continue
            for c in range(f2v.shape[1]):
                p = f2v[f, c]
                if p >= 0 and _slot(local, size, p) < 0:
                    local[size] = p
                    size += 1
    for t in range(m):
        for c in range(f2v.shape[1]):
            p = f2v[faces[t], c]
            if p >= 0 and _slot(local, size, p) < 0:
                local[size] = p
                size += 1
    return n, m, size


@njit(parallel=True, cache=True)
def _vertex_row_sizes(f2v, e2v, e2f, v2f, v2e, count):
    """the points each of the first ``count`` vertices' faces and edges hold, itself counted"""
    sizes = np.zeros(count, dtype=np.int64)
    bound = 1 + 2 * v2e.shape[1] + (v2f.shape[1] + 2 * v2e.shape[1]) * f2v.shape[1]
    for v in prange(count):
        edges    = np.empty(v2e.shape[1], dtype=np.int64)
        faces    = np.empty(v2f.shape[1], dtype=np.int64)
        local    = np.empty(bound,        dtype=np.int64)
        sizes[v] = _gather_about(v, f2v, e2v, e2f, v2f, v2e, edges, faces, local)[2]
    return sizes


@njit(cache=True)
def _pass_about(own, middles, centres, first_centres, second_centres, ends, n, m, border, hard, keep_borders, out):
    """
    One pass about a vertex of ``n`` edges and ``m`` faces, by the rules of
    :func:`subdivide_catmull_clark`: ``out[0]`` the vertex's point,
    ``out[1 + i]`` the point made on its edge ``i`` and ``out[1 + n + t]``
    the point made on its face ``t``, each a row over the points the inputs
    are rows over. ``own`` is the vertex; ``middles[i]`` the middle of edge
    ``i``; ``centres[t]`` the centre of face ``t``; ``first_centres[i]`` and
    ``second_centres[i]`` the centres of the faces ``e2f`` gives edge ``i``;
    ``ends[i]`` its far end. ``border[i]``: edge ``i`` has fewer than two
    faces; ``hard[i]``: it is kept sharp.
    """
    width = own.shape[0]
    for t in range(m):
        for c in range(width):
            out[1 + n + t, c] = centres[t, c]
    for i in range(n):
        if hard[i] or border[i]:
            for c in range(width):
                out[1 + i, c] = middles[i, c]
        else:
            for c in range(width):
                out[1 + i, c] = middles[i, c] * 0.5 + first_centres[i, c] * 0.25 + second_centres[i, c] * 0.25

    # the vertex point: _compute_vertex_points, or its _keep_borders twin
    on_border = n != m
    inverse   = 1.0 / n if n > 0 else 0.0
    if (keep_borders and (on_border or n == 0)) or (not keep_borders and n < 3):
        for c in range(width):
            out[0, c] = own[c]
    elif not keep_borders and on_border:
        count = 0
        for i in range(n):
            if border[i]:
                count += 1
        for c in range(width):
            if count > 0:
                total = 0.0
                for i in range(n):
                    if border[i]:
                        total += middles[i, c]
                out[0, c] = (own[c] + total / count) * 0.5
            else:
                out[0, c] = own[c]
    else:
        for c in range(width):
            q = 0.0
            for t in range(m):
                q += centres[t, c]
            r = 0.0
            for i in range(n):
                r += middles[i, c]
            out[0, c] = (q * inverse + 2.0 * r * inverse + (n - 3.0) * own[c]) * inverse

    # the hard edges: _sharpen_vertex_points
    if keep_borders and on_border:
        return
    touched = False
    sharp   = 0
    first   = -1
    second  = -1
    for i in range(n):
        if hard[i]:
            touched = True
        if hard[i] or border[i]:
            sharp += 1
            if sharp == 1:
                first = i
            elif sharp == 2:
                second = i
    if not touched or n < 3:
        return
    if sharp == 2:
        for c in range(width):
            out[0, c] = 0.75 * own[c] + 0.125 * (ends[first, c] + ends[second, c])
    elif sharp > 2:
        for c in range(width):
            out[0, c] = own[c]


@njit(cache=True)
def _face_corners(f2v, f):
    """the corners face ``f`` holds"""
    corners = 0
    for c in range(f2v.shape[1]):
        if f2v[f, c] >= 0:
            corners += 1
    return corners


@njit(parallel=True, cache=True)
def _vertex_rows(steps, starts, f2v, f2e, e2v, e2f, v2f, v2e, hard, keep_borders, cols, weights, held):
    """
    Where each vertex is after ``steps`` Catmull-Clark passes (1 or more),
    as :func:`subdivide_catmull_clark` moves it, as a blend of the mesh's
    points: vertex ``v``'s blend is ``weights[starts[v]:starts[v + 1]]`` of
    the points ``cols`` holds there (:func:`_vertex_row_sizes` counts
    them), written in place. ``hard`` marks the edges kept sharp.
    ``held[v]`` False: a pass after the first does not keep the faces about
    ``v`` as they were (a face holding ``v`` twice, an edge of more than two
    faces, a face with holes, a point no face holds), so the blend of those
    passes is not ``v``'s.
    """
    count = starts.shape[0] - 1
    bound = 1 + 2 * v2e.shape[1] + (v2f.shape[1] + 2 * v2e.shape[1]) * f2v.shape[1]
    for v in prange(count):
        edges = np.empty(v2e.shape[1], dtype=np.int64)
        faces = np.empty(v2f.shape[1], dtype=np.int64)
        local = np.empty(bound,        dtype=np.int64)
        n, m, size = _gather_about(v, f2v, e2v, e2f, v2f, v2e, edges, faces, local)
        good          = v < v2e.shape[0] and v < v2f.shape[0]
        faces_of_edge = np.full((n, 2), -1, dtype=np.int64)
        border        = np.zeros(n, dtype=np.bool_)
        sharp         = np.zeros(n, dtype=np.bool_)
        for i in range(n):
            e         = edges[i]
            border[i] = e2f[e, 0] < 0 or e2f[e, 1] < 0
            sharp[i]  = hard[e]
            for k in range(2):
                if e2f[e, k] >= 0:
                    faces_of_edge[i, k] = _slot(faces, m, e2f[e, k])

        # the first pass, over the points of the vertex's faces
        own            = np.zeros(size)
        middles        = np.zeros((n, size))
        ends           = np.zeros((n, size))
        centres        = np.zeros((m, size))
        first_centres  = np.zeros((n, size))
        second_centres = np.zeros((n, size))
        own[0]         = 1.0
        for i in range(n):
            e = edges[i]
            for k in range(2):
                middles[i, _slot(local, size, e2v[e, k])] += 0.5
            other = e2v[e, 0]
            if other == v:
                other = e2v[e, 1]
            ends[i, _slot(local, size, other)] = 1.0
            for k in range(2):
                f = e2f[e, k]
                if f < 0:
                    continue
                share = 1.0 / _face_corners(f2v, f)
                for c in range(f2v.shape[1]):
                    p = f2v[f, c]
                    if p < 0:
                        continue
                    if k == 0:
                        first_centres[i, _slot(local, size, p)] += share
                    else:
                        second_centres[i, _slot(local, size, p)] += share
        for t in range(m):
            share = 1.0 / _face_corners(f2v, faces[t])
            for c in range(f2v.shape[1]):
                p = f2v[faces[t], c]
                if p >= 0:
                    centres[t, _slot(local, size, p)] += share
        state = np.zeros((1 + n + m, size))
        _pass_about(own, middles, centres, first_centres, second_centres, ends, n, m, border, sharp, keep_borders, state)
        row = state[0].copy()

        if steps > 1:
            # each later pass, over the vertex (0), the points made on its
            # edges (1 + i) and on its faces (1 + n + t); face t leaves at the
            # vertex the quad of the vertex, the points made on its two edges
            # at the vertex and the point made on it
            width   = 1 + n + m
            own2    = np.zeros(width)
            mid2    = np.zeros((n, width))
            end2    = np.zeros((n, width))
            cen2    = np.zeros((m, width))
            uses    = np.zeros(n, dtype=np.int64)
            own2[0] = 1.0
            for i in range(n):
                mid2[i, 0]     = 0.5
                mid2[i, 1 + i] = 0.5
                end2[i, 1 + i] = 1.0
            for t in range(m):
                f       = faces[t]
                corners = _face_corners(f2v, f)
                place   = -1
                for c in range(corners):
                    if f2v[f, c] == v:
                        if place >= 0:
                            good = False
                        place = c
                if place < 0:
                    good = False
                    continue
                a = _slot(edges, n, f2e[f, place])
                b = _slot(edges, n, f2e[f, (place + corners - 1) % corners])
                if a < 0 or b < 0 or a == b:
                    good = False
                    continue
                uses[a] += 1
                uses[b] += 1
                cen2[t, 0]         = 0.25
                cen2[t, 1 + a]     = 0.25
                cen2[t, 1 + n + t] = 0.25
                cen2[t, 1 + b]     = 0.25

            # an edge's half is on the quads of the faces e2f gives it, no other
            first2  = np.zeros((n, width))
            second2 = np.zeros((n, width))
            for i in range(n):
                given = 0
                for k in range(2):
                    if e2f[edges[i], k] < 0:
                        continue
                    given += 1
                    t = faces_of_edge[i, k]
                    if t < 0:
                        good = False
                    elif k == 0:
                        first2[i] = cen2[t]
                    else:
                        second2[i] = cen2[t]
                if uses[i] != given:
                    good = False

            step = np.zeros((width, width))
            _pass_about(own2, mid2, cen2, first2, second2, end2, n, m, border, sharp, keep_borders, step)

            # the vertex after the last pass, as a row over the points after
            # the first: row 0 of step ** (steps - 1)
            blend    = np.zeros(width)
            blend[0] = 1.0
            for _ in range(steps - 1):
                after = np.zeros(width)
                for a in range(width):
                    if blend[a] != 0.0:
                        for b in range(width):
                            after[b] += blend[a] * step[a, b]
                blend = after
            row = np.zeros(size)
            for a in range(width):
                if blend[a] != 0.0:
                    for b in range(size):
                        row[b] += blend[a] * state[a, b]
        held[v] = good

        base = starts[v]
        for k in range(size):
            cols[base + k]    = local[k]
            weights[base + k] = row[k]
