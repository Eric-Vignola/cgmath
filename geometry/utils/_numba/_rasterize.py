"""
Numba kernels for sprite compositing, behind ``composite_sprite`` and
``composite_sprite_aa`` in ``geometry/utils/main.py``: the UV draws use them
to put every face, edge or point into a picture.

The ``_cv_`` kernels rasterize a line or a polygon as OpenCV does with
LINE_8 (``cv2.line`` with thickness 1, ``cv2.fillPoly``), pixel for pixel, so
that ``_composite_polygons``, ``_composite_lines`` and ``_composite_sprites``
can draw every face, edge or point in one call and give the pictures the
per-face loops in ``UVData`` give.
"""

import numpy as np
from numba import njit


@njit(fastmath=True, parallel=False, cache=True)
def _composite_sprite(sprite, buffer, mask, offset, color):
    """
    Composites a sprite to a buffer and computes the overlap to a mask.

    Runs on one thread: the draws call it for every face, edge or point, on a
    sprite the size of it, too small to repay starting the parallel threads.

    Parameters
    ----------
    sprite : np.ndarray
        Grayscale sprite image (H, W), uint8, values 0-255.
    buffer : np.ndarray
        RGB destination buffer (H, W, 3), uint8.
    mask : np.ndarray or None
        Existing mask to check for overlaps (H, W, 3), uint8, or None to
        skip the test: numba compiles that case without it, and overlap and
        ratio stay 0.
    offset : np.ndarray
        (x, y) position to place sprite, int32.
    color : np.ndarray
        RGB color tint (3,), uint8.

    Returns
    -------
    tuple
        (count, overlap, ratio) - pixel count, overlap count, overlap ratio.
    """
    count   = 0
    overlap = 0
    ratio   = 0.0

    for x in range(sprite.shape[1]):
        xx = offset[0] + x

        if xx >= 0 and xx < buffer.shape[1]:
            for y in range(sprite.shape[0]):
                yy = offset[1] + y

                if yy >= 0 and yy < buffer.shape[0]:
                    if sprite[y, x] > 0:
                        count += 1

                        # blend in the color
                        w = float(sprite[y, x]) / 255.0
                        c = 0.0

                        for i in range(3):
                            c                 = float(color[i]) - float(buffer[yy, xx, i])
                            c                 = np.round(c * w)
                            c                 = c + float(buffer[yy, xx, i])
                            buffer[yy, xx, i] = c

                        if mask is not None:
                            if np.sum(mask[yy, xx]) > 0:
                                overlap += 1

    if count > 0:
        ratio = overlap / count

    return count, overlap, ratio


@njit(fastmath=True, parallel=False, cache=True)
def _composite_sprite_aa(sprite, sprite_buffer):
    """
    Composites an antialiased sprite to a grayscale sprite buffer.

    Each pixel blends toward white (255) based on sprite intensity.

    Runs on one thread: the draws call it for every face, on a sprite the
    size of that face, too small to repay starting the parallel threads.

    Parameters
    ----------
    sprite : np.ndarray
        Grayscale sprite (H, W), uint8, values 0-255.
    sprite_buffer : np.ndarray
        Grayscale destination buffer (H, W), uint8. Modified in-place.
    """
    for y in range(sprite.shape[0]):
        for x in range(sprite.shape[1]):
            if sprite[y, x] > 0:
                w = float(sprite[y, x]) / 255.0
                c = 255.0 - float(sprite_buffer[y, x])
                c = np.round(c * w)
                c = c + float(sprite_buffer[y, x])
                sprite_buffer[y, x] = c


# --------------------------------------------------------------------------- #
#                   OpenCV's LINE_8 rasterization, batched                    #
# --------------------------------------------------------------------------- #

# OpenCV's fixed point for polygon edges (drawing.cpp: XY_SHIFT, XY_ONE)
_XY_SHIFT = 16
_XY_ONE   = 1 << _XY_SHIFT
_INT_MAX  = 2147483647


@njit(cache=True)
def _cv_line(sprite, x0, y0, x1, y1):
    """
    Sets to 255 the pixels ``cv2.line`` sets with thickness 1 and LINE_8.

    OpenCV's Line() walks a LineIterator from the left end (leftToRight):
    Bresenham with the error starting at dx - 2 dy on the major axis, both
    ends included. Both ends must lie in the sprite: the draws size each
    sprite to its face or edge, so OpenCV clips nothing there either.
    """
    if x1 < x0:
        x0, y0, x1, y1 = x1, y1, x0, y0

    dx = x1 - x0
    dy = y1 - y0
    sy = 1
    if dy < 0:
        dy = -dy
        sy = -1

    steep = dy > dx
    if steep:
        dx, dy = dy, dx

    err   = dx - (dy + dy)
    plus  = dx + dx
    minus = -(dy + dy)

    x = x0
    y = y0
    for _ in range(dx + 1):
        sprite[y, x] = 255

        if err < 0:
            err += minus + plus
            if steep:
                x += 1
            else:
                y += sy
        else:
            err += minus

        if steep:
            y += sy
        else:
            x += 1


@njit(cache=True)
def _cv_poly_edges(sprite, xs, ys, count, ey0, ey1, ex, edx, n):
    """
    OpenCV's CollectPolyEdges for one closed contour, as ``cv2.fillPoly``
    runs it with LINE_8, shift 0 and every point in the sprite.

    Draws each edge with ``_cv_line``, and records each edge that is not
    horizontal from its upper end: rows ``ey0`` to ``ey1``, ``ex`` in 16.16
    fixed point, ``edx`` per row as C++ divides (truncated). Returns the
    edge count after the contour's edges.
    """
    px = xs[count - 1]
    py = ys[count - 1]

    for i in range(count):
        qx = xs[i]
        qy = ys[i]
        _cv_line(sprite, px, py, qx, qy)

        if py != qy:
            x0   = px << _XY_SHIFT
            x1   = qx << _XY_SHIFT
            num  = x1 - x0
            den  = qy - py
            step = abs(num) // abs(den)
            if (num < 0) != (den < 0):
                step = -step

            if py < qy:
                ey0[n] = py
                ey1[n] = qy
                ex[n]  = x0
            else:
                ey0[n] = qy
                ey1[n] = py
                ex[n]  = x1
            edx[n] = step
            n += 1

        px = qx
        py = qy

    return n


@njit(cache=True)
def _cv_edge_before(a, b, ey0, ex, edx):
    """OpenCV's CmpEdges: by upper row, then x, then dx"""
    if ey0[a] != ey0[b]:
        return ey0[a] < ey0[b]
    if ex[a] != ex[b]:
        return ex[a] < ex[b]
    return edx[a] < edx[b]


@njit(cache=True)
def _cv_fill_edges(sprite, ey0, ey1, ex, edx, nxt, order, total):
    """
    OpenCV's FillEdgeCollection for LINE_8, on the first ``total`` edges.

    Fills each row between pairs of edges (even-odd), from the x of the left
    edge rounded up to the x of the right one rounded down, both included;
    an edge covers rows ``ey0`` to ``ey1 - 1``. (OpenCV 5.0.0 does this; a
    rule rounding both ends to nearest differs from it in a third of random
    polygons.) The active edge list, its insertions
    and its bubble sort follow OpenCV's, so crossing and coincident edges
    pair up as they do there. ``nxt`` holds ``total + 1`` links, ``order``
    ``total`` indices.
    """
    if total < 2:
        return

    height = sprite.shape[0]
    width  = sprite.shape[1]

    y_min = np.int64(_INT_MAX)
    y_max = np.int64(-_INT_MAX - 1)
    x_min = np.int64(0x7FFFFFFFFFFFFFFF)
    x_max = np.int64(-1)
    for i in range(total):
        x_end = ex[i] + (ey1[i] - ey0[i]) * edx[i]
        y_min = min(y_min, ey0[i])
        y_max = max(y_max, ey1[i])
        x_min = min(x_min, min(ex[i], x_end))
        x_max = max(x_max, max(ex[i], x_end))

    if y_max < 0 or y_min >= height or x_max < 0 or x_min >= (np.int64(width) << _XY_SHIFT):
        return

    # sort the edges (insertion sort, edges per face are few)
    for i in range(total):
        j = i - 1
        while j >= 0 and _cv_edge_before(i, order[j], ey0, ex, edx):
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = i

    head = total  # OpenCV's tmp: the active list hangs from it
    nxt[head] = -1
    i         = 0
    y_max     = min(y_max, height)

    for y in range(ey0[order[0]], y_max):
        draw     = False
        clipline = y < 0
        prelast  = head
        last     = nxt[head]

        while True:
            e_y0 = ey0[order[i]] if i < total else np.int64(_INT_MAX)
            if last < 0 and e_y0 != y:
                break

            # drop the edge whose lower end this row reaches
            if last >= 0 and ey1[last] == y:
                nxt[prelast] = nxt[last]
                last         = nxt[last]
                continue

            keep_prelast = prelast
            if last >= 0 and (e_y0 > y or ex[last] < ex[order[i]]):
                # go to the next edge in the active list
                prelast = last
                last    = nxt[last]
            elif i < total:
                # insert the edge whose upper end this row reaches
                e            = order[i]
                nxt[prelast] = e
                nxt[e]       = last
                prelast      = e
                i += 1
            else:
                break

            if draw:
                if not clipline:
                    if ex[keep_prelast] > ex[prelast]:
                        x1 = (ex[prelast] + _XY_ONE - 1) >> _XY_SHIFT
                        x2 = ex[keep_prelast] >> _XY_SHIFT
                    else:
                        x1 = (ex[keep_prelast] + _XY_ONE - 1) >> _XY_SHIFT
                        x2 = ex[prelast] >> _XY_SHIFT

                    if x1 < width and x2 >= 0:
                        if x1 < 0:
                            x1 = 0
                        if x2 >= width:
                            x2 = width - 1
                        for x in range(x1, x2 + 1):
                            sprite[y, x] = 255

                ex[keep_prelast] += edx[keep_prelast]
                ex[prelast]      += edx[prelast]

            draw = not draw

        # sort the active list by x (bubble sort)
        keep_prelast = -1
        while True:
            prelast       = head
            last          = nxt[head]
            last_exchange = -1

            while last != keep_prelast and last >= 0 and nxt[last] >= 0:
                te = nxt[last]
                if ex[last] > ex[te]:
                    nxt[prelast]  = te
                    nxt[last]     = nxt[te]
                    nxt[te]       = last
                    prelast       = te
                    last_exchange = prelast
                else:
                    prelast = last
                    last    = te

            if last_exchange < 0:
                break
            keep_prelast = last_exchange
            if keep_prelast == nxt[head] or keep_prelast == head:
                break


@njit(cache=True)
def _cv_fill_poly(sprite, xs, ys, starts, n_contours, ey0, ey1, ex, edx, nxt, order):
    """
    Sets to 255 the pixels ``cv2.fillPoly(sprite, contours, 255)`` sets:
    contour c is ``xs[starts[c]:starts[c + 1]]``, ``ys`` alike, every point in
    the sprite. The edge arrays hold one edge per point, ``nxt`` one more.
    """
    total = 0
    for c in range(n_contours):
        start = starts[c]
        count = starts[c + 1] - start
        if count > 0:
            total = _cv_poly_edges(
                sprite, xs[start:], ys[start:], count, ey0, ey1, ex, edx, total
            )
    _cv_fill_edges(sprite, ey0, ey1, ex, edx, nxt, order, total)


@njit(cache=True)
def _face_bounds(points, vertex_indices, i):
    """the point count and bounding box of face i, its -1 entries skipped"""
    count = 0
    min_x = np.int64(0)
    min_y = np.int64(0)
    max_x = np.int64(0)
    max_y = np.int64(0)

    for k in range(vertex_indices.shape[1]):
        v = vertex_indices[i, k]
        if v >= 0:
            x = np.int64(points[v, 0])
            y = np.int64(points[v, 1])
            if count == 0:
                min_x = x
                max_x = x
                min_y = y
                max_y = y
            else:
                min_x = min(min_x, x)
                max_x = max(max_x, x)
                min_y = min(min_y, y)
                max_y = max(max_y, y)
            count += 1

    return count, min_x, min_y, max_x, max_y


@njit(cache=True)
def _composite_polygons(
    points,
    vertex_indices,
    hole_slot,
    slot_contours,
    contour_starts,
    contour_vertices,
    buffer,
    mask,
    colors,
    indices,
    counts,
    overlaps,
    ratios,
):
    """
    Draws every face as ``UVData.draw_faces``' loop does with cv2 and no
    antialiasing: each face of 3 points or more is filled as ``cv2.fillPoly``
    fills it in a sprite the size of its bounding box, then composited with
    ``_composite_sprite``, in order.

    Parameters
    ----------
    points : np.ndarray
        Pixel positions (N, 2), integers.
    vertex_indices : np.ndarray
        The points of each face (F, M), -1 for none.
    hole_slot : np.ndarray
        (F,) -1 for a face without holes, else its slot in ``slot_contours``.
    slot_contours, contour_starts, contour_vertices : np.ndarray
        The contours of the faces with holes: slot s has contours
        ``slot_contours[s]`` to ``slot_contours[s + 1] - 1``, the outer one
        first; contour c has the points ``contour_vertices[contour_starts[c]
        :contour_starts[c + 1]]``.
    buffer, mask : np.ndarray
        As ``_composite_sprite`` takes them; mask may be None.
    colors : np.ndarray
        (F, 3) uint8, the colour of each face.
    indices : np.ndarray
        (F,) where face i writes into ``counts``, ``overlaps`` and ``ratios``.
    """
    n_faces = vertex_indices.shape[0]
    n_cols  = vertex_indices.shape[1]

    # scratch for the largest face: its sprite, its points, its edges
    max_area   = 1
    max_points = 1
    for i in range(n_faces):
        count, min_x, min_y, max_x, max_y = _face_bounds(points, vertex_indices, i)
        if count >= 3:
            max_area   = max(max_area, (max_x - min_x + 1) * (max_y - min_y + 1))
            max_points = max(max_points, count)
    for s in range(slot_contours.shape[0] - 1):
        span       = contour_starts[slot_contours[s + 1]] - contour_starts[slot_contours[s]]
        max_points = max(max_points, span)

    sprites = np.empty(max_area, dtype=np.uint8)
    xs      = np.empty(max_points, dtype=np.int64)
    ys      = np.empty(max_points, dtype=np.int64)
    ey0     = np.empty(max_points, dtype=np.int64)
    ey1     = np.empty(max_points, dtype=np.int64)
    ex      = np.empty(max_points, dtype=np.int64)
    edx     = np.empty(max_points, dtype=np.int64)
    nxt     = np.empty(max_points + 1, dtype=np.int64)
    order   = np.empty(max_points, dtype=np.int64)
    starts  = np.zeros(2, dtype=np.int64)
    offset  = np.empty(2, dtype=np.int32)

    for i in range(n_faces):
        count, min_x, min_y, max_x, max_y = _face_bounds(points, vertex_indices, i)
        if count < 3:
            continue

        width  = max_x - min_x + 1
        height = max_y - min_y + 1
        sprites[: width * height] = 0
        sprite = sprites[: width * height].reshape((height, width))

        slot = hole_slot[i]
        if slot < 0:
            # one contour: the face's points in order
            n = 0
            for k in range(n_cols):
                v = vertex_indices[i, k]
                if v >= 0:
                    xs[n] = np.int64(points[v, 0]) - min_x
                    ys[n] = np.int64(points[v, 1]) - min_y
                    n += 1
            starts[0] = 0
            starts[1] = n
            _cv_fill_poly(sprite, xs, ys, starts, 1, ey0, ey1, ex, edx, nxt, order)

        else:
            # the outer contour, then each hole
            first  = contour_starts[slot_contours[slot]]
            n_cont = slot_contours[slot + 1] - slot_contours[slot]
            if starts.shape[0] < n_cont + 1:
                starts = np.zeros(n_cont + 1, dtype=np.int64)
            for c in range(n_cont + 1):
                starts[c] = contour_starts[slot_contours[slot] + c] - first
            for k in range(starts[n_cont]):
                v     = contour_vertices[first + k]
                xs[k] = np.int64(points[v, 0]) - min_x
                ys[k] = np.int64(points[v, 1]) - min_y
            _cv_fill_poly(sprite, xs, ys, starts, n_cont, ey0, ey1, ex, edx, nxt, order)

        offset[0] = min_x
        offset[1] = min_y
        count, overlap, ratio = _composite_sprite(sprite, buffer, mask, offset, colors[i])
        counts[indices[i]]   = count
        overlaps[indices[i]] = overlap
        ratios[indices[i]]   = ratio


@njit(cache=True)
def _composite_lines(edges, buffer, mask, colors, indices, counts, overlaps, ratios):
    """
    Draws every edge as ``UVData.draw_edges``' loop does with cv2, thickness 1
    and no antialiasing: each edge is drawn as ``cv2.line`` draws it in a
    sprite the size of its bounding box, then composited with
    ``_composite_sprite``, in order.

    ``edges`` holds the pixel positions of the two ends of each edge (E, 2,
    2); the other arguments are as ``_composite_polygons`` takes them.
    """
    n_edges = edges.shape[0]

    max_area = 1
    for i in range(n_edges):
        width    = abs(np.int64(edges[i, 1, 0]) - np.int64(edges[i, 0, 0])) + 1
        height   = abs(np.int64(edges[i, 1, 1]) - np.int64(edges[i, 0, 1])) + 1
        max_area = max(max_area, width * height)

    sprites = np.empty(max_area, dtype=np.uint8)
    offset  = np.empty(2, dtype=np.int32)

    for i in range(n_edges):
        x0 = np.int64(edges[i, 0, 0])
        y0 = np.int64(edges[i, 0, 1])
        x1 = np.int64(edges[i, 1, 0])
        y1 = np.int64(edges[i, 1, 1])

        min_x  = min(x0, x1)
        min_y  = min(y0, y1)
        width  = max(x0, x1) - min_x + 1
        height = max(y0, y1) - min_y + 1
        sprites[: width * height] = 0
        sprite = sprites[: width * height].reshape((height, width))

        _cv_line(sprite, x0 - min_x, y0 - min_y, x1 - min_x, y1 - min_y)

        offset[0] = min_x
        offset[1] = min_y
        count, overlap, ratio = _composite_sprite(sprite, buffer, mask, offset, colors[i])
        counts[indices[i]]   = count
        overlaps[indices[i]] = overlap
        ratios[indices[i]]   = ratio


@njit(cache=True)
def _composite_sprites(sprite, offsets, buffer, mask, colors, indices, counts, overlaps, ratios):
    """
    Composites one sprite at each of ``offsets`` (P, 2) with
    ``_composite_sprite``, in order, as ``UVData.draw_points``' loop does; the
    other arguments are as ``_composite_polygons`` takes them.
    """
    offset = np.empty(2, dtype=np.int32)

    for i in range(offsets.shape[0]):
        offset[0] = offsets[i, 0]
        offset[1] = offsets[i, 1]
        count, overlap, ratio = _composite_sprite(sprite, buffer, mask, offset, colors[i])
        counts[indices[i]]   = count
        overlaps[indices[i]] = overlap
        ratios[indices[i]]   = ratio