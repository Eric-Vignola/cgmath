"""
Numba kernels for sprite compositing, behind ``composite_sprite`` and
``composite_sprite_aa`` in ``geometry/utils/main.py``: the UV draws use them
to put every face, edge or point into a picture.

The ``_cv_`` kernels rasterize as OpenCV 5.0 does, pixel for pixel: a
polygon as ``cv2.fillPoly`` fills it, its antialiased outline as
``cv2.polylines`` draws it, a line as ``cv2.line`` draws it (LINE_8 or
LINE_AA, of any thickness) and a disk as ``cv2.circle`` fills it. So
``_composite_polygons``, ``_composite_lines`` and ``_composite_sprites`` can
draw every face, edge or point in one call and give the pictures of the
per-face loops in ``UVData``, and those loops draw without cv2.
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


# --------------------------------------------------------------------------- #
#          OpenCV's LINE_AA lines, thick lines and disks (drawing.cpp)          #
# --------------------------------------------------------------------------- #

# LineAA's slope correction and filter tables
_SLOPE_CORR = np.array([
    181, 181, 181, 182, 182, 183, 184, 185, 187, 188, 190, 192, 194, 196, 198, 201,
    203, 206, 209, 211, 214, 218, 221, 224, 227, 231, 235, 238, 242, 246, 250, 254,
], dtype=np.int64)
_FILTER = np.array([
    168, 177, 185, 194, 202, 210, 218, 224, 231, 236, 241, 246, 249, 252, 254, 254,
    254, 254, 252, 249, 246, 241, 236, 231, 224, 218, 210, 202, 194, 185, 177, 168,
    158, 149, 140, 131, 122, 114, 105, 97, 89, 82, 75, 68, 62, 56, 50, 45,
    40, 36, 32, 28, 25, 22, 19, 16, 14, 12, 11, 9, 8, 7, 5, 5,
], dtype=np.int64)

# SinTable: the sine of 0 to 450 degrees to 7 decimals, as OpenCV stores it
# (in floats) for ellipse2Poly
_SIN = np.array(
    [round(float(np.sin(np.deg2rad(a))), 7) for a in range(451)], dtype=np.float32
).astype(np.float64)


@njit(cache=True)
def _cv_div(a, b):
    """C's integer division: truncated toward zero"""
    q = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        q = -q
    return q


@njit(cache=True)
def _cv_round(v):
    """cvRound: to the nearest integer, halves to even"""
    return np.int64(np.rint(v))


@njit(cache=True)
def _cv_clip_line(width, height, x1, y1, x2, y2):
    """
    OpenCV's clipLine on [0, width) x [0, height), in int64: whether any of
    the segment lies there, and its ends moved onto the border if not
    """
    if width <= 0 or height <= 0:
        return False, x1, y1, x2, y2

    right  = width - 1
    bottom = height - 1
    c1 = int(x1 < 0) + int(x1 > right) * 2 + int(y1 < 0) * 4 + int(y1 > bottom) * 8
    c2 = int(x2 < 0) + int(x2 > right) * 2 + int(y2 < 0) * 4 + int(y2 > bottom) * 8

    if (c1 & c2) == 0 and (c1 | c2) != 0:
        if c1 & 12:
            a  = np.int64(0) if c1 < 8 else bottom
            x1 += np.int64(float(a - y1) * float(x2 - x1) / float(y2 - y1))
            y1 = a
            c1 = int(x1 < 0) + int(x1 > right) * 2
        if c2 & 12:
            a  = np.int64(0) if c2 < 8 else bottom
            x2 += np.int64(float(a - y2) * float(x2 - x1) / float(y2 - y1))
            y2 = a
            c2 = int(x2 < 0) + int(x2 > right) * 2
        if (c1 & c2) == 0 and (c1 | c2) != 0:
            if c1:
                a  = np.int64(0) if c1 == 1 else right
                y1 += np.int64(float(a - x1) * float(y2 - y1) / float(x2 - x1))
                x1 = a
                c1 = 0
            if c2:
                a  = np.int64(0) if c2 == 1 else right
                y2 += np.int64(float(a - x2) * float(y2 - y1) / float(x2 - x1))
                x2 = a
                c2 = 0

    return (c1 | c2) == 0, x1, y1, x2, y2


@njit(cache=True)
def _cv_blend_aa(sprite, x, y, a):
    """LineAA's pixel: toward 255 by a / 256, applied twice as OpenCV does"""
    c = np.int64(sprite[y, x])
    c += ((255 - c) * a + 127) >> 8
    c += ((255 - c) * a + 127) >> 8
    sprite[y, x] = c


@njit(cache=True)
def _cv_line_aa(sprite, x1, y1, x2, y2):
    """
    OpenCV's LineAA in 255: the line ``cv2.line`` draws with LINE_AA and
    thickness 1, its ends in 16.16 fixed point. Clipped to the sprite as
    OpenCV clips it: the ends may lie anywhere.
    """
    height = np.int64(sprite.shape[0])
    width  = np.int64(sprite.shape[1])
    inside, x1, y1, x2, y2 = _cv_clip_line(width << _XY_SHIFT, height << _XY_SHIFT, x1, y1, x2, y2)
    if not inside:
        return

    dx = x2 - x1
    dy = y2 - y1
    j  = np.int64(-1) if dx < 0 else np.int64(0)
    ax = (dx ^ j) - j
    i  = np.int64(-1) if dy < 0 else np.int64(0)
    ay = (dy ^ i) - i

    x_step = np.int64(0)
    y_step = np.int64(0)
    if ax > ay:
        dy = (dy ^ j) - j
        if j != 0:
            x1, x2 = x2, x1
            y1, y2 = y2, y1
        y_step = _cv_div(dy << _XY_SHIFT, ax | 1)
        x2 += _XY_ONE
        ecount = (x2 >> _XY_SHIFT) - (x1 >> _XY_SHIFT)
        j      = -(x1 & (_XY_ONE - 1))
        y1    += ((y_step * j) >> _XY_SHIFT) + (_XY_ONE >> 1)
        slope  = (y_step >> (_XY_SHIFT - 5)) & 0x3F
        if y_step < 0:
            slope ^= 0x3F
        i = (x1 >> (_XY_SHIFT - 7)) & 0x78
        j = (x2 >> (_XY_SHIFT - 7)) & 0x78
    else:
        dx = (dx ^ i) - i
        if i != 0:
            x1, x2 = x2, x1
            y1, y2 = y2, y1
        x_step = _cv_div(dx << _XY_SHIFT, ay | 1)
        y2 += _XY_ONE
        ecount = (y2 >> _XY_SHIFT) - (y1 >> _XY_SHIFT)
        j      = -(y1 & (_XY_ONE - 1))
        x1    += ((x_step * j) >> _XY_SHIFT) + (_XY_ONE >> 1)
        slope  = (x_step >> (_XY_SHIFT - 5)) & 0x3F
        if x_step < 0:
            slope ^= 0x3F
        i = (y1 >> (_XY_SHIFT - 7)) & 0x78
        j = (y2 >> (_XY_SHIFT - 7)) & 0x78

    slope = np.int64(0x100) if (slope & 0x20) else _SLOPE_CORR[slope]

    # the weights of the first and last pixels
    ep = np.empty(9, dtype=np.int64)
    t0 = slope << 7
    t1 = ((0x78 - i) | 4) * slope
    t2 = (j | 4) * slope
    ep[0] = 0
    ep[8] = slope
    ep[1] = ((((j - i) & 0x78) | 4) * slope >> 8) & 0x1FF
    ep[3] = ep[1]
    ep[2] = (t1 >> 8) & 0x1FF
    ep[4] = ((((j - i) + 0x80) | 4) * slope >> 8) & 0x1FF
    ep[5] = ((t1 + t0) >> 8) & 0x1FF
    ep[6] = (t2 >> 8) & 0x1FF
    ep[7] = ((t2 + t0) >> 8) & 0x1FF

    scount = np.int64(0)
    if ax > ay:
        x = x1 >> _XY_SHIFT
        while ecount >= 0:
            if 0 <= x < width:
                y    = (y1 >> _XY_SHIFT) - 1
                s    = (int(scount >= 2) + 1) & (scount | 2)
                e    = (int(ecount >= 2) + 1) & (ecount | 2)
                corr = ep[s * 3 + e]
                dist = (y1 >> (_XY_SHIFT - 5)) & 31
                a    = (corr * _FILTER[dist + 32] >> 8) & 0xFF
                if 0 <= y < height:
                    _cv_blend_aa(sprite, x, y, a)
                a = (corr * _FILTER[dist] >> 8) & 0xFF
                if 0 <= y + 1 < height:
                    _cv_blend_aa(sprite, x, y + 1, a)
                a = (corr * _FILTER[63 - dist] >> 8) & 0xFF
                if 0 <= y + 2 < height:
                    _cv_blend_aa(sprite, x, y + 2, a)
            x      += 1
            y1     += y_step
            scount += 1
            ecount -= 1
    else:
        y = y1 >> _XY_SHIFT
        while ecount >= 0:
            if 0 <= y < height:
                x    = (x1 >> _XY_SHIFT) - 1
                s    = (int(scount >= 2) + 1) & (scount | 2)
                e    = (int(ecount >= 2) + 1) & (ecount | 2)
                corr = ep[s * 3 + e]
                dist = (x1 >> (_XY_SHIFT - 5)) & 31
                a    = (corr * _FILTER[dist + 32] >> 8) & 0xFF
                if 0 <= x < width:
                    _cv_blend_aa(sprite, x, y, a)
                a = (corr * _FILTER[dist] >> 8) & 0xFF
                if 0 <= x + 1 < width:
                    _cv_blend_aa(sprite, x + 1, y, a)
                a = (corr * _FILTER[63 - dist] >> 8) & 0xFF
                if 0 <= x + 2 < width:
                    _cv_blend_aa(sprite, x + 2, y, a)
            y      += 1
            x1     += x_step
            scount += 1
            ecount -= 1


@njit(cache=True)
def _cv_line2(sprite, x1, y1, x2, y2):
    """
    OpenCV's Line2 in 255: a LINE_8 line between ends in 16.16 fixed point,
    as FillConvexPoly outlines a polygon. Clipped to the sprite.
    """
    height = np.int64(sprite.shape[0])
    width  = np.int64(sprite.shape[1])
    inside, x1, y1, x2, y2 = _cv_clip_line(width << _XY_SHIFT, height << _XY_SHIFT, x1, y1, x2, y2)
    if not inside:
        return

    dx = x2 - x1
    dy = y2 - y1
    j  = np.int64(-1) if dx < 0 else np.int64(0)
    ax = (dx ^ j) - j
    i  = np.int64(-1) if dy < 0 else np.int64(0)
    ay = (dy ^ i) - i

    x_step = np.int64(0)
    y_step = np.int64(0)
    if ax > ay:
        dy = (dy ^ j) - j
        if j != 0:
            x1, x2 = x2, x1
            y1, y2 = y2, y1
        y_step = _cv_div(dy << _XY_SHIFT, ax | 1)
        ecount = (x2 - x1) >> _XY_SHIFT
    else:
        dx = (dx ^ i) - i
        if i != 0:
            x1, x2 = x2, x1
            y1, y2 = y2, y1
        x_step = _cv_div(dx << _XY_SHIFT, ay | 1)
        ecount = (y2 - y1) >> _XY_SHIFT

    x1 += _XY_ONE >> 1
    y1 += _XY_ONE >> 1

    # the last pixel first, then the line from the first
    px = (x2 + (_XY_ONE >> 1)) >> _XY_SHIFT
    py = (y2 + (_XY_ONE >> 1)) >> _XY_SHIFT
    if 0 <= px < width and 0 <= py < height:
        sprite[py, px] = 255

    if ax > ay:
        x = x1 >> _XY_SHIFT
        while ecount >= 0:
            y = y1 >> _XY_SHIFT
            if 0 <= x < width and 0 <= y < height:
                sprite[y, x] = 255
            x      += 1
            y1     += y_step
            ecount -= 1
    else:
        y = y1 >> _XY_SHIFT
        while ecount >= 0:
            x = x1 >> _XY_SHIFT
            if 0 <= x < width and 0 <= y < height:
                sprite[y, x] = 255
            x1     += x_step
            y      += 1
            ecount -= 1


@njit(cache=True)
def _cv_fill_convex(sprite, xs, ys, npts, antialias):
    """
    OpenCV's FillConvexPoly in 255 for points in 16.16 fixed point: the
    outline first (Line2, or LineAA with antialiasing), then each row from
    one edge to the other, with LINE_8 both ends rounded to nearest, with
    LINE_AA the left one up and the right one down (rows are not re-fetched
    on the last row there, as OpenCV does). Clipped to the sprite.
    """
    height = np.int64(sprite.shape[0])
    width  = np.int64(sprite.shape[1])
    delta  = np.int64(_XY_ONE >> 1)
    if antialias:
        delta1 = np.int64(_XY_ONE - 1)
        delta2 = np.int64(0)
    else:
        delta1 = np.int64(_XY_ONE >> 1)
        delta2 = np.int64(_XY_ONE >> 1)

    p0x  = xs[npts - 1]
    p0y  = ys[npts - 1]
    xmin = xs[0]
    xmax = xs[0]
    ymin = ys[0]
    ymax = ys[0]
    imin = 0
    for k in range(npts):
        px = xs[k]
        py = ys[k]
        if py < ymin:
            ymin = py
            imin = k
        ymax = max(ymax, py)
        xmax = max(xmax, px)
        xmin = min(xmin, px)
        if antialias:
            _cv_line_aa(sprite, p0x, p0y, px, py)
        else:
            _cv_line2(sprite, p0x, p0y, px, py)
        p0x = px
        p0y = py

    xmin = (xmin + delta) >> _XY_SHIFT
    xmax = (xmax + delta) >> _XY_SHIFT
    ymin = (ymin + delta) >> _XY_SHIFT
    ymax = (ymax + delta) >> _XY_SHIFT
    if npts < 3 or xmax < 0 or ymax < 0 or xmin >= width or ymin >= height:
        return

    # the two edges walked down from the top point: left and right
    ymax  = min(ymax, height - 1)
    e_idx = np.array([imin, imin], dtype=np.int64)
    e_di  = np.array([1, npts - 1], dtype=np.int64)
    e_x   = np.array([-_XY_ONE, -_XY_ONE], dtype=np.int64)
    e_dx  = np.zeros(2, dtype=np.int64)
    e_ye  = np.array([ymin, ymin], dtype=np.int64)
    edges = np.int64(npts)
    y     = ymin

    while True:
        if (not antialias) or y < ymax or y == ymin:
            for k in range(2):
                if y >= e_ye[k]:
                    idx0 = e_idx[k]
                    di   = e_di[k]
                    idx  = idx0 + di
                    if idx >= npts:
                        idx -= npts
                    while True:
                        # C's `for (; edges-- > 0; )`
                        remaining = edges
                        edges -= 1
                        if remaining <= 0:
                            break
                        ty = (ys[idx] + delta) >> _XY_SHIFT
                        if ty > y:
                            e_ye[k]  = ty
                            e_dx[k]  = _cv_div((xs[idx] - xs[idx0]) * 2 + (ty - y), 2 * (ty - y))
                            e_x[k]   = xs[idx0]
                            e_idx[k] = idx
                            break
                        idx0 = idx
                        idx += di
                        if idx >= npts:
                            idx -= npts

        if edges < 0:
            break

        if y >= 0:
            left  = 1 if e_x[0] > e_x[1] else 0
            right = 1 - left
            xx1   = (e_x[left] + delta1) >> _XY_SHIFT
            xx2   = (e_x[right] + delta2) >> _XY_SHIFT
            if xx2 >= 0 and xx1 < width:
                if xx1 < 0:
                    xx1 = 0
                if xx2 >= width:
                    xx2 = width - 1
                for x in range(xx1, xx2 + 1):
                    sprite[y, x] = 255

        e_x[0] += e_dx[0]
        e_x[1] += e_dx[1]
        y += 1
        if y > ymax:
            break


@njit(cache=True)
def _cv_hline(sprite, y, x1, x2):
    """a row of 255 from x1 to x2, clipped to the sprite"""
    height = sprite.shape[0]
    width  = sprite.shape[1]
    if 0 <= y < height and x2 >= 0 and x1 < width:
        x1 = max(x1, 0)
        x2 = min(x2, width - 1)
        for x in range(x1, x2 + 1):
            sprite[y, x] = 255


@njit(cache=True)
def _cv_disk(sprite, cx, cy, radius):
    """OpenCV's Circle, filled, in 255: integer centre and radius, LINE_8.
    Clipped to the sprite"""
    err   = np.int64(0)
    dx    = np.int64(radius)
    dy    = np.int64(0)
    plus  = np.int64(1)
    minus = (np.int64(radius) << 1) - 1
    while dx >= dy:
        _cv_hline(sprite, cy - dy, cx - dx, cx + dx)
        _cv_hline(sprite, cy + dy, cx - dx, cx + dx)
        _cv_hline(sprite, cy - dx, cx - dy, cx + dy)
        _cv_hline(sprite, cy + dx, cx - dy, cx + dy)
        dy   += 1
        err  += plus
        plus += 2
        mask  = np.int64(0) if err <= 0 else np.int64(-1)
        err  -= minus & mask
        dx   += mask
        minus -= mask & 2


@njit(cache=True)
def _cv_disk_poly(sprite, cx, cy, radius, antialias):
    """
    OpenCV's EllipseEx for a filled full circle, in 255: centre and radius
    in 16.16 fixed point, the polygon ellipse2Poly makes (a point every 90,
    30, 18 or 5 degrees as the radius grows) filled by FillConvexPoly.
    Clipped to the sprite.
    """
    radius = abs(radius)
    delta  = (radius + (_XY_ONE >> 1)) >> _XY_SHIFT
    if delta < 3:
        delta = 90
    elif delta < 10:
        delta = 30
    elif delta < 15:
        delta = 18
    else:
        delta = 5

    n  = 360 // delta + 2
    xs = np.empty(n, dtype=np.int64)
    ys = np.empty(n, dtype=np.int64)
    m  = 0
    px_prev = np.int64(-1)
    py_prev = np.int64(-1)
    fx = float(cx)
    fy = float(cy)
    fr = float(radius)
    a  = 0
    while a < 360 + delta:
        angle = a if a <= 360 else 360
        vx = fx + fr * _SIN[450 - angle]
        vy = fy + fr * _SIN[angle]
        px = _cv_round(vx / _XY_ONE) << _XY_SHIFT
        py = _cv_round(vy / _XY_ONE) << _XY_SHIFT
        px += _cv_round(vx - float(px))
        py += _cv_round(vy - float(py))
        if px != px_prev or py != py_prev:
            xs[m] = px
            ys[m] = py
            m += 1
            px_prev = px
            py_prev = py
        a += delta

    # a polygon of one point: the centre, twice
    if m == 1:
        xs[0] = cx
        ys[0] = cy
        xs[1] = cx
        ys[1] = cy
        m = 2

    _cv_fill_convex(sprite, xs, ys, m, antialias)


@njit(cache=True)
def _cv_circle(sprite, cx, cy, radius, antialias):
    """
    ``cv2.circle(sprite, (cx, cy), radius, 255, -1, LINE_AA if antialias
    else LINE_8)``: a filled circle, integer centre and radius, clipped to
    the sprite
    """
    if antialias:
        _cv_disk_poly(sprite, np.int64(cx) << _XY_SHIFT, np.int64(cy) << _XY_SHIFT, np.int64(radius) << _XY_SHIFT, True)
    else:
        _cv_disk(sprite, cx, cy, radius)


@njit(cache=True)
def _cv_thick_line(sprite, x0, y0, x1, y1, thickness, antialias):
    """
    ``cv2.line`` of thickness above 1, in 255: OpenCV's ThickLine, a
    quadrilateral filled by FillConvexPoly and a disk at each end (Circle
    with LINE_8, EllipseEx with LINE_AA). Both ends must lie in the sprite:
    OpenCV gives other pixels for a thick line running out of the picture,
    and the draws pad each sprite by thickness - 1 so none does.
    """
    p0x = np.int64(x0) << _XY_SHIFT
    p0y = np.int64(y0) << _XY_SHIFT
    p1x = np.int64(x1) << _XY_SHIFT
    p1y = np.int64(y1) << _XY_SHIFT

    dx  = float(p0x - p1x) * (1.0 / _XY_ONE)
    dy  = float(p1y - p0y) * (1.0 / _XY_ONE)
    r   = dx * dx + dy * dy
    odd = thickness & 1
    t   = np.int64(thickness) << (_XY_SHIFT - 1)

    if abs(r) > 2.220446049250313e-16:
        r   = (float(t) + odd * _XY_ONE * 0.5) / np.sqrt(r)
        dpx = _cv_round(dy * r)
        dpy = _cv_round(dx * r)
        xs  = np.array([p0x + dpx, p0x - dpx, p1x - dpx, p1x + dpx], dtype=np.int64)
        ys  = np.array([p0y + dpy, p0y - dpy, p1y - dpy, p1y + dpy], dtype=np.int64)
        _cv_fill_convex(sprite, xs, ys, 4, antialias)

    for _ in range(2):
        if antialias:
            _cv_disk_poly(sprite, p0x, p0y, t, True)
        else:
            _cv_disk(sprite, (p0x + (_XY_ONE >> 1)) >> _XY_SHIFT, (p0y + (_XY_ONE >> 1)) >> _XY_SHIFT, (t + (_XY_ONE >> 1)) >> _XY_SHIFT)
        p0x = p1x
        p0y = p1y


@njit(cache=True)
def _cv_any_line(sprite, x0, y0, x1, y1, thickness, antialias):
    """
    ``cv2.line(sprite, (x0, y0), (x1, y1), 255, thickness, LINE_AA if
    antialias else LINE_8)``, thickness 1 or more: both ends must lie in the
    sprite
    """
    if thickness > 1:
        _cv_thick_line(sprite, x0, y0, x1, y1, thickness, antialias)
    elif antialias:
        _cv_line_aa(
            sprite,
            np.int64(x0) << _XY_SHIFT,
            np.int64(y0) << _XY_SHIFT,
            np.int64(x1) << _XY_SHIFT,
            np.int64(y1) << _XY_SHIFT,
        )
    else:
        _cv_line(sprite, x0, y0, x1, y1)


@njit(cache=True)
def _cv_polyline(sprite, xs, ys, count, antialias):
    """
    ``cv2.polylines(sprite, [points], True, 255, 1, LINE_AA if antialias
    else LINE_8)``: a closed outline, from the last point to the first and
    then along the points. Every point must lie in the sprite.
    """
    if count <= 0:
        return
    px = np.int64(xs[count - 1])
    py = np.int64(ys[count - 1])
    for k in range(count):
        qx = np.int64(xs[k])
        qy = np.int64(ys[k])
        if antialias:
            _cv_line_aa(sprite, px << _XY_SHIFT, py << _XY_SHIFT, qx << _XY_SHIFT, qy << _XY_SHIFT)
        else:
            _cv_line(sprite, px, py, qx, qy)
        px = qx
        py = qy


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
    antialias,
    buffer,
    mask,
    colors,
    indices,
    counts,
    overlaps,
    ratios,
):
    """
    Draws every face as ``UVData.draw_faces``' loop does with cv2: each face
    of 3 points or more is filled as ``cv2.fillPoly`` fills it in a sprite
    the size of its bounding box; with antialiasing each of its contours is
    outlined as ``cv2.polylines`` outlines it with LINE_AA in a second sprite,
    blended into the first by ``_composite_sprite_aa``; then the sprite is
    composited with ``_composite_sprite``, in order.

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
    antialias : None or True
        True to outline the faces; None not to, and numba then compiles the
        fill alone, without the outline.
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
    if antialias is None:
        outlines = np.empty(0, dtype=np.uint8)
    else:
        outlines = np.empty(max_area, dtype=np.uint8)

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
            n_cont    = 1
            starts[0] = 0
            starts[1] = n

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

        # the antialiased outline of each contour, blended in
        if antialias is not None:
            outlines[: width * height] = 0
            outline = outlines[: width * height].reshape((height, width))
            for c in range(n_cont):
                _cv_polyline(outline, xs[starts[c]:], ys[starts[c]:], starts[c + 1] - starts[c], True)
            _composite_sprite_aa(outline, sprite)

        offset[0] = min_x
        offset[1] = min_y
        count, overlap, ratio = _composite_sprite(sprite, buffer, mask, offset, colors[i])
        counts[indices[i]]   = count
        overlaps[indices[i]] = overlap
        ratios[indices[i]]   = ratio


@njit(cache=True)
def _composite_lines(edges, thickness, antialias, buffer, mask, colors, indices, counts, overlaps, ratios):
    """
    Draws every edge as ``UVData.draw_edges``' loop does with cv2: each edge
    is drawn as ``cv2.line`` draws it in a sprite the size of its bounding
    box grown by thickness - 1 on each side, then composited with
    ``_composite_sprite``, in order.

    ``edges`` holds the pixel positions of the two ends of each edge (E, 2,
    2). ``thickness`` is None for lines of thickness 1, else the thickness;
    ``antialias`` None for LINE_8, else whether to antialias. numba compiles
    the lines each kind of call draws and no others: thin LINE_8 (None,
    None), thin LINE_AA (None, True), thick of either kind (int, bool). The
    other arguments are as ``_composite_polygons`` takes them.
    """
    n_edges = edges.shape[0]
    pad     = np.int64(0)
    if thickness is not None:
        pad = thickness - 1

    max_area = 1
    for i in range(n_edges):
        width    = abs(np.int64(edges[i, 1, 0]) - np.int64(edges[i, 0, 0])) + 1 + 2 * pad
        height   = abs(np.int64(edges[i, 1, 1]) - np.int64(edges[i, 0, 1])) + 1 + 2 * pad
        max_area = max(max_area, width * height)

    sprites = np.empty(max_area, dtype=np.uint8)
    offset  = np.empty(2, dtype=np.int32)

    for i in range(n_edges):
        x0 = np.int64(edges[i, 0, 0])
        y0 = np.int64(edges[i, 0, 1])
        x1 = np.int64(edges[i, 1, 0])
        y1 = np.int64(edges[i, 1, 1])

        min_x  = min(x0, x1) - pad
        min_y  = min(y0, y1) - pad
        width  = max(x0, x1) + pad - min_x + 1
        height = max(y0, y1) + pad - min_y + 1
        sprites[: width * height] = 0
        sprite = sprites[: width * height].reshape((height, width))

        if thickness is not None and thickness > 1:
            if antialias is None:
                _cv_thick_line(sprite, x0 - min_x, y0 - min_y, x1 - min_x, y1 - min_y, thickness, False)
            else:
                _cv_thick_line(sprite, x0 - min_x, y0 - min_y, x1 - min_x, y1 - min_y, thickness, antialias)
        elif antialias is None or not antialias:
            _cv_line(sprite, x0 - min_x, y0 - min_y, x1 - min_x, y1 - min_y)
        else:
            _cv_line_aa(
                sprite,
                (x0 - min_x) << _XY_SHIFT,
                (y0 - min_y) << _XY_SHIFT,
                (x1 - min_x) << _XY_SHIFT,
                (y1 - min_y) << _XY_SHIFT,
            )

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