"""
Numba kernels for sprite compositing, behind ``composite_sprite`` and
``composite_sprite_aa`` in ``geometry/utils/main.py``: the UV draws use them
to put every face, edge or point into a picture.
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