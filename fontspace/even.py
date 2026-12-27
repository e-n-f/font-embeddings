"""Even out a specimen whose letters are not all to one scale.

In hand lettering each letter may have a size of its own, and a typewriter's small capitals
and figures are far smaller than its capitals.  The encoder looks for one font that has all
those sizes, lands between them, and the decoder draws a blur.  Here each shown letter is
resized toward the size at which it best matches what the font as a whole suggests for it,
the font is encoded again from those, and so on until they agree.  Which letters are the odd
ones is not said anywhere: the typical letter stays as it is and the others come to it.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, maximum_filter

from .layout import BASELINE_FRAC

SIZES = np.linspace(-0.7, 0.7, 29)      # log of the sizes tried
SHIFTS = np.arange(-3, 4) * 0.02        # and of the distances up or down, in cells
SIZE_COST, SHIFT_COST = 0.35, 6.0       # what departing from the letter as shown costs, in overlap
ROUNDS = 5
LEAVE = 0.04                            # resizing by less than this is not worth redrawing for


def outline(g):
    """Signed distance to the edge of the ink, and half the thickness of the thinner strokes,
    both in cells; None if there is next to no ink."""
    ink = g > 0.5
    if ink.sum() < 4:
        return None
    d = distance_transform_edt(ink) - distance_transform_edt(~ink)
    d = np.where(abs(d) <= 1, np.clip(g - 0.5, -0.5, 0.5), d - np.sign(d) * 0.5)
    middle = d[(d >= maximum_filter(d, 3)) & (d > 0.4)]
    return d / len(g), (np.percentile(middle, 15) if len(middle) else 0) / len(g)


def resized(shape, size, shift, res):
    """The letter e^size times as large about the baseline, its strokes as thick as they were."""
    d, half = shape
    n, s = len(d), np.exp(size)
    y, x = (np.mgrid[:res, :res] + 0.5) / res
    at = [((y - BASELINE_FRAC - shift) / s + BASELINE_FRAC) * n - 0.5, ((x - 0.5) / s + 0.5) * n - 0.5]
    d = s * map_coordinates(d, at, order=1, mode="nearest") - (s - 1) * half
    return np.clip(d * res + 0.5, 0, 1).astype(np.float32)


def even_out(glyphs, mask, encode, plain, res=64):
    """glyphs [characters, cell, cell], mask: which are shown.  encode(glyphs, mask) -> z, at res;
    plain(z, ids) -> what the decoder draws for them, [n, res, res].
    -> the glyphs with the shown ones evened out, and {id: log of its resizing}."""
    soft = lambda x: gaussian_filter(x, (0, 1.5, 1.5))
    shapes = {i: outline(glyphs[i]) for i in np.flatnonzero(mask)}
    shapes = {i: s for i, s in shapes.items() if s is not None}
    if not shapes:
        return glyphs, {}
    ids = np.array(list(shapes))
    mask = np.isin(np.arange(len(mask)), ids)
    tries = [soft(np.stack([resized(s, k, 0, res) for k in SIZES])) for s in shapes.values()]
    size, shift = np.zeros(len(ids)), np.zeros(len(ids))
    for _ in range(ROUNDS):
        now = np.zeros((len(mask), res, res), np.float32)
        for i, k, t in zip(ids, size, shift):
            now[i] = resized(shapes[i], k, t, res)
        want = soft(plain(encode(now, mask), ids))
        for j, ways in enumerate(tries):
            best = (-np.inf, 0, 0)
            for t in SHIFTS:
                t = round(t * res)
                p = np.roll(want[j], -t, 0)
                same = 2 * np.minimum(ways, p).sum((1, 2)) / (ways.sum((1, 2)) + p.sum())
                same = same - SIZE_COST * SIZES ** 2 - SHIFT_COST * (t / res) ** 2
                k = same.argmax()
                best = max(best, (same[k], SIZES[k], t / res))
            size[j], shift[j] = (size[j] + best[1]) / 2, (shift[j] + best[2]) / 2
        size, shift = size - np.median(size), shift - np.median(shift)
    out = glyphs.copy()
    for i, k, t in zip(ids, size, shift):
        if abs(k) > LEAVE or abs(t) > LEAVE / 4:
            out[i] = resized(shapes[i], k, t, glyphs.shape[1])
    return out, dict(zip(ids.tolist(), size.tolist()))
