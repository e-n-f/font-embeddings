"""Waist: how high the middle bars of a font's capitals sit, and a bend that moves them.

The training fonts put the middle bar of E within a narrow band (half of the cap
height, give or take 0.05; the lowest of two thousand is at 0.40), so a design whose
bars sit far lower or higher, like an Art Deco face with its E barred at a quarter of
its height, is outside what the model can carry from one letter to another.  Fine-tuning
draws the E it is shown, but F, H, B, P and R come out barred in the middle.

`decode --waist` puts that right after decoding: it measures the waist (the middle bar
of E, F and H, as a fraction of cap height) of the specimen's own glyphs and of the
decoded capitals the specimen lacks, and bends those capitals vertically, so that the
height the decoder put its bars at moves to the specimen's.  The bend is piecewise
linear and leaves alone the bands a stroke wide at the baseline, at cap height and
around the bar itself, so horizontal strokes keep their thickness; what stretches or
shrinks are the open parts between them.

Only the letters with a bar across the waist are bent (A E F H).  In Manifesto, the
face of the Malenia titles, the low bars do not go with low bowls or joins: its B has
a small upper bowl over a large lower one (bending the B down squashed the wrong
bowl), and the bowls of P and R, the bar of G, the junctions of K, X and Y and the
spine of S sit where they do in other fonts; bending K and X down also broke their
strokes apart.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

from .layout import CHAR_INDEX

# the capitals with a bar across the waist; the others have nothing there that follows
# the bars (see above), and bending them only kinks their strokes
CAPS = "AEFH"
BARRED = "EFH"


def _runs(v):
    v = np.r_[False, v, False].astype(int)
    d = np.diff(v)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def bar_height(g, ch):
    """Height of the middle bar of E, F or H as a fraction of the glyph's height
    (0 at its foot, 1 at its top), or None when the glyph does not read as one."""
    b = np.asarray(g) > 0.5
    if b.sum() < 15:
        return None
    ys = np.flatnonzero(b.any(1))
    top, bot = ys[0], ys[-1]
    h = bot - top + 1
    if h < 8:
        return None
    stems = _runs(b[top:bot + 1].sum(0) > 0.75 * h)
    if not stems:
        return None
    if ch in "EF":
        x0 = stems[0][1] + 1
        x1 = np.flatnonzero(b.any(0))[-1]
        if x1 - x0 < 3:
            return None
        rs = _runs(b[:, x0:x1 + 1].sum(1) >= max(2, 0.3 * (x1 - x0 + 1)))
        rs = [r for r in rs if r[1] - r[0] < 0.3 * h]
        if len(rs) != (3 if ch == "E" else 2):
            return None
        r = rs[1]
    else:
        if len(stems) != 2:
            return None
        x0, x1 = stems[0][1] + 1, stems[1][0] - 1
        if x1 - x0 < 2:
            return None
        rs = _runs(b[:, x0:x1 + 1].sum(1) >= 0.8 * (x1 - x0 + 1))
        rs = [r for r in rs if r[0] > top + 0.1 * h and r[1] < bot - 0.1 * h]
        if len(rs) != 1:
            return None
        r = rs[0]
    return (bot - (r[0] + r[1]) / 2) / h


def waist(glyphs, which):
    """Median bar height over the E, F and H in `which` (a set of characters), or None."""
    v = [bar_height(glyphs[CHAR_INDEX[c]], c) for c in BARRED if c in which]
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def cap_band(glyphs):
    """(top, baseline) rows of the capitals, and the stroke weight in rows."""
    tops, bots, ws = [], [], []
    for c in "EFHILNTUZ":
        b = glyphs[CHAR_INDEX[c]] > 0.5
        ys = np.flatnonzero(b.any(1))
        if len(ys) < 4:
            continue
        tops.append(ys[0]); bots.append(ys[-1] + 1)
        dt = ndimage.distance_transform_edt(b)
        ridge = (dt >= ndimage.maximum_filter(dt, 3)) & b
        if ridge.any():
            ws.append(2 * np.median(dt[ridge]))
    if not tops:
        return None
    return float(np.median(tops)), float(np.median(bots)), float(np.median(ws)) if ws else 2.0


def bend(g, top, base, have, want, stroke):
    """Bend one glyph [r, r] vertically so a bar at fraction `have` of the cap height
    (measured up from `base`, the baseline row) lands at `want`."""
    h = base - top
    s = min(stroke / h, 0.12)
    lo, hi = s, 1 - s
    half = s / 2
    want = float(np.clip(want, lo + half + 0.02, hi - half - 0.02))
    have = float(np.clip(have, lo + half + 0.02, hi - half - 0.02))
    # output fraction -> input fraction: fixed bands at the foot, the top and the bar
    fo = [-10, 0, lo, want - half, want + half, hi, 1, 10]
    fi = [-10, 0, lo, have - half, have + half, hi, 1, 10]
    r = g.shape[0]
    rows = np.arange(r, dtype=np.float64) + 0.5
    # a smooth monotone curve through the anchors, so diagonals bow a little rather than kink
    src = base - PchipInterpolator(fo, fi)((base - rows) / h) * h - 0.5
    yy = np.repeat(src[:, None], g.shape[1], 1)
    xx = np.repeat(np.arange(g.shape[1], dtype=np.float64)[None], r, 0)
    return ndimage.map_coordinates(g, [yy, xx], order=1, mode="constant", cval=0.0).astype(g.dtype)


def apply(glyphs, shown, specimen_glyphs, verbose=None):
    """Bend the decoded capitals the specimen does not show so their bars sit at the
    specimen's waist.  glyphs: decoded [N, r, r]; shown: bool [N]; specimen_glyphs: the
    specimen's own cells [N, r', r'].  Returns (glyphs, message)."""
    seen = {c for c in CAPS if shown[CHAR_INDEX[c]]}
    want = waist(specimen_glyphs, seen)
    if want is None:
        return glyphs, "waist: the specimen shows no E, F or H with a measurable middle bar"
    unseen = [c for c in CAPS if c not in seen]
    own = {c: bar_height(glyphs[CHAR_INDEX[c]], c) for c in BARRED if c in unseen}
    own = {c: v for c, v in own.items() if v is not None}
    # letters without a bar of their own (B, K, X, ...) bend from the H's bar: of the
    # three it is the one most like their middles, and fine-tuning moves it least
    have = own.get("H", float(np.median(list(own.values()))) if own else None)
    note = ""
    if have is None:
        have, note = 0.5, " (assumed: no unseen E, F or H to measure)"
    band = cap_band(glyphs)
    if band is None or not unseen:
        return glyphs, "waist: nothing to bend"
    top, base, stroke = band
    out = glyphs.copy()
    for c in unseen:
        i = CHAR_INDEX[c]
        out[i] = bend(glyphs[i], top, base, own.get(c, have), want, stroke)
    mine = "".join(f", {c} {v:.2f}" for c, v in own.items() if c != "H")
    return out, (f"waist: specimen {want:.2f}, decoded {have:.2f}{note}{mine}; bent {''.join(unseen)}")
