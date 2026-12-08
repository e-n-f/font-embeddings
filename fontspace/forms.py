"""Alternate letterforms: a, g and J each come in two structurally different forms.

  a  double-storey (primary)  |  single-storey (alternate)
  g  single-storey (primary)  |  double-storey / binocular (alternate)
  J  sits on the baseline     |  descends below it

A font uses one form or the other, never a blend, so a model that learns both
in one slot averages them and draws ghosts.  The model therefore has a slot
for each form: the 94 characters' own slots hold the primary forms (the more
common ones, so earlier checkpoints keep their meaning) and three extra slots
after them hold the alternates.  Specimens, extraction and rendering still
speak in 94 characters; to_slots / from_slots convert at the boundary.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .layout import BASELINE_FRAC, CHAR_INDEX, N_GLYPHS

VARIANT_CHARS = "agJ"
RULES_VERSION = 4   # bump when classify_forms changes, to recompute cached forms.npy
FORM_NAMES = {"a": ("double", "single"), "g": ("single", "double"), "J": ("baseline", "descending")}
N_SLOTS = N_GLYPHS + len(VARIANT_CHARS)
PRIMARY = np.array([CHAR_INDEX[c] for c in VARIANT_CHARS])
ALTERNATE = np.arange(N_GLYPHS, N_SLOTS)
SLOT_CHAR = list(range(N_GLYPHS)) + PRIMARY.tolist()   # slot -> character index


def slots_of(chars):
    """All slots that can hold these characters (both forms of a, g, J)."""
    out = []
    for c in chars:
        out.append(CHAR_INDEX[c])
        if c in VARIANT_CHARS:
            out.append(N_GLYPHS + VARIANT_CHARS.index(c))
    return out


def _holes(ink):
    lab, n = ndimage.label(~ink)
    if n == 0:
        return []
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    min_px = max(3, ink.size // 1000)
    sizes = ndimage.sum(np.ones_like(ink), lab, range(1, n + 1))
    return [lab == l for l in range(1, n + 1) if l not in border and sizes[l - 1] >= min_px]


def _rows(ink):
    return np.flatnonzero(ink.any(1))


def _bowl(ink, base):
    """The main counter above the baseline: the largest hole whose centre is above it."""
    hs = [h for h in _holes(ink) if _rows(h).mean() < base]
    return max(hs, key=lambda h: h.sum()) if hs else None


def _bowl_found(grey, thr, base, bridge=True):
    """_bowl, retrying where there is no closed bowl: first with a lower ink threshold
    (hairlines at this resolution are only faint pixels), then, if bridge, closing
    gaps of a pixel (stencil cuts). Returns (ink as used, bowl or None)."""
    ink = grey > thr
    tries = [ink, grey > thr * 0.4]
    if bridge:
        tries.append(ndimage.binary_closing(np.pad(ink, 3), iterations=1)[3:-3, 3:-3])
    for im in tries:
        h = _bowl(im, base)
        if h is not None:
            return im, h
    return ink, None


def _strokes_down_middle(ink):
    """How many separate ink runs a vertical line through the middle third of the
    glyph crosses (upper quartile over those columns, since an arch or loop may not span them all)."""
    cols = np.flatnonzero(ink.any(0))
    if not len(cols):
        return 0
    lo, hi = cols[0], cols[-1]
    counts = [int((np.diff(np.r_[0, ink[:, c].astype(np.int8)]) == 1).sum())
              for c in range(lo + (hi - lo) // 3, hi - (hi - lo) // 3 + 1)]
    return np.percentile(counts, 75)


def _strokes_above(ink, hole):
    """How many separate ink runs lie above the hole, in the middle third of its columns
    (median over those columns)."""
    cols = np.flatnonzero(hole.any(0))
    lo, hi = cols[0], cols[-1]
    counts = []
    for c in range(lo + (hi - lo) // 3, hi - (hi - lo) // 3 + 1):
        top = np.flatnonzero(hole[:, c])
        if len(top):
            col = ink[:top[0], c].astype(np.int8)
            counts.append(int((np.diff(np.r_[0, col]) == 1).sum()))
    return np.median(counts) if counts else 0


def _right_gap(ink, hole, base, xh):
    """True if some row between the bowl's counter and just below the baseline has no
    ink right of the counter's centre: the bowl closes on itself (double-storey g)
    rather than running on into a stem (single-storey)."""
    cols = np.flatnonzero(hole.any(0))
    right = ink[:, int(np.ceil((cols[0] + cols[-1]) / 2)):]
    y0, y1 = _rows(hole)[-1] + 1, min(int(round(base + 0.15 * xh)), ink.shape[0] - 1)
    return any(not right[y].any() for y in range(y0, y1 + 1))


def classify_forms(glyphs, mask):
    """glyphs [94, r, r] (ink in [0, 1] or uint8), mask [94] -> int8 [3]:
    0 primary form, 1 alternate, -1 glyph absent."""
    thr = 127 if glyphs.dtype == np.uint8 else 0.5
    r = glyphs.shape[-1]
    base = BASELINE_FRAC * r
    out = np.full(len(VARIANT_CHARS), -1, np.int8)
    ink = lambda c: glyphs[CHAR_INDEX[c]] > thr

    top = None
    for c in "xzvnou":            # x-height from a flat-topped lowercase letter if possible
        if mask[CHAR_INDEX[c]] and len(_rows(ink(c))):
            top = _rows(ink(c))[0]
            break
    xh = None if top is None else base - top
    # o as the reference for how a bowl sits in this font, and how many ink runs its
    # strokes make (two per stroke in outline fonts, three in inline ones)
    o = ink("o") if mask[CHAR_INDEX["o"]] else None
    o_bowl = _bowl_found(glyphs[CHAR_INDEX["o"]], thr, base)[1] if o is not None else None
    o_runs = _strokes_down_middle(o) if o is not None else 2
    o_bottom = _rows(o_bowl)[-1] if o_bowl is not None else base

    # outline and inline fonts draw each stroke as two or three lines, which the
    # counter-based tests below misread; there, count lines down the middle instead
    outline = o is not None and o_runs >= 4
    per_stroke = o_runs / 2

    if mask[CHAR_INDEX["a"]]:
        a, h = _bowl_found(glyphs[CHAR_INDEX["a"]], thr, base, bridge=False)
        if xh is None or h is None or xh < 4:
            out[0] = 0
        else:
            # single-storey: the bowl's counter reaches well up into the x-height, and
            # only the bowl's own top lies above it (a double-storey a has the arch
            # too; in heavy weights its eye may fill in, hence both tests)
            out[0] = int((base - _rows(h)[0]) / xh > 0.62 and _strokes_above(a, h) <= 1)
            # in an outline font the largest "counter" may be a stroke's hollow: there,
            # a line down the middle crossing the arch too means double-storey
            if outline and _strokes_down_middle(a) / per_stroke >= 2.5:
                out[0] = 0
    if mask[CHAR_INDEX["g"]]:
        g, h = _bowl_found(glyphs[CHAR_INDEX["g"]], thr, base)
        if xh is None or xh < 4:
            out[1] = 0
        else:
            # double-storey: the upper bowl closes on itself above the baseline, higher
            # than o's counter comes down; single-storey, its right side runs on into
            # the stem (loop-tailed scripts included)
            out[1] = int(h is not None and (o_bottom - _rows(h)[-1]) / xh > 0.06
                         and _right_gap(g, h, base, xh))
            # outline fonts: a line down the middle crossing the bowl's top and bottom
            # and then the loop's top and bottom
            if outline and _strokes_down_middle(g) / per_stroke >= 3.25:
                out[1] = 1
    if mask[CHAR_INDEX["J"]]:
        rows = _rows(ink("J"))
        out[2] = int(len(rows) > 0 and rows[-1] > base + 0.04 * r)
    return out


def to_slots(glyphs, mask, forms=None):
    """[..., 94, r, r] glyphs and [..., 94] mask -> [..., 97] slot arrays.
    Each a, g, J goes to the slot of its own form; forms [..., 3] as from
    classify_forms (computed here for a single font if not given)."""
    if forms is None:
        forms = classify_forms(glyphs, mask)
    forms = np.asarray(forms)
    g = np.concatenate([glyphs, glyphs[..., PRIMARY, :, :]], axis=-3)
    alt = forms == 1
    m = np.concatenate([mask & True, mask[..., PRIMARY] & alt], axis=-1)
    m[..., PRIMARY] &= ~alt
    return g, m


def from_slots(x, choice):
    """[..., 97, ...] per-slot array -> [..., 94, ...], taking for a, g, J the
    slot of the chosen form (choice: 3 ints, 0 primary / 1 alternate)."""
    x = np.asarray(x) if not hasattr(x, "index_select") else x
    out = x[:N_GLYPHS].clone() if hasattr(x, "clone") else x[:N_GLYPHS].copy()
    for k, ch in enumerate(choice):
        if ch == 1:
            out[PRIMARY[k]] = x[ALTERNATE[k]]
    return out


def parse_form_overrides(specs):
    """['a=single', 'J=descending'] -> {0: 1, 2: 1} (variant index -> form)."""
    out = {}
    for s in specs or []:
        c, _, name = s.partition("=")
        if c not in FORM_NAMES or name not in FORM_NAMES[c]:
            choices = ", ".join(f"{k}={'|'.join(v)}" for k, v in FORM_NAMES.items())
            raise SystemExit(f"--form {s!r}: expected one of {choices}")
        out[VARIANT_CHARS.index(c)] = FORM_NAMES[c].index(name)
    return out


def describe(choice, probs=None):
    parts = []
    for k, c in enumerate(VARIANT_CHARS):
        s = f"{c} {FORM_NAMES[c][choice[k]]}"
        if probs is not None:
            s += f" ({probs[k]:.2f})"
        parts.append(s)
    return ", ".join(parts)
