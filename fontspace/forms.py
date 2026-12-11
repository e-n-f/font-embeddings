"""Alternate letterforms: some characters come in structurally different forms.

A font uses one form or another, never a blend, so a model that learns all of a
character's forms in one slot averages them and draws ghosts (a 'g' with a faint
second storey, a 'Q' with a smear where its tail might go).  The decoder therefore
has one slot per form; the encoder, which sees the glyph, needs no such help.

Two kinds of variable character:

  labelled  a, g, J: two forms each, recognised by rule (classify_forms):
              a  double-storey (primary) | single-storey
              g  single-storey (primary) | double-storey / binocular
              J  sits on the baseline    | descends below it
  learned   Q, 1, $, @, y, l, f: K forms each, found by the model itself.  In training every
            form's slot draws the glyph and only the closest is trained (the others
            get a small share, so none is left unused); each slot thus specialises
            in one kind of design (Q tails that cross the bowl, that hang below it, ...;
            y with a straight tail or a curved one; l plain or with a curved foot; f
            standing on the baseline or with a tail curving below it).

A head on z predicts which form a font uses.  The primary form of each character
lives in the character's own slot (so earlier checkpoints keep their meaning), the
others in slots after the 94.  Specimens, extraction and rendering still speak in
94 characters; from_slots picks a form for each variable character.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .layout import BASELINE_FRAC, CHAR_INDEX, N_GLYPHS

# character -> names of its forms (labelled) or number of forms (learned)
VARIANTS = {
    "a": ("double", "single"),
    "g": ("single", "double"),
    "J": ("baseline", "descending"),
    "Q": 3,
    "1": 2,
    "$": 2,
    "@": 3,
    "y": 2,
    "l": 2,
    "f": 2,
}
# add new characters at the end: an older checkpoint's slots and form-head rows are
# then a prefix of the new ones, and FontVAE.load_compatible keeps them
LABELLED = "agJ"            # classify_forms labels these, in this order
RULES_VERSION = 4   # bump when classify_forms changes, to recompute cached forms.npy

VARIANT_CHARS = "".join(VARIANTS)
FORM_NAMES = {c: v if isinstance(v, tuple) else tuple(str(i + 1) for i in range(v))
              for c, v in VARIANTS.items()}
N_FORMS = [len(FORM_NAMES[c]) for c in VARIANT_CHARS]
K_MAX = max(N_FORMS)
N_SLOTS = N_GLYPHS + sum(k - 1 for k in N_FORMS)
PRIMARY = np.array([CHAR_INDEX[c] for c in VARIANT_CHARS])

# slots of each variable character's forms, and of every character ([94, K_MAX], -1 padded)
FORM_SLOTS = []
_next = N_GLYPHS
for _c, _k in zip(VARIANT_CHARS, N_FORMS):
    FORM_SLOTS.append([CHAR_INDEX[_c]] + list(range(_next, _next + _k - 1)))
    _next += _k - 1
CHAR_SLOTS = np.full((N_GLYPHS, K_MAX), -1, np.int64)
CHAR_SLOTS[:, 0] = np.arange(N_GLYPHS)
VARIANT_OF_CHAR = np.full(N_GLYPHS, -1, np.int64)
for _v, (_c, _sl) in enumerate(zip(VARIANT_CHARS, FORM_SLOTS)):
    CHAR_SLOTS[CHAR_INDEX[_c], :len(_sl)] = _sl
    VARIANT_OF_CHAR[CHAR_INDEX[_c]] = _v
# the form head's logits: one group of N_FORMS[v] per variable character
FORM_OFFSETS = np.cumsum([0] + N_FORMS)
N_FORM_LOGITS = int(FORM_OFFSETS[-1])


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
    out = np.full(len(LABELLED), -1, np.int8)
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


def from_slots(x, choice):
    """[N_SLOTS, ...] per-slot array (numpy or torch) -> [94, ...], drawing each
    variable character in the chosen form (choice: one form index per VARIANT_CHARS)."""
    out = x[:N_GLYPHS].clone() if hasattr(x, "clone") else np.array(x[:N_GLYPHS])
    for v, k in enumerate(choice):
        if k > 0:
            out[PRIMARY[v]] = x[FORM_SLOTS[v][k]]
    return out


def char_slots(choice):
    """The slot drawing each of the 94 characters, for these forms."""
    return from_slots(np.arange(N_SLOTS), choice)


def form_groups(logits):
    """[..., N_FORM_LOGITS] -> list over VARIANT_CHARS of [..., N_FORMS[v]] logits."""
    return [logits[..., FORM_OFFSETS[v]:FORM_OFFSETS[v + 1]] for v in range(len(N_FORMS))]


def labels_for_variants(labelled):
    """classify_forms output ([..., len(LABELLED)]) -> [..., len(VARIANT_CHARS)], -1 for
    the learned characters (and for labelled ones whose glyph is absent)."""
    labelled = np.asarray(labelled)
    out = np.full(labelled.shape[:-1] + (len(VARIANT_CHARS),), -1, np.int64)
    for j, c in enumerate(LABELLED):
        out[..., VARIANT_CHARS.index(c)] = labelled[..., j]
    return out


def pick_forms(losses, labels):
    """Training's choice of form per target glyph: the rule's label where there is
    one, else the form whose slot draws the glyph best.
    losses [T, K_MAX] (from FontVAE.form_losses), labels [T] (-1: none) -> [T]."""
    best = losses.detach().argmin(1)
    return labels.where(labels >= 0, best)


def parse_form_overrides(specs):
    """['a=single', 'Q=2'] -> {variant index: form index}."""
    out = {}
    for s in specs or []:
        c, _, name = s.partition("=")
        if c not in FORM_NAMES or name not in FORM_NAMES[c]:
            choices = ", ".join(f"{k}={'|'.join(v)}" for k, v in FORM_NAMES.items())
            raise SystemExit(f"--form {s!r}: expected one of {choices}")
        out[VARIANT_CHARS.index(c)] = FORM_NAMES[c].index(name)
    return out


def describe(choice, probs=None):
    """'a=double (0.93), ..., Q=2 (0.61)': each chosen form, as --form takes it, with the
    model's probability of it."""
    parts = []
    for v, c in enumerate(VARIANT_CHARS):
        s = f"{c}={FORM_NAMES[c][choice[v]]}"
        if probs is not None:
            s += f" ({probs[v][choice[v]]:.2f})"
        parts.append(s)
    return ", ".join(parts)
