"""Rotation hints for finetune: a specimen's b, turned half round, says how its q looks.

In the training fonts a q is, very often, a b turned through 180 degrees (and p a d,
u an n, 9 a 6): over 1500 of them the overlap of the one with the other turned is 0.89
at the median (IoU, best shift), against 0.78 for a d and a mirrored b (mirroring
reverses the stress of a contrasted letter, turning does not) and 0.41 for a q and
another font's b turned.  A specimen that shows one of a pair and not the other can
therefore lend its drawing to the other.

How far to trust that depends on the design (a q with a spur or a tail, a b with a
foot, ascenders longer than descenders), so each hint is measured against the shared
decoder's own drawings of the two at the font's starting z.  The turned b is put
back on the font's x-height band (its bowl lands where a q's bowl goes), and it is
trusted as far as those two agree (how much of each lies within a pixel of the other: 0.98 or more in New York and Times, 0.92 to 1
in the Letter Spirit designs, 0.91 in a hand-lettered sign).  Inside the band it says
how the whole letter looks; beyond it only where the two shared drawings agree, so a
long ascender is not forced on a short descender.
"""
from __future__ import annotations

import numpy as np

from .layout import BASELINE_FRAC, CHAR_INDEX

PAIRS = (("b", "q"), ("d", "p"), ("n", "u"), ("6", "9"))
TRUST_FROM, TRUST_FULL = 0.85, 0.97    # agreement of the shared drawings: no trust .. full trust


def _shift(x, dy, dx):
    out = np.zeros_like(x)
    h, w = x.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        x[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _dilate(b, r):
    from scipy import ndimage
    return ndimage.binary_dilation(b, iterations=r) if r else b


def _band_top(ref, glyphs, have, chars, base):
    """Top row of the band the characters sit in (x-height, figure height): the
    specimen's own where it shows some of them, else the shared decoder's."""
    def top(g, rel):
        b = g > (0.5 * max(g.max(), 0.2) if rel else 0.5)
        ys = np.flatnonzero(b.any(1))
        return ys[0] if len(ys) and ys[-1] >= base - 3 else None
    for src, rel in ((glyphs, False), (ref, True)):
        t = [top(src[CHAR_INDEX[c]], rel) for c in chars if rel or c in have]
        t = [v for v in t if v is not None]
        if len(t) >= 2:
            return float(np.median(t))
    return None


def hints(ref, glyphs, have, want, tol=2):
    """ref: shared drawings [N, r, r] (probabilities, every glyph slot by char index);
    glyphs: the specimen's cells [N, r, r]; have: chars the specimen shows (trained);
    want: chars it lacks.  Returns a list of (target index, image [r, r], weight map
    [r, r], trust, description)."""
    out = []
    r = ref.shape[-1]
    base = int(round(BASELINE_FRAC * r))
    bands = {"lower": _band_top(ref, glyphs, have, "xnouvwzmrsace", base),
             "figure": _band_top(ref, glyphs, have, "0123456789", base)}
    for a, b in PAIRS:
        band = bands["figure" if a.isdigit() else "lower"]
        if band is None:
            continue
        # turning the cell about its centre puts the band [band, base] at [r - base, r - band];
        # this shift puts it back where it was (the cells are centred across already)
        dy = int(round(band + base - r))
        for src, dst in ((a, b), (b, a)):
            if src not in have or dst not in want:
                continue
            i, j = CHAR_INDEX[src], CHAR_INDEX[dst]
            # each drawn against its own darkest ink: the shared decoder hedges, and draws
            # a thin or unusual design faintly all over
            rs = _shift(np.ascontiguousarray(ref[i][::-1, ::-1] > 0.5 * max(ref[i].max(), 0.2)), dy, 0)
            rd = ref[j] > 0.5 * max(ref[j].max(), 0.2)
            if rs.sum() < 10 or rd.sum() < 10:
                continue
            # how much of each lies within a pixel of the other (IoU would mark a thin
            # design down for strokes a pixel apart), allowing the pair to sit a little
            # differently
            rd1 = _dilate(rd, 1)
            best = max(0.5 * ((s & rd1).sum() / max(s.sum(), 1) + (rd & _dilate(s, 1)).sum() / rd.sum())
                       for s in (_shift(rs, ey, ex) for ey in range(-2, 3) for ex in range(-2, 3)))
            trust = float(np.clip((best - TRUST_FROM) / (TRUST_FULL - TRUST_FROM), 0, 1))
            if trust == 0:
                out.append((j, None, None, 0.0, f"{src}->{dst} {best:.2f}"))
                continue
            img = _shift(np.ascontiguousarray(glyphs[i][::-1, ::-1]), dy, 0)
            # inside the band the turned glyph has its say everywhere; beyond it (an
            # ascender turned into a descender, usually of another length) only where
            # the two shared drawings agree
            disagree = (rs & ~_dilate(rd, tol)) | (rd & ~_dilate(rs, tol))
            weight = ~_dilate(disagree, tol)
            weight[max(int(band) - tol, 0):base + tol] = True
            out.append((j, img.astype(np.float32), weight.astype(np.float32), trust, f"{src}->{dst} {best:.2f}"))
    return out
