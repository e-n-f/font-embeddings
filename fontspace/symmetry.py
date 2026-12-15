"""Rotation hints for finetune: a specimen's b, turned half round, says how its q looks.

In the training fonts a q is, very often, a b turned through 180 degrees (and p a d,
u an n, 9 a 6): over 1500 of them the overlap of the one with the other turned is 0.89
at the median (IoU, best shift), against 0.78 for a d and a mirrored b (mirroring
reverses the stress of a contrasted letter, turning does not) and 0.41 for a q and
another font's b turned.  A specimen that shows one of a pair and not the other can
therefore lend its drawing to the other.

How far to trust that depends on the design (a q with a spur or a tail, a b with a
foot, ascenders longer than descenders), so each hint is measured against the shared
decoder's own drawings of the two at the font's starting z: the turned b is shifted to
where it best covers the shared q, it is trusted as far as those two agree (IoU), and
only where they agree (so a long ascender is not forced on a short descender).
"""
from __future__ import annotations

import numpy as np

from .layout import CHAR_INDEX

PAIRS = (("b", "q"), ("d", "p"), ("n", "u"), ("6", "9"))
TRUST_FROM, TRUST_FULL = 0.6, 0.85     # IoU of the shared drawings: no trust .. full trust


def _shift(x, dy, dx):
    out = np.zeros_like(x)
    h, w = x.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        x[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _dilate(b, r):
    from scipy import ndimage
    return ndimage.binary_dilation(b, iterations=r) if r else b


def hints(ref, glyphs, have, want, tol=2):
    """ref: shared drawings [N, r, r] (probabilities, every glyph slot by char index);
    glyphs: the specimen's cells [N, r, r]; have: chars the specimen shows (trained);
    want: chars it lacks.  Returns a list of (target index, image [r, r], weight map
    [r, r], trust, description)."""
    out = []
    r = ref.shape[-1]
    for a, b in PAIRS:
        for src, dst in ((a, b), (b, a)):
            if src not in have or dst not in want:
                continue
            i, j = CHAR_INDEX[src], CHAR_INDEX[dst]
            rs, rd = ref[i][::-1, ::-1] > 0.5, ref[j] > 0.5
            if rs.sum() < 10 or rd.sum() < 10:
                continue
            best, at = -1.0, (0, 0)
            for dy in range(-r // 2, r // 2 + 1):
                for dx in range(-r // 8, r // 8 + 1):
                    s = _shift(rs, dy, dx)
                    iou = (s & rd).sum() / max((s | rd).sum(), 1)
                    if iou > best:
                        best, at = iou, (dy, dx)
            trust = float(np.clip((best - TRUST_FROM) / (TRUST_FULL - TRUST_FROM), 0, 1))
            if trust == 0:
                out.append((j, None, None, 0.0, f"{src}->{dst} {best:.2f}"))
                continue
            img = _shift(np.ascontiguousarray(glyphs[i][::-1, ::-1]), *at)
            # where the two shared drawings disagree (beyond tol), the hint has no say
            s = _shift(rs, *at)
            disagree = (s & ~_dilate(rd, tol)) | (rd & ~_dilate(s, tol))
            weight = (~_dilate(disagree, tol)).astype(np.float32)
            out.append((j, img.astype(np.float32), weight, trust, f"{src}->{dst} {best:.2f}"))
    return out
