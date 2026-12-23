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
trusted as far as those two agree (how much of each lies within a pixel of the other:
0.98 or more in New York and Times, 0.92 to 1 in the Letter Spirit designs, 0.91 in a
hand-lettered sign).  It says how the letter looks inside the band only: beyond it an
ascender turned round is no descender (a b's flag serif is no foot serif for a q).
There the letter with the same kind of end lends its own, unturned: a q's foot for a p,
a b's top for a d, set on the stem the turned glyph has there.

Two more relations are built rather than turned: an m from an n (its stems and arch,
the counters narrowed to the width of the shared decoder's own m; only where the n's
right side is a plain stem)
and an n from an m, an r from an n (the n's first stem and the start of its arch, as
wide as the shared decoder's own r, the r's terminal left free), an i or a j from
the other's dot and stem, and the top of a J from an I's top and stem,
moved onto the shared decoder's stem (not the i's foot or the j's hook).  They are
trusted as the turned ones are, and a letter that is itself only hinted (an n turned
from a u) can lend itself on, at the product of the two trusts.
"""
from __future__ import annotations

import numpy as np

from .layout import BASELINE_FRAC, CHAR_INDEX

PAIRS = (("b", "q"), ("d", "p"), ("n", "u"), ("6", "9"))
# the letter whose ascender or descender a letter's own is like (the same end, not turned):
# a p's foot is a q's foot, a d's flag a b's
EXTENDER = {"p": "q", "q": "p", "b": "d", "d": "b"}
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


def _ink(g, rel):
    """Where a drawing has ink: the specimen's at 50%, the shared decoder's against its
    own darkest ink (it hedges, and draws a thin or unusual design faintly all over)."""
    return g > (0.5 * max(g.max(), 0.2) if rel else 0.5)


def _agree(a, b):
    """How much of each lies within a pixel of the other (IoU would mark a thin design
    down for strokes a pixel apart), allowing the two to sit a little differently."""
    b1 = _dilate(b, 1)
    return max(0.5 * ((s & b1).sum() / max(s.sum(), 1) + (b & _dilate(s, 1)).sum() / max(b.sum(), 1))
               for s in (_shift(a, ey, ex) for ey in range(-2, 3) for ex in range(-2, 3)))


def _trust(agree):
    return float(np.clip((agree - TRUST_FROM) / (TRUST_FULL - TRUST_FROM), 0, 1))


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
            best = _agree(rs, rd)
            trust = _trust(best)
            if trust == 0:
                out.append((j, None, None, 0.0, f"{src}->{dst} {best:.2f}"))
                continue
            img = _shift(np.ascontiguousarray(glyphs[i][::-1, ::-1]), dy, 0)
            # only inside the band: what lies beyond it is an ascender turned into a
            # descender, and its end is a different thing (a b's flag serif is no foot
            # for a q, and descenders are usually shorter); that is left to the decoder
            weight = np.zeros((r, r), bool)
            weight[max(int(band) - tol, 0):base + tol] = True
            desc = f"{src}->{dst} {best:.2f}"
            # the end it lacks can come from the letter with the same kind of end, set on
            # the stem the turned glyph has there
            k = EXTENDER.get(dst)
            if k in have:
                rows = slice(base + tol, r) if dst in "pq" else slice(0, max(int(band) - tol, 0))
                mine, theirs = img[rows], glyphs[CHAR_INDEX[k]][rows]
                if mine.sum() > 2 and theirs.sum() > 2:
                    cx = lambda a: (a.sum(0) * np.arange(r)).sum() / a.sum()
                    img[rows] = _shift(np.ascontiguousarray(theirs), 0, int(round(cx(mine) - cx(theirs))))
                    weight[rows] = True
                    desc += f" (its {'foot' if dst in 'pq' else 'top'} from {k})"
            out.append((j, img.astype(np.float32), weight.astype(np.float32), trust, desc))
    if bands["lower"] is not None:
        # a letter hinted whole (an n turned from a u) can lend itself on in turn
        lent = {CHAR_INDEX[c]: c for c in "nmij"}
        made = {lent[j]: (img, t) for j, img, w, t, _ in out if img is not None and j in lent}
        out += built(ref, glyphs, have, want, int(round(bands["lower"])), base, tol, made)
    return out


# ---- letters built from others: an m from an n's stems and arch, an n from an m's;
# an i or a j from the other's dot and stem

def _stems(ink, top, base):
    """Column runs [(x0, x1)] that are stems: inked down most of the band."""
    frac = ink[top:base].mean(0)
    v = np.r_[False, frac > 0.7, False].astype(int)
    d = np.diff(v)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _stretch(cols, w):
    """Resample a block of columns [r, k] to w columns."""
    k = cols.shape[1]
    if k == 0 or w <= 0:
        return cols[:, :0]
    xs = (np.arange(w) + 0.5) * k / w - 0.5
    return np.stack([np.interp(xs, np.arange(k), row) for row in cols])


def _centre(block, r):
    """Set a block [r, w] in a cell, centred across by its ink (as the specimen does)."""
    out = np.zeros((r, r), block.dtype)
    xs = np.flatnonzero(block.max(0) > 0.25)
    if not len(xs):
        return out
    block = block[:, xs[0]:xs[-1] + 1]
    w = block.shape[1]
    if w > r:
        block = block[:, (w - r) // 2:(w - r) // 2 + r]; w = r
    x0 = (r - w) // 2
    out[:, x0:x0 + w] = block
    return out


def _arches(g, ink, dst_ink, top, base, to_m):
    """n to m: the n's first stem, arch, right stem, the arch again and the right stem
    again, the counters narrowed to the shared decoder's own m width.  Only where the
    n's right side is a plain stem: a curl or swash, doubled or set at the m's right
    edge, made strange m's and pulled other letters askew.  m to n: the m's first stem
    and arch, then its last stem.  Returns (cell, weight or None for all of it), or None."""
    r = g.shape[0]
    st = _stems(ink, top, base)
    xs, dx = np.flatnonzero(ink.any(0)), np.flatnonzero(dst_ink.any(0))
    if not st or len(xs) < 3 or len(dx) < 3:
        return None
    x0, x1 = xs[0], xs[-1]
    left = g[:, x0:st[0][1] + 1]
    if to_m:
        if len(st) == 2:      # only the counters narrow, not the stems
            width = dx[-1] - dx[0] + 1 - left.shape[1]
            stem, tail = g[:, st[1][0]:st[1][1] + 1], g[:, st[1][1] + 1:x1 + 1]
            cw = int(round((width - 2 * stem.shape[1] - tail.shape[1]) / 2))
            if cw >= 2:
                arch = _stretch(g[:, st[0][1] + 1:st[1][0]], cw)
                return _centre(np.concatenate([left, arch, stem, arch, stem, tail], 1), r), None
        return None
    if len(st) != 3:
        return None
    dst = _stems(dst_ink, top, base)
    if len(dst) != 2:
        return None
    arch = _stretch(g[:, st[0][1] + 1:st[1][0]], dst[1][0] - dst[0][1] - 1)
    return _centre(np.concatenate([left, arch, g[:, st[2][0]:x1 + 1]], 1), r), None


def _shoulder(g, ink, dst_ink, top, base):
    """n to r: the n's first stem and the start of its arch, cut before its right stem
    and to the width of the shared decoder's own r, set where that r is.  Only the stem
    and the top of the arch are weighted: the r's terminal (a ball, a flag, a droop) is
    its own."""
    st = _stems(ink, top, base)
    xs, dx = np.flatnonzero(ink.any(0)), np.flatnonzero(dst_ink.any(0))
    if len(st) != 2 or len(xs) < 3 or len(dx) < 3:
        return None
    x0 = xs[0]
    w = min(st[1][0], x0 + dx[-1] - dx[0] + 1) - x0
    if w <= st[0][1] - x0 + 1:
        return None
    r = g.shape[0]
    out = np.zeros_like(g)
    weight = np.zeros(g.shape, np.float32)
    w = min(w, r - dx[0])
    out[:, dx[0]:dx[0] + w] = g[:, x0:x0 + w]
    # the stem whole, the arch only near the top of the band: further down it is
    # turning towards the n's right stem, which no r has (Dunstable: a grey blob)
    s1 = dx[0] + st[0][1] - x0 + 1
    weight[:, dx[0]:s1] = 1
    weight[:top + int(0.4 * (base - top)), s1:dx[0] + w] = 1
    return out, weight


def _stem_x(ink, top, bottom):
    """Centre column of the stem between rows top and bottom."""
    a = ink[top:bottom].astype(float)
    return (a.sum(0) * np.arange(a.shape[1])).sum() / a.sum() if a.sum() else None


def _dotted(g, ink, dst_ink, top, base, cut):
    """i from j or j from i: the source above `cut` (dot and stem, not the foot or the
    hook), moved across onto the shared decoder's own stem."""
    sx, dx = _stem_x(ink, top, cut), _stem_x(dst_ink, top, cut)
    if sx is None or dx is None:
        return None
    out = np.zeros_like(g)
    out[:cut] = _shift(np.ascontiguousarray(g[:cut]), 0, int(round(dx - sx)))
    weight = np.zeros(g.shape, np.float32)
    weight[:cut] = 1
    return out, weight


def built(ref, glyphs, have, want, top, base, tol, made=None):
    """made: {char: (image, trust)} for letters the specimen lacks but another hint draws."""
    made = made or {}
    r = ref.shape[-1]
    cut = base - 2 * tol            # above an i's foot serif and a j's turn
    out = []
    for src, dst in (("n", "m"), ("m", "n"), ("n", "r"), ("i", "j"), ("j", "i"), ("I", "J")):
        if (src not in have and src not in made) or dst not in want:
            continue
        i, j = CHAR_INDEX[src], CHAR_INDEX[dst]
        source, given = (glyphs[i], 1.0) if src in have else made[src]
        rs, rd = _ink(ref[i], True), _ink(ref[j], True)
        if dst == "r":
            make = lambda g, ink: _shoulder(g, ink, rd, top, base)
        elif src in "mn":
            make = lambda g, ink: _arches(g, ink, rd, top, base, dst == "m")
        elif dst == "J":
            # the I's top serif and stem, down to just over half the cap height (the
            # J's hook, or its descent, is its own), on the shared decoder's J stem
            ys = np.flatnonzero(rs.any(1))
            if not len(ys):
                continue
            ct = ys[0]
            make = lambda g, ink: _dotted(g, ink, rd, ct, base, ct + int(0.55 * (base - ct)))
        else:
            make = lambda g, ink: _dotted(g, ink, rd, top, base, cut)
        made_shared = make(rs.astype(np.float32), rs)
        if made_shared is None:
            out.append((j, None, None, 0.0, f"{src}->{dst} (no stems)"))
            continue
        shared, w = made_shared
        w = np.ones((r, r), bool) if w is None else w > 0
        best = _agree((shared > 0.5) & w, rd & w)
        trust = _trust(best) * given
        desc = f"{src}->{dst} {best:.2f}" + ("" if src in have else f" (from the hinted {src})")
        res = make(source, source > 0.5) if trust else None
        if res is None:
            out.append((j, None, None, 0.0, desc + (" (its stems unclear)" if trust else "")))
            continue
        img, weight = res
        weight = np.ones((r, r), np.float32) if weight is None else weight
        if weight.mean() < 1:
            desc += " (its right side)" if src in "mn" and dst != "r" else ""
        out.append((j, img.astype(np.float32), weight, trust, desc))
    return out


# a letter drawn round another: over 1500 training fonts the O lies inside the Q (all of
# its ink within a pixel of the Q's, unshifted, in 89%; 70% for another font's O) and
# the C inside the G, and above 70% of the O's height (50% of the C's) the Q (G) has
# no ink of its own beyond them: its tail (spur, bar) is below that
CONTAINS = (("O", "Q", 0.7), ("C", "G", 0.5))


def contains(ref, have, want):
    """The letters in `want` that are drawn round another (see CONTAINS): a list of
    (dst index, src index, cut fraction, trust, description).  The source is the
    specimen's if it shows it, else the finetuned decoder's own, drawn partway through
    and then held fixed (see finetune).  Trusted as far as the shared decoder's own
    drawings, at the font's starting z, keep to it."""
    out = []
    for src, dst, frac in CONTAINS:
        if dst not in want:
            continue
        s, d = CHAR_INDEX[src], CHAR_INDEX[dst]
        si, di = _ink(ref[s], True), _ink(ref[d], True)
        if not si.any() or not di.any():
            continue
        inside = (si & _dilate(di, 1)).sum() / si.sum()
        ys = np.flatnonzero(si.any(1))
        cut = int(ys[0] + frac * (ys[-1] - ys[0]))
        up = di.copy()
        up[cut:] = False
        near = (up & _dilate(si, 1)).sum() / max(up.sum(), 1)
        t = _trust(min(inside, near))
        out.append((d, s, frac, t, f"{dst} round {src}" + ("" if src in have else " (the fit's own)")))
    return out
