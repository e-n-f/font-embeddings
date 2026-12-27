"""Straighten stems that were pulled two ways.

A letter the specimen lacks takes its parts from several that it shows.  Where a narrow P moves
the stem of a b beside the bowl, but nothing moves the ascender, the stem comes out tilted or
bent.  Each row of the letter is slid back to where the stem would be straight.  The decoder's
own drawing says where the stem is and how it leans, so italics stay italic.  Rows that are
already in line, usually the bowl's, are not moved, and neither is a letter whose stem goes far
out of line, which is a bend borrowed on purpose (the leg of Hit Parade's U)."""
import numpy as np

FAR = 0.05       # a stem further out of line than this, of the cell, is meant to be bent
LEAST = 0.008    # less than this is not worth moving
STRAIGHT = 0.008 # how straight a stem is in the decoder's drawing
TALL = 0.45      # how much of the letter's height a stem must run
LEANS = np.arange(-0.3, 0.301, 0.02)


def slide(g, by):
    """g [r, r] with each row y moved right by by[y] pixels."""
    x = np.arange(g.shape[1])
    return np.stack([np.interp(x - b, x, row, left=0, right=0) for row, b in zip(g, by)])


def find_stem(plain):
    """The stem of a letter as the decoder drew it: (lean, left edge, right edge, rows), the
    edges as columns once the lean is taken out, or None."""
    r = len(plain)
    rows = np.flatnonzero(plain.max(1) > 0.5)
    if not len(rows):
        return None
    y = np.arange(r) - r / 2
    best = None
    for lean in LEANS:
        up = slide(plain, lean * y)
        edge = np.diff(up, axis=1).sum(0)
        score = (edge ** 2).sum()
        if best is None or score > best[0]:
            best = score, lean, up
    _, lean, up = best
    ink = up > 0.5
    height = ink.sum(0)
    c = int(height.argmax())
    tall = height >= 0.85 * height[c]
    a = b = c
    while a > 0 and tall[a - 1]:
        a -= 1
    while b < r - 1 and tall[b + 1]:
        b += 1
    mid = (a + b) // 2
    run = np.flatnonzero(ink[:, mid])
    if len(run) < TALL * (rows[-1] - rows[0] + 1) or run[-1] - run[0] + 1 > 1.1 * len(run) or b - a > 0.25 * r:
        return None
    return lean, a - 0.5, b + 0.5, run


def follow(plain, drawn, stem):
    """How far right of a straight stem each row of the drawing's is [r], or None."""
    lean, a, b, run = stem
    r = len(plain)
    y = np.arange(r) - r / 2
    up, was = slide(drawn, lean * y), slide(plain, lean * y)
    reach = int(round(1.6 * FAR * r))
    found = np.full((r, 2), np.nan)
    for row in run:
        for side, (edge, step) in enumerate(((a, -1), (b, 1))):
            out = int(round(edge + 4 * step * r / 128))
            if not 0 <= out < r or was[row, out] > 0.5:         # joined to something on this side
                continue
            line = up[row]
            x = int(round((a + b) / 2))
            if line[x] <= 0.5:                                  # moved clear of its middle
                near = np.flatnonzero(line[max(0, x - reach):x + reach + 1] > 0.5)
                if not len(near):
                    continue
                x = max(0, x - reach) + near[np.abs(near - min(reach, x)).argmin()]
            while 0 < x < r - 1 and line[x + step] > 0.5:
                x += step
            if not 0 < x < r - 1:
                continue
            at = x + step * (line[x] - 0.5) / max(line[x] - line[x + step], 1e-3)
            if abs(at - edge) <= 2 * reach:
                found[row, side] = at
    # ends of a stem are rounded or have serifs: leave them out
    trim = max(2, round(0.06 * len(run)))
    found[run[:trim]] = found[run[-trim:]] = np.nan
    if (~np.isnan(found)).sum(0).max() < 0.3 * len(run):
        return None
    # both edges at once where both are free; a difference in width is no drift
    both = ~np.isnan(found).any(1)
    if both.sum() >= 4:
        width = np.median(found[both, 1] - found[both, 0])
        found[:, 1] -= width
    elif np.isnan(found[:, 0]).sum() < np.isnan(found[:, 1]).sum():
        found[:, 1] = np.nan
    else:
        found[:, 0] = np.nan
    have = np.flatnonzero(~np.isnan(found).all(1))
    at = np.nanmean(found[have], axis=1)
    soft = np.exp(-0.5 * ((np.arange(r)[:, None] - have) / (0.03 * r)) ** 2) + 1e-12
    # past the ends of what was found, the nearest is as good as is known
    rows = np.clip(np.arange(r), have[0], have[-1])
    line = (soft[rows] * at).sum(1) / soft[rows].sum(1)
    return line - np.median(line[have])


class Plumb:
    """The stems of one font.  plain [N, r, r]: the decoder's drawings of its characters.
    shown: which of them the specimen has, and real [N, r, r] its glyphs of those."""

    def __init__(self, plain, real=None, shown=()):
        self.plain, self.shown = plain, set(np.flatnonzero(shown).tolist())
        self.stems, r = {}, plain.shape[-1]
        for i, g in enumerate(plain):
            stem = find_stem(g)
            own = None if stem is None else follow(g, g, stem)
            # the side of an O or the arm of an x is not straight where the decoder draws it
            if own is not None and np.abs(own).max() <= STRAIGHT * r:
                self.stems[i] = stem, own
        if self.stems:      # nor are the strokes of an A or a V stems: they lean unlike the rest
            lean = np.median([s[0][0] for s in self.stems.values()])
            self.stems = {i: s for i, s in self.stems.items() if abs(s[0][0] - lean) < 0.05}
        # a hand-lettered font's stems are not to be made straighter than its own
        out = [d for d in (self.drift(i, real[i]) for i in self.shown) if d is not None]
        self.allow = float(np.median([np.abs(d).max() for d in out])) if out else 0.0

    def drift(self, i, drawn):
        if i not in self.stems:
            return None
        stem, own = self.stems[i]
        d = follow(self.plain[i], drawn, stem)
        return None if d is None else d - own

    def straighten(self, i, drawn):
        """A drawing [r, r] of character i with its stem put in line.  Characters the
        specimen shows are left as they are."""
        d = None if i in self.shown else self.drift(i, drawn)
        if d is None:
            return drawn
        most, r = np.abs(d).max(), len(drawn)
        if most > FAR * r or most <= max(self.allow, LEAST * r):
            return drawn
        return slide(drawn, -d * (1 - self.allow / most))
