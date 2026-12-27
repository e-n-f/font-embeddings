"""Straighten stems that were pulled two ways.

A letter the specimen lacks takes its parts from several that it shows.  Where a narrow P moves
the stem of a b beside the bowl, but nothing moves the ascender, the stem comes out tilted or
bent.  Each row of the letter is slid back to where the stem would be straight.  The decoder's
own drawing says where the stems are and how they lean, so italics stay italic.  Each leg of
an m is followed by itself, and what is between two stems moves with both.  Rows that are
already in line, usually the bowl's, are not moved, and neither is a stem that bends far out of
line, which is borrowed on purpose (the leg of Hit Parade's U).  One that only tilts is not: a
capital M can lend its diagonals to the legs of an m."""
import numpy as np

FAR = 0.05       # a stem further out of line than this, of the cell, is meant to be bent
TILT = 0.12      # unless it is straight, and no further out than this
BENT = 0.012     # how far from a straight line such a stem may be
LEAST = 0.008    # less than this is not worth moving
STRAIGHT = 0.012 # how straight a stem is in the decoder's drawing
TALL = 0.45      # how much of the letter's height a stem must run
LEANS = np.arange(-0.3, 0.301, 0.02)


def slide(g, by):
    """g [r, r] with each row y moved right by by[y] pixels."""
    x = np.arange(g.shape[1])
    return np.stack([np.interp(x - b, x, row, left=0, right=0) for row, b in zip(g, by)])


def find_stems(plain):
    """The stems of a letter as the decoder drew it: [(lean, left edge, right edge, rows)], the
    edges as columns once the lean is taken out."""
    r = len(plain)
    rows = np.flatnonzero(plain.max(1) > 0.5)
    if not len(rows):
        return []
    y = np.arange(r) - r / 2
    best = None
    for lean in LEANS:
        up = slide(plain, lean * y)
        score = (np.diff(up, axis=1).sum(0) ** 2).sum()
        if best is None or score > best[0]:
            best = score, lean, up
    _, lean, up = best
    ink = up > 0.5
    height = ink.sum(0)
    left, stems = height.copy(), []
    while left.max() >= TALL * (rows[-1] - rows[0] + 1):
        c = int(left.argmax())
        tall = height >= 0.85 * height[c]
        a = b = c
        while a > 0 and tall[a - 1]:
            a -= 1
        while b < r - 1 and tall[b + 1]:
            b += 1
        run = np.flatnonzero(ink[:, (a + b) // 2])
        if len(run) and run[-1] - run[0] + 1 <= 1.1 * len(run) and b - a <= 0.25 * r:
            stems.append((lean, a - 0.5, b + 0.5, run))
        margin = max(3, (b - a) // 2)
        left[max(0, a - margin):b + margin + 1] = 0
    return stems


def follow(plain, drawn, stem):
    """How far right of a straight stem each row of the drawing's is [r], or None."""
    lean, a, b, run = stem
    r = len(plain)
    y = np.arange(r) - r / 2
    up, was = slide(drawn, lean * y), slide(plain, lean * y)
    reach = int(round(0.09 * r))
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
            if abs(at - edge) <= 1.3 * reach:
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
            for stem in find_stems(g):
                own = follow(g, g, stem)
                # the side of an O or the arm of an x is not straight where the decoder draws it
                if own is not None and np.abs(own).max() <= STRAIGHT * r:
                    self.stems.setdefault(i, []).append((stem, own))
        if self.stems:      # nor are the strokes of an A or a V stems: they lean unlike the rest
            lean = np.median([s[0][0][0] for s in self.stems.values()])
            self.stems = {i: s for i, s in self.stems.items() if abs(s[0][0][0] - lean) < 0.05}
        # a hand-lettered font's stems are not to be made straighter than its own
        out = [np.abs(d).max() for i in self.shown for _, d in self.drift(i, real[i])]
        self.allow = float(np.median(out)) if out else 0.0

    def drift(self, i, drawn):
        """[(stem, how far right of straight each row of it is [r])]"""
        got = [(stem, own, follow(self.plain[i], drawn, stem)) for stem, own in self.stems.get(i, [])]
        return [(stem, d - own) for stem, own, d in got if d is not None]

    def straighten(self, i, drawn):
        """A drawing [r, r] of character i with its stems put in line.  Characters the
        specimen shows are left as they are."""
        r = len(drawn)
        y = np.arange(r)
        at, by, moved = [], [], False
        for (lean, a, b, run), d in ([] if i in self.shown else self.drift(i, drawn)):
            most = np.abs(d).max()
            if most > FAR * r:
                line = np.polyval(np.polyfit(run, d[run], 1), run)
                if most > TILT * r or np.abs(d[run] - line).max() > BENT * r:
                    most = 0            # bent on purpose
            keep = most <= max(self.allow, LEAST * r)
            moved |= not keep
            at.append((a + b) / 2 + lean * (y - r / 2))
            by.append(np.zeros(r) if keep else -d * (1 - self.allow / most))
        if not moved:
            return drawn
        order = np.argsort([x.mean() for x in at])
        at, by = np.array(at)[order], np.array(by)[order]
        x = np.arange(r)
        return np.stack([np.interp(x - np.interp(x, at[:, k], by[:, k]), x, drawn[k], left=0, right=0) for k in y])
