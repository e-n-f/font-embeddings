"""Invented quirks: teach the renderer to carry a detail from the letters a specimen shows
to the ones it lacks.

No training font has Hit Parade's curled n or Malenia's low-barred E, so a model cannot
learn to expect them.  What it can learn is what to do with such a thing when a specimen
shows it.  So in training, some fonts are given a detail nobody drew, put consistently
wherever it belongs, and the renderer, shown a few letters with it, must draw it on others:

  part    One stroke end is picked at random and changed: a curl or spur is added, the leg
          is bent, or both.  The same change is made at every matching place in the font,
          including places that match turned through 180 degrees (a u's top left is an
          n's bottom right).  Matching is by the ink alone, with no list of letter pairs.
          Where the changed stroke would run into the rest of the letter it is left out:
          an m's middle leg may have no room for the curl on its last one.  Those places are
          reported too, so that leaving a stroke alone is taught as well.
          How much of the surroundings has to match varies.  A small area finds every
          foot in the font; a large one, for an n's last foot, finds little more than
          those of h and m and the top left of u.
  waist   The bars of A, E, F and H are moved to one height, low or high.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .layout import CHAR_INDEX

LETTERS = np.array([i for c, i in CHAR_INDEX.items() if c.isalnum()])
BASE_RES = 64           # sizes below are in pixels of a 64 px cell, and scale with the data
R, Q = 7, 12            # half-widths of the smallest patch that is matched, and of the one that is changed
CONTEXT = ((7, 0.86, 0.9), (10, 0.82, 0.9), (12, 0.82, 0.9), (14, 0.8, 0.9))    # half-width, range of thresholds
SAME, TURNED, NO_ROOM = 0, 1, 2


def _find(X, P, thr, r, q):
    """Places in X [N, h, w] whose patch looks like P, as it is or turned: (glyph, y, x, turned)."""
    N, H, W = X.shape
    k = 2 * r + 1
    ones, n = torch.ones(1, 1, k, k), k * k
    x = X[:, None]
    mu = F.conv2d(x, ones) / n
    sd = (F.conv2d(x * x, ones) / n - mu ** 2).clamp(min=1e-3).sqrt()
    hits, apart = [], round(0.6 * k)
    for turned, T in ((0, P), (1, P.flip(0, 1))):
        t = (T - T.mean()) / T.std(unbiased=False).clamp(min=1e-3)
        c = (F.conv2d(x, t[None, None]) / n / sd)[:, 0]
        for g in torch.nonzero(c.flatten(1).amax(1) >= thr)[:, 0].tolist():
            cc = c[g].clone()
            for _ in range(3):          # an m has three feet
                v, i = cc.flatten().max(0)
                if v < thr:
                    break
                yy, xx = divmod(int(i), cc.shape[1])
                cc[max(0, yy - apart):yy + apart + 1, max(0, xx - apart):xx + apart + 1] = -1
                yy, xx = yy + r, xx + r
                if q <= yy < H - q and q <= xx < W - q and not any(
                        h[0] == g and abs(h[1] - yy) + abs(h[2] - xx) < apart for h in hits):
                    hits.append((g, yy, xx, turned))
    return hits


def _change(rng, stroke, s, q):
    """A random change to a stroke end: (ink to add, ink to keep, sampling grid of the bend),
    each on a (2q+1)-square window centred on the end."""
    ax = torch.arange(-q, q + 1).float()
    gy, gx = torch.meshgrid(ax, ax, indexing="ij")
    dist = (gy ** 2 + gx ** 2).sqrt()
    kind = rng.choice(["curl", "bend", "both"], p=[0.35, 0.2, 0.45])
    dy = dx = 0.0
    if kind != "curl":              # swing the end of the leg aside, by up to 5 px
        a, m = rng.uniform(0, 2 * math.pi), rng.uniform(2, 5) * s
        dy, dx = 0.5 * m * math.sin(a), m * math.cos(a)     # mostly sideways
    bump = (1 - (dist / q) ** 2).clamp(min=0) ** 1.5
    grid = torch.stack([(gx - dx * bump) / q, (gy - dy * bump) / q], -1)
    add, keep = torch.zeros_like(gy), torch.ones_like(gy)
    if kind != "bend":
        th, length = rng.uniform(0, 2 * math.pi), rng.uniform(5, 15) * s
        c0, c1 = rng.uniform(-0.35, 0.35, 2) / s
        w = float(np.clip(stroke / 2 * rng.uniform(0.5, 1.05), 0.7 * s, 3.5 * s))
        py, px, d = dy, dx, torch.full_like(gy, 99.0)
        for u in np.arange(0, length, 0.5):
            d = torch.minimum(d, ((gy - py) ** 2 + (gx - px) ** 2).sqrt() - w * (1 - 0.5 * u / length))
            py, px = py + 0.5 * math.sin(th), px + 0.5 * math.cos(th)
            th += 0.5 * (c0 if u < length / 2 else c1)      # an S as often as a hook
            if max(abs(py), abs(px)) > q - w - 1:
                break
        add = (0.5 - d).clamp(0, 1)
        if rng.random() < 0.3:      # in place of the old ending, not on top of it
            keep = (((gy - dy) ** 2 + (gx - dx) ** 2).sqrt() - rng.uniform(2, 4) * s + 0.5).clamp(0, 1)
    return add, keep, grid


def _apply(w, add, keep, grid):
    w = F.grid_sample(w[None, None], grid[None], align_corners=True)[0, 0]
    return torch.maximum(w * keep, add)


def part(x, rng, tries=14):
    """x [N, r, r] ink of one font's letters -> (changed copy, places) where each place is
    (glyph, y, x, SAME | TURNED | NO_ROOM); places is empty if no stroke end would do."""
    s = x.shape[-1] / BASE_RES
    r, q, wide = round(R * s), round(Q * s), CONTEXT[int(rng.integers(len(CONTEXT)))]
    c, thr = round(wide[0] * s), rng.uniform(*wide[1:])
    edge_of_cell = max(c, q) + 1        # feet stand near the edge: work with paper around the cell
    x = F.pad(x, (edge_of_cell,) * 4)
    H = x.shape[-1]
    ink = (x > 0.5)
    for _ in range(tries):
        a = int(rng.integers(len(x)))
        ys, xs = torch.nonzero(ink[a], as_tuple=True)
        if len(ys) < 30 * s * s:
            continue
        j = int(rng.integers(len(ys)))
        cy, cx = int(ys[j]), int(xs[j])
        if not (q <= cy < H - q and q <= cx < H - q):
            continue
        P = x[a, cy - r:cy + r + 1, cx - r:cx + r + 1]
        if not 0.08 < P.mean() < 0.45:
            continue
        # a stroke end: the ink leaves the patch on one side, or now and then two (a serif, a corner)
        sides = sum(bool(e.max() > 0.5) for e in (P[0], P[-1], P[:, 0], P[:, -1]))
        if sides != 1 and not (sides == 2 and rng.random() < 0.3):
            continue
        hits = _find(x, x[a, cy - c:cy + c + 1, cx - c:cx + c + 1], thr, c, q)
        if len({h[0] for h in hits}) < 3:
            continue
        b = P > 0.5
        edge = (b[1:] != b[:-1]).sum() + (b[:, 1:] != b[:, :-1]).sum()
        stroke = float(2 * b.sum() / edge.clamp(min=1))
        add, keep, grid = _change(rng, stroke, s, q)
        ax = torch.arange(-q, q + 1).float()
        far = (ax[:, None] ** 2 + ax[None] ** 2).sqrt() > 4.5 * s
        gap = max(1, round(1.5 * s))

        def window(h):
            g, y0, x0, t = h
            w = x[g, y0 - q:y0 + q + 1, x0 - q:x0 + q + 1]
            return w.flip(0, 1) if t else w

        def room(h):
            """The new ink, with a little clearance, must not touch ink other than its own stroke's."""
            old = window(h)
            fresh = ((_apply(old, add, keep, grid) - old).clamp(min=0) * far)
            halo = F.max_pool2d(fresh[None, None], 2 * gap + 1, 1, gap)[0, 0] * far
            # the stroke it grows from: the source's own ink, which every match shares
            other = (old - F.max_pool2d(src[None, None], 3, 1, 1)[0, 0]).clamp(min=0) > 0.4
            return float((halo * other).sum()) <= 0.06 * float(halo.sum()) + 1e-3

        src = x[a, cy - q:cy + q + 1, cx - q:cx + q + 1]
        fit = [room(h) for h in hits]
        put = [h for h, ok in zip(hits, fit) if ok]
        if len({h[0] for h in put}) < 3:
            continue
        out = x.clone()
        for h in put:
            g, y0, x0, t = h
            w = out[g, y0 - q:y0 + q + 1, x0 - q:x0 + q + 1]
            new = _apply(w.flip(0, 1) if t else w, add, keep, grid)
            out[g, y0 - q:y0 + q + 1, x0 - q:x0 + q + 1] = new.flip(0, 1) if t else new
        if float((out - x).abs().sum()) < 6 * s * s * len(put):     # too slight to see
            continue
        e = edge_of_cell
        at = lambda h: (h[0], h[1] - e, h[2] - e)
        return out[:, e:-e, e:-e], [(*at(h), TURNED if h[3] else SAME) for h in put] + \
                                   [(*at(h), NO_ROOM) for h, ok in zip(hits, fit) if not ok]
    e = edge_of_cell
    return x[:, e:-e, e:-e], []


def waist(glyphs, mask, rng):
    """glyphs [94, r, r] (numpy) of one font -> (copy with the bars of A E F H moved, characters changed)."""
    from .waist import bar_height, bend, cap_band
    band = cap_band(glyphs)
    if band is None or band[1] - band[0] < 10:
        return glyphs, []
    want = rng.uniform(0.2, 0.38) if rng.random() < 0.6 else rng.uniform(0.62, 0.78)
    out, done = glyphs.copy(), []
    for c in "AEFH":
        i = CHAR_INDEX[c]
        have = bar_height(glyphs[i], c) if mask[i] else None
        if have is not None:
            out[i] = bend(glyphs[i], *band[:2], have, want, band[2])
            done.append(i)
    return (out, done) if len(done) >= 3 else (glyphs, [])


def quirky(glyphs, mask, rng, p_waist=0.15):
    """One font with an invented quirk.  glyphs [94, r, r] numpy ink, mask [94] ->
    (glyphs, weight [94, r, r]: 1 where the quirk is or was left out for want of room,
    carriers: characters that have it, spared: characters it was left out of,
    places [(character, y, x, turned)] of a quirk of the part kind, where it was put)."""
    where = np.zeros_like(glyphs)
    if rng.random() < p_waist:
        out, done = waist(glyphs, mask, rng)
        if done:
            where[done] = np.abs(out[done] - glyphs[done]) > 0.2
            return out, where, done, [], []
    chars = LETTERS[mask[LETTERS]]
    if len(chars) < 8:
        return glyphs, where, [], [], []
    out, places = part(torch.from_numpy(glyphs[chars]), rng)
    if not places:
        return glyphs, where, [], [], []
    res = glyphs.copy()
    res[chars] = out.numpy()
    q = round(0.8 * Q * glyphs.shape[-1] / BASE_RES)
    for g, y, x, _ in places:
        where[chars[g], max(0, y - q):y + q + 1, max(0, x - q):x + q + 1] = 1
    has = {int(chars[p[0]]) for p in places if p[3] != NO_ROOM}
    return (res, where, sorted(has), sorted({int(chars[p[0]]) for p in places} - has),
            [(int(chars[p[0]]), *p[1:]) for p in places if p[3] != NO_ROOM])
