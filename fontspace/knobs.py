"""Knobs: properties of a design measured from its glyph images, and directions in the
font space that change them.

    contrast  how much thicker the thick strokes are than the thin ones (log ratio of
              the 80th to the 20th percentile of stroke width, in any direction)
    weight    median stroke width (log)
    width     glyph width over glyph height (log)

Each is measured per glyph and standardised against the training fonts' own values for
that glyph (an 'o' is wider than an 'l' in every font), then averaged over the letters
and digits a font has.  So a font's score is comparable whichever glyphs it shows: in
the training fonts, the capitals' scores predict the lowercase's closely (r = 0.90 for
contrast, 0.99 weight, 0.93 width).  That is what lets a capitals-only specimen say how
its lowercase should look, which the model on its own transfers poorly (it has rarely
had to infer one case from the other).

A direction per knob comes from regressing library z on the three scores: how z moves,
across the training fonts, per unit of that score (one standard deviation) with the
other two, and the font's category (serif, sans serif, ...), held fixed.  `edit --add contrast=1`
uses it; `match` moves a z along the directions until the glyphs the decoder draws for
the specimen's missing characters score as the specimen's own glyphs do.

    python -m fontspace.knobs --run runs/base --data data64     (writes runs/base/knobs.npz)
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import ndimage

from .layout import CHAR_INDEX

KNOBS = ("contrast", "weight", "width")
MEASURED = np.array([CHAR_INDEX[c] for c in
                     "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"])


def glyph_measures(g):
    """g: [r, r] ink coverage in [0, 1] -> (contrast, weight, width), or None.

    Stroke widths are read off the ridge of the distance transform (twice the distance
    from each ridge point to the nearest edge): contrast is how far the thick strokes
    outweigh the thin ones (log of the 80th over the 20th percentile, whatever their
    direction, so the thin diagonals of an A or N count as well as the hairlines of a
    Bodoni), weight the median width."""
    b = g > 0.5
    if b.sum() < 15:
        return None
    ys, xs = np.nonzero(b)
    h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
    dt = ndimage.distance_transform_edt(b)
    widths = 2 * dt[(dt >= ndimage.maximum_filter(dt, 3)) & b]
    if len(widths) < 8:
        return None
    lo, mid, hi = np.percentile(widths, [20, 50, 80])
    return (np.log(hi / lo), np.log(mid), np.log(w / h))


def raw_measures(glyphs, mask):
    """[N_GLYPHS, r, r], [N_GLYPHS] -> [len(MEASURED), 3] with NaN where not measured."""
    out = np.full((len(MEASURED), len(KNOBS)), np.nan)
    for j, gi in enumerate(MEASURED):
        if mask[gi]:
            m = glyph_measures(np.asarray(glyphs[gi], np.float32))
            if m is not None:
                out[j] = m
    return out


def scores(raw, stats, which=None):
    """Standardised knob scores [3] from raw measures, over the glyphs in `which`
    (bool over MEASURED; default all); NaN where fewer than 3 glyphs were measured."""
    z = (raw - stats["mean"]) / stats["std"]
    if which is not None:
        z = np.where(which[:, None], z, np.nan)
    n = (~np.isnan(z)).sum(0)
    with np.errstate(invalid="ignore"):
        s = np.nanmean(z, 0) if (n > 0).any() else np.full(len(KNOBS), np.nan)
    return np.where(n >= 3, s, np.nan)


def fit(data, library_z, keep, n_fonts=4000, seed=0):
    """Per-glyph statistics and knob directions from the training fonts.
    keep: dataset indices of the library's rows, in order."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(keep), min(n_fonts, len(keep)), replace=False)
    raw = np.stack([raw_measures(data.glyphs[keep[i]] / 255.0, data.mask[keep[i]]) for i in pick])
    stats = {"mean": np.nanmean(raw, 0), "std": np.nanstd(raw, 0) + 1e-6}
    S = np.stack([scores(r, stats) for r in raw])
    ok = ~np.isnan(S).any(1)
    Z = library_z[pick][ok]
    S = S[ok]
    # regress z on the three scores together: each coefficient is how z typically moves,
    # in the training fonts, per unit of one score with the others held fixed.  (The
    # least-norm z change that a regression the other way would give moves z only along
    # a sliver the decoder hardly responds to.)
    # The fonts' categories (serif, sans serif, display, ...) go in as further regressors:
    # high contrast mostly comes with serifs, and without them the contrast direction
    # would add serifs too.
    cats = np.array([data.styles[keep[i]].category or "?" for i in pick])[ok]
    common = [c for c in np.unique(cats) if (cats == c).sum() >= 30]
    C = np.stack([(cats == c).astype(float) for c in common], 1) if common else np.zeros((len(Z), 0))
    D = directions(Z, S, C)
    if not np.isfinite(D).all():
        raise ValueError("knob directions came out non-finite")
    # how much of each score z explains, for the record (ridge regression z -> score).
    # errstate: Apple's Accelerate BLAS, which numpy uses on macOS, raises spurious
    # divide-by-zero/overflow flags in matmul even when the results are fine.
    Zc, Sc = (Z - Z.mean(0)).astype(np.float64), S - S.mean(0)
    with np.errstate(all="ignore"):
        W = np.linalg.solve(Zc.T @ Zc + 1e-2 * len(Z) * np.eye(Z.shape[1]), Zc.T @ Sc)
        r2 = 1 - ((Sc - Zc @ W) ** 2).sum(0) / (Sc ** 2).sum(0)
    # the fonts' z, scores and categories are kept too, so that match() can fit directions
    # among the fonts near a specimen, where the global ones may hardly move the drawing
    return {"stats": stats, "dirs": D, "z": Z.astype(np.float32), "scores": S.astype(np.float32),
            "cats": C.astype(np.float32)}, r2


def directions(Z, S, C):
    """Regress z on the scores (plus category one-hots C): [3, zdim]."""
    C = C[:, C.std(0) > 0] if C.shape[1] else C
    X = np.concatenate([S - S.mean(0), C - C.mean(0)], 1)
    return np.linalg.lstsq(X, Z - Z.mean(0), rcond=None)[0][:len(KNOBS)]


def local_directions(knobs, z, n=400):
    """Knob directions fitted on the n library fonts nearest z (the global ones when the
    saved knobs predate the stored library)."""
    if "z" not in knobs or len(knobs["z"]) < 2 * n:
        return knobs["dirs"]
    near = np.argsort(((knobs["z"] - z) ** 2).sum(1))[:n]
    return directions(knobs["z"][near], knobs["scores"][near], knobs["cats"][near])


def save(path, k):
    np.savez(path, mean=k["stats"]["mean"], std=k["stats"]["std"], names=np.array(KNOBS),
             z=k["z"], scores=k["scores"], cats=k["cats"],
             **{n: k["dirs"][i] for i, n in enumerate(KNOBS)})


def load(run_path):
    p = os.path.join(run_path, "knobs.npz")
    if not os.path.exists(p):
        return None
    f = np.load(p)
    k = {"stats": {"mean": f["mean"], "std": f["std"]},
         "dirs": np.stack([f[k] for k in KNOBS])}
    if "z" in f:
        k.update(z=f["z"], scores=f["scores"], cats=f["cats"])
    return k


def match(run, z, glyphs, mask, knobs, which=KNOBS, steps=4, limit=2.5, verbose=True):
    """Move z along the knob directions until the decoder's drawings of the measured
    characters the specimen lacks score as the specimen's own glyphs do.
    Returns the new z (unchanged when there is nothing to match)."""
    seen = mask[MEASURED].astype(bool)
    target = scores(raw_measures(glyphs, mask), knobs["stats"])
    ks = [KNOBS.index(k) for k in which if not np.isnan(target[KNOBS.index(k)])]
    if not ks or (~seen).sum() < 10:
        return z
    full = np.ones(len(CHAR_INDEX), bool)

    def drawn(zz):
        g = run.decode(zz, cell=run.res)
        return scores(raw_measures(g, full), knobs["stats"], which=~seen)[ks]

    D = local_directions(knobs, z)[ks]
    t = np.zeros(len(ks))
    cur = drawn(z)
    start = cur.copy()
    err = np.abs(target[ks] - cur).sum()
    for _ in range(steps):
        # damped Gauss-Newton on a finite-difference Jacobian; a step that does not
        # bring the drawn scores closer is halved, then given up
        J = np.stack([(drawn(z + (t + 0.5 * e) @ D) - cur) / 0.5 for e in np.eye(len(ks))], 1)
        r = target[ks] - cur
        dt = np.linalg.solve(J.T @ J + 0.1 * np.eye(len(ks)), J.T @ r)
        dt *= min(1.0, 1.0 / max(np.abs(dt).max(), 1e-9))       # at most one unit a step
        for _ in range(3):
            tn = np.clip(t + dt, -limit, limit)
            new = drawn(z + tn @ D)
            if np.abs(target[ks] - new).sum() < err:
                t, cur, err = tn, new, np.abs(target[ks] - new).sum()
                break
            dt /= 2
        else:
            break
    if verbose:
        names = [KNOBS[k] for k in ks]
        print("match: " + ", ".join(
            f"{n} {s:+.2f} -> {c:+.2f} (specimen {g:+.2f})"
            for n, s, c, g in zip(names, start, cur, target[ks]))
            + "  (moved " + ", ".join(f"{n} {v:+.1f}" for n, v in zip(names, t)) + ")", file=sys.stderr)
    return (z + t @ D).astype(np.float32)


def main():
    import argparse
    import torch
    from .attributes import embed_all
    from .dataset import FontData, run_excludes_mono
    from .model import FontVAE
    from .train import pick_device
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--device")
    p.add_argument("--fonts", type=int, default=4000, help="training fonts to fit on")
    a = p.parse_args()
    data = FontData(a.data, exclude_mono=run_excludes_mono(a.run))
    keep = data.library_idx    # the library's rows (attributes.py)
    lp = os.path.join(a.run, "library.npz")
    lib = np.load(lp) if os.path.exists(lp) else None
    if lib is not None and len(lib["z"]) == len(keep):
        Z = lib["z"]
    else:
        print("library.npz does not match this dataset; encoding the fonts", file=sys.stderr)
        dev = pick_device(a.device)
        st = torch.load(os.path.join(a.run, "model.pt"), map_location=dev)
        model = FontVAE(**st["cfg"]).to(dev)
        model.load_compatible(st["model"])
        Z = embed_all(model, data, dev)[keep]
    k, r2 = fit(data, Z, keep, a.fonts)
    save(os.path.join(a.run, "knobs.npz"), k)
    print("knob directions (how much of each score z predicts): " +
          ", ".join(f"{k} r2={v:.2f}" for k, v in zip(KNOBS, r2)))
    print(f"wrote {a.run}/knobs.npz")


if __name__ == "__main__":
    main()
