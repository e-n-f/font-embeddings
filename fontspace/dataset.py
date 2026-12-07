"""Build and load the training set.

    python -m fontspace.dataset build --fonts ~/fonts/google/ofl --out data --res 64

writes data/glyphs.u8 (raw uint8 [N, 94, res, res], 255 = ink), data/mask.npy
([N, 94] bool, glyph present) and data/meta.json (one Style per row).

    python -m fontspace.dataset unsmallcap --data data

marks the lowercase of small-caps and caps-only fonts as missing, so that the
model never learns "lowercase may look like the capitals".  build does this
automatically; run it by hand on a dataset built before it existed.  The
original mask is kept as mask.with-smallcaps.npy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from .layout import CHAR_INDEX, N_GLYPHS
from .render import Style, list_styles, render_style

FONT_EXT = (".ttf", ".otf", ".ttc", ".otc")


def _find_fonts(dirs):
    for d in dirs:
        if os.path.isfile(d):
            yield d
            continue
        for root, _, files in os.walk(d):
            for f in sorted(files):
                if f.lower().endswith(FONT_EXT):
                    yield os.path.join(root, f)


def _styles_of(path):
    try:
        return list_styles(path)
    except Exception as e:  # broken / unsupported font
        print(f"skip {path}: {e}", file=sys.stderr)
        return []


def _render(args):
    style, res = args
    try:
        g, m = render_style(style, res)
    except Exception as e:
        print(f"skip {style.label}: {e}", file=sys.stderr)
        return None
    if m.sum() < 80:
        return None
    return style, g, m


def build(font_dirs, out, res, workers):
    os.makedirs(out, exist_ok=True)
    paths = list(_find_fonts(font_dirs))
    print(f"{len(paths)} font files", file=sys.stderr)
    with Pool(workers) as pool:
        styles = [s for ss in pool.imap(_styles_of, paths, chunksize=8) for s in ss]
        print(f"{len(styles)} styles to render", file=sys.stderr)
        metas, masks, seen = [], [], set()
        with open(os.path.join(out, "glyphs.u8"), "wb") as f:
            for i, r in enumerate(pool.imap(_render, [(s, res) for s in styles], chunksize=4)):
                if i % 500 == 0:
                    print(f"  {i}/{len(styles)}", file=sys.stderr)
                if r is None:
                    continue
                style, g, m = r
                h = hashlib.sha1(g[:, ::4, ::4].tobytes()).hexdigest()
                if h in seen:  # same design shipped twice (otf+ttf, duplicates)
                    continue
                seen.add(h)
                f.write(g.tobytes())
                metas.append(style.to_json())
                masks.append(m)
    np.save(os.path.join(out, "mask.npy"), np.stack(masks))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"res": res, "n": len(metas), "styles": metas}, f)
    print(f"wrote {len(metas)} styles to {out}", file=sys.stderr)
    unsmallcap(out)


LOWER = [CHAR_INDEX[c] for c in "abcdefghijklmnopqrstuvwxyz"]


def _crop(a):
    ys, xs = np.nonzero(a > 127)
    if len(ys) == 0:
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def caps_likeness(g, m, letters="aegnr"):
    """Median IoU between each lowercase letter and its capital scaled to the
    same box.  About 0.9 for small caps and unicase, 0.4 for ordinary fonts."""
    from PIL import Image
    s = []
    for c in letters:
        lo, up = CHAR_INDEX[c], CHAR_INDEX[c.upper()]
        if not (m[lo] and m[up]):
            continue
        a, b = _crop(g[lo]), _crop(g[up])
        if a is None or b is None:
            continue
        b = np.asarray(Image.fromarray(b).resize((a.shape[1], a.shape[0]), Image.BILINEAR))
        A, B = a > 127, b > 127
        s.append((A & B).sum() / max((A | B).sum(), 1))
    return float(np.median(s)) if len(s) >= 4 else 0.0


def is_small_caps_name(family):
    return (family.endswith(" SC") or " SC " in family) and not family.startswith("Noto")


def unsmallcap(root, threshold=0.8):
    meta = json.load(open(os.path.join(root, "meta.json")))
    res, styles = meta["res"], meta["styles"]
    mpath = os.path.join(root, "mask.npy")
    backup = os.path.join(root, "mask.with-smallcaps.npy")
    mask = np.load(backup if os.path.exists(backup) else mpath)
    if not os.path.exists(backup):
        np.save(backup, mask)
    glyphs = np.memmap(os.path.join(root, "glyphs.u8"), np.uint8, "r",
                       shape=(len(styles), N_GLYPHS, res, res))
    flagged = defaultdict(list)
    for i, st in enumerate(styles):
        fam = st["family"]
        if is_small_caps_name(fam):
            why = "SC name"
        else:
            sc = caps_likeness(glyphs[i], mask[i])
            if sc <= threshold:
                continue
            why = f"lowercase = caps ({sc:.2f})"
        mask[i, LOWER] = False
        flagged[fam].append(why)
    np.save(mpath, mask)
    with open(os.path.join(root, "smallcaps.txt"), "w") as f:
        for fam in sorted(flagged):
            f.write(f"{fam}\t{len(flagged[fam])} styles\t{flagged[fam][0]}\n")
    n = sum(len(v) for v in flagged.values())
    print(f"lowercase masked in {n} styles of {len(flagged)} families "
          f"(list in {root}/smallcaps.txt)", file=sys.stderr)


class FontData:
    """Memory-mapped dataset with family-level train/val split and attribute groups."""

    def __init__(self, root, val_frac=0.03, seed=0):
        meta = json.load(open(os.path.join(root, "meta.json")))
        self.res = meta["res"]
        self.styles = [Style(**s) for s in meta["styles"]]
        n = len(self.styles)
        self.glyphs = np.memmap(os.path.join(root, "glyphs.u8"), np.uint8, "r",
                                shape=(n, N_GLYPHS, self.res, self.res))
        self.mask = np.load(os.path.join(root, "mask.npy"))
        fams = sorted({s.family for s in self.styles})
        rng = np.random.default_rng(seed)
        val_fams = set(rng.choice(fams, max(1, int(len(fams) * val_frac)), replace=False)) \
            if len(fams) > 10 else set()
        self.val_idx = np.array([i for i, s in enumerate(self.styles) if s.family in val_fams], int)
        self.train_idx = np.array([i for i, s in enumerate(self.styles) if s.family not in val_fams], int)

        # attribute targets: weight, italic, width (normalised roughly to [-1, 1])
        self.attr = np.array([[(s.weight - 400) / 300, float(s.italic), (s.width - 100) / 25]
                              for s in self.styles], np.float32)

        # weight series for the linearity loss: same family/italic/width, many weights
        groups = defaultdict(dict)
        for i, s in enumerate(self.styles):
            groups[(s.family, s.italic, s.width)][s.weight] = i
        self.triples = []   # (a, b, c) with weight(b) = (weight(a) + weight(c)) / 2
        train = set(self.train_idx.tolist())
        for g in groups.values():
            ws = sorted(g)
            for ia in range(len(ws)):
                for ic in range(ia + 2, len(ws)):
                    mid = (ws[ia] + ws[ic]) / 2
                    if mid in g and all(g[w] in train for w in (ws[ia], mid, ws[ic])):
                        self.triples.append((g[ws[ia]], g[mid], g[ws[ic]]))
        self.triples = np.array(self.triples, int).reshape(-1, 3)
        self.groups = groups

    def __len__(self):
        return len(self.styles)

    def batch(self, idx):
        """Returns (glyphs float32 [B, 94, r, r] in [0, 1], mask bool [B, 94])."""
        order = np.argsort(idx)
        g = np.empty((len(idx), N_GLYPHS, self.res, self.res), np.uint8)
        g[order] = self.glyphs[np.asarray(idx)[order]]
        return g.astype(np.float32) / 255.0, self.mask[idx]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--fonts", nargs="+", required=True, help="font files or directories")
    b.add_argument("--out", required=True)
    b.add_argument("--res", type=int, default=64)
    b.add_argument("--workers", type=int, default=os.cpu_count())
    u = sub.add_parser("unsmallcap", help="mask the lowercase of small-caps / caps-only fonts")
    u.add_argument("--data", required=True)
    u.add_argument("--threshold", type=float, default=0.8)
    a = p.parse_args()
    if a.cmd == "build":
        build(a.fonts, a.out, a.res, a.workers)
    else:
        unsmallcap(a.data, a.threshold)


if __name__ == "__main__":
    main()
