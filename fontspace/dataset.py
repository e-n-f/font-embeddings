"""Build and load the training set.

    python -m fontspace.dataset build --fonts ~/fonts/google/ofl --out data --res 64

writes data/glyphs.u8 (raw uint8 [N, 94, res, res], 255 = ink), data/mask.npy
([N, 94] bool, glyph present) and data/meta.json (one Style per row).

    python -m fontspace.dataset unsmallcap --data data

marks the lowercase of small-caps and caps-only fonts as missing, so that the
model never learns "lowercase may look like the capitals".  Caps-only and
unicase fonts are recognised by their lowercase having no ascenders.  build does this
automatically; run it by hand on a dataset built before it existed.  The
original mask is kept as mask.with-smallcaps.npy.

FontData(root, exclude_mono=True) leaves monospaced fonts out of training and of
the library (see is_monospaced); `train --no-monospace` uses it.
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
from .render import Style, is_excluded, list_styles, render_style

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
    stale = os.path.join(out, "mask.with-smallcaps.npy")   # an earlier build's
    if os.path.exists(stale):
        os.remove(stale)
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


def _height(g):
    ys = np.nonzero((g > 127).any(1))[0]
    return ys.max() - ys.min() + 1 if len(ys) else 0


def ascender_ratio(g, m):
    """Median height of b d h k l over that of a c e m n o r s u v w x z.
    About 1.4 for an ordinary lowercase (1.19 at the 5th percentile, heavy and
    blobby fonts included); 1.0 when the lowercase is small caps or the
    capitals again.  0 if too few of those glyphs exist to tell."""
    up = [_height(g[CHAR_INDEX[c]]) for c in "bdhkl" if m[CHAR_INDEX[c]]]
    lo = [_height(g[CHAR_INDEX[c]]) for c in "acemnorsuvwxz" if m[CHAR_INDEX[c]]]
    up, lo = [h for h in up if h], [h for h in lo if h]
    if len(up) < 3 or len(lo) < 5:
        return 0.0
    return float(np.median(up) / np.median(lo))


def caps_like(g, m, threshold=1.1):
    r = ascender_ratio(g, m)
    return 0 < r < threshold, r


def is_placeholder(g, m):
    """Fonts that draw every letter as the same shape (Flow Block, Betania
    Patmos GuideLine, ...): distinct capitals are pixel-identical."""
    cs = [g[CHAR_INDEX[c]] > 127 for c in "ABEGHNRS" if m[CHAR_INDEX[c]]]
    if len(cs) < 4:
        return False
    same = [(a & b).sum() > 0.99 * max((a | b).sum(), 1) for a, b in zip(cs, cs[1:])]
    return np.mean(same) > 0.5


def is_small_caps_name(family):
    return (family.endswith(" SC") or " SC " in family) and not family.startswith("Noto")


def unsmallcap(root, threshold=1.1):
    meta = json.load(open(os.path.join(root, "meta.json")))
    res, styles = meta["res"], meta["styles"]
    mpath = os.path.join(root, "mask.npy")
    backup = os.path.join(root, "mask.with-smallcaps.npy")
    mask = np.load(backup if os.path.exists(backup) else mpath)
    if mask.shape[0] != len(styles):   # backup left by an earlier build of other fonts
        mask = np.load(mpath)
        if os.path.exists(backup):
            os.remove(backup)
    if not os.path.exists(backup):
        np.save(backup, mask)
    glyphs = np.memmap(os.path.join(root, "glyphs.u8"), np.uint8, "r",
                       shape=(len(styles), N_GLYPHS, res, res))
    flagged = defaultdict(list)
    fams = defaultdict(list)
    for i, st in enumerate(styles):
        fams[st["family"]].append(i)
    for fam, ii in fams.items():
        if is_excluded(styles[ii[0]]["path"], fam):
            mask[ii] = False
            flagged[fam] = ["not a text font: whole font dropped"] * len(ii)
            continue
        if all(is_placeholder(glyphs[i], mask[i]) for i in ii):
            mask[ii] = False
            flagged[fam] = ["placeholder: whole font dropped"] * len(ii)
            continue
        if is_small_caps_name(fam):
            why = "SC name"
        else:
            # caps-only if most of the family's styles lack ascenders; one or two
            # extreme widths of an ordinary family can fail the test on their own
            rs = [caps_like(glyphs[i], mask[i], threshold) for i in ii]
            if sum(f for f, _ in rs) * 2 < len(ii):
                continue
            why = f"no ascenders ({np.median([r for _, r in rs]):.2f})"
        mask[np.ix_(ii, LOWER)] = False
        flagged[fam] = [why] * len(ii)
    np.save(mpath, mask)
    with open(os.path.join(root, "smallcaps.txt"), "w") as f:
        for fam in sorted(flagged):
            f.write(f"{fam}\t{len(flagged[fam])} styles\t{flagged[fam][0]}\n")
    n = sum(len(v) for v in flagged.values())
    print(f"lowercase masked in {n} styles of {len(flagged)} families "
          f"(list in {root}/smallcaps.txt)", file=sys.stderr)


def smallcaps_sheet(root, out, near=1.25, threshold=1.1):
    """One row per family that unsmallcap flags (and, below a rule, those with
    an ascender ratio between threshold and near that it lets through): the
    family name, how many of its styles are flagged, the ratio, then
    Aa Bb Ee Gg Hh Nn Rr from the original glyphs."""
    from PIL import Image, ImageDraw
    meta = json.load(open(os.path.join(root, "meta.json")))
    res, styles = meta["res"], meta["styles"]
    backup = os.path.join(root, "mask.with-smallcaps.npy")
    mask = np.load(backup if os.path.exists(backup) else os.path.join(root, "mask.npy"))
    glyphs = np.memmap(os.path.join(root, "glyphs.u8"), np.uint8, "r",
                       shape=(len(styles), N_GLYPHS, res, res))
    fams = defaultdict(list)   # family -> [(ratio, failed, style index)]
    for i, st in enumerate(styles):
        flag, r = caps_like(glyphs[i], mask[i], threshold)
        fams[st["family"]].append((r, flag, i))
    flagged, near_miss = [], []
    for fam, v in sorted(fams.items()):
        nf = sum(f for _, f, _ in v)
        tag = f"{fam[:28]}  {nf}/{len(v)}"
        if is_excluded(styles[v[0][2]]["path"], fam):
            flagged.append((tag + " DROP", v[0][2], v[0][0]))
        elif all(is_placeholder(glyphs[i], mask[i]) for _, _, i in v):
            flagged.append((tag + " DROP", v[0][2], v[0][0]))
        elif is_small_caps_name(fam) or nf * 2 >= len(v):
            # show the style with the highest ratio: the least clear-cut one
            r, _, i = max(v)
            flagged.append((tag + (" SC" if is_small_caps_name(fam) else ""), i, r))
        elif nf or any(threshold <= r < near for r, _, _ in v):
            r, _, i = min(x for x in v if x[0] >= threshold or x[1])
            near_miss.append((tag, i, r))
    pairs = "AaBbEeGgHhNnRr"
    cell, label = res // 2 + 4, 230
    rows = flagged + [None] + near_miss
    img = Image.new("L", (label + cell * (len(pairs) * 3 // 2), cell * len(rows) + 4), 255)
    d = ImageDraw.Draw(img)
    for r, row in enumerate(rows):
        y = r * cell + 2
        if row is None:
            d.line([(0, y + cell // 2), (img.width, y + cell // 2)], fill=0)
            d.text((4, y + 2), f"kept: ratio {threshold}-{near}, or a minority of styles fail:", fill=0)
            continue
        name, i, r = row
        d.text((4, y + cell // 3), f"{name}  {r:.2f}", fill=0)
        for j, c in enumerate(pairs):
            if not mask[i, CHAR_INDEX[c]]:
                continue
            g = Image.fromarray(255 - np.asarray(glyphs[i, CHAR_INDEX[c]]))
            g = g.resize((cell - 4, cell - 4), Image.LANCZOS)
            img.paste(g, (label + (j + j // 2) * cell, y))
    img.save(out)
    print(f"{len(flagged)} flagged, {len(near_miss)} near misses -> {out}", file=sys.stderr)


def forms_sheet(root, out, per_row=24, rows=2, seed=0):
    """For a, g and J: random fonts classified as each form, to check the
    classification by eye (forms.py) before training on it."""
    from PIL import Image, ImageDraw
    from .forms import FORM_NAMES, LABELLED, classify_forms
    meta = json.load(open(os.path.join(root, "meta.json")))
    res, styles = meta["res"], meta["styles"]
    mask = np.load(os.path.join(root, "mask.npy"))
    glyphs = np.memmap(os.path.join(root, "glyphs.u8"), np.uint8, "r",
                       shape=(len(styles), N_GLYPHS, res, res))
    forms = np.array([classify_forms(np.asarray(glyphs[i]), mask[i]) for i in range(len(styles))])
    rng = np.random.default_rng(seed)
    cell, label = res, 150
    blocks = [(k, f) for k in range(len(LABELLED)) for f in (0, 1)]
    img = Image.new("L", (label + per_row * cell, len(blocks) * rows * cell + 8 * len(blocks)), 255)
    d = ImageDraw.Draw(img)
    y = 0
    for k, f in blocks:
        c = LABELLED[k]
        pool = np.flatnonzero(forms[:, k] == f)
        pick = rng.choice(pool, min(len(pool), per_row * rows), replace=False) if len(pool) else []
        d.text((4, y + 4), f"{c} {FORM_NAMES[c][f]}", fill=0)
        d.text((4, y + 18), f"{len(pool)} styles", fill=0)
        for j, i in enumerate(pick):
            g = Image.fromarray(255 - np.asarray(glyphs[i, CHAR_INDEX[c]]))
            img.paste(g, (label + (j % per_row) * cell, y + (j // per_row) * cell))
        y += rows * cell + 8
        d.line([(0, y - 4), (img.width, y - 4)], fill=160)
    img.save(out)
    print(f"wrote {out}", file=sys.stderr)


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def is_monospaced(style):
    """Google Fonts calls it MONOSPACE, or all its letters have one advance width.

    Monospaced designs bend their letters to fill one width (slab-serifed i, l and r,
    narrow m and w, wide f and t), and the cells keep no spacing to tell them apart.
    None when the font file cannot be read (only the category is known then).
    """
    if style.category.upper() == "MONOSPACE":
        return True
    import logging
    from fontTools.ttLib import TTCollection, TTFont
    logging.getLogger("fontTools").setLevel(logging.ERROR)   # odd but harmless tables
    try:
        # opened whole and closed at once: a lazily read font keeps its file open, and
        # thousands of them run out of file handles
        if style.path.lower().endswith((".ttc", ".otc")):
            coll = TTCollection(style.path)
            tt = coll.fonts[style.face]
        else:
            coll = tt = TTFont(style.path)
        try:
            cmap, hm = tt.getBestCmap() or {}, tt["hmtx"].metrics
            widths = {hm[cmap[ord(c)]][0] for c in LETTERS if ord(c) in cmap and cmap[ord(c)] in hm}
        finally:
            coll.close()
        return len(widths) == 1
    except Exception:
        return None


def run_excludes_mono(run):
    """Whether the run was trained with --no-monospace (from its args.json)."""
    try:
        return bool(json.load(open(os.path.join(run, "args.json"))).get("no_monospace"))
    except (OSError, ValueError):
        return False


class FontData:
    """Memory-mapped dataset with family-level train/val split and attribute groups."""

    def __init__(self, root, val_frac=0.03, seed=0, exclude_mono=False):
        meta = json.load(open(os.path.join(root, "meta.json")))
        self.root = root
        self.res = meta["res"]
        self.styles = [Style(**s) for s in meta["styles"]]
        n = len(self.styles)
        self.glyphs = np.memmap(os.path.join(root, "glyphs.u8"), np.uint8, "r",
                                shape=(n, N_GLYPHS, self.res, self.res))
        self.mask = np.load(os.path.join(root, "mask.npy"))
        self.forms = self._forms(root)   # [n, 3] which form of a, g, J each font uses (by rule)
        from .forms import labels_for_variants
        self.form_labels = labels_for_variants(self.forms)   # [n, len(VARIANT_CHARS)], -1: unknown
        usable = self.mask.sum(1) >= 16   # placeholder fonts are masked out entirely
        self.exclude_mono = exclude_mono
        if exclude_mono:
            usable = usable & ~self.monospaced()
        # the library's rows (attributes.py, knobs.py): what training sees, val included
        self.library_idx = np.flatnonzero(usable)
        fams = sorted({s.family for s, u in zip(self.styles, usable) if u})
        rng = np.random.default_rng(seed)
        val_fams = set(rng.choice(fams, max(1, int(len(fams) * val_frac)), replace=False)) \
            if len(fams) > 10 else set()
        self.val_idx = np.array([i for i, s in enumerate(self.styles)
                                 if usable[i] and s.family in val_fams], int)
        self.train_idx = np.array([i for i, s in enumerate(self.styles)
                                   if usable[i] and s.family not in val_fams], int)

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

    def monospaced(self):
        """[n] bool, is_monospaced for each style (cached in mono.npy)."""
        if getattr(self, "_mono", None) is not None:
            return self._mono
        path = os.path.join(self.root, "mono.npy")
        key = hashlib.sha1("\n".join(f"{s.path}#{s.face}" for s in self.styles).encode()).hexdigest()
        if os.path.exists(path) and os.path.exists(path + ".key") and open(path + ".key").read() == key:
            self._mono = np.load(path)
            return self._mono
        found, unread = {}, 0
        for s in self.styles:
            k = (s.path, s.face)
            if k not in found:
                found[k] = is_monospaced(s)
                unread += found[k] is None
        self._mono = np.array([bool(found[(s.path, s.face)]) for s in self.styles])
        n_fam = len({s.family for s, m in zip(self.styles, self._mono) if m})
        print(f"{self._mono.sum()} monospaced styles in {n_fam} families"
              + (f" ({unread} font files unreadable: judged by category alone)" if unread else ""),
              file=sys.stderr)
        if not unread:   # a guess from the category alone is not worth keeping
            try:
                np.save(path, self._mono)
                open(path + ".key", "w").write(key)
            except OSError:
                pass
        return self._mono

    def _forms(self, root):
        """Classify each font's a, g, J (cached in forms.npy, keyed by the mask it was made from)."""
        from .forms import RULES_VERSION, classify_forms
        path = os.path.join(root, "forms.npy")
        key = hashlib.sha1(self.mask.tobytes()).hexdigest() + f" v{RULES_VERSION}"
        if os.path.exists(path) and os.path.exists(path + ".key") and open(path + ".key").read() == key:
            return np.load(path)
        forms = np.array([classify_forms(np.asarray(self.glyphs[i]), self.mask[i])
                          for i in range(len(self.styles))], np.int8).reshape(-1, 3)
        try:
            np.save(path, forms)
            open(path + ".key", "w").write(key)
        except OSError:
            pass
        return forms

    def __len__(self):
        return len(self.styles)

    def batch(self, idx):
        """(glyphs float32 [B, 94, r, r] in [0, 1], mask bool [B, 94])."""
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
    u.add_argument("--threshold", type=float, default=1.1)
    v = sub.add_parser("smallcaps-sheet", help="image of what unsmallcap flags, to check by eye")
    v.add_argument("--data", required=True)
    v.add_argument("--out", default="smallcaps.png")
    v.add_argument("--near", type=float, default=1.25)
    fs = sub.add_parser("forms-sheet", help="image of how a, g, J are classified into their two forms")
    fs.add_argument("--data", required=True)
    fs.add_argument("--out", default="forms.png")
    a = p.parse_args()
    if a.cmd == "forms-sheet":
        forms_sheet(a.data, a.out)
    elif a.cmd == "build":
        build(a.fonts, a.out, a.res, a.workers)
    elif a.cmd == "smallcaps-sheet":
        smallcaps_sheet(a.data, a.out, a.near)
    else:
        unsmallcap(a.data, a.threshold)


if __name__ == "__main__":
    main()
