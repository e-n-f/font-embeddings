"""Attribute directions in the font space, found from paired styles of one family.

    bold      = mean over families of  z(weight 700) - z(weight 400)
    light     = mean of z(300) - z(400)
    black     = mean of z(900) - z(700)
    italic    = mean of z(italic) - z(roman)   (same family, weight, width)
    condensed = mean of z(width 75) - z(width 100)
    expanded  = mean of z(width 125) - z(width 100)
    small_caps = mean of z(Family SC) - z(Family)  (same weight, italic, width); the
                SC families' lowercase slots hold small capitals.  Subtracting it repairs
                lowercase that drifts towards small capitals when only capitals are seen.
    serif, sans_serif, display, handwriting, monospace = category mean - overall mean
                (Google Fonts METADATA categories; unpaired, so cruder; monospace takes
                every monospaced font, also those found by their advance widths)
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import torch


@torch.no_grad()
def embed_all(model, data, dev, batch=16):
    model.eval()
    import sys
    import time
    out, t0 = [], time.time()
    print(f"encoding {len(data)} styles", file=sys.stderr)
    for s in range(0, len(data), batch):
        if s and s % (batch * 50) == 0:
            done = s / len(data)
            print(f"  {s}/{len(data)}, about {(time.time() - t0) * (1 - done) / done / 60:.0f} min left",
                  file=sys.stderr)
        idx = np.arange(s, min(s + batch, len(data)))
        g, m = data.batch(idx)
        mu, _ = model.encode(torch.from_numpy(g).to(dev), torch.from_numpy(m).to(dev))
        out.append(mu.cpu().numpy())
    return np.concatenate(out)


def small_caps_pairs(Z, labels):
    """z(Family SC ...) - z(Family ...) for every style that has a regular twin.

    Noto's "SC" families are Simplified Chinese, not small caps, and are skipped.
    """
    idx = {l: i for i, l in enumerate(labels)}
    out = []
    for l, i in idx.items():
        fam = l.split(" w")[0]
        if not fam.endswith(" SC") or fam.startswith("Noto"):
            continue
        twin = l.replace(" SC", "", 1)
        if twin in idx:
            out.append(Z[i] - Z[idx[twin]])
    return out


def compute_directions(model, data, dev, out_dir=None):
    # fonts the dataset masks out entirely (dingbats, placeholders) have no glyphs
    # to encode: leave them out of the directions and the library
    keep = np.flatnonzero(data.mask.sum(1) >= 16)
    Z = embed_all(model, data, dev)[keep]
    S = [data.styles[i] for i in keep]
    pairs = defaultdict(list)

    by_fiw = defaultdict(dict)    # (family, italic, width) -> weight -> idx
    by_fww = defaultdict(dict)    # (family, weight, width) -> italic -> idx
    by_fwi = defaultdict(dict)    # (family, weight, italic) -> width -> idx
    for i, s in enumerate(S):
        by_fiw[(s.family, s.italic, s.width)][s.weight] = i
        by_fww[(s.family, s.weight, s.width)][s.italic] = i
        by_fwi[(s.family, s.weight, s.italic)][s.width] = i
    for g in by_fiw.values():
        for name, a, b in (("bold", 400, 700), ("light", 400, 300), ("black", 700, 900)):
            if a in g and b in g:
                pairs[name].append(Z[g[b]] - Z[g[a]])
    for g in by_fww.values():
        if False in g and True in g:
            pairs["italic"].append(Z[g[True]] - Z[g[False]])
    for g in by_fwi.values():
        for name, w in (("condensed", 75), ("expanded", 125)):
            if 100 in g and w in g:
                pairs[name].append(Z[g[w]] - Z[g[100]])

    pairs["small_caps"] = small_caps_pairs(Z, [s.label for s in S])

    dirs = {k: np.mean(v, 0) for k, v in pairs.items() if len(v) >= 3}
    counts = {k: len(v) for k, v in pairs.items()}
    mean = Z.mean(0)
    cats = defaultdict(list)
    for i, s in enumerate(S):
        if s.category:
            cats[s.category.lower()].append(i)
    for c, ii in cats.items():
        if len(ii) >= 10:
            dirs[c] = Z[ii].mean(0) - mean
            counts[c] = len(ii)
    # monospace from every monospaced font found (by category or by equal advance widths),
    # not only the ones Google Fonts' metadata calls MONOSPACE
    mono = np.flatnonzero(data.monospaced()[keep])
    if len(mono) >= 10:
        dirs["monospace"] = Z[mono].mean(0) - mean
        counts["monospace"] = len(mono)
    print("attribute pair counts:", counts)
    if out_dir:   # the library holds what training saw (no monospaced fonts with --no-monospace)
        lib = np.isin(keep, data.library_idx)
        np.savez(os.path.join(out_dir, "library.npz"), z=Z[lib],
                 labels=np.array([s.label for s, l in zip(S, lib) if l]))
    return dirs


def main():
    """python -m fontspace.attributes --run runs/base --data data64

    (Re)computes attributes.npz and library.npz from the current checkpoint,
    e.g. after stopping training early.
    """
    import argparse
    from .dataset import FontData, run_excludes_mono
    from .model import FontVAE
    from .train import pick_device
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--device")
    a = p.parse_args()
    dev = pick_device(a.device)
    st = torch.load(os.path.join(a.run, "model.pt"), map_location=dev)
    model = FontVAE(**st["cfg"]).to(dev)
    model.load_compatible(st["model"])
    data = FontData(a.data, exclude_mono=run_excludes_mono(a.run))
    dirs = compute_directions(model, data, dev, out_dir=a.run)
    np.savez(os.path.join(a.run, "attributes.npz"), **dirs)
    print(f"wrote {a.run}/attributes.npz and library.npz (checkpoint step {st['step']})")
    from . import knobs
    k, r2 = knobs.fit(data, np.load(os.path.join(a.run, "library.npz"))["z"], data.library_idx)
    knobs.save(os.path.join(a.run, "knobs.npz"), k)
    print("wrote knobs.npz (" + ", ".join(f"{k} r2={v:.2f}" for k, v in zip(knobs.KNOBS, r2)) + ")")


if __name__ == "__main__":
    main()
