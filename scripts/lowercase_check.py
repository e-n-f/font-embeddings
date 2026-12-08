"""How well does the model infer a lowercase from capitals alone?

    python scripts/lowercase_check.py --run runs/base --data data64

Encodes only A-Z of held-out fonts that have an ordinary lowercase, decodes
the whole font, and compares the predicted lowercase with the real one:

  ascender ratio   height of b d h k l over a c e m n o r s u v w x z
                   (about 1.4 for a real lowercase, 1.0 for small capitals)
  small-capped     share of fonts whose predicted ratio is below 1.15
  too faint        share whose predicted lowercase has too little solid ink
                   to measure (thin scripts); not counted as small-capped
  lowercase BCE    per glyph, against the real lowercase

Safe to run while training is writing checkpoints: it reads model.pt once
and runs on the CPU by default.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fontspace.cli import Run  # noqa: E402
from fontspace.dataset import LOWER, FontData, ascender_ratio, is_small_caps_name  # noqa: E402
from fontspace.layout import CHAR_INDEX, N_GLYPHS  # noqa: E402

UPPER = [CHAR_INDEX[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=400, help="fonts to test")
    p.add_argument("--device", default="cpu")
    p.add_argument("--worst", type=int, default=10, help="list this many most small-capped fonts")
    a = p.parse_args()

    run = Run(a.run, a.device)
    data = FontData(a.data)
    pool = data.val_idx
    if len(pool) < a.n:   # top up with training fonts; the val set is only ~3%
        rest = np.random.default_rng(0).permutation(data.train_idx)
        pool = np.concatenate([pool, rest[:a.n - len(pool)]])
    nval = len(data.val_idx)

    rows = []
    for k, i in enumerate(pool):
        g, m = data.batch_chars(np.array([i]))
        g, m = g[0], m[0]
        st = data.styles[i]
        if not m[LOWER].all() or not m[UPPER].all() or is_small_caps_name(st.family):
            continue
        true_r = ascender_ratio((g * 255).astype(np.uint8), m)
        if true_r < 1.2:
            continue
        obs = np.zeros(N_GLYPHS, bool)
        obs[UPPER] = True
        z, _ = run.encode(g, obs)
        pred = run.decode(z, cell=data.res)
        pred_r = ascender_ratio((pred * 255).astype(np.uint8), np.ones(N_GLYPHS, bool))
        pt = torch.from_numpy(pred[LOWER]).clamp(1e-4, 1 - 1e-4)
        bce = torch.nn.functional.binary_cross_entropy(pt, torch.from_numpy(g[LOWER]),
                                                       reduction="sum").item() / len(LOWER)
        rows.append((st.label, k < nval, true_r, pred_r, bce))

    lab, isval, tr, pr, bce = zip(*rows)
    tr, pr, bce, isval = map(np.array, (tr, pr, bce, isval))
    step = torch.load(os.path.join(a.run, "model.pt"), map_location="cpu").get("step", "?")
    print(f"step {step}: {len(rows)} fonts ({isval.sum()} held out), capitals only -> lowercase")
    faint = pr == 0
    for name, sel in (("all", np.ones_like(isval)), ("held out", isval)):
        if sel.sum() == 0:
            continue
        ok = sel & ~faint
        print(f"  {name:9s} ascender ratio {np.median(pr[ok]):.3f} (real {np.median(tr[ok]):.3f})"
              f"   small-capped {np.mean(pr[ok] < 1.15):6.1%}   too faint {np.mean(faint[sel]):5.1%}"
              f"   lowercase BCE {np.mean(bce[sel]):.1f}")
    print("  most small-capped:")
    for j in [j for j in np.argsort(pr) if not faint[j]][:a.worst]:
        print(f"    {pr[j]:.2f} (real {tr[j]:.2f})  {lab[j]}")


if __name__ == "__main__":
    main()
