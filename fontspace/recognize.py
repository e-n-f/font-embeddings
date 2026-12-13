"""A glyph recogniser, for fine-tuning to lean on.

    python -m fontspace.recognize build --run runs/base [--data data] [--fonts 3000]
    python -m fontspace.recognize train --run runs/base [--epochs 8]
    python -m fontspace.recognize test  --run runs/base --data data   (or --fonts DIR...)

A small CNN that says which of the 94 characters a glyph cell at the model's
resolution is.  It sees the whole cell, so size and height on the baseline count:
o and O, s and S, c and C are told apart the way a specimen shows them.  Every
form of a variable character (one- and two-storey a, ...) is the same character.

build writes RUN/recognizer-glyphs.u8 (+ .npy labels): every slot of `--fonts`
library fonts as the run's decoder draws them, and with --data, the real
rendered glyphs of as many dataset fonts.  train fits an ensemble of two
classifiers on them, with shifts, small rescales, bolder and lighter strokes,
blur and broken strokes, and writes RUN/recognizer.pt.

finetune --recognize W uses it: each step some glyphs the specimen lacks are
drawn by the fine-tuned decoder, jittered and blurred a few ways (so that the
decoder cannot satisfy the classifier with pixel noise it alone sees), and
penalised when the ensemble's belief in the right character falls below
--recognize-threshold, or below its belief in the shared decoder's drawing of
it, if that is lower (l, I and | are hard to tell apart in many fonts; nothing
is asked of them that the shared drawing did not have).  Above that, nothing:
the letter may take on any style as long as it still reads as itself.  Use it
with a lower --keep, which is what otherwise stops style spreading.

What it does in practice: with --keep 0 --recognize 1 every missing glyph stays
legible, where --keep 0 alone pastes the specimen's glyphs over the alphabet,
and a specimen far from the library (Helen Keller's hand) gets readable
capitals in its own stroke.  It does not by itself carry one glyph's quirk to
others; a lower threshold lets some through (the North Cape H's curl onto C, G,
O) at the cost of damaging those letters.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layout import N_GLYPHS, CHARSET
from .forms import CHAR_SLOTS, N_SLOTS

# the character each slot draws
SLOT_CHAR = np.zeros(N_SLOTS, np.int64)
for _c in range(N_GLYPHS):
    for _s in CHAR_SLOTS[_c]:
        if _s >= 0:
            SLOT_CHAR[_s] = _c


class GlyphClassifier(nn.Module):
    def __init__(self, res=64, width=32):
        super().__init__()
        c = [1, width, 2 * width, 4 * width, 8 * width]
        layers = []
        for a, b in zip(c, c[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
                       nn.Conv2d(b, b, 3, padding=1, stride=2), nn.GroupNorm(8, b), nn.SiLU()]
        self.conv = nn.Sequential(*layers)
        # no global pooling: where the ink sits in the cell (x-height or cap height,
        # on the baseline or hanging below) is part of what the character is
        side = res // 16
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(c[-1] * side * side, 256),
                                  nn.SiLU(), nn.Linear(256, N_GLYPHS))

    def forward(self, x):          # x: [B, 1, res, res] ink coverage in [0, 1]
        return self.head(self.conv(x * 2 - 1))


class Recognizer(nn.Module):
    """An ensemble; log of the averaged probabilities."""

    def __init__(self, res=64, n=2, width=32):
        super().__init__()
        self.res = res
        self.nets = nn.ModuleList(GlyphClassifier(res, width) for _ in range(n))

    def forward(self, x):
        p = torch.stack([F.softmax(m(x), -1) for m in self.nets]).mean(0)
        return p.clamp(min=1e-8).log()


def load(run_path, dev):
    p = os.path.join(run_path, "recognizer.pt")
    if not os.path.exists(p):
        return None
    st = torch.load(p, map_location=dev)
    r = Recognizer(**st["cfg"]).to(dev).eval()
    r.load_state_dict(st["model"])
    for q in r.parameters():
        q.requires_grad_(False)
    return r


# ----------------------------------------------------------------------------- augmentation
def _shift_scale(x, shift, scale, gen):
    b = len(x)
    s = 1 + (torch.rand(b, generator=gen) * 2 - 1) * scale
    t = (torch.rand(b, 2, generator=gen) * 2 - 1) * shift * 2 / x.shape[-1]
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = 1 / s
    theta[:, 1, 1] = 1 / s
    # scale about the cell's baseline-ish centre, so sizes change a little, not positions
    theta[:, :, 2] = t
    grid = F.affine_grid(theta.to(x.device), x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def _blur(x, sigma):
    k = torch.arange(-2, 3, dtype=x.dtype, device=x.device)
    w = torch.exp(-k ** 2 / (2 * sigma ** 2))
    w = w / w.sum()
    x = F.conv2d(x, w.view(1, 1, 1, 5), padding=(0, 2))
    return F.conv2d(x, w.view(1, 1, 5, 1), padding=(2, 0))


def augment(x, gen):
    """Training augmentation: the variety of drawings a fine-tuned decoder makes."""
    b = len(x)
    x = _shift_scale(x, 3, 0.08, gen)
    r = torch.rand(b, generator=gen)
    bold = F.max_pool2d(x, 3, 1, 1)
    light = -F.max_pool2d(-x, 3, 1, 1)
    sel = r[:, None, None, None].to(x.device)
    x = torch.where(sel < 0.2, bold, torch.where(sel > 0.85, light, x))
    # broken strokes: a few small holes
    holes = (torch.rand(b, 1, x.shape[-1] // 8, x.shape[-1] // 8, generator=gen) < 0.04).float()
    holes = F.interpolate(holes, size=x.shape[-2:], mode="nearest").to(x.device)
    use = (torch.rand(b, 1, 1, 1, generator=gen) < 0.3).float().to(x.device)
    x = x * (1 - holes * use)
    x = torch.where(torch.rand(b, 1, 1, 1, generator=gen).to(x.device) < 0.3, _blur(x, 1.0), x)
    g = torch.exp(torch.randn(b, 1, 1, 1, generator=gen) * 0.3).to(x.device)
    x = x.clamp(0, 1) ** g
    x = x + 0.05 * torch.randn(x.shape, generator=gen).to(x.device) * (torch.rand(b, 1, 1, 1, generator=gen) < 0.3).float().to(x.device)
    return x.clamp(0, 1)


def _shift(x, dy, dx):
    """Move the glyph by (dy, dx) pixels, filling with white (rolling would wrap ink
    from one edge of the cell to the other, which the decoder could exploit)."""
    h, w = x.shape[-2:]
    p = F.pad(x, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)))
    return p[..., max(-dy, 0):max(-dy, 0) + h, max(-dx, 0):max(-dx, 0) + w]


def views(x, n=4):
    """Differentiable jittered copies for finetuning: shifted a pixel or two, one blurred."""
    out = [x]
    for dy, dx in [(1, -1), (-1, 1), (2, 1)][:max(0, n - 2)]:
        out.append(_shift(x, dy, dx))
    if n > 1:
        out.append(_blur(x, 1.0))
    return torch.cat(out)


# ----------------------------------------------------------------------------- build
def cmd_build(a):
    from .cli import Run
    run = Run(a.run, a.device)
    res = run.res
    lib = run.library
    if lib is None:
        sys.exit(f"{a.run} has no library.npz")
    Z = lib["z"]
    rng = np.random.default_rng(0)
    pick = rng.permutation(len(Z))[:a.fonts]
    imgs, labels = [], []
    # the slots this model has learned (not the extra forms of characters it predates)
    from .forms import FORM_SLOTS
    fresh = {s for v in run.model.fresh_forms for s in FORM_SLOTS[v][1:]}
    slots_np = np.array([s for s in range(N_SLOTS) if s not in fresh])
    slots = torch.from_numpy(slots_np).to(run.dev)
    t = time.time()
    with torch.no_grad():
        for i in range(0, len(pick), a.batch):
            z = torch.from_numpy(Z[pick[i:i + a.batch]]).to(run.dev)
            # some fonts in between library fonts too, for variety
            if i % (2 * a.batch) == a.batch:
                j = torch.from_numpy(Z[rng.integers(len(Z), size=len(z))]).to(run.dev)
                w = torch.rand(len(z), 1, device=run.dev) * 0.5
                z = z * (1 - w) + j * w
            lg = run.model.decode(z.repeat_interleave(len(slots), 0), slots.repeat(len(z)))
            imgs.append((torch.sigmoid(lg[:, 0]) * 255).round().byte().cpu().numpy())
            labels.append(np.tile(SLOT_CHAR[slots_np], len(z)))
            if (i // a.batch) % 20 == 0:
                print(f"  decoded {i + len(z)}/{len(pick)} fonts ({time.time() - t:.0f}s)", file=sys.stderr)
    if a.data:
        from .dataset import FontData
        fd = FontData(a.data)
        n = min(a.fonts, len(fd.train_idx))
        idx = np.sort(rng.permutation(fd.train_idx)[:n])
        for i in range(0, n, 256):
            g, m = fd.glyphs[idx[i:i + 256]], fd.mask[idx[i:i + 256]]
            g = np.asarray(g)
            if g.shape[-1] != res:
                sys.exit(f"--data is at {g.shape[-1]}px, the run at {res}px")
            imgs.append(g[m])
            labels.append(np.nonzero(m)[1])
        print(f"  added {n} dataset fonts", file=sys.stderr)
    imgs = np.concatenate(imgs)
    labels = np.concatenate(labels)
    out = os.path.join(a.run, "recognizer-glyphs")
    imgs.tofile(out + ".u8")
    np.save(out + ".npy", np.stack([labels, np.full(len(labels), res)]))
    print(f"wrote {out}.u8: {len(labels)} glyphs", file=sys.stderr)


# ----------------------------------------------------------------------------- train
def cmd_train(a):
    from .train import pick_device
    dev = pick_device(a.device)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    base = os.path.join(a.run, "recognizer-glyphs")
    labels, res = np.load(base + ".npy")
    res = int(res[0])
    imgs = np.fromfile(base + ".u8", np.uint8).reshape(-1, res, res)
    n = len(labels)
    rng = np.random.default_rng(1)
    order = rng.permutation(n)
    nval = min(5000, n // 20)
    val, tr = order[:nval], order[nval:]
    gen = torch.Generator().manual_seed(0)
    model = Recognizer(res, a.ensemble, a.width).to(dev)
    labels_t = torch.from_numpy(labels)

    def batch(ix, aug):
        x = torch.from_numpy(imgs[np.sort(ix)]).float()[:, None] / 255
        y = labels_t[np.sort(ix)]
        if aug:
            x = augment(x, gen)
        return x.to(dev), y.to(dev)

    for k, net in enumerate(model.nets):
        torch.manual_seed(k)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        steps = a.epochs * len(tr) // a.batch
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
        net.train()
        t = time.time()
        for s in range(steps):
            ix = tr[np.random.default_rng((k, s)).integers(len(tr), size=a.batch)]
            x, y = batch(ix, True)
            loss = F.cross_entropy(net(x), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if s % 500 == 0 or s == steps - 1:
                net.eval()
                with torch.no_grad():
                    acc = np.mean([(net(batch(val[i:i + 500], False)[0]).argmax(-1).cpu()
                                    == labels_t[np.sort(val[i:i + 500])]).float().mean().item()
                                   for i in range(0, nval, 500)])
                net.train()
                print(f"  net {k + 1}/{a.ensemble} step {s}/{steps}: loss {loss.item():.3f}, "
                      f"val accuracy {acc:.3f} ({time.time() - t:.0f}s)", file=sys.stderr)
        net.eval()
    out = os.path.join(a.run, "recognizer.pt")
    torch.save(dict(cfg=dict(res=res, n=a.ensemble, width=a.width), model=model.state_dict()), out)
    print(f"wrote {out}", file=sys.stderr)


def confusions(rec, x, y, top=20):
    with torch.no_grad():
        pred = torch.cat([rec(x[i:i + 512]).argmax(-1) for i in range(0, len(x), 512)]).cpu().numpy()
    acc = (pred == y).mean()
    pairs = {}
    for t, p in zip(y, pred):
        if t != p:
            pairs[(CHARSET[t], CHARSET[p])] = pairs.get((CHARSET[t], CHARSET[p]), 0) + 1
    worst = sorted(pairs.items(), key=lambda kv: -kv[1])[:top]
    return acc, worst


def cmd_test(a):
    """Accuracy on real fonts the classifier never saw: --data's validation families
    (build leaves them out), or font files rendered here."""
    from .train import pick_device
    from .dataset import _find_fonts
    from .render import list_styles, render_style
    dev = pick_device(a.device)
    rec = load(a.run, dev)
    if rec is None:
        sys.exit("no recognizer.pt; run train first")
    xs, ys = [], []
    if a.data:
        from .dataset import FontData
        fd = FontData(a.data)
        for i in fd.val_idx:
            m = fd.mask[i]
            xs.append(np.asarray(fd.glyphs[i])[m]); ys.append(np.flatnonzero(m))
    for path in _find_fonts(a.fonts or []):
        try:
            for st in list_styles(path):
                g, m = render_style(st, rec.res)
                xs.append(g[m]); ys.append(np.flatnonzero(m))
        except Exception as e:
            print(f"skip {path}: {e}", file=sys.stderr)
    x = torch.from_numpy(np.concatenate(xs)).float()[:, None].to(dev)
    if x.max() > 1:
        x = x / 255
    y = np.concatenate(ys)
    acc, worst = confusions(rec, x, y)
    print(f"{len(xs)} fonts, {len(y)} glyphs: accuracy {acc:.3f}")
    print("most confused (true -> read as): " + ", ".join(f"{t}->{p} {n}" for (t, p), n in worst))


def main():
    ap = argparse.ArgumentParser(prog="python -m fontspace.recognize")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build")
    s.add_argument("--run", required=True); s.add_argument("--data")
    s.add_argument("--fonts", type=int, default=3000); s.add_argument("--batch", type=int, default=16)
    s.add_argument("--device")
    s = sub.add_parser("train")
    s.add_argument("--run", required=True); s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--batch", type=int, default=256); s.add_argument("--lr", type=float, default=2e-3)
    s.add_argument("--ensemble", type=int, default=2); s.add_argument("--width", type=int, default=16)
    s.add_argument("--device")
    s = sub.add_parser("test")
    s.add_argument("--run", required=True); s.add_argument("--fonts", nargs="+"); s.add_argument("--data")
    s.add_argument("--device")
    a = ap.parse_args()
    {"build": cmd_build, "train": cmd_train, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
