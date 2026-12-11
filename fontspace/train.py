"""Train the font VAE.

    python -m fontspace.train --data data --out runs/base

Each step, for a batch of fonts:
  * encode a random subset A of each font's glyphs (often only a few),
  * decode a random set of target glyphs (mostly ones *not* in A) from z,
  * KL-regularise the font posterior towards N(0, I) (smooth, averageable space),
  * pull the embeddings of a second, independent subset towards A's (consistency),
  * for evenly spaced weights of one family, pull the middle weight's embedding to
    the midpoint of its neighbours (makes weight a straight line in z),
  * linearly predict weight / italic / width from the embedding (linear attributes),
  * draw each target of a variable character (a, g, J, Q, 1, $, @, y, l, f) in every one of its
    forms and train the right one: the rule's label for a, g and J, else whichever
    comes closest (see forms.py); and predict from z which form the font uses.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import FontData
from .forms import (CHAR_SLOTS, LABELLED, N_FORMS, VARIANT_CHARS, VARIANT_OF_CHAR, form_groups,
                    from_slots, pick_forms)
from .layout import CHAR_INDEX, N_GLYPHS, DEMO_WORD, compose_specimen
from .model import FontVAE


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def memory_report(dev):
    try:
        if dev.type == "mps":
            return f", GPU memory {torch.mps.driver_allocated_memory() / 1e9:.1f} GB"
        if dev.type == "cuda":
            return f", GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
        import resource
        return f", peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB"
    except Exception:
        return ""


def memory_now(dev):
    """Short memory figure for the log line, '' where unknown."""
    try:
        if dev.type == "mps":
            return f" | GPU {torch.mps.driver_allocated_memory() / 1e9:.1f} GB"
        if dev.type == "cuda":
            return f" | GPU {torch.cuda.memory_reserved() / 1e9:.1f} GB"
    except Exception:
        pass
    return ""


def release_cache(dev):
    """Hand cached, unused GPU memory back. MPS keeps freed blocks for reuse, and over
    hours they fragment and pile up until the machine swaps; dropping them now and
    then keeps memory (and speed) steady at the cost of a little reallocation."""
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()


CAPS = np.array([CHAR_INDEX[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"])
SMALL = np.array([CHAR_INDEX[c] for c in "abcdefghijklmnopqrstuvwxyz"])


def sample_subsets(mask, rng, min_k=1, p_all=0.15, max_k=None, p_case=0.0):
    """mask [B, G] bool -> observed bool [B, G]; sizes log-uniform in [min_k, min(max_k, n_present)].
    With probability p_case a font that has both cases shows only its capitals, or only its
    lowercase (and maybe some digits and punctuation), so that the decoder learns to carry
    a style from one case to the other, as a specimen of capitals alone asks of it."""
    B, G = mask.shape
    obs = np.zeros_like(mask)
    for b in range(B):
        present = np.flatnonzero(mask[b])
        if (p_case and rng.random() < p_case and mask[b, CAPS].sum() >= 8
                and mask[b, SMALL].sum() >= 8):
            hide = SMALL if rng.random() < 0.5 else CAPS
            m = mask[b].copy()
            m[hide] = False
            present = np.flatnonzero(m)
        n = len(present) if max_k is None else min(len(present), max_k)
        if rng.random() < p_all:
            k = n
        else:
            k = int(round(math.exp(rng.uniform(math.log(min_k), math.log(n)))))
        obs[b, rng.choice(present, max(1, min(k, n)), replace=False)] = True
    return obs


def sample_targets(mask, obs, rng, t):
    """Pick t target glyphs per font, preferring glyphs that were not observed."""
    B = mask.shape[0]
    fi, gi = [], []
    for b in range(B):
        unseen = np.flatnonzero(mask[b] & ~obs[b])
        seen = np.flatnonzero(obs[b])
        n_unseen = min(len(unseen), max(t - min(len(seen), t // 4), 0))
        sel = list(rng.choice(unseen, n_unseen, replace=False)) if n_unseen else []
        sel += list(rng.choice(seen, min(len(seen), t - len(sel)), replace=False))
        fi += [b] * len(sel)
        gi += sel
    return np.array(fi), np.array(gi)


def recon_loss(logits, target, grad_w):
    """Per-image BCE (summed over pixels) plus an edge-sharpness term."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").flatten(1).sum(1)
    if grad_w:
        p = torch.sigmoid(logits)
        gx = lambda x: x[..., :, 1:] - x[..., :, :-1]
        gy = lambda x: x[..., 1:, :] - x[..., :-1, :]
        edge = (gx(p) - gx(target)).abs().flatten(1).sum(1) + (gy(p) - gy(target)).abs().flatten(1).sum(1)
        bce = bce + grad_w * edge
    return bce


def demo_chars():
    return sorted({CHAR_INDEX[c] for c in DEMO_WORD})


def chosen_forms(model, mu):
    """[B, zdim] -> [B, len(VARIANT_CHARS)]: the most likely form of each variable character."""
    return np.stack([p.argmax(-1).cpu().numpy() for p in model.predict_forms(mu)], 1)


def target_slots(gi, fi, choice):
    """The slot that draws character gi of font fi, with forms choice [B, V]."""
    var = VARIANT_OF_CHAR[gi]
    slots = np.array(gi)
    v = var >= 0
    slots[v] = CHAR_SLOTS[gi[v], choice[fi[v], var[v]]]
    return slots


def variant_recon(model, z, fi_t, gi_t, targets, labels_b, grad_w, share):
    """Reconstruction of targets glyphs gi_t of fonts fi_t from z [T, zdim].

    A variable character is drawn in each of its forms. The rule's label (for a, g,
    J) or else the closest form is trained; for learned characters the other forms
    get `share` of the loss, so that no form goes unused.
    Returns (per-target loss [T], variant index [T] (-1: none), label [T], chosen form [T])."""
    L, _ = model.form_losses(z, gi_t, targets, lambda lg, t: recon_loss(lg, t, grad_w))
    var = torch.as_tensor(VARIANT_OF_CHAR, device=z.device)[gi_t]
    lab = torch.where(var >= 0, labels_b[fi_t, var.clamp_min(0)], torch.full_like(var, -1))
    choice = pick_forms(L, lab)
    best = L.gather(1, choice[:, None])[:, 0]
    present = L < 1e8
    others = torch.where(present, L, torch.zeros_like(L)).sum(1) - best
    learned = ((var >= 0) & (lab < 0)).float()
    loss = best + share * learned * others / (present.sum(1) - 1).clamp_min(1)
    return loss, best, var, lab, choice


def form_loss(model, mus, labels_b, fi_t, var, lab, choice):
    """Cross-entropy of the form head: against the rule's labels for every font of the
    batch (from each embedding in mus), and against the forms chosen in training for
    the targets of learned characters (from the first).  Masked rather than selected,
    so tensor shapes stay the same from step to step (see FontVAE.encode)."""
    groups = [form_groups(model.form_head(m)) for m in mus]
    num = den = 0.0
    for v, K in enumerate(N_FORMS):
        known = (labels_b[:, v] >= 0).float()
        y = labels_b[:, v].clamp(0, K - 1)
        for g in groups:
            num = num + (F.cross_entropy(g[v], y, reduction="none") * known).sum()
            den = den + known.sum()
        t = ((var == v) & (lab < 0)).float()
        num = num + (F.cross_entropy(groups[0][v][fi_t], choice.clamp(0, K - 1), reduction="none") * t).sum()
        den = den + t.sum()
    return 2 * num / den.clamp_min(1)


def kl_normal(mu, logvar):
    return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1).sum(1)


@torch.no_grad()
def evaluate(model, data, dev, rng, n=64):
    """Reconstruction error (mean BCE per glyph, unseen glyphs only) vs number of observed glyphs."""
    model.eval()
    idx = data.val_idx if len(data.val_idx) else data.train_idx
    idx = rng.choice(idx, min(n, len(idx)), replace=False)
    g_np, m_np = data.batch(idx)
    g = torch.from_numpy(g_np).to(dev)
    res = {}
    for k in (1, 4, 13, 94):
        obs = np.zeros_like(m_np)
        if k == 13:   # the letters of the demo word
            obs[:, demo_chars()] = True
            obs &= m_np
        elif k == 94:
            obs = m_np.copy()
        else:
            for b in range(len(idx)):
                obs[b, rng.choice(np.flatnonzero(m_np[b]), k, replace=False)] = True
        mu, _ = model.encode(g, torch.from_numpy(obs).to(dev))
        tgt = m_np & ~obs if k < 94 else m_np
        fi, gi = np.nonzero(tgt)
        sl = target_slots(gi, fi, chosen_forms(model, mu))   # each font in its predicted forms
        fi_t, gi_t = torch.from_numpy(fi).to(dev), torch.from_numpy(gi).to(dev)
        sl_t = torch.from_numpy(sl).to(dev)
        tot = 0.0
        for c in range(0, len(fi_t), 512):
            f, gg, ss = fi_t[c:c + 512], gi_t[c:c + 512], sl_t[c:c + 512]
            l = F.binary_cross_entropy_with_logits(model.decode(mu[f], ss)[:, 0], g[f, gg], reduction="none")
            tot += l.flatten(1).sum(1).sum().item()
        res[f"k{k}"] = tot / len(fi_t)
    model.train()
    return res


@torch.no_grad()
def sample_sheet(model, data, dev, path, n=4, seed=1):
    """Rows: real font, reconstruction from 'Hamburgefonts' only, from all glyphs."""
    model.eval()
    rng = np.random.default_rng(seed)
    idx = data.val_idx if len(data.val_idx) >= n else data.train_idx
    idx = np.sort(rng.choice(idx, n, replace=False))
    g_np, m_np = data.batch(idx)
    g = torch.from_numpy(g_np).to(dev)
    demo = np.zeros_like(m_np)
    demo[:, demo_chars()] = True
    demo &= m_np
    mu_demo, _ = model.encode(g, torch.from_numpy(demo).to(dev))
    mu_all, _ = model.encode(g, torch.from_numpy(m_np).to(dev))
    cell = 48
    sheets = []
    for b in range(n):
        sheets.append(compose_specimen(g_np[b], m_np[b], cell))
        for mu in (mu_demo[b], mu_all[b]):
            pick = chosen_forms(model, mu[None])[0]
            sheets.append(compose_specimen(from_slots(model.decode_font(mu).cpu().numpy(), pick), None, cell))
    from PIL import Image
    w, h = sheets[0].size
    out = Image.new("L", (w, (h + 8) * len(sheets)), 128)
    for i, s in enumerate(sheets):
        out.paste(s, (0, i * (h + 8)))
    out.save(path)
    model.train()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch", type=int, default=16, help="fonts per step (memory grows with batch x targets)")
    p.add_argument("--targets", type=int, default=16, help="decoded glyphs per font per step")
    p.add_argument("--zdim", type=int, default=128)
    p.add_argument("--base", type=int, default=32, help="network width multiplier")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta", type=float, default=1.0, help="KL weight")
    p.add_argument("--beta-warmup", type=int, default=5000)
    p.add_argument("--grad-w", type=float, default=1.0, help="edge loss weight")
    p.add_argument("--cons-w", type=float, default=1.0, help="subset-consistency weight")
    p.add_argument("--lin-w", type=float, default=20.0, help="weight-linearity weight")
    p.add_argument("--attr-w", type=float, default=20.0, help="linear attribute probe weight")
    p.add_argument("--form-w", type=float, default=5.0, help="form prediction weight")
    p.add_argument("--share", type=float, default=0.05,
                   help="share of the loss for a learned character's forms that did not win")
    p.add_argument("--p-case", type=float, default=0.25,
                   help="share of training subsets that show one case only (capitals or lowercase), "
                        "to teach carrying a style across cases")
    p.add_argument("--lin-batch", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--release-every", type=int, default=100,
                   help="release cached GPU memory every this many steps (0: never)")
    p.add_argument("--no-monospace", action="store_true",
                   help="leave monospaced fonts out of training and the library (they still give "
                        "the monospace attribute direction); also on --resume, to train them out")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dev = pick_device(a.device)
    data = FontData(a.data, exclude_mono=a.no_monospace)
    print(f"device {dev}; {len(data.train_idx)} train / {len(data.val_idx)} val styles; "
          f"{len(data.triples)} weight triples; res {data.res}")
    model = FontVAE(res=data.res, zdim=a.zdim, base=a.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 1000) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    step = 0
    ck = os.path.join(a.out, "model.pt")
    if a.resume and os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        upgraded = model.load_compatible(st["model"])
        step = st["step"]
        if "opt" in st and not upgraded:
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
        else:
            # fresh optimiser (slimmed checkpoint, or new parameters): pick the schedule
            # up at this step, with a short warm-up so Adam's first steps stay small
            start = step
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: min(1.0, (s - start + 1) / 300) *
                (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))),
                last_epoch=-1)
            sched.last_epoch = step - 1
            with warnings.catch_warnings():   # stepping before opt.step() is intended here
                warnings.simplefilter("ignore")
                sched.step()
        print(f"resumed at step {step}" + (" (added form slots for " + "".join(VARIANT_CHARS[v] for v in model.fresh_forms) + ")" if upgraded and model.fresh_forms else ""))
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

    rng = np.random.default_rng(step)
    attr_t = torch.from_numpy(data.attr).to(dev)
    labels_t = torch.from_numpy(data.form_labels).to(dev)
    t0, hist = time.time(), {}
    learned = [v for v, c in enumerate(VARIANT_CHARS) if c not in LABELLED]
    wins = torch.zeros(len(VARIANT_CHARS) * max(N_FORMS), device=dev)   # how often each learned form won
    first = step
    model.train()
    while step < a.steps:
        ts = time.time()
        idx = rng.choice(data.train_idx, a.batch, replace=False)
        g_np, m_np = data.batch(idx)
        t_data = time.time() - ts
        g = torch.from_numpy(g_np).to(dev)
        obs = sample_subsets(m_np, rng, p_case=a.p_case)
        obs2 = sample_subsets(m_np, rng, min_k=8, max_k=16, p_all=0.0)
        fi, gi = sample_targets(m_np, obs, rng, a.targets)

        mu, lv = model.encode(g, torch.from_numpy(obs).to(dev))
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        fi_t, gi_t = torch.from_numpy(fi).to(dev), torch.from_numpy(gi).to(dev)
        labels_b = labels_t[torch.from_numpy(idx).to(dev)]
        rec_img, rec_best, var, lab, choice = variant_recon(
            model, z[fi_t], fi_t, gi_t, g[fi_t, gi_t].unsqueeze(1), labels_b, a.grad_w, a.share)
        # average per font, scaled to a whole font (94 glyphs) so it balances the KL
        rec = rec_img.mean() * N_GLYPHS
        kl = kl_normal(mu, lv).mean()
        beta = a.beta * min(1.0, step / max(1, a.beta_warmup))

        mu2, _ = model.encode(g, torch.from_numpy(obs2).to(dev))
        cons = (mu - mu2).pow(2).sum(1).mean()
        idx_t = torch.from_numpy(idx).to(dev)
        attr = (F.mse_loss(model.attr_head(mu), attr_t[idx_t]) +
                F.mse_loss(model.attr_head(mu2), attr_t[idx_t]))

        form = form_loss(model, (mu, mu2), labels_b, fi_t, var, lab, choice)

        lin = torch.zeros((), device=dev)
        if len(data.triples) and a.lin_w:
            tri = data.triples[rng.choice(len(data.triples), a.lin_batch)]
            flat = tri.reshape(-1)
            tg_np, tm_np = data.batch(flat)
            common = tm_np.reshape(-1, 3, N_GLYPHS).all(1)
            sub = np.zeros_like(common)
            for b in range(len(tri)):
                pr = np.flatnonzero(common[b])
                sub[b, rng.choice(pr, min(16, len(pr)), replace=False)] = True
            sub = np.repeat(sub, 3, axis=0)
            tmu, _ = model.encode(torch.from_numpy(tg_np).to(dev), torch.from_numpy(sub).to(dev))
            tmu = tmu.view(-1, 3, tmu.shape[1])
            lin = (tmu[:, 1] - 0.5 * (tmu[:, 0] + tmu[:, 2])).pow(2).sum(1).mean()

        loss = rec + beta * kl + a.cons_w * cons + a.lin_w * lin + a.attr_w * attr + a.form_w * form
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1

        with torch.no_grad():
            w = ((var >= 0) & (lab < 0)).float()
            wins.scatter_add_(0, var.clamp_min(0) * max(N_FORMS) + choice, w)
        for k, v in dict(rec=rec_best.mean(), kl=kl, cons=cons, lin=lin, attr=attr, form=form).items():
            hist[k] = hist.get(k, 0.0) + float(v.detach())
        if step - first in (1, 2, 3, 5, 10, 20, 50):   # early feedback; the first step includes warm-up
            print(f"  step {step} took {time.time() - ts:.2f}s (loading data {t_data:.2f}s)"
                  f"{memory_report(dev)}", flush=True)
        if a.release_every and step % a.release_every == 0:
            release_cache(dev)
        if step % a.log_every == 0:
            dt = time.time() - t0
            print(f"step {step} " + " ".join(f"{k} {v / a.log_every:.2f}" for k, v in hist.items())
                  + f" | {a.log_every / dt:.2f} it/s" + memory_now(dev), flush=True)
            hist, t0 = {}, time.time()
        if step % (10 * a.log_every) == 0:
            # share of training examples each learned form won: a form near 0% is unused
            wn = wins.view(len(VARIANT_CHARS), -1).cpu().numpy()
            print("  learned forms used: " + ", ".join(
                f"{VARIANT_CHARS[v]} " + "/".join(f"{100 * x / max(1, wn[v].sum()):.0f}"
                                                  for x in wn[v, :N_FORMS[v]]) + "%"
                for v in learned), flush=True)
            wins.zero_()
        if step % a.save_every == 0 or step == a.steps:
            torch.save(dict(model=model.state_dict(), cfg=model.cfg, opt=opt.state_dict(),
                            sched=sched.state_dict(), step=step), ck)
            sample_sheet(model, data, dev, os.path.join(a.out, f"samples_{step:06d}.png"))
            ev = evaluate(model, data, dev, np.random.default_rng(0))
            print(f"  eval (BCE/glyph on unseen glyphs, by #observed): {ev}", flush=True)
            release_cache(dev)
            t0 = time.time()

    from .attributes import compute_directions
    dirs = compute_directions(model, data, dev, out_dir=a.out)
    np.savez(os.path.join(a.out, "attributes.npz"), **dirs)
    print("attribute directions:", {k: round(float(np.linalg.norm(v)), 2) for k, v in dirs.items()})
    from . import knobs
    k, r2 = knobs.fit(data, np.load(os.path.join(a.out, "library.npz"))["z"], data.library_idx)
    knobs.save(os.path.join(a.out, "knobs.npz"), k)
    print("knob directions:", {k: round(float(v), 2) for k, v in zip(knobs.KNOBS, r2)})


if __name__ == "__main__":
    main()
