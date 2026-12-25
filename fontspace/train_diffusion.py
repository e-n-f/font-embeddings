"""Train the diffusion renderer on top of a trained VAE (whose weights stay frozen).

    python -m fontspace.train_diffusion --vae runs/base --data data64

writes runs/base/diffusion/{model.pt, samples_*.png}.  The VAE can be trained at
a lower resolution than the diffusion data (its glyphs are resized for it).

Each step: encode a random subset of each font's glyphs with the VAE (as in VAE
training, so the renderer learns to work from few glyphs too), then teach the
U-Net to denoise target glyphs given z, the character and the VAE's blurry
version of the glyph.  z is replaced by a learned "null" 10% of the time so
classifier-free guidance can be used when sampling.

    python -m fontspace.train_diffusion --vae runs/base --data data64 --refs 8 --init runs/base/diffusion

--refs N also shows the U-Net up to N of the observed letters themselves (reference.py), so
that details z has no room for can carry over to the others, and gives some of the fonts an
invented quirk to carry (quirks.py).  It writes runs/base/diffusion-refs/.  --init starts from
a renderer already trained, with or without references; that one is left as it is.  At
every save it prints how well quirks carry to unseen letters of held-out fonts.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .dataset import FontData, run_excludes_mono
from .diffusion import GlyphUNet, load_state, sample, upgrade_state, vae_coarse
from .forms import N_SLOTS, from_slots, pick_forms, VARIANT_OF_CHAR
from .layout import compose_specimen
from .model import FontVAE
from .quirks import quirky
from .reference import matching_pairs
from .train import (chosen_forms, demo_chars, memory_report, pick_device, release_cache, sample_subsets,
                    sample_targets)


def load_vae(run, dev):
    st = torch.load(os.path.join(run, "model.pt"), map_location=dev)
    vae = FontVAE(**st["cfg"]).to(dev).eval()
    if vae.load_compatible(st["model"]):
        print("warning: this VAE predates the current form slots; resume its training first")
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def to_res(g, res):
    """[B, G, r, r] -> [B, G, res, res] (area resize)."""
    if g.shape[-1] == res:
        return g
    B, G = g.shape[:2]
    return F.interpolate(g.flatten(0, 1)[:, None], size=(res, res), mode="area")[:, 0].view(B, G, res, res)


def nearest_slots(vae, z, gi, glyphs, labels):
    """The slot of the form each glyph is drawn in: the rule's label for a, g and J (labels
    [T, V], -1 unknown), otherwise the VAE form whose drawing is closest.
    z [T, zdim], gi [T], glyphs [T, 1, r, r] at the VAE's resolution."""
    L, slots = vae.form_losses(z, gi, glyphs, lambda lg, t: F.binary_cross_entropy_with_logits(
        lg, t, reduction="none").flatten(1).sum(1), variable_only=True)
    var = torch.as_tensor(VARIANT_OF_CHAR, device=z.device)[torch.as_tensor(gi, device=z.device)]
    lab = torch.where(var >= 0, labels[torch.arange(len(var), device=z.device), var.clamp_min(0)],
                      torch.full_like(var, -1))
    return slots.gather(1, pick_forms(L, lab)[:, None])[:, 0]


MAX_PLACES = 64


def make_example(g, m, rng, targets, refs, p_quirk):
    """One font, ready to train on with references: its glyphs (perhaps with a quirk), the
    characters observed, the ones shown to the matcher (padded with -1), the ones to draw,
    where in those the quirk is (or was left out for want of room), what each target is
    (1 has the quirk, 2 had no room for it, 0 neither), and the quirk's places."""
    where, has, spared, places = np.zeros_like(g), [], [], []
    if rng.random() < p_quirk:
        g, where, has, spared, places = quirky(g, m, rng)
    obs = sample_subsets(m[None], rng, p_case=0.2)[0]
    if has:     # show it on one to three letters at least, and keep some to draw
        has = rng.permutation(has)
        n = min(int(rng.integers(1, 4)), len(has) - 1)
        obs[has] &= rng.random(len(has)) < 0.5
        obs[has[:n]], obs[has[n]] = True, False
    shown = [c for c in has if obs[c]]
    keep = shown[:max(1, int(rng.integers(1, refs // 2 + 1)))] if len(shown) else []
    rest = [c for c in rng.permutation(np.flatnonzero(obs)) if c not in keep]
    ref = np.full(refs, -1)
    ref_l = (keep + rest)[:refs]
    ref[:len(ref_l)] = ref_l
    tg = [c for c in has if not obs[c]][:targets // 2] + \
         [c for c in rng.permutation(spared).astype(int) if not obs[c]][:max(1, targets // 8)]
    more = [c for c in rng.permutation(np.flatnonzero(m & ~obs)) if c not in tg]
    more += list(rng.permutation(np.flatnonzero(obs)))
    tg = (tg + more)[:targets]
    tg = np.array((tg * targets)[:targets])     # a font with fewer characters than that: again
    pl = np.full((MAX_PLACES, 4), -1)
    # shown or drawn here; the others are of no use
    places = [p for p in places if p[0] in ref or p[0] in tg][:MAX_PLACES]
    pl[:len(places)] = np.array(places).reshape(-1, 4)
    return g, obs, ref, tg, where[tg], np.array([1 if c in has else 2 if c in spared else 0 for c in tg]), pl


class Examples(torch.utils.data.IterableDataset):
    """Batches of make_example, made in worker processes: quirks take a tenth of a second or so each."""

    def __init__(self, root, exclude_mono, batch, targets, refs, p_quirk, seed):
        self.args = (root, exclude_mono)
        self.batch, self.targets, self.refs, self.p_quirk, self.seed = batch, targets, refs, p_quirk, seed

    def __iter__(self):
        torch.set_num_threads(1)
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        data = FontData(self.args[0], exclude_mono=self.args[1])    # opened here: a memmap pickles as a copy
        while True:
            idx = rng.choice(data.train_idx, self.batch, replace=False)
            g, m = data.batch(idx)
            ex = [make_example(g[b], m[b], rng, self.targets, self.refs, self.p_quirk) for b in range(len(idx))]
            yield (idx, *[np.stack([e[k] for e in ex]) for k in range(7)])


@torch.no_grad()
def ref_inputs(vae, z, g, ref, labels, res):
    """The matcher's (before, after, shown) for the shown letters ref [B, K] of fonts g with style z."""
    # letters a font has fewer of than K are drawn too, and blanked: the GPU then sees the
    # same shapes at every step
    B, K = ref.shape
    fi, gi = torch.arange(B, device=z.device).repeat_interleave(K), ref.clamp(min=0).flatten()
    there = (ref >= 0)[:, :, None, None]
    real = g[fi, gi]
    si = nearest_slots(vae, z[fi], gi, to_res(real[:, None], vae.cfg["res"]), labels[fi])
    before = (vae_coarse(vae, z[fi], si, res)[:, 0].view(B, K, res, res) + 1) / 2 * there
    after = real.view(B, K, *real.shape[1:]) * there
    return before, after, ref >= 0


def iou(p, t):
    p, t = (p > 0.5).flatten(1), (t > 0.5).flatten(1)
    return (p & t).sum(1) / (p | t).sum(1).clamp(min=1)


@torch.no_grad()
def quirk_score(net, vae, data, dev, n=48, refs=8, seed=0):
    """How well invented quirks carry to unseen letters of held-out fonts: overlap with the
    right answer around the quirk, for the decoder's drawing and the matcher's first guess,
    where the quirk belongs and where it was left out for want of room."""
    net.eval()
    rng = np.random.default_rng(seed)
    pool = data.val_idx if len(data.val_idx) else data.train_idx
    got = {1: [], 2: []}
    for i in rng.choice(pool, min(n, len(pool)), replace=False):
        g, m = data.batch(np.array([i]))
        g, obs, ref, tg, where, kind, _ = make_example(g[0], m[0], rng, 12, refs, 1.0)
        if not (kind == 1).any():
            continue
        gt, lab = torch.from_numpy(g[None]).to(dev), torch.from_numpy(data.form_labels[[i]]).to(dev)
        mu, _ = vae.encode(to_res(gt, vae.cfg["res"]), torch.from_numpy(obs[None]).to(dev))
        gi = torch.from_numpy(tg).to(dev)
        zt = mu.expand(len(gi), -1)
        real = gt[0, gi]
        si = nearest_slots(vae, zt, gi, to_res(real[:, None], vae.cfg["res"]), lab.expand(len(gi), -1))
        coarse = (vae_coarse(vae, zt, si, data.res)[:, 0] + 1) / 2
        _, logits = net.matcher(coarse[None], *ref_inputs(vae, mu, gt, torch.from_numpy(ref[None]).to(dev), lab, data.res))
        w = torch.from_numpy(where).to(dev)
        a, b = iou(coarse * w, real * w).cpu(), iou(torch.sigmoid(logits)[:, 0] * w, real * w).cpu()
        for k in got:
            for j in np.flatnonzero((kind == k) & ~obs[tg]):
                got[k].append((a[j].item(), b[j].item()))
    net.train()
    return {k: (np.mean(v, 0).round(3).tolist(), len(v)) for k, v in got.items() if v}


@torch.no_grad()
def sample_sheet(net, vae, data, dev, path, n=4, seed=1, guidance=2.0, steps=20):
    """Per font: real, VAE from 'Hamburgefonts', diffusion from 'Hamburgefonts'."""
    net.eval()
    rng = np.random.default_rng(seed)
    pool = data.val_idx if len(data.val_idx) >= n else data.train_idx
    idx = np.sort(rng.choice(pool, n, replace=False))
    g_np, m_np = data.batch(idx)
    g = torch.from_numpy(g_np).to(dev)
    demo = np.zeros_like(m_np)
    demo[:, demo_chars()] = True
    demo &= m_np
    mu, _ = vae.encode(to_res(g, vae.cfg["res"]), torch.from_numpy(demo).to(dev))
    gen = torch.Generator(device="cpu").manual_seed(0)
    cell, sheets = 48, []
    gids = torch.arange(N_SLOTS, device=dev)
    for b in range(n):
        z = mu[b].expand(len(gids), -1)
        coarse = vae_coarse(vae, z, gids, data.res)
        hint = None
        if net.cfg.get("refs"):
            ref = torch.from_numpy(np.flatnonzero(demo[b]))[None].to(dev)
            hint, _ = net.matcher((coarse[:, 0][None] + 1) / 2, *ref_inputs(
                vae, mu[b][None], g[b][None], ref, torch.from_numpy(data.form_labels[idx[b]][None]).to(dev), data.res))
        x = sample_on(net, z, gids, coarse, steps, guidance, gen, hint)
        pick = chosen_forms(vae, mu[b][None])[0]
        sheets += [compose_specimen(g_np[b], m_np[b], cell),
                   compose_specimen(from_slots(((coarse[:, 0] + 1) / 2).cpu().numpy(), pick), None, cell),
                   compose_specimen(from_slots(x.cpu().numpy(), pick), None, cell)]
    w, h = sheets[0].size
    out = Image.new("L", (w, (h + 8) * len(sheets)), 128)
    for i, s in enumerate(sheets):
        out.paste(s, (0, i * (h + 8)))
    out.save(path)
    net.train()


def sample_on(net, z, gids, coarse, steps, guidance, gen_cpu, hint=None):
    """Sampling with CPU-seeded noise, so results match across devices for a seed."""
    torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=gen_cpu)))
    return sample(net, z, gids, coarse, steps=steps, guidance=guidance, hint=hint)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vae", required=True, help="trained VAE run directory")
    p.add_argument("--data", required=True)
    p.add_argument("--out", help="default: <vae>/diffusion, or <vae>/diffusion-refs with --refs")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch", type=int, default=16, help="fonts per step")
    p.add_argument("--accum", type=int, default=1, metavar="N",
                   help="work through each batch in N parts: about 1/N of the memory, same training")
    p.add_argument("--targets", type=int, default=8, help="glyphs per font per step")
    p.add_argument("--base", type=int, default=64, help="U-Net width")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--p-uncond", type=float, default=0.1)
    p.add_argument("--z-noise", type=float, default=1.0,
                   help="sample z from the posterior with this std multiplier (robustness to vague z)")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--device")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--release-every", type=int, default=100,
                   help="release cached GPU memory every this many steps (0: never)")
    p.add_argument("--no-monospace", action="store_true", default=None,
                   help="leave monospaced fonts out (default: as the VAE run was trained)")
    p.add_argument("--refs", type=int, default=0, metavar="N",
                   help="show the renderer up to N of the specimen's own letters (try 8)")
    p.add_argument("--p-quirk", type=float, default=0.6, help="with --refs: share of fonts given an invented quirk")
    p.add_argument("--quirk-w", type=float, default=6.0, help="with --refs: extra loss weight where the quirk is")
    p.add_argument("--guess-w", type=float, default=0.5, help="with --refs: weight of the matcher's own loss")
    p.add_argument("--match-w", type=float, default=0.02,
                   help="with --refs: weight of matching the places a quirk was put")
    p.add_argument("--workers", type=int, default=4, help="with --refs: processes preparing examples")
    p.add_argument("--init", metavar="DIR", help="start from the renderer in DIR (e.g. one trained without --refs)")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.accum < 1 or a.batch % a.accum:
        p.error("--batch must be a multiple of --accum")
    if a.refs and a.refs < 2:
        p.error("--refs needs at least 2 letters")

    out = a.out or os.path.join(a.vae, "diffusion-refs" if a.refs else "diffusion")
    os.makedirs(out, exist_ok=True)
    dev = pick_device(a.device)
    data = FontData(a.data, exclude_mono=a.no_monospace if a.no_monospace is not None
                    else run_excludes_mono(a.vae))
    vae = load_vae(a.vae, dev)
    vres = vae.cfg["res"]
    ck = os.path.join(out, "model.pt")
    start = None
    if a.init and not (a.resume and os.path.exists(ck)):
        start = torch.load(os.path.join(a.init, "model.pt") if os.path.isdir(a.init) else a.init, map_location=dev)
        a.base = start["cfg"]["base"]
        if start["cfg"].get("refs") and not a.refs:
            p.error("--init is a renderer with references: give --refs too")
        if start["cfg"]["res"] != data.res:
            p.error(f"--init draws at {start['cfg']['res']} px, the data is {data.res} px")
    net = GlyphUNet(res=data.res, zdim=vae.cfg["zdim"], base=a.base, refs=bool(a.refs)).to(dev)
    if start:
        load_state(net, start["ema"])
        print(f"starting from {a.init}, step {start['step']}")
    ema = copy.deepcopy(net).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    step = 0
    if a.resume and os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        grown = st["model"]["glyph_emb.weight"].shape[0] < N_SLOTS
        net.load_state_dict(upgrade_state(st["model"]))
        ema.load_state_dict(upgrade_state(st["ema"]))
        if not grown:       # the optimizer's state no longer fits a grown embedding
            opt.load_state_dict(st["opt"])
        step = st["step"]
        print(f"resumed at step {step}")
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    print(f"device {dev}; data res {data.res}, VAE res {vres}; U-Net "
          f"{sum(q.numel() for q in net.parameters()) / 1e6:.1f}M params")

    rng = np.random.default_rng(step + 12345)
    labels_t = torch.from_numpy(data.form_labels).to(dev)
    t0, acc = time.time(), 0.0
    net.train()
    first = step
    fonts = a.batch // a.accum      # at a time
    batches = None
    if a.refs:
        batches = iter(torch.utils.data.DataLoader(
            Examples(a.data, data.exclude_mono, fonts, a.targets, a.refs, a.p_quirk, step + 1),
            batch_size=None, num_workers=a.workers))
    while step < a.steps:
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            if a.refs:
                idx, g_np, obs, ref, tg, where, _, places = [np.asarray(x) for x in next(batches)]
                fi, gi = np.repeat(np.arange(fonts), a.targets), tg.ravel()
            else:
                idx = rng.choice(data.train_idx, fonts, replace=False)
                g_np, m_np = data.batch(idx)
                obs = sample_subsets(m_np, rng)
                fi, gi = sample_targets(m_np, obs, rng, a.targets)
            g = torch.from_numpy(g_np).to(dev)
            fi_t, gi_t = torch.from_numpy(fi).to(dev), torch.from_numpy(gi).to(dev)
            with torch.no_grad():
                mu, lv = vae.encode(to_res(g, vres), torch.from_numpy(obs).to(dev))
                z = mu + a.z_noise * torch.randn_like(mu) * (0.5 * lv).exp()
                z_font, z = z, z[fi_t]
                tgt = g[fi_t, gi_t][:, None]
                labels = labels_t[torch.from_numpy(idx).to(dev)]
                si_t = nearest_slots(vae, z, gi, to_res(tgt, vres), labels[fi_t])
                coarse = vae_coarse(vae, z, si_t, data.res)
                if a.refs:
                    shown = ref_inputs(vae, z_font, g, torch.from_numpy(ref).to(dev), labels, data.res)
            x0 = tgt * 2 - 1
            B = len(x0)
            t = torch.sigmoid(torch.randn(B, device=dev))          # logit-normal: focus mid-noise
            noise = torch.randn_like(x0)
            xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * noise
            drop = torch.rand(B, device=dev) < a.p_uncond
            if a.refs:
                r = data.res
                pairs = matching_pairs(places, tg, ref, r)
                hint, guess, miss = net.matcher((coarse[:, 0].view(fonts, a.targets, r, r) + 1) / 2, *shown,
                                                pairs=[x.to(dev) if torch.is_tensor(x) else x for x in pairs])
                no_hint = drop | (torch.rand(B, device=dev) < a.p_uncond)     # fonts with no specimen, too
                wt = 1 + a.quirk_w * torch.from_numpy(where).to(dev).view(B, 1, r, r)
                v = net(xt, t, z, si_t, coarse, drop_z=drop, hint=hint, drop_hint=no_hint)
                loss = ((v - (noise - x0)).pow(2) * wt).mean() + a.guess_w * (
                    F.binary_cross_entropy_with_logits(guess, tgt, reduction="none") * wt).mean() + a.match_w * miss
            else:
                v = net(xt, t, z, si_t, coarse, drop_z=drop)
                loss = F.mse_loss(v, noise - x0)
            (loss / a.accum).backward()
            acc += loss.item() / a.accum
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for gparam in opt.param_groups:
            gparam["lr"] = a.lr * min(1.0, (step + 1) / 1000)
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - d)
        step += 1
        if step - first in (1, 2, 3, 5, 10, 20, 50):   # early feedback; step 1 includes warm-up
            print(f"  step {step} took {time.time() - ts:.2f}s{memory_report(dev)}", flush=True)
        if a.release_every and step % a.release_every == 0:
            release_cache(dev)
        if step % a.log_every == 0:
            print(f"step {step} loss {acc / a.log_every:.4f} | "
                  f"{a.log_every / (time.time() - t0):.2f} it/s{memory_report(dev)}", flush=True)
            t0, acc = time.time(), 0.0
        if step % a.save_every == 0 or step == a.steps:
            torch.save(dict(model=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                            cfg=net.cfg, step=step, vae=os.path.abspath(a.vae)), ck)
            sample_sheet(ema, vae, data, dev, os.path.join(out, f"samples_{step:06d}.png"))
            if a.refs:
                q = quirk_score(ema, vae, data, dev, refs=a.refs)
                say = {1: "where it belongs", 2: "left out, no room"}
                print("  quirks on unseen letters of held-out fonts, decoder -> matcher: " + "; ".join(
                    f"{say[k]} {v[0]:.3f} -> {v[1]:.3f} ({c})" for k, (v, c) in q.items()), flush=True)
            release_cache(dev)
            t0 = time.time()


if __name__ == "__main__":
    main()
