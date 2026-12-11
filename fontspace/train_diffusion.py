"""Train the diffusion renderer on top of a trained VAE (whose weights stay frozen).

    python -m fontspace.train_diffusion --vae runs/base --data data64

writes runs/base/diffusion/{model.pt, samples_*.png}.  The VAE can be trained at
a lower resolution than the diffusion data (its glyphs are resized for it).

Each step: encode a random subset of each font's glyphs with the VAE (as in VAE
training, so the renderer learns to work from few glyphs too), then teach the
U-Net to denoise target glyphs given z, the character and the VAE's blurry
version of the glyph.  z is replaced by a learned "null" 10% of the time so
classifier-free guidance can be used when sampling.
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
from .diffusion import GlyphUNet, sample, upgrade_state, vae_coarse
from .forms import N_SLOTS, from_slots, pick_forms, VARIANT_OF_CHAR
from .layout import compose_specimen
from .model import FontVAE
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
        x = sample_on(net, z, gids, coarse, steps, guidance, gen)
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


def sample_on(net, z, gids, coarse, steps, guidance, gen_cpu):
    """Sampling with CPU-seeded noise, so results match across devices for a seed."""
    torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=gen_cpu)))
    return sample(net, z, gids, coarse, steps=steps, guidance=guidance)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vae", required=True, help="trained VAE run directory")
    p.add_argument("--data", required=True)
    p.add_argument("--out", help="default: <vae>/diffusion")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch", type=int, default=16, help="fonts per step")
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
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    out = a.out or os.path.join(a.vae, "diffusion")
    os.makedirs(out, exist_ok=True)
    dev = pick_device(a.device)
    data = FontData(a.data, exclude_mono=a.no_monospace if a.no_monospace is not None
                    else run_excludes_mono(a.vae))
    vae = load_vae(a.vae, dev)
    vres = vae.cfg["res"]
    net = GlyphUNet(res=data.res, zdim=vae.cfg["zdim"], base=a.base).to(dev)
    ema = copy.deepcopy(net).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    step = 0
    ck = os.path.join(out, "model.pt")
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
    while step < a.steps:
        ts = time.time()
        idx = rng.choice(data.train_idx, a.batch, replace=False)
        g_np, m_np = data.batch(idx)
        g = torch.from_numpy(g_np).to(dev)
        obs = sample_subsets(m_np, rng)
        fi, gi = sample_targets(m_np, obs, rng, a.targets)
        fi_t, gi_t = torch.from_numpy(fi).to(dev), torch.from_numpy(gi).to(dev)
        with torch.no_grad():
            mu, lv = vae.encode(to_res(g, vres), torch.from_numpy(obs).to(dev))
            z = mu + a.z_noise * torch.randn_like(mu) * (0.5 * lv).exp()
            z = z[fi_t]
            # the slot of the form each target is drawn in: the rule's label for a, g
            # and J, otherwise the VAE form whose drawing is closest
            tgt = g[fi_t, gi_t][:, None]
            L, slots = vae.form_losses(z, gi, to_res(tgt, vres), lambda lg, t: F.binary_cross_entropy_with_logits(
                lg, t, reduction="none").flatten(1).sum(1), variable_only=True)
            var = torch.as_tensor(VARIANT_OF_CHAR, device=dev)[gi_t]
            labels = labels_t[torch.from_numpy(idx[fi]).to(dev)]
            lab = torch.where(var >= 0, labels[torch.arange(len(var), device=dev), var.clamp_min(0)],
                              torch.full_like(var, -1))
            si_t = slots.gather(1, pick_forms(L, lab)[:, None])[:, 0]
            coarse = vae_coarse(vae, z, si_t, data.res)
        x0 = tgt * 2 - 1
        B = len(x0)
        t = torch.sigmoid(torch.randn(B, device=dev))          # logit-normal: focus mid-noise
        noise = torch.randn_like(x0)
        xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * noise
        drop = torch.rand(B, device=dev) < a.p_uncond
        v = net(xt, t, z, si_t, coarse, drop_z=drop)
        loss = F.mse_loss(v, noise - x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for gparam in opt.param_groups:
            gparam["lr"] = a.lr * min(1.0, (step + 1) / 1000)
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - d)
        step += 1
        acc += loss.item()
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
            release_cache(dev)
            t0 = time.time()


if __name__ == "__main__":
    main()
