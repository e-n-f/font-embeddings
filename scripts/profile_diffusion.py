"""Time each part of a diffusion training step, to find what makes steps slow.

    python scripts/profile_diffusion.py --vae runs/base --data data64

Runs a few warm-up steps and then --steps timed ones, waiting for the GPU after each
part, and prints the average time of each.  It trains a throwaway U-Net: the real
run's checkpoint is not touched.
"""
import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fontspace.diffusion import GlyphUNet, vae_coarse  # noqa: E402
from fontspace.dataset import FontData  # noqa: E402
from fontspace.forms import VARIANT_OF_CHAR, pick_forms  # noqa: E402
from fontspace.train import pick_device, sample_subsets, sample_targets  # noqa: E402
from fontspace.train_diffusion import load_vae, to_res  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vae", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--device")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--targets", type=int, default=8)
    p.add_argument("--base", type=int, default=64)
    a = p.parse_args()

    dev = pick_device(a.device)
    data = FontData(a.data)
    vae = load_vae(a.vae, dev)
    vres = vae.cfg["res"]
    net = GlyphUNet(res=data.res, zdim=vae.cfg["zdim"], base=a.base).to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    labels_t = torch.from_numpy(data.form_labels).to(dev)
    rng = np.random.default_rng(0)

    def sync():
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    times, n_pairs = defaultdict(float), []
    for it in range(a.warmup + a.steps):
        clock = {}
        sync()
        t = time.time()

        def lap(name):
            nonlocal t
            sync()
            now = time.time()
            clock[name] = now - t
            t = now

        idx = rng.choice(data.train_idx, a.batch, replace=False)
        g_np, m_np = data.batch(idx)
        g = torch.from_numpy(g_np).to(dev)
        obs = sample_subsets(m_np, rng)
        fi, gi = sample_targets(m_np, obs, rng, a.targets)
        fi_t, gi_t = torch.from_numpy(fi).to(dev), torch.from_numpy(gi).to(dev)
        lap("data")
        with torch.no_grad():
            mu, lv = vae.encode(to_res(g, vres), torch.from_numpy(obs).to(dev))
            z = (mu + torch.randn_like(mu) * (0.5 * lv).exp())[fi_t]
            tgt = g[fi_t, gi_t][:, None]
            lap("vae encode")
            L, slots = vae.form_losses(z, gi, to_res(tgt, vres), lambda lg, tt: F.binary_cross_entropy_with_logits(
                lg, tt, reduction="none").flatten(1).sum(1), variable_only=True)
            n_pairs.append(int((VARIANT_OF_CHAR[gi] >= 0).sum()))
            lap("choose forms")
            var = torch.as_tensor(VARIANT_OF_CHAR, device=dev)[gi_t]
            labels = labels_t[torch.from_numpy(idx[fi]).to(dev)]
            lab = torch.where(var >= 0, labels[torch.arange(len(var), device=dev), var.clamp_min(0)],
                              torch.full_like(var, -1))
            si_t = slots.gather(1, pick_forms(L, lab)[:, None])[:, 0]
            lap("pick slots")
            coarse = vae_coarse(vae, z, si_t, data.res)
            lap("vae coarse")
        x0 = tgt * 2 - 1
        B = len(x0)
        tt = torch.sigmoid(torch.randn(B, device=dev))
        noise = torch.randn_like(x0)
        xt = (1 - tt)[:, None, None, None] * x0 + tt[:, None, None, None] * noise
        drop = torch.rand(B, device=dev) < 0.1
        v = net(xt, tt, z, si_t, coarse, drop_z=drop)
        loss = F.mse_loss(v, noise - x0)
        lap("u-net forward")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        lap("u-net backward")
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        lap("optimizer")
        loss.item()
        lap("loss.item")
        if it >= a.warmup:
            for k, v_ in clock.items():
                times[k] += v_

    total = sum(times.values()) / a.steps
    print(f"device {dev}; {a.steps} timed steps after {a.warmup} warm-up; "
          f"variable-character targets per step {np.mean(n_pairs):.1f}")
    for k, v_ in times.items():
        print(f"  {k:15s} {v_ / a.steps:6.3f}s  {100 * v_ / a.steps / total:5.1f}%")
    print(f"  {'total':15s} {total:6.3f}s  ({1 / total:.2f} it/s)")


if __name__ == "__main__":
    main()
