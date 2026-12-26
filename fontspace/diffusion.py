"""A diffusion (flow-matching) renderer for the font space.

The VAE decoder draws each glyph as the *average* of what fonts with embedding z
look like, so details that vary (swashes, hairlines, ink traps) blur away.  This
model keeps the VAE's encoder and space unchanged and replaces only the drawing:

    x_noise --(U-Net conditioned on z, character, VAE's blurry glyph)--> sharp glyph

The blurry VAE glyph gives the layout; z and the character give the style, so
the network's job is to add the detail the VAE averaged out.  Classifier-free
guidance on z (--guidance > 1) exaggerates what is specific to the font.

With refs=True the network also gets hints from the specimen's own letters (reference.py),
for the details z has no room for.  Fonts without a specimen (library fonts, mixes, edits)
are drawn as before: training leaves the hints out now and then.

Flow matching: x_t = (1 - t) x_0 + t noise, the network predicts v = noise - x_0,
sampling integrates from t = 1 to 0 with Heun steps.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .forms import FORM_SLOTS, N_SLOTS
from .reference import RefMatcher


def gn(c):
    return nn.GroupNorm(min(32, c // 4), c)


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = (t[:, None] * 1000) * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond):
        super().__init__()
        self.n1, self.c1 = gn(cin), nn.Conv2d(cin, cout, 3, 1, 1)
        self.n2, self.c2 = gn(cout), nn.Conv2d(cout, cout, 3, 1, 1)
        self.mod = nn.Linear(cond, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, c):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.mod(c)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b
        h = self.c2(F.silu(h))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n = gn(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.out = nn.Conv2d(c, c, 1)
        self.heads = heads
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.out(h.transpose(-1, -2).reshape(B, C, H, W))


class GlyphUNet(nn.Module):
    def __init__(self, res=64, zdim=128, base=64, mults=(1, 2, 4, 4), gdim=64, cond=256, refs=False):
        super().__init__()
        self.cfg = dict(res=res, zdim=zdim, base=base, mults=tuple(mults), gdim=gdim, cond=cond, refs=refs)
        self.glyph_emb = nn.Embedding(N_SLOTS, gdim)   # one per glyph form, as in the VAE
        self.null_z = nn.Parameter(torch.zeros(zdim))
        self.t_mlp = nn.Sequential(nn.Linear(128, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.c_mlp = nn.Sequential(nn.Linear(zdim + gdim, cond), nn.SiLU(), nn.Linear(cond, cond))
        chs = [base * m for m in mults]
        self.inp = nn.Conv2d(2, chs[0], 3, 1, 1)   # noisy glyph + VAE's blurry glyph
        if refs:
            self.matcher = RefMatcher()
            # starts at zero: a renderer trained without references goes on from where it was
            self.hint_in = nn.Conv2d(RefMatcher.HINT, chs[0], 3, 1, 1)
            nn.init.zeros_(self.hint_in.weight)
            nn.init.zeros_(self.hint_in.bias)
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = chs[0]
        skips = []
        for i, ch in enumerate(chs):
            self.down.append(nn.ModuleList([ResBlock(c, ch, cond), ResBlock(ch, ch, cond)]))
            skips.append(ch)
            c = ch
            self.pool.append(nn.Conv2d(c, c, 3, 2, 1) if i < len(chs) - 1 else nn.Identity())
        self.mid1, self.mid_attn, self.mid2 = ResBlock(c, c, cond), Attention(c), ResBlock(c, c, cond)
        self.up, self.unpool = nn.ModuleList(), nn.ModuleList()
        for i, ch in reversed(list(enumerate(chs))):
            self.up.append(nn.ModuleList([ResBlock(c + skips[i], ch, cond), ResBlock(ch, ch, cond)]))
            c = ch
            self.unpool.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
        self.out = nn.Sequential(gn(c), nn.SiLU(), nn.Conv2d(c, 1, 3, 1, 1))

    def forward(self, x, t, z, gids, coarse, drop_z=None, hint=None, drop_hint=None):
        """x, coarse: [B,1,r,r] in [-1,1]; t [B]; z [B,zdim]; drop_z bool [B] -> unconditional on z.
        hint: the matcher's [B, HINT, r, r], or None; drop_hint bool [B] -> as if there were none."""
        if drop_z is not None:
            z = torch.where(drop_z[:, None], self.null_z.expand_as(z), z)
        c = self.t_mlp(timestep_embedding(t, 128)) + self.c_mlp(torch.cat([z, self.glyph_emb(gids)], 1))
        c = F.silu(c)
        h = self.inp(torch.cat([x, coarse], 1))
        if hint is not None:
            e = self.hint_in(hint)
            h = h + (e if drop_hint is None else e * (~drop_hint)[:, None, None, None])
        hs = []
        for (b1, b2), pool in zip(self.down, self.pool):
            h = b2(b1(h, c), c)
            hs.append(h)
            h = pool(h)
        h = self.mid2(self.mid_attn(self.mid1(h, c)), c)
        for (b1, b2), unpool in zip(self.up, self.unpool):
            h = b2(b1(torch.cat([h, hs.pop()], 1), c), c)
            h = unpool(h)
        return self.out(h)


def upgrade_state(sd):
    """A state dict from before some form slots existed: each missing slot's glyph
    embedding starts as a copy of its character's usual slot (until retrained, that
    form is drawn like the usual one, which is what the VAE also draws for it)."""
    w = sd.get("glyph_emb.weight")
    if w is None or w.shape[0] >= N_SLOTS:
        return sd
    rows = list(w)
    for sl in FORM_SLOTS:
        for slot in sl[1:]:
            if slot >= len(rows):
                rows.append(w[sl[0]])
    return {**sd, "glyph_emb.weight": torch.stack(rows)}


def load_state(net, sd):
    """Load a renderer's weights; one trained without references may go into a net that has
    them, which then draws as it did until trained further.  Returns whether anything was new."""
    missing, extra = net.load_state_dict(upgrade_state(sd), strict=False)
    new = [k for k in missing if not k.startswith(("matcher.", "hint_in."))]
    if new or extra:
        raise RuntimeError(f"not this renderer's weights: missing {new}, unexpected {extra}")
    return bool(missing)


def vae_coarse(vae, z, gids, res):
    """The VAE decoder's glyph, at `res`, scaled to [-1, 1]."""
    logits = vae.decode(z, gids)
    if logits.shape[-1] != res:
        logits = F.interpolate(logits, size=(res, res), mode="bilinear", align_corners=False)
    return torch.sigmoid(logits) * 2 - 1


@torch.no_grad()
def sample(net, z, gids, coarse, steps=25, guidance=2.0, generator=None, start=1.0, hint=None,
           begin=None, progress=None):
    """Heun integration of the flow from noise (t=1) to glyphs (t=0).  Returns ink in [0,1].

    start < 1 begins part-way, from the VAE's glyph (or `begin`, if given) noised to that
    level (as in SDEdit): the renderer then only sharpens what the decoder drew, where from pure
    noise it redraws the glyph as z says fonts like this one look.  The renderer is
    trained beside the shared decoder, whose glyphs are blurry where fonts differ,
    so it learns to take detail from z rather than from them; a finetuned decoder's
    serifs, which z alone does not imply, are then redrawn away."""
    # hint: from the specimen's letters (reference.py); guidance exaggerates it along with z
    # progress: called with (steps done, steps) after each step
    B, r = len(gids), coarse.shape[-1]
    x = torch.randn(B, 1, r, r, device=coarse.device, generator=generator)
    if start < 1.0:
        x = (1 - start) * (coarse if begin is None else begin) + start * x
    n = max(1, round(steps * start))
    ts = torch.linspace(start, 0, n + 1, device=coarse.device)
    steps = n

    def vel(x, t):
        tt = t.expand(B)
        if guidance == 1.0:
            return net(x, tt, z, gids, coarse, hint=hint)
        drop = torch.cat([torch.zeros(B, dtype=torch.bool, device=x.device),
                          torch.ones(B, dtype=torch.bool, device=x.device)])
        both = net(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([z, z]), torch.cat([gids, gids]),
                   torch.cat([coarse, coarse]),
                   drop_z=drop, hint=None if hint is None else torch.cat([hint, hint]), drop_hint=drop)
        vc, vu = both.chunk(2)
        return vu + guidance * (vc - vu)

    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        v0 = vel(x, t0)
        x1 = x + (t1 - t0) * v0
        if i < steps - 1:
            x1 = x + (t1 - t0) * 0.5 * (v0 + vel(x1, t1))
        x = x1
        if progress:
            x[0, 0, 0, 0].item()      # wait for the GPU, which otherwise runs behind
            progress(i + 1, steps)
    return ((x.clamp(-1, 1) + 1) / 2)[:, 0]


def firm(x, hard=16, lo=0.25, hi=0.75):
    """x [N, r, r], drawings made in one step -> the same with crisp edges and clean paper.
    One step gives the average of what the renderer might draw: whole, but soft where it is
    unsure, and with a grain from the noise.  Contrast around half ink would lose hairlines,
    which are nowhere near black, so each drawing's cut-off is put where its ink stays the
    same (between lo and hi)."""
    ink = (x * (x > 0.1)).sum((1, 2), keepdim=True)          # without the grain
    lo, hi = torch.full_like(ink, lo), torch.full_like(ink, hi)
    for _ in range(20):
        at = (lo + hi) / 2
        more = (torch.sigmoid((x - at) * hard) - torch.sigmoid(-at * hard)).sum((1, 2), keepdim=True) > ink
        lo, hi = torch.where(more, at, lo), torch.where(more, hi, at)
    white, black = torch.sigmoid(-at * hard), torch.sigmoid((1 - at) * hard)
    return ((torch.sigmoid((x - at) * hard) - white) / (black - white)).clamp(0, 1)


def most_typical(draws):
    """draws [N, B, r, r]: N drawings of each glyph -> [B], for each glyph which one
    overlaps the others most.  A break or a stray mark is seldom in the same place twice."""
    ink = (draws > 0.5).flatten(2).float()                                  # [N, B, r*r]
    both = torch.einsum("ibp,jbp->bij", ink, ink)
    size = ink.sum(2).T                                                     # [B, N]
    either = size[:, :, None] + size[:, None] - both
    return (both / either.clamp(min=1)).sum(2).argmax(1)
