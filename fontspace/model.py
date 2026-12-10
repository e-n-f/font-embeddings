"""Set-encoder / conditional-decoder VAE over fonts.

Each observed glyph image is encoded, *knowing which character it is*, into a
Gaussian opinion (mu_i, var_i) about the font's style vector z.  Opinions from
any number of glyphs are combined by precision weighting (a product of
Gaussians), so one glyph gives a vague estimate and many glyphs a sharp one,
and the result does not depend on which or how many glyphs were seen.

The decoder renders any glyph of the font from (z, character).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layout import N_GLYPHS
from .forms import CHAR_SLOTS, FORM_OFFSETS, FORM_SLOTS, N_FORM_LOGITS, N_SLOTS, VARIANT_CHARS, form_groups


def gn(c):
    return nn.GroupNorm(min(32, c // 4), c)


class ResDown(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, 2, 1)
        self.n1 = gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.n2 = gn(cout)
        self.skip = nn.Conv2d(cin, cout, 1, 2)

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class FiLMUp(nn.Module):
    """Upsample x2, two convs, feature-wise modulation from the conditioning vector."""

    def __init__(self, cin, cout, cond):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.n1 = gn(cout)
        self.n2 = gn(cout)
        self.film = nn.Linear(cond, 4 * cout)
        self.skip = nn.Conv2d(cin, cout, 1)

    def forward(self, x, c):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        s1, b1, s2, b2 = self.film(c)[:, :, None, None].chunk(4, 1)
        h = F.silu(self.n1(self.c1(x)) * (1 + s1) + b1)
        h = self.n2(self.c2(h)) * (1 + s2) + b2
        return F.silu(h + self.skip(x))


def _chans(res, base, maxc):
    n = (res // 4).bit_length() - 1          # number of x2 stages between res and 4
    return [min(maxc, base * 2 ** i) for i in range(n + 1)]


class GlyphEncoder(nn.Module):
    def __init__(self, res, zdim, gdim, base=32, maxc=256):
        super().__init__()
        ch = _chans(res, base, maxc)
        self.stem = nn.Conv2d(1, ch[0], 3, 1, 1)
        self.downs = nn.ModuleList(ResDown(a, b) for a, b in zip(ch[:-1], ch[1:]))
        feat = ch[-1] * 4 * 4
        self.head = nn.Sequential(
            nn.Linear(feat + gdim, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, 2 * zdim))

    def forward(self, img, gemb):
        h = self.stem(img)
        for d in self.downs:
            h = d(h)
        h = F.adaptive_avg_pool2d(h, 4).flatten(1)
        mu, logvar = self.head(torch.cat([h, gemb], 1)).chunk(2, 1)
        return mu, logvar.clamp(-8, 6)


class GlyphDecoder(nn.Module):
    def __init__(self, res, zdim, gdim, base=32, maxc=256, cond=512):
        super().__init__()
        ch = list(reversed(_chans(res, base, maxc)))   # 4x4 -> res
        self.cond = nn.Sequential(nn.Linear(zdim + gdim, cond), nn.SiLU(), nn.Linear(cond, cond), nn.SiLU())
        self.init = nn.Linear(cond, ch[0] * 16)
        self.ups = nn.ModuleList(FiLMUp(a, b, cond) for a, b in zip(ch[:-1], ch[1:]))
        self.out = nn.Conv2d(ch[-1], 1, 3, 1, 1)
        self.c0 = ch[0]

    def forward(self, z, gemb):
        c = self.cond(torch.cat([z, gemb], 1))
        h = F.silu(self.init(c)).view(-1, self.c0, 4, 4)
        for u in self.ups:
            h = u(h, c)
        return self.out(h)  # logits


class FontVAE(nn.Module):
    PAD = 128
    def __init__(self, res=64, zdim=128, gdim=64, base=32, n_attr=3):
        super().__init__()
        self.cfg = dict(res=res, zdim=zdim, gdim=gdim, base=base, n_attr=n_attr)
        # the encoder knows the character (its image shows the form); the decoder
        # has a slot per form of each variable character (see forms.py)
        self.glyph_emb_enc = nn.Embedding(N_GLYPHS, gdim)
        self.glyph_emb_dec = nn.Embedding(N_SLOTS, gdim)
        self.enc = GlyphEncoder(res, zdim, gdim, base)
        self.dec = GlyphDecoder(res, zdim, gdim, base)
        # linear probe: encourages weight/italic/width to be linear directions in z
        self.attr_head = nn.Linear(zdim, n_attr)
        # which form of each variable character the font uses, from z alone
        self.form_head = nn.Linear(zdim, N_FORM_LOGITS)

    def load_compatible(self, sd):
        """Load a state dict, upgrading one with fewer form slots (or none): a new
        slot starts as a slightly perturbed copy of its character's primary slot
        (the perturbation lets learned forms drift apart), and a form head of the
        wrong shape starts untrained.  Returns True if an upgrade was needed.
        Sets self.fresh_forms: indices into VARIANT_CHARS whose forms the checkpoint
        had not learned yet (their new slots and form-head rows are untrained)."""
        sd = dict(sd)
        old = False
        n_rows = sd["glyph_emb_dec.weight"].shape[0]
        n_logits = sd["form_head.weight"].shape[0] if "form_head.weight" in sd else 0
        self.fresh_forms = [v for v, sl in enumerate(FORM_SLOTS)
                            if n_rows <= N_GLYPHS or max(sl) >= n_rows
                            or FORM_OFFSETS[v + 1] > n_logits]
        w = sd["glyph_emb_enc.weight"]
        if w.shape[0] != N_GLYPHS:       # per-form encoder slots (an earlier version)
            sd["glyph_emb_enc.weight"] = w[:N_GLYPHS]
            old = True
        w = sd["glyph_emb_dec.weight"]
        if w.shape[0] != N_SLOTS:
            g = torch.Generator().manual_seed(0)
            rows = list(w[:N_SLOTS])
            for c, sl in zip(VARIANT_CHARS, FORM_SLOTS):
                for slot in sl[1:]:
                    if slot >= len(rows):    # a slot the checkpoint lacks
                        base_row = w[sl[0]]
                        rows.append(base_row + 0.05 * base_row.std() *
                                    torch.randn(base_row.shape, generator=g).to(base_row))
            sd["glyph_emb_dec.weight"] = torch.stack(rows)
            old = True
        # form head: keep the rows of the characters the checkpoint already had
        own = self.form_head.state_dict()
        for k, v in own.items():
            have = sd.get("form_head." + k)
            if have is None or have.shape != v.shape:
                if have is not None and have.shape[1:] == v.shape[1:] and have.shape[0] < v.shape[0]:
                    v = v.clone()
                    v[:have.shape[0]] = have
                sd["form_head." + k] = v
                old = True
        self.load_state_dict(sd)
        return old

    # --- encoding -------------------------------------------------------------
    def encode_glyphs(self, imgs, gids):
        """imgs [M, 1, r, r], gids [M] -> per-glyph (mu, logvar)."""
        return self.enc(imgs, self.glyph_emb_enc(gids))

    def encode(self, glyphs, observed):
        """glyphs [B, G, r, r], observed bool [B, G] -> font posterior (mu, logvar) [B, zdim].

        Precision-weighted combination of the observed glyphs' opinions.
        """
        B, G = observed.shape
        fi, gi = observed.nonzero(as_tuple=True)
        imgs = glyphs[fi, gi].unsqueeze(1)
        # Pad the number of encoded glyphs up to a multiple of PAD so tensor shapes
        # repeat from step to step.  On Apple's MPS backend every new shape costs a
        # graph compilation, which otherwise dominates training time.  The padding
        # rows go to a dummy font B that is dropped below.
        n = len(fi)
        pad = -n % self.PAD
        if pad:
            dev = glyphs.device
            fi = torch.cat([fi, torch.full((pad,), B, device=dev, dtype=fi.dtype)])
            gi = torch.cat([gi, torch.zeros(pad, device=dev, dtype=gi.dtype)])
            imgs = torch.cat([imgs, imgs.new_zeros((pad,) + imgs.shape[1:])])
        if torch.is_grad_enabled():
            mu_i, lv_i = self.encode_glyphs(imgs, gi)
        else:   # inference (eval, embedding the library): bound peak memory
            parts = [self.encode_glyphs(imgs[k:k + 512], gi[k:k + 512]) for k in range(0, len(gi), 512)]
            mu_i, lv_i = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        prec_i = torch.exp(-lv_i)
        zd = mu_i.shape[1]
        prec = torch.zeros(B + 1, zd, device=glyphs.device).index_add(0, fi, prec_i)[:B]
        wmu = torch.zeros(B + 1, zd, device=glyphs.device).index_add(0, fi, prec_i * mu_i)[:B]
        mu = wmu / prec.clamp_min(1e-6)
        return mu, -torch.log(prec.clamp_min(1e-6))

    # --- decoding -------------------------------------------------------------
    def decode(self, z, gids):
        """z [M, zdim], gids [M] -> logits [M, 1, r, r]."""
        return self.dec(z, self.glyph_emb_dec(gids))

    def decode_font(self, z, chunk=256):
        """z [zdim] -> every slot, ink coverage [N_SLOTS, r, r]."""
        gids = torch.arange(N_SLOTS, device=z.device)
        out = [torch.sigmoid(self.decode(z.expand(len(g), -1), g)) for g in gids.split(chunk)]
        return torch.cat(out)[:, 0]

    def decode_font_logits(self, z):
        """z [zdim] -> logits for every slot [N_SLOTS, r, r]."""
        gids = torch.arange(N_SLOTS, device=z.device)
        return self.decode(z.expand(N_SLOTS, -1), gids)[:, 0]

    def predict_forms(self, z):
        """z [..., zdim] -> for each variable character, the probabilities of its forms
        (a list over VARIANT_CHARS of [..., N_FORMS[v]])."""
        return [l.softmax(-1) for l in form_groups(self.form_head(z))]

    def form_losses(self, z, chars, targets, loss_fn, variable_only=False):
        """Draw each target glyph in every form of its character.
        z [T, zdim], chars [T], targets [T, 1, r, r] -> (losses [T, K_MAX], slots [T, K_MAX]);
        loss_fn(logits, targets) -> per-image loss; absent forms get a huge loss.
        variable_only: draw only characters with several forms, which is all choosing a
        form needs; the others get loss 0 for their one form."""
        # which (target, form) pairs exist is worked out on the CPU, and their number
        # padded to a multiple of 16, so the GPU sees only a few shapes from step to step
        # (see encode); padding rows land in a spare cell that is dropped
        T, K = len(chars), CHAR_SLOTS.shape[1]
        cs = CHAR_SLOTS[np.asarray(chars.cpu() if torch.is_tensor(chars) else chars)]
        drawn = cs >= 0
        base = np.full(T * K + 1, 1e9, np.float32)
        if variable_only:
            single = drawn.sum(1) == 1
            base[:T * K][(drawn & single[:, None]).ravel()] = 0.0
            drawn &= ~single[:, None]
        ti, ki = np.nonzero(drawn)
        pad = -len(ti) % 16 or (16 if not len(ti) else 0)
        rows = torch.from_numpy(np.r_[ti, np.zeros(pad, np.int64)]).to(z.device)
        sl = torch.from_numpy(np.r_[cs[ti, ki], np.zeros(pad, np.int64)]).to(z.device)
        cell = torch.from_numpy(np.r_[ti * K + ki, np.full(pad, T * K)]).to(z.device)
        l = loss_fn(self.decode(z[rows], sl), targets[rows])
        L = torch.from_numpy(base).to(z.device, l.dtype).scatter(0, cell, l)
        L = L[:T * K].view(T, K)
        slots = torch.from_numpy(cs).to(z.device)
        return L, slots
