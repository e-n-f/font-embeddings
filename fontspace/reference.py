"""Let the diffusion renderer look at the specimen's own letters.

z is one vector for the whole font: weight, width and x-height fit in it, the curl on a u
does not.  RefMatcher adds what z loses.  For each letter the specimen shows there are two
drawings, the shared decoder's (what a font with this z would ordinarily have) and the
specimen's own.  Their difference is what is peculiar to this font.  For a letter to be
drawn there is only the decoder's drawing.  The matcher compares it, place by place, with
the decoder's drawings of the shown letters, and where a place looks alike it brings over
that place's difference.

  * Places are matched wherever they sit in the cell, so an m can take from an n although
    its legs stand elsewhere (the decoder's coarse layout grid links only letters of like
    width).
  * Every shown letter is offered as it is and turned through 180 degrees, so a u can lend
    to an n.  Nothing says which letters go together.
  * It is not told which letters they are, only what they look like.
  * How alike two places are is measured as well as learned: the correlation of the
    surroundings, out to 8, 14 and 20 pixels.  Close up, an n's last foot looks like any
    other foot; with 20 pixels around it, it looks most like the top left of a turned u.
    Learned features alone settled on any foot and averaged many.

  * A change is brought over only where the letter it comes from began by looking like this
    one.  An A turned round is much like a V, but if this font's A has its bar a little
    higher than usual, that is a change to a bar, and the V has none.

Its output is extra input for the U-Net: the matched differences, and its own first guess
at the letter, which has a loss of its own so that the matching is learned directly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _conv(i, o, stride=1, dil=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, dil, dilation=dil), nn.GroupNorm(8, o), nn.SiLU())


def surroundings(x, reach):
    """[N, 1, r, r] ink -> [N, (r/2)^2, d]: what lies within `reach` pixels of every second
    pixel, normalised so that a dot product is a correlation."""
    small = F.avg_pool2d(F.pad(x, (1, 1, 1, 1)), 4, 2)
    k = 2 * (reach // 2) + 1
    u = F.unfold(small, k, padding=k // 2).transpose(1, 2)
    u = u - u.mean(-1, keepdim=True)
    return u / u.norm(dim=-1, keepdim=True).clamp(min=1.0)      # nearly blank ones stay short


def again(f, *args):
    """f(*args), in training worked out a second time for the gradient rather than kept: saves memory."""
    return checkpoint(f, *args, use_reentrant=False) if torch.is_grad_enabled() else f(*args)


class RefMatcher(nn.Module):
    HINT = 4 + 1        # channels handed to the U-Net: gain, loss, before, after; first guess
    REACH = (8, 14, 20)
    SLIGHT = 0.22       # change in ink too slight to pass on, where the vote is divided
    NEAR = 6            # pixels around the ink of a shown letter that are offered as places to match
    STRICT = 8.0        # how fast a change fades with strokes nearby that only its own letter has
    FAR, RIM = 4, 3     # how far such a stroke is followed, and the margin around it, in pixels
    ALONE = 0.08        # ink that only the letter to draw has, at which a change starts to fade
    CLASH = 0.14        # disagreement between overlapping pieces at which they start to fade
    PATCH = 8           # size of the pieces brought over, laid every 4 pixels so they overlap

    def __init__(self, width=48, key=32, feat=16):
        super().__init__()
        self.cfg = dict(width=width, key=key, feat=feat)
        d = width
        self.f0 = _conv(1, 24)
        # features at half resolution that see about 30 px around: enough to tell the last leg
        # of an m from the middle one
        self.f1 = nn.Sequential(_conv(24, d, 2), _conv(d, d), _conv(d, d, dil=2), _conv(d, d, dil=4), _conv(d, d))
        self.kq = nn.Linear(d, key)
        self.sharp = nn.Parameter(torch.tensor(1.5))
        self.none = nn.Parameter(torch.randn(key))      # what a place that matches nothing looks for
        self.like = nn.Parameter(torch.tensor([0.0, 8.0, 26.0]))    # how much each reach counts
        self.enough = nn.Parameter(torch.tensor(0.7))   # correlation below which nothing matches
        self.turned = nn.Parameter(torch.zeros(1))      # how much less a turned match counts
        self.val = nn.Sequential(_conv(3, 24), nn.Conv2d(24, 24, 3, 2, 1), nn.SiLU(), nn.Conv2d(24, feat, 3, 1, 1))
        self.dec = nn.Sequential(_conv(24 + 4 + feat, 48), _conv(48, 48), _conv(48, 32))
        self.out = nn.Conv2d(32, 1, 3, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _embed(self, x):
        return F.normalize(self.kq(x.flatten(2).transpose(1, 2)), dim=-1)

    def _match(self, q, k, v, ok, lender, n_lenders, turned, near_q, near_k, pairs):
        """One font: q [Q, key] places to draw, k, v [m, .] places shown, of which ok are real and
        turned are turned; near_q, near_k their surroundings at each reach.
        -> what is brought over [Q, nv], and how much each pair counted (when drawing, how sure
        the vote is instead)."""
        if not self.training and pairs is None and len(q) > 1024:       # or a whole font shown takes gigabytes
            parts = [self._match(q[i:i + 1024], k, v, ok, lender, n_lenders, turned,
                                 [n[i:i + 1024] for n in near_q], near_k, pairs) for i in range(0, len(q), 1024)]
            return tuple(torch.cat(x) for x in zip(*parts))
        a = q @ k.T * self.sharp.exp()
        for w, dq, dk in zip(self.like, near_q, near_k):
            a = a + w * (dq @ dk.T)
        a = a + turned.float() * self.turned
        a = a.masked_fill(~ok, float("-inf"))
        blank = (q @ F.normalize(self.none, dim=0))[:, None] * self.sharp.exp() + self.like.sum() * self.enough
        a = torch.cat([a, blank], 1).softmax(-1)[:, :-1]
        found = None if pairs is None else a[pairs[0], pairs[1].clamp(min=0)] * (pairs[1] >= 0)
        if not self.training and pairs is None:
            return self._majority(a, v, lender, n_lenders)
        return a @ v, found

    def _majority(self, a, v, lender, n_lenders):
        """What most of the vote agrees on: the weighted median over the letters
        shown, rather than the mean.  Where T says a stem is straight and a fifth of the vote
        goes to U's bent leg, the mean is a stem with the ghost of a bend, and the renderer
        draws the ghost.  A letter with a clear lender is unaffected.
        a [Q, m] votes, v [m, nv], lender [m] which letter each place is in.
        -> [Q, nv], and the largest share of the vote any letter has [Q]."""
        # which places each letter has [lenders, most], padded with one that has no votes and
        # rounded up so shapes repeat.  With a whole font shown, going over every place once
        # for each letter takes minutes and gigabytes
        m, lender = len(v), lender.cpu()        # whole numbers, which Mac GPUs do not all sort
        count = torch.bincount(lender, minlength=n_lenders)
        most = -(-int(count.max()) // 128) * 128
        order = lender.argsort(stable=True)
        nth = torch.arange(m) - (count.cumsum(0) - count)[lender[order]]
        places = torch.full((n_lenders * most,), m)
        places[lender[order] * most + nth] = order
        places = places.to(v.device)
        theirs = torch.cat([v, v.new_zeros(1, v.shape[1])])[places].view(n_lenders, most, -1)
        out, share = [], []
        for part in a.split(256):
            mine = F.pad(part, (0, 1))[:, places].view(-1, n_lenders, most).transpose(0, 1)       # [lenders, q, most]
            w = mine.sum(2)
            x = (mine @ theirs / w.clamp(min=1e-6)[:, :, None]).transpose(0, 1)                    # [q, lenders, nv]
            w = w.T
            share.append(w.amax(1))
            w = torch.cat([w, (1 - w.sum(1, keepdim=True)).clamp(min=0)], 1)        # "none" says nothing changes
            x, order = F.pad(x, (0, 0, 0, 1)).sort(1)
            upto = w[:, :, None].expand_as(x).gather(1, order).cumsum(1)
            at = (upto < 0.5 * upto[:, -1:]).sum(1, keepdim=True).clamp(max=n_lenders)
            out.append(x.gather(1, at)[:, 0])
        return torch.cat(out), torch.cat(share)

    def forward(self, target, before, after, shown, pairs=None):
        """target [B, T, r, r]: the decoder's drawings of the letters to draw, ink in 0..1.
        before, after [B, K, r, r]: its drawings of the shown letters, and their real glyphs.
        shown [B, K] bool: which of those are there (fonts show different numbers).
        -> (hint [B*T, HINT, r, r], logits of the first guess [B*T, 1, r, r]).
        pairs: in training, places known to correspond (matching_pairs): also returns how
        surprised the matching was by them."""
        B, T, r, _ = target.shape
        K = before.shape[1]
        before = torch.cat([before, before.flip(2, 3)], 1).flatten(0, 1)[:, None]
        after = torch.cat([after, after.flip(2, 3)], 1).flatten(0, 1)[:, None]
        t = target.flatten(0, 1)[:, None]
        h0 = self.f0(t)
        q = self._embed(self.f1(h0)[:, :, ::2, ::2]).view(B, -1, self.kq.out_features)
        k = again(lambda x: self._embed(self.f1(self.f0(x))), before).view(B, -1, self.kq.out_features)
        diff = after - before
        v = again(self.val, torch.cat([before, after, diff], 1)).flatten(2).transpose(1, 2)
        pieces = F.unfold(torch.cat([diff.clamp(min=0), (-diff).clamp(min=0), before, after], 1),
                          self.PATCH, padding=self.PATCH // 2 - 1, stride=2).transpose(1, 2)
        v = torch.cat([v, pieces], 2)
        nv = v.shape[-1]
        v = v.reshape(B, -1, nv)
        n = (r // 2) ** 2
        # only places with ink near them, before or after, are worth matching.  Some blank
        # paper must be among them: the inside of a D, or the space beside an I, otherwise finds
        # nothing blank that stays blank, and takes on the nearest letter's stroke
        near = F.max_pool2d(torch.maximum(before, after), 2 * self.NEAR, 2, self.NEAR - 1).flatten(1) > 0.1       # [B*2K, n]
        ok = near.view(B, 2 * K, n) & torch.cat([shown, shown], 1)[:, :, None]
        ok = ok.view(B, -1)
        # keep the most any font needs, rounded up so tensor shapes repeat (see FontVAE.encode)
        m = min(ok.shape[1], -(-max(1, int(ok.sum(1).max())) // 1024) * 1024)
        val, idx = ok.float().topk(m, dim=1)
        by_font = [None] * B
        if pairs is not None:
            where = torch.full((B, 2 * K * n), -1, device=t.device).scatter_(
                1, idx, torch.where(val > 0.5, torch.arange(m, device=t.device), -1).expand(B, -1))
            qi, ki, group, n_groups = pairs
            pos = where.gather(1, ki)
            by_font = [(qi[b], pos[b]) for b in range(B)]
        # One font at a time, and worked out again on the way back rather than kept: a table of
        # every place to draw against every place shown takes gigabytes for a batch of fonts
        got, found = [], []
        for b in range(B):
            i, letters = idx[b], slice(b * T, (b + 1) * T)
            with torch.no_grad():
                near_q = [surroundings(t[letters], reach).view(T, r // 2, r // 2, -1)[:, ::2, ::2].flatten(0, 2)
                          for reach in self.REACH]
                near_k = [surroundings(before.view(B, 2 * K, 1, r, r)[b], reach).flatten(0, 1)[i]
                          for reach in self.REACH]
            g, p = again(self._match, q[b], k[b, i], v[b, i], val[b] > 0.5, i // n, 2 * K, i >= K * n, near_q, near_k, by_font[b])
            got.append(g)
            found.append(p)
        got = torch.cat(got).view(B * T, -1, nv).transpose(1, 2)
        miss = None
        if pairs is not None:       # a place may correspond to several; any of them will do
            group = group.flatten()     # padding goes to a last group, which is dropped
            total = torch.zeros(n_groups + 1, device=t.device).index_add(0, group, torch.cat(found).float())[:-1]
            known = torch.zeros(n_groups + 1, device=t.device).index_add(0, group, (pos >= 0).flatten().float())[:-1] > 0
            miss = -(total.clamp(min=1e-5).log() * known).sum() / known.sum().clamp(min=1)
        f = self.cfg["feat"]
        s = r // 4
        feat = F.interpolate(got[:, :f].reshape(B * T, f, s, s), size=(r, r), mode="bilinear", align_corners=False)
        fold = dict(output_size=(r, r), kernel_size=self.PATCH, padding=self.PATCH // 2 - 1, stride=4)     # as in unfold
        cover = F.fold(torch.ones(1, self.PATCH ** 2, s * s, device=t.device), **fold)
        moved = F.fold(got[:, f:], **fold) / cover
        added, lost, was, now = moved.split(1, 1)
        extra = F.avg_pool2d((was - t).clamp(min=0), 5, 1, 2)
        fits = (1 - self.STRICT * extra).clamp(0, 1)
        if found[0] is not None and pairs is None:
            # the stroke the letter lacks can be thicker or further along in the real font: Series
            # D's A has its bar lower than the decoder's, and V took the rest of it.  So follow
            # the ink that would be added on from there
            new = (now - t).clamp(min=0)
            for _ in range(self.FAR):
                extra = torch.maximum(extra, F.max_pool2d(extra, 3, 1, 1) * new)
            extra = torch.maximum(extra, F.max_pool2d(extra * new, 2 * self.RIM + 1, 1, self.RIM))
            fits = (1 - self.STRICT * extra).clamp(0, 1)
            # the renderer draws a faint smudge as a nick in a stem.  A slight change counts only
            # where one letter has most of the vote, as when the letter to draw is itself shown
            sure = F.interpolate(torch.cat(found).view(B * T, 1, s, s), size=(r, r), mode="bilinear",
                                 align_corners=False)
            least = (self.SLIGHT * ((1 - sure) / 0.3).clamp(0, 1)).clamp(min=1e-3)
            much = F.max_pool2d(F.avg_pool2d(added + lost, 3, 1, 1), 5, 1, 2)
            fits = fits * ((much - least) / least).clamp(0, 1)
            # A letter unlike any shown is matched piecemeal, a bit from each.  Pieces that do not
            # fit together where they overlap are dropped, as in Math & Design's W; a detail that
            # comes whole from one letter is kept
            p2 = self.PATCH ** 2
            ds = got[:, f:f + p2] - got[:, f + p2:f + 2 * p2]
            apart = (F.fold(ds ** 2, **fold) / cover - (F.fold(ds, **fold) / cover) ** 2).clamp(min=0).sqrt()
            apart = F.avg_pool2d(apart, 7, 1, 3)
            fits = fits * (1 - (apart - self.CLASH) / self.CLASH).clamp(0, 1)
            # Nor is a change of use where the letter has a stroke that the one it comes from
            # lacks both before and after: M's middle ends in a point where m has a leg
            alone = F.avg_pool2d((t - torch.maximum(was, now)).clamp(min=0), 5, 1, 2)
            fits = fits * (1 - (alone - self.ALONE) / self.ALONE).clamp(0, 1)
            # A stroke in empty space looks at home in the empty space by any letter: the bowl of
            # a B that hangs below the line turns up under every other letter, and turned, over
            # it.  So what is added must join on to the letter, as the tail of a 5 does on an S
            ink = t + (now - t).clamp(min=0) * fits
            joined = ink * (F.max_pool2d(t, 5, 1, 2) > 0.15)    # or be where the letter nearly is
            for _ in range(r):
                joined = torch.minimum(F.max_pool2d(joined, 3, 1, 1), ink)
            loose = (ink - joined) / ink.clamp(min=0.1)
            fits = fits * (1 - F.max_pool2d(loose, 3, 1, 1)).clamp(0, 1)
        moved = torch.cat([added * fits, lost * fits, t + (was - t) * fits, t + (now - t) * fits], 1)
        feat = feat * fits
        logits = torch.logit(t.clamp(0.02, 0.98)) + self.out(self.dec(torch.cat([h0, moved, feat], 1)))
        guess = torch.sigmoid(logits)
        hint = torch.cat([moved, guess * 2 - 1], 1)
        return (hint, logits) if pairs is None else (hint, logits, miss)


def matching_pairs(places, targets, refs, r):
    """Which places of the shown letters correspond to which of the letters to draw, from where
    a quirk was put.  places [B, P, 4] (character, y, x, turned; -1 padded), targets [B, T] and
    refs [B, K] characters.  -> index tensors [B, P] (query cell, key cell, group), groups: each
    group is one place to draw with all the places that would do for it.  P and groups are
    padded to powers of two, so the GPU sees only a few shapes (each new one is compiled)."""
    B, T = targets.shape
    K, qn, kn = refs.shape[1], r // 4, r // 2
    out, groups = [[] for _ in range(B)], 0
    for b in range(B):
        pl = [p for p in places[b].tolist() if p[0] >= 0]
        src = [(k, p) for p in pl for k in (refs[b] == p[0]).nonzero()[0]]
        if not src:
            continue
        for p in pl:
            for t in (targets[b] == p[0]).nonzero()[0]:
                cy, cx = round((p[1] - 0.5) / 4), round((p[2] - 0.5) / 4)
                for gy in range(cy - 1, cy + 2):
                    for gx in range(cx - 1, cx + 2):
                        if not (0 <= gy < qn and 0 <= gx < qn):
                            continue
                        keys = []
                        for k, s in src:
                            turned = s[3] != p[3]
                            sy, sx = (r - 1 - s[1], r - 1 - s[2]) if turned else s[1:3]
                            ky = round((sy + 4 * gy + 0.5 - p[1] - 0.5) / 2)
                            kx = round((sx + 4 * gx + 0.5 - p[2] - 0.5) / 2)
                            keys += [((k + K * turned) * kn * kn + y * kn + x) for y in range(ky - 1, ky + 2)
                                     for x in range(kx - 1, kx + 2) if 0 <= y < kn and 0 <= x < kn]
                        out[b] += [(t * qn * qn + gy * qn + gx, k, groups) for k in set(keys)]
                        groups += bool(keys)
    P = 1 << (max(1024, *map(len, out)) - 1).bit_length()
    G = 1 << (max(256, groups) - 1).bit_length()
    a = np.tile(np.array([0, 0, G]), (B, P, 1))
    for b, o in enumerate(out):
        if o:
            a[b, :len(o)] = o
    a = torch.from_numpy(a)
    return a[..., 0], a[..., 1], a[..., 2], G
