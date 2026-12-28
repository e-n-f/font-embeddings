"""fontspace: embed fonts from specimens, edit the embeddings, render new specimens.

  specimen  FONT.ttf -o spec.png [--axis wght=700]   canonical specimen of a font file
  extract   SCAN.png --lines rows.txt -o spec.png    irregular specimen -> canonical layout
  encode    SPEC.png -o a.npz [--chars Hamburgefonts] [--refine 300]  embed (all or some glyphs)
  decode    a.npz -o out.png [--text "..."]           render the full font from an embedding
  finetune  SPEC.png -o a.pt [--holdout hnV]          adapt the decoder to one font's quirks
  edit      a.npz -o b.npz --add bold=1 --add italic=0.5
  mix       a.npz b.npz [c.npz ...] [--weights ...] -o m.npz
  interp    a.npz b.npz -o strip.png [--steps 7]     visual interpolation
  attrs                                               list attribute directions
  library   [--search NAME]                           list training-set fonts usable as  lib:NAME
  nearest   FONT [-n 10] [--other-families] [-o PNG]  library fonts closest to FONT

Anywhere an embedding file is expected you can also give  lib:"Family w700"  to use a
training-set style, a canonical specimen .png (encoded on the fly), or a fine-tuned
font .pt (its own decoder is then used for all decoding in that command).
Model files come from --run (default: $FONTSPACE_RUN or runs/base).

Some characters have several forms: a, g and J two each (double/single-storey a and
g, baseline/descending J), and Q, 1, $, @, y, l and f forms the model found itself (numbered).
A font is drawn with the forms its specimen shows; otherwise the model predicts them.
Override with  --form a=single --form g=double --form J=descending --form Q=2  on any
command.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .forms import VARIANT_CHARS, VARIANT_OF_CHAR, char_slots, describe, parse_form_overrides
from .knobs import KNOBS
from .layout import CHARSET, CHAR_INDEX, N_GLYPHS, SPECIMEN_CELL, compose_specimen, slice_specimen
from .model import FontVAE
from .plumb import Plumb


# ----------------------------------------------------------------------------- model
def steps_arg(v):
    """A step count, or "auto" (None): until the fit stops improving."""
    return None if v == "auto" else int(v)


def progress_line(draw, draws):
    """For sample(progress=...): rewrites one line on the terminal with how far the drawing
    is and about how long is left.  None, so nothing, if the output is not a terminal."""
    if not sys.stderr.isatty():
        return None
    if draw == 0:
        progress_line.began = time.time()

    def show(step, steps):
        done, total = draw * steps + step, draws * steps
        left = round((time.time() - progress_line.began) * (total - done) / done)
        which = f"drawing {draw + 1} of {draws}, " if draws > 1 else ""
        end = f"about {left // 60}:{left % 60:02d} left" if done < total else ""
        print(f"\r  {which}step {step} of {steps} ({100 * done // total}%) {end}".ljust(70), end="",
              file=sys.stderr, flush=True)
        if done == total:
            print("\r" + " " * 70 + "\r", end="", file=sys.stderr, flush=True)
    return show


class Run:
    def __init__(self, path, device=None):
        from .train import pick_device
        self.path = path
        self.dev = pick_device(device)
        st = torch.load(os.path.join(path, "model.pt"), map_location=self.dev)
        self.model = FontVAE(**st["cfg"]).to(self.dev).eval()
        self.model.load_compatible(st["model"])
        # per variable character: has this checkpoint learned its forms?  (A model from
        # before a character was made variable draws only its usual form.)
        self.forms_trained = np.ones(len(VARIANT_CHARS), bool)
        self.forms_trained[self.model.fresh_forms] = False
        if not self.forms_trained.all():
            print("note: this model predates the forms of " +
                  "".join(VARIANT_CHARS[v] for v in self.model.fresh_forms) +
                  "; it draws only their usual form", file=sys.stderr)
        self.form_override = {}   # variant index -> form, from the font's own specimen
        self.cli_forms = {}       # ... and from --form, which wins
        self.base_dec = {k: v.detach().clone() for k, v in self.model.dec.state_dict().items()}
        self.res = st["cfg"]["res"]
        self.zdim = st["cfg"].get("zdim", 128)
        ap = os.path.join(path, "attributes.npz")
        self.attrs = dict(np.load(ap)) if os.path.exists(ap) else {}
        lp = os.path.join(path, "library.npz")
        self.library = dict(np.load(lp)) if os.path.exists(lp) else None
        from .knobs import load as load_knobs
        self.knobs = load_knobs(path)
        self.diff = None
        self.evened = None        # the specimen's glyphs brought to one scale, with --even
        self.specimen = None      # (glyphs, mask) the font comes from, for a renderer with references
        self.style_z = None       # z the diffusion renderer takes its style from, if not the font's

    def use_diffusion(self, path=None, steps=None, guidance=2.0, seed=0, start=None, draws=None, as_drawn=False,
                      only=None, blander=0.0):
        from .diffusion import GlyphUNet, load_state
        path = path or os.path.join(self.path, "diffusion")
        ck = os.path.join(path, "model.pt") if os.path.isdir(path) else path
        if not os.path.exists(ck):
            sys.exit(f"no diffusion model at {ck}; train one with python -m fontspace.train_diffusion")
        st = torch.load(ck, map_location=self.dev)
        net = GlyphUNet(**st["cfg"]).to(self.dev).eval()
        load_state(net, st["ema"])
        self.diff = dict(net=net, steps=steps, guidance=guidance, seed=seed, start=start, draws=draws,
                         as_drawn=as_drawn, only=only, blander=blander)

    def choose_forms(self, z):
        """Which form of each variable character to draw for z:
        --form > the font's own specimen > the model's guess.  Returns (forms, probs)."""
        with torch.no_grad():
            zt = torch.as_tensor(np.asarray(z, np.float32), device=self.dev)
            probs = [p.cpu().numpy() for p in self.model.predict_forms(zt)]
        pick = [int(p.argmax()) if t else 0 for p, t in zip(probs, self.forms_trained)]
        for k, v in {**self.form_override, **self.cli_forms}.items():
            pick[k] = v
        return pick, probs

    @torch.no_grad()
    def match_forms(self, z, glyphs, mask):
        """{variant index: form} for the variable characters a specimen shows: the
        form whose slot, drawn from z, comes closest to the glyph."""
        chars = np.flatnonzero(mask & (VARIANT_OF_CHAR >= 0))
        chars = chars[self.forms_trained[VARIANT_OF_CHAR[chars]]]
        if not len(chars):
            return {}
        zt = torch.as_tensor(np.asarray(z, np.float32), device=self.dev)
        ct = torch.from_numpy(chars).to(self.dev)
        tgt = torch.from_numpy(glyphs[chars]).float().to(self.dev)[:, None]
        L, _ = self.model.form_losses(zt.expand(len(chars), -1), ct, tgt, lambda lg, t:
                                      F.binary_cross_entropy_with_logits(lg, t, reduction="none").flatten(1).sum(1))
        return {int(VARIANT_OF_CHAR[c]): int(k) for c, k in zip(chars, L.argmin(1).tolist())}

    def slots_for(self, z, glyphs, mask):
        """The slot drawing each of the 94 characters when fitting z to these glyphs:
        the specimen's own forms where it shows them, else the chosen ones."""
        pick = self.choose_forms(z)[0]
        for k, v in self.match_forms(z, glyphs, mask).items():
            pick[k] = v
        return char_slots(pick)

    @torch.no_grad()
    def encode(self, glyphs, mask):
        g = torch.from_numpy(glyphs).float().to(self.dev)[None]
        m = torch.from_numpy(mask).to(self.dev)[None]
        mu, lv = self.model.encode(g, m)
        return mu[0].cpu().numpy(), lv[0].cpu().numpy()

    # steps=None: run until the error on the specimen's glyphs improves by less than
    # STOP_TOL (relative) over STOP_WINDOW steps, checked every STOP_EVERY, up to max_steps
    STOP_TOL, STOP_WINDOW, STOP_EVERY = 0.01, 100, 25
    CONTAIN_FROM = 100   # finetune steps before an unseen O is drawn for the Q to go round

    @classmethod
    def converged(cls, hist, i):
        """hist: {step: error}.  True once the last STOP_WINDOW steps gained under STOP_TOL."""
        back = i - cls.STOP_WINDOW
        return back in hist and hist[i] > hist[back] * (1 - cls.STOP_TOL)

    @torch.no_grad()
    def even_out(self, glyphs, mask):
        """The shown glyphs brought to one scale (even.py)."""
        from .even import even_out

        def plain(z, ids):
            slots = torch.from_numpy(char_slots(self.choose_forms(z)[0]))[ids].to(self.dev)
            zt = torch.from_numpy(np.asarray(z, np.float32)).to(self.dev)[None].expand(len(ids), -1)
            return torch.sigmoid(self.model.decode(zt, slots))[:, 0].cpu().numpy()
        out, sizes = even_out(glyphs, mask, lambda g, m: self.encode(g, m)[0], plain, self.res)
        told = [f"{CHARSET[i]} {np.exp(k):.2f}" for i, k in sorted(sizes.items(), key=lambda x: x[1]) if abs(k) > 0.1]
        print("evened out: " + (", ".join(told) or "nothing by more than a tenth"), file=sys.stderr)
        return out

    def refine(self, z, glyphs, mask, steps=None, lr=0.02, prior_w=1.0, max_steps=2000):
        """Adjust z so the decoder reproduces the observed glyphs (encoder output as start).

        The one-pass encoder regresses unusual designs towards the average; a few
        hundred gradient steps on z alone fit them much more closely while keeping
        z an ordinary point of the space (a Gaussian prior term keeps it in range;
        the fewer glyphs the specimen shows, the more that prior counts).
        """
        gids = torch.from_numpy(self.slots_for(z, glyphs, mask)[mask]).to(self.dev)
        target = torch.from_numpy(glyphs[mask]).float().to(self.dev)[:, None]
        zt = torch.tensor(np.asarray(z, np.float32), device=self.dev, requires_grad=True)
        opt = torch.optim.Adam([zt], lr=lr)
        for p in self.model.parameters():
            p.requires_grad_(False)
        hist = {}
        for i in range(steps if steps is not None else max_steps):
            logits = self.model.decode(zt.expand(len(gids), -1), gids)
            rec = F.binary_cross_entropy_with_logits(logits, target, reduction="none").flatten(1).sum(1).mean()
            # the evidence is the glyphs the specimen shows: five glyphs must not pull
            # z as hard as a whole font would, or z goes wherever the shared decoder
            # draws those five best, whatever it then does to the rest (a logo's a
            # turning every round lowercase letter into an a)
            loss = rec * len(gids) + prior_w * 0.5 * zt.pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i == 0 or (i + 1) % 100 == 0:
                print(f"  refine {i + 1}: recon {rec.item():.1f}/glyph", file=sys.stderr)
            if steps is None and i % self.STOP_EVERY == 0:
                hist[i] = rec.item()
                if self.converged(hist, i):
                    print(f"  refine {i + 1}: recon {rec.item():.1f}/glyph (settled)", file=sys.stderr)
                    break
        return zt.detach().cpu().numpy()

    RECOGNIZE_SCALE = 50.0   # recognize 1: missing the threshold by a factor e costs as much as ~50 pixels of error
    STYLE_PARAMS = ("cond.", "init.", ".film.")   # the decoder layers that turn z into drawing decisions

    def finetune(self, z, glyphs, mask, holdout=None, steps=None, lr=3e-4, scope="all", anchor=1e-2,
                 keep=1.0, keep_n=16, seed=0, keep_z=None, keep_sure=0.35, max_steps=3000,
                 recognize=0.0, recognize_threshold=0.9, recognize_n=24, rotate=0.0, reach=0.0, reach_n=16,
                 whole=0.0, whole_n=16):
        """Adapt the decoder (and z) to one font's glyphs.

        scope "style" trains only the layers that map z to per-layer modulation
        (the conditioning MLP and FiLM projections), keeping the convolution
        filters that know how glyphs are drawn; "all" trains the whole decoder.
        anchor pulls weights back towards the shared model, so the result stays
        close to the space.  Glyphs in `holdout` are not trained on: their error is
        reported, to see whether what is learned transfers to unseen glyphs.

        keep guards the glyphs the specimen does not show.  The shared decoder draws
        them once, at keep_z (the encoder's z, before any refining; default the
        starting z); each step keep_n of them are drawn by the
        fine-tuned decoder too, and its drawing is penalised
        for ink more than a few pixels from any of the shared drawing's ink, and for
        the shared drawing's ink having none of its own within as many pixels, and
        for ink in the narrow gaps the shared drawing leaves between its strokes.
        Strokes can move and change shape, but not appear or vanish: the specimen's
        E cannot lend its middle arm to F and L, nor can an h lose its ascender.

        recognize guards them more loosely, by what they are rather than how the
        shared decoder draws them (see recognize.py): each step recognize_n of them
        are drawn and a glyph classifier, shown each a few jittered ways, must still
        read each as its own character with at least recognize_threshold
        confidence (or as much as it reads the shared drawing, if less).  With a
        low keep, that lets the specimen's quirks spread to letters it lacks for as
        long as they stay legible.

        reach keeps the ascenders and descenders of the glyphs the specimen lacks: each
        must reach at least half as far beyond the x-height (above) or the baseline (below)
        as the shared decoder draws it, at keep_z.  Its shape is otherwise free, and a
        short ascender may spread from the specimen, but a q cannot lose its descender to
        the specimen's a (Ray Guns), as it can with keep off.

        whole keeps the glyphs the specimen lacks in one piece where the shared decoder
        draws them so: when the fit draws a glyph in pieces that the shared decoder's
        drawing, at keep_z, joins with at least half ink, it is asked for ink along the
        shortest way between them through that drawing.  A Q's tail cannot come loose as a
        blob under the bowl (Times Semi Bold), nor a v's foot; an i's dot, a colon or the
        bars of = are drawn apart by the shared decoder too and are left alone.

        rotate lends the specimen's b, d, n and 6, turned through 180 degrees, to the q,
        p, u and 9 it lacks (and back), as far and where the shared decoder's own
        drawings of the pair say this design keeps to that symmetry (symmetry.py).
        """
        from .train import recon_loss
        if holdout is None:
            holdout = np.zeros_like(mask)
        slots = torch.from_numpy(self.slots_for(z, glyphs, mask & ~holdout)).to(self.dev)
        dec = self.model.dec
        names = [n for n, _ in dec.named_parameters()
                 if scope == "all" or any(k in "." + n for k in self.STYLE_PARAMS)]
        params = dict(dec.named_parameters())
        for n, p in params.items():
            p.requires_grad_(n in names)
        init = {n: params[n].detach().clone() for n in names}
        zt = torch.tensor(np.asarray(z, np.float32), device=self.dev, requires_grad=True)
        opt = torch.optim.Adam([{"params": [params[n] for n in names], "lr": lr},
                                {"params": [zt], "lr": lr * 10}])
        train, held = mask & ~holdout, mask & holdout
        g = torch.from_numpy(glyphs).float().to(self.dev)
        tr = torch.from_numpy(np.flatnonzero(train)).to(self.dev)
        ho = torch.from_numpy(np.flatnonzero(held)).to(self.dev)
        emb = self.model.glyph_emb_dec
        unseen = torch.from_numpy(np.flatnonzero(~train)).to(self.dev)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        tol = max(1, self.res // 20)         # how far ink may move from the shared drawing
        # the shared decoder's drawing of each unseen glyph, made once, at the encoder's
        # z: refining and finetuning fit z to the specimen alone, and a caps-only
        # specimen's fitted z can be one where the shared decoder draws lowercase
        # badly (h without its ascender), which the limits below would then enforce
        if keep and len(unseen):
            with torch.no_grad():
                zk = zt.detach() if keep_z is None else torch.tensor(
                    np.asarray(keep_z, np.float32), device=self.dev)
                pb_full = torch.sigmoid(dec(zk.expand(len(slots), -1), emb(slots)))
                pb_all = pb_full[unseen]
                # generous all-or-nothing limits, the same both ways, so that inside them
                # the specimen's style is free and nothing is pulled halfway (which
                # blurs): ink may go anywhere within tol of what the shared decoder draws
                # even faintly (= ~ _ are often drawn below 50%), and wherever it draws
                # surely there must be ink within tol (strokes may move, not vanish; a
                # stroke much fainter than the rest, such as a foot it hedges about, is
                # not required)
                near_all = (F.max_pool2d(pb_all, 2 * tol + 1, 1, tol) > 0.1).float()
                # "surely" relative to the glyph's own darkest ink: = ~ _ and a hedged J
                # are drawn faint all over, and their strokes are still required
                rel = pb_all / pb_all.amax((1, 2, 3), keepdim=True).clamp(min=0.2)
                sure_all = (rel > keep_sure).float()
                # but not into the narrow gaps between its strokes (apertures of e and
                # s, small counters, the crotch of y): those are within tol of ink on
                # both sides, so "near", yet ink there closes the letter up.  They are
                # what a closing of the sure ink fills where the drawing is faint
                # (often blurry there rather than empty; a hedged stroke between two
                # sure ones, drawn at 30-50%, stays allowed though not required).
                closed = -F.max_pool2d(-F.max_pool2d(sure_all, 2 * tol + 1, 1, tol), 2 * tol + 1, 1, tol)
                near_all = near_all * (1 - closed * (rel < min(0.3, keep_sure)).float())
                # a glyph drawn almost the same as another (Q and O, l and I) is told
                # apart from it by ink the shared decoder may draw only faintly, such
                # as Q's tail; that ink is required too, though other faint strokes
                # (a hedged foot on r) are not
                full = (pb_full > 0.5).flatten(1).float()
                inter = full @ full.T
                iou = inter / (full.sum(1)[:, None] + full.sum(1)[None] - inter).clamp(min=1)
                iou.fill_diagonal_(-1)
                best, twin = iou[unseen].max(1)
                apart = ((pb_all - pb_full[twin] > 0.2) & (pb_all > 0.1)).float() \
                    * (best > 0.85).float()[:, None, None, None]
                sure_all = torch.maximum(sure_all, apart)
                near_all = torch.maximum(near_all, apart)

        rec = None
        if recognize and len(unseen):
            from .recognize import load as load_recognizer, views
            rec = load_recognizer(self.path, self.dev)
            if rec is None:
                sys.exit(f"--recognize needs {self.path}/recognizer.pt: python -m fontspace.recognize build/train --run {self.path}")
            from .recognize import SLOT_CHAR
            char_of = torch.from_numpy(SLOT_CHAR).to(self.dev)
            with torch.no_grad():
                zk = zt.detach() if keep_z is None else torch.tensor(
                    np.asarray(keep_z, np.float32), device=self.dev)
                ref = torch.sigmoid(dec(zk.expand(len(unseen), -1), emb(slots[unseen])))
                lp_ref = rec(ref).gather(1, char_of[slots[unseen]][:, None])[:, 0]
                # ask no more than the shared drawing achieves (l, I, | look alike in many fonts)
                need_all = torch.minimum(lp_ref, torch.tensor(float(np.log(recognize_threshold)), device=self.dev))
                # the classifier is not hurt by marks well away from a letter's strokes (it
                # is trained to ignore noise), so the decoder can satisfy it cheaply with
                # them: a bar far above a capital says "tall, so not lowercase".  Ink is
                # not allowed well away from anything the shared decoder draws, even
                # faintly (twice keep's distance, so strokes may still curl, lean and
                # change shape)
                far_all = 1 - (F.max_pool2d(ref, 4 * tol + 1, 1, 2 * tol) > 0.1).float()
                print(f"  recognize: shared drawings read at {lp_ref.exp().mean().item():.2f} on average; "
                      f"{(lp_ref.exp() < 0.5).sum().item()} below 0.5", file=sys.stderr)

        if reach and len(unseen):
            from .layout import BASELINE_FRAC
            with torch.no_grad():
                zk = zt.detach() if keep_z is None else torch.tensor(
                    np.asarray(keep_z, np.float32), device=self.dev)
                pr = torch.sigmoid(dec(zk.expand(len(slots), -1), emb(slots)))[:, 0].cpu().numpy()
            base = BASELINE_FRAC * self.res
            sure = lambda p: p > 0.5 * max(p.max(), 0.2)
            xs = np.flatnonzero(sure(pr[CHAR_INDEX["x"]]).any(1))
            xh = xs[0] if len(xs) else base - 0.35 * self.res
            r_idx, r_up, r_down = [], [], []
            for i in unseen.tolist():
                rows = np.flatnonzero(sure(pr[i]).any(1))
                if not len(rows):
                    continue
                up = xh - 0.5 * (xh - rows[0]) if rows[0] < xh - 2 * tol else -1
                down = base + 0.5 * (rows[-1] + 1 - base) if rows[-1] + 1 > base + 2 * tol else -1
                if up >= 0 or down >= 0:
                    r_idx.append(i); r_up.append(up); r_down.append(down)
            reach_ok = bool(r_idx)
            if reach_ok:
                r_idx = torch.tensor(r_idx, device=self.dev)
                rr = torch.arange(self.res, device=self.dev, dtype=torch.float32)
                # rows a glyph's ink must reach into; none where it has no ascender (descender)
                f32 = lambda v: torch.tensor(np.asarray(v, np.float32), device=self.dev)   # MPS has no float64
                r_upm = (rr[None] <= f32(r_up)[:, None]).float()
                r_dnm = (rr[None] >= f32(r_down)[:, None]).float() * (f32(r_down) >= 0).float()[:, None]
                print(f"  reach: {len(r_idx)} glyphs keep their ascenders or descenders", file=sys.stderr)

        if whole and len(unseen):
            from scipy import ndimage
            with torch.no_grad():
                zk = zt.detach() if keep_z is None else torch.tensor(
                    np.asarray(keep_z, np.float32), device=self.dev)
                w_solid = (torch.sigmoid(dec(zk.expand(len(unseen), -1), emb(slots[unseen])))[:, 0]
                           > 0.5).cpu().numpy()
            # the closed counters of each letter and figure (an O's, an e's eye):
            # background not reached from the edge, of a few pixels at least.  Not a 4's
            # (many are open at the top) nor a symbol's: a $ whose bar does not cross
            # its S, or an @ with an open tail, are designs, not breaks
            char_of_idx = {i: c for c, i in CHAR_INDEX.items()}
            w_holes = []
            for u, sd in zip(unseen.tolist(), w_solid):
                if not char_of_idx[u].isalnum() or char_of_idx[u] == "4":
                    w_holes.append([])
                    continue
                bl, nb = ndimage.label(~sd)
                edge = set(np.unique(np.concatenate([bl[0], bl[-1], bl[:, 0], bl[:, -1]]))) - {0}
                w_holes.append([bl == b for b in range(1, nb + 1)
                                if b not in edge and (bl == b).sum() >= max(3, self.res ** 2 // 500)])
            w_stats = [0, 0]        # pieces joined or counters closed, glyph drawings checked
            w_pos = {g: k for k, g in enumerate(unseen.tolist())}

            def closed(ink, k):
                """Whether a drawing keeps closed every counter that unseen[k]'s shared drawing does."""
                bl, _ = ndimage.label(~ink, ndimage.generate_binary_structure(2, 1))
                outer = np.unique(np.concatenate([bl[0], bl[-1], bl[:, 0], bl[:, -1]]))
                return not any(np.isin(bl[h & ~ink], outer[outer > 0]).any() for h in w_holes[k])

        hint, cont = [], []
        if rotate and len(unseen):
            from .symmetry import hints
            with torch.no_grad():
                zk = zt.detach() if keep_z is None else torch.tensor(
                    np.asarray(keep_z, np.float32), device=self.dev)
                ref_all = torch.sigmoid(dec(zk.expand(len(slots), -1), emb(slots)))[:, 0].cpu().numpy()
            chars = {c: i for c, i in CHAR_INDEX.items()}
            hs = hints(ref_all, glyphs, {c for c, i in chars.items() if train[i]},
                       {c for c, i in chars.items() if not train[i]}, tol=tol)
            if hs:
                print("  related: " + ", ".join(f"{d} (trust {t:.2f})" for _, _, _, t, d in hs), file=sys.stderr)
            hint = [h for h in hs if h[3] > 0]
            if hint:
                h_idx = torch.tensor([h[0] for h in hint], device=self.dev)
                h_img = torch.from_numpy(np.stack([h[1] for h in hint]))[:, None].to(self.dev)
                h_w = torch.from_numpy(np.stack([h[2] for h in hint]))[:, None].to(self.dev)
                h_t = torch.tensor([h[3] for h in hint], device=self.dev)
            from .symmetry import contains
            cs = contains(ref_all, {c for c, i in chars.items() if train[i]},
                          {c for c, i in chars.items() if not train[i]})
            if cs:
                print("  related: " + ", ".join(f"{d} (trust {t:.2f})" for *_, t, d in cs), file=sys.stderr)
            cont = [c for c in cs if c[3] > 0]
            if cont:
                c_dst = torch.tensor([c[0] for c in cont], device=self.dev)
                c_src = torch.tensor([c[1] for c in cont], device=self.dev)
                c_seen = torch.from_numpy(train[[c[1] for c in cont]]).to(self.dev)[:, None, None, None]
                # an O the specimen lacks: the finetuned decoder's own, drawn once the fit
                # has had CONTAIN_FROM steps to take on the specimen's style, and then held
                # fixed (c_snap).  Not as it goes: Q and O share most of the decoder, so
                # pulling the Q to the O moved the O too, and the two chased each other
                # into a broken ring (Strand).  Nor the shared decoder's, at the starting
                # z: a sans O there, and Karnak's slab Q, pulled between it and the round
                # O the fit drew, came out pinched.
                c_snap = [None]
                c_frac = torch.tensor([c[2] for c in cont], device=self.dev)
                c_t = torch.tensor([c[3] for c in cont], device=self.dev)
                # below the cut, where the Q's tail goes: near where the shared decoder
                # draws its Q, even faintly, but not its O; the tail can change shape
                # there but not swell into a blob under the bowl (Karnak)
                from scipy import ndimage
                sd = ref_all[[c[0] for c in cont]] > 0.25
                so = ref_all[[c[1] for c in cont]] > 0.5
                tail = sd & ~np.stack([ndimage.maximum_filter(m, 2 * tol - 1) for m in so])
                c_tail = torch.from_numpy(np.stack([ndimage.maximum_filter(m, 2 * tol - 1) for m in tail])
                                          .astype(np.float32))[:, None].to(self.dev)
                hint = hint or [None]       # turns the term on

        def rotate_loss():
            # the decoder learns the hinted letters; the font's z, which every letter is
            # drawn from, is left to the specimen's own glyphs
            loss = 0.0
            if hint[0] is not None:
                lg = dec(zt.detach().expand(len(h_idx), -1), emb(slots[h_idx]))
                bce = F.binary_cross_entropy_with_logits(lg, h_img, reduction="none") * h_w
                loss = (bce.flatten(1).sum(1) * h_t).mean()
            if cont:
                loss = loss + contain_loss()
            return loss

        def contain_loss():
            # a Q drawn round the font's O: above the cut it is drawn as the O is; below
            # it, wherever the O has ink the Q has some within a pixel, and none away
            # from both the O's and the shared decoder's Q tail (c_tail).  Within a
            # pixel let the bowl thicken on both sides, and the fit made the Q heavier
            # than its O (Karnak).  The O is the specimen's, or else the fit's own
            zd = zt.detach()
            snap = c_snap[0] if c_snap[0] is not None else torch.zeros_like(g[c_src][:, None])
            src = torch.where(c_seen, g[c_src][:, None], snap)
            on = (c_seen.flatten() | (c_snap[0] is not None)).float()
            lg = dec(zd.expand(len(c_dst), -1), emb(slots[c_dst]))
            r = max(1, self.res // 64)
            si = (src > 0.5).float()
            near = F.max_pool2d(si, 2 * r + 1, 1, r)
            rows = torch.arange(self.res, device=self.dev, dtype=torch.float32)
            inked = si.amax(-1)[:, 0] > 0                    # (n, rows)
            top = torch.where(inked, rows, float(self.res)).amin(1)
            bot = torch.where(inked, rows, -1.0).amax(1)
            above = (rows[None] < top[:, None] + c_frac[:, None] * (bot - top)[:, None]).float()
            need = F.binary_cross_entropy_with_logits(F.max_pool2d(lg, 2 * r + 1, 1, r),
                                                      torch.ones_like(lg), reduction="none") * si
            ab = above[:, None, :, None]
            same = F.binary_cross_entropy_with_logits(lg, src.clamp(0, 1), reduction="none") * ab
            stray = F.binary_cross_entropy_with_logits(lg, torch.zeros_like(lg), reduction="none") \
                * (1 - near) * (1 - ab) * (1 - c_tail)
            return ((same + (need + stray) * (1 - ab)).flatten(1).sum(1) * c_t * on).mean()

        def recognize_loss():
            k = torch.randperm(len(unseen), generator=rng)[:recognize_n].to(self.dev)
            pick = unseen[k]
            lg = dec(zt.expand(len(pick), -1), emb(slots[pick]))
            x = torch.sigmoid(lg)
            stray = (F.binary_cross_entropy_with_logits(lg, torch.zeros_like(lg), reduction="none")
                     * far_all[k]).flatten(1).sum(1).mean()
            nv = 4
            lp = rec(views(x, nv)).view(nv, len(pick), -1)
            lp = lp.gather(2, char_of[slots[pick]].view(1, -1, 1).expand(nv, -1, 1))[..., 0]
            # every view must read right, not just their average
            return F.relu(need_all[k][None] - lp).mean() * len(pick), stray

        def recognized():
            with torch.no_grad():
                x = torch.sigmoid(dec(zt.detach().expand(len(unseen), -1), emb(slots[unseen])))
                p = rec(x).gather(1, char_of[slots[unseen]][:, None])[:, 0].exp()
            return p

        def reach_loss():
            k = torch.randperm(len(r_idx), generator=rng)[:reach_n].to(self.dev)
            lg = dec(zt.expand(len(k), -1), emb(slots[r_idx[k]]))[:, 0]
            rowmax = lg.amax(2)                                   # the most ink in each row
            loss = 0.0
            for m in (r_upm[k], r_dnm[k]):
                has = m.sum(1) > 0
                if has.any():
                    # the farthest-reaching ink within the required rows (the max keeps the
                    # gradient on the pixel that would supply it)
                    far = (rowmax - 1e4 * (1 - m)).amax(1)
                    loss = loss + (F.binary_cross_entropy_with_logits(
                        far, torch.ones_like(far), reduction="none") * has.float()).sum() / len(k)
            return loss

        def geodesic(a, road, conn):
            """Steps from `a` to each pixel of `road`, moving through `road`."""
            dist = np.full(a.shape, np.inf, np.float32)
            dist[a] = 0
            front, t = a, 0
            while front.any():
                t += 1
                front = ndimage.binary_dilation(front, conn) & road & ~np.isfinite(dist)
                dist[front] = t
            return dist

        def whole_loss():
            k = torch.randperm(len(unseen), generator=rng)[:whole_n]
            lg = dec(zt.expand(len(k), -1), emb(slots[unseen[k.to(self.dev)]]))[:, 0]
            eight = np.ones((3, 3), bool)
            four = ndimage.generate_binary_structure(2, 1)
            want = np.zeros(lg.shape, np.float32)
            ink = (lg.detach() > 0).cpu().numpy()
            for j, u in enumerate(k.tolist()):
                lab, n = ndimage.label(ink[j], eight)
                sz = np.bincount(lab.ravel())[1:]
                big = 1 + int(sz.argmax()) if n else 0
                main = lab == big
                for q in range(1, n + 1):
                    if q == big or sz[q - 1] < 3:      # specks are left to keep and recognize
                        continue
                    piece = lab == q
                    road = w_solid[u] | main | piece
                    rl, _ = ndimage.label(road, eight)
                    if rl[main][0] != rl[piece][0]:
                        continue        # drawn apart by the shared decoder too
                    # the shortest ways between them through the shared drawing are
                    # where the distances from each end sum to their least
                    tot = geodesic(main, road, eight) + geodesic(piece, road, eight)
                    way = (tot <= tot.min() + 1) & ~main & ~piece
                    want[j] = np.maximum(want[j], ndimage.binary_dilation(way, eight))
                    w_stats[0] += 1
                # a counter the shared drawing closes that this one lets out to the edge:
                # ink where the shortest way out crosses the shared drawing's stroke
                if not w_holes[u]:
                    continue
                bg = ~ink[j]
                bl, _ = ndimage.label(bg, four)
                outer = np.unique(np.concatenate([bl[0], bl[-1], bl[:, 0], bl[:, -1]]))
                out = None
                for h in w_holes[u]:
                    inside = h & bg
                    if not np.isin(bl[inside], outer[outer > 0]).any():
                        continue        # still closed
                    if out is None:
                        edge = np.zeros_like(bg)
                        edge[[0, -1]] = edge[:, [0, -1]] = True
                        out = geodesic(edge & bg, bg, four)
                    tot = geodesic(inside, bg, four) + out
                    gap = (tot <= tot.min() + 1) & w_solid[u]
                    want[j] = np.maximum(want[j], ndimage.binary_dilation(gap, eight))
                    w_stats[0] += 1
            w_stats[1] += len(k)
            if not want.any():
                return lg.sum() * 0
            w = torch.from_numpy(want).to(self.dev)
            return (F.binary_cross_entropy_with_logits(lg, torch.ones_like(lg), reduction="none")
                    * w).flatten(1).sum(1).mean()

        def keep_loss():
            k = torch.randperm(len(unseen), generator=rng)[:keep_n].to(self.dev)
            pick, near, sure = unseen[k], near_all[k], sure_all[k]
            lg = dec(zt.expand(len(pick), -1), emb(slots[pick]))
            stray = F.binary_cross_entropy_with_logits(lg, torch.zeros_like(lg), reduction="none") * (1 - near)
            # the most ink within tol of each pixel (max-pooling the logits keeps the
            # gradient on the pixel that would supply it)
            nearby = F.max_pool2d(lg, 2 * tol + 1, 1, tol)
            gap = F.binary_cross_entropy_with_logits(nearby, torch.ones_like(lg), reduction="none") * sure
            return (stray + gap).flatten(1).sum(1).mean()

        def err(ids):
            with torch.no_grad():
                lg = dec(zt.detach().expand(len(ids), -1), emb(slots[ids]))
                return F.binary_cross_entropy_with_logits(lg[:, 0], g[ids], reduction="none").flatten(1).sum(1).mean().item()

        def report(i):
            msg = f"  finetune {i}: trained glyphs {err(tr):.1f}/glyph"
            if len(ho):
                msg += f", held-out glyphs {err(ho):.1f}/glyph"
            if rec is not None:
                p = recognized()
                msg += f", unseen read right {p.mean().item():.2f} (worst {p.min().item():.2f})"
            if whole and len(unseen) and w_stats[1]:
                msg += f", whole: {w_stats[0]} loose pieces or open counters in {w_stats[1]} drawings"
                w_stats[:] = [0, 0]
            print(msg, file=sys.stderr)

        report(0)
        hist = {}
        train_params = [params[n] for n in names] + [zt]
        gnorm = 0.0
        last = steps if steps is not None else max_steps
        for i in range(1, last + 1):
            lg = dec(zt.expand(len(tr), -1), emb(slots[tr]))
            loss = recon_loss(lg, g[tr][:, None], 1.0).mean()
            loss = loss + anchor * sum((params[n] - init[n]).pow(2).sum() for n in names) \
                + 0.5 * zt.pow(2).sum() / N_GLYPHS
            if keep and len(unseen):
                loss = loss + keep * keep_loss()
            if reach and len(unseen) and reach_ok:
                loss = loss + reach * reach_loss()
            if whole and len(unseen):
                loss = loss + whole * whole_loss()
            if hint:
                loss = loss + rotate * rotate_loss()
            if rec is not None:
                rl, stray = recognize_loss()
                loss = loss + recognize * (self.RECOGNIZE_SCALE * rl + stray)
            opt.zero_grad()
            loss.backward()
            if rec is not None:
                # the recognition term is zero while every glyph reads right, then jumps
                # when one dips below the threshold; Adam, used to the small gradients of
                # a fit that has nearly settled, would take a huge step and wreck the
                # decoder.  Limit each step's gradient to a few times its recent size.
                gn = torch.nn.utils.clip_grad_norm_(train_params, 3 * gnorm if gnorm else float("inf"))
                gnorm = 0.9 * gnorm + 0.1 * min(gn.item(), 3 * gnorm) if gnorm else gn.item()
            opt.step()
            if cont and c_snap[0] is None and i >= self.CONTAIN_FROM:
                with torch.no_grad():
                    snap = torch.sigmoid(dec(zt.detach().expand(len(c_src), -1), emb(slots[c_src])))
                # with whole on, not while an O the specimen lacks is still broken open
                # (its counter is mended later, but the Q would keep the break); for at
                # most another CONTAIN_FROM steps
                if not (whole and len(unseen)) or i >= 2 * self.CONTAIN_FROM or all(
                        closed(snap[j, 0].cpu().numpy() > 0.5, w_pos[s])
                        for j, s in enumerate(c_src.tolist()) if s in w_pos):
                    c_snap[0] = snap
                    if not c_seen.all():
                        print(f"  finetune {i}: the fit's own O (C) drawn for the Q (G) to go round",
                              file=sys.stderr)
            if steps is None and i % self.STOP_EVERY == 0:
                hist[i] = err(tr)
                if self.converged(hist, i) and not (cont and c_snap[0] is None):
                    print(f"  finetune {i}: trained glyphs {hist[i]:.1f}/glyph (settled)", file=sys.stderr)
                    break
            if i % 100 == 0 or i == last:
                report(i)
        for p in dec.parameters():
            p.requires_grad_(False)
        return zt.detach().cpu().numpy(), {n: params[n].detach().cpu() for n in names}

    def apply_decoder(self, state):
        sd = self.model.dec.state_dict()
        sd.update({k: v.to(self.dev) for k, v in state.items()})
        self.model.dec.load_state_dict(sd)

    @torch.no_grad()
    def decode(self, z, cell=SPECIMEN_CELL, sharpen=None, forms=None):
        """Full font as ink coverage [N_GLYPHS, cell, cell].

        Logits are upsampled before the sigmoid, which gives clean edges at a
        higher resolution than the model's own; sharpen > 1 makes edges harder.
        forms: which form of each variable character (default: choose_forms).
        """
        zt = torch.from_numpy(np.asarray(z, np.float32)).to(self.dev)
        if forms is None:
            forms = self.choose_forms(z)[0]
        gids = torch.from_numpy(char_slots(forms)).to(self.dev)
        if self.diff:
            return self._decode_diffusion(zt, gids, cell, sharpen)
        logits = self.model.decode(zt.expand(len(gids), -1), gids)
        if cell != self.res:
            logits = F.interpolate(logits, size=(cell, cell), mode="bicubic", align_corners=False)
        return torch.sigmoid(logits * (sharpen or 1.0))[:, 0].cpu().numpy()

    @torch.no_grad()
    def _decode_diffusion(self, zt, gids, cell, sharpen):
        from .diffusion import firm, most_typical, sample, vae_coarse
        net, d = self.diff["net"], self.diff
        res = net.cfg["res"]
        z = zt.expand(len(gids), -1)
        coarse = vae_coarse(self.model, z, gids, res)
        soft = (coarse + 1) / 2
        if d["blander"]:
            z = self.toward_average(z)
            coarse = vae_coarse(self.model, z, gids, res)
        # a finetuned font's z is fitted along with its decoder and can end far from any
        # font the renderer was trained on (twice the usual length): the renderer then
        # takes its style from the font's z before finetuning, and its layout from the
        # finetuned decoder's glyphs
        if self.style_z is not None and not getattr(self, "own_z", False):
            z = torch.from_numpy(np.asarray(self.style_z, np.float32)).to(self.dev).expand(len(gids), -1)
        hint = self.specimen_hint(gids if d["only"] is None else gids[d["only"]], res)
        fitted = getattr(self, "_ft_applied", None) not in (None, "(blend)")
        # the matcher's first guess (its hint's last channel) already has the specimen's
        # details where the shared decoder's glyph does not; a finetuned decoder has its own
        begin = hint[:, -1:] if hint is not None and not fitted else None
        only = d["only"]
        if only is not None:        # --only: the hints were worked out for these alone
            z, gids, coarse = z[only], gids[only], coarse[only]
        start = self.diffusion_start()
        torch.manual_seed(d["seed"])   # same seed -> same noise, so edits/interpolations stay comparable
        draws = d["draws"] or (1 if hint is None else 5)
        # shown the specimen's letters, the renderer's first step is its best (README); without
        # them, or starting from a finetuned decoder's glyphs, one step is only a blur
        steps = d["steps"] or (1 if hint is not None and start == 1 else 25)
        x = torch.stack([
            sample(net, z, gids, coarse, steps=steps, guidance=d["guidance"],
                   start=start, hint=hint, begin=begin, progress=progress_line(i, draws))
            for i in range(draws)])
        best = most_typical(x)
        x = x.flatten(0, 1)[:, None]
        if cell != res:
            soft = F.interpolate(soft, size=(cell, cell), mode="bicubic", align_corners=False)
            x = F.interpolate(x, size=(cell, cell), mode="bicubic", align_corners=False).clamp(0, 1)
        if sharpen is None and hint is not None and steps == 1:
            x = firm(x[:, 0])[:, None]
            best = most_typical(x.view(draws, len(gids), cell, cell))
        elif sharpen not in (None, 1.0):   # steepen the edge profile around 50% ink
            x = torch.sigmoid((x - 0.5) * 8 * sharpen)
        x = x[:, 0].cpu().numpy()
        if hint is not None and not d["as_drawn"]:
            real, shown = self.specimen
            real = F.interpolate(torch.from_numpy(real).float()[:, None], size=(cell, cell), mode="bicubic",
                                 align_corners=False)[:, 0].clamp(0, 1).numpy()
            plumb = Plumb(soft[:, 0].cpu().numpy(), real, shown)
            x = np.stack([plumb.straighten(i % len(gids) if only is None else only[i % len(gids)], g)
                          for i, g in enumerate(x)]).astype(np.float32)
        # every drawing [N, glyphs, cell, cell], and which of each glyph's was kept
        self.drawings = x.reshape(draws, len(gids), cell, cell), best.cpu().numpy()
        kept = self.drawings[0][self.drawings[1], np.arange(len(gids))]
        if only is None:
            return kept
        glyphs = np.zeros((N_GLYPHS, cell, cell), np.float32)
        glyphs[only] = kept
        return glyphs

    def toward_average(self, z):
        """--blander: z moved that part of the way to the average font.  The shared decoder's
        glyphs then have less of the font in them, both those to draw and those the specimen's
        letters are compared with, so more of it has to come from the letters themselves."""
        part = self.diff["blander"]
        if not part:
            return z
        return z + part * (torch.from_numpy(space_centre(self)).to(z) - z)

    def specimen_hint(self, gids, res):
        """What the specimen's own letters say about the glyphs to draw (reference.py), or
        None if the renderer takes no references or the font has no specimen (a library
        font, a mix, an edit).  Both sides of the comparison are the shared decoder's
        drawings at the encoder's z, as in training: a fine-tuned decoder already draws
        the shown letters as they are, and would show nothing peculiar about them."""
        net = self.diff["net"]
        if not net.cfg.get("refs") or self.specimen is None or not self.specimen[1].any():
            return None
        from .diffusion import vae_coarse
        from .train_diffusion import ref_inputs
        glyphs, mask = self.specimen
        at = lambda r: torch.from_numpy(resize_glyphs(glyphs, r)).float().to(self.dev)[None]
        ref = torch.from_numpy(np.flatnonzero(mask))[None].to(self.dev)
        fitted = {k: v.detach().clone() for k, v in self.model.dec.state_dict().items()}
        self.model.dec.load_state_dict(self.base_dec)
        try:
            mu, _ = self.model.encode(at(self.res), torch.from_numpy(mask)[None].to(self.dev))
            mu = self.toward_average(mu)
            none = torch.full((1, len(VARIANT_CHARS)), -1, device=self.dev)      # forms: whichever is closest
            shown = ref_inputs(self.model, mu, at(res), ref, none, res)
            coarse = (vae_coarse(self.model, mu.expand(len(gids), -1), gids, res)[:, 0] + 1) / 2
            # a few letters at a time: each is compared with every shown one
            return torch.cat([net.matcher(c[None], *shown)[0] for c in coarse.split(16)])
        finally:
            self.model.dec.load_state_dict(fitted)

    def diffusion_start(self):
        """--diffusion-from, or by default 0.4 for a finetuned decoder (its glyphs are the
        best evidence of the font, and the renderer redraws away what z alone does not
        imply) and pure noise otherwise: starting part-way from a blurry drawing (the shared
        decoder's, or the reference matcher's guess) breaks its edges into square steps."""
        start = self.diff["start"]
        if start is None:
            start = 0.4 if getattr(self, "_ft_applied", None) not in (None, "(blend)") else 1.0
        return start

    def lookup(self, name):
        if self.library is None:
            sys.exit("this run has no library.npz (it is written at the end of training)")
        labels = list(self.library["labels"])
        hits = [i for i, l in enumerate(labels) if l.lower() == name.lower()] or \
               [i for i, l in enumerate(labels) if name.lower() in l.lower()]
        if not hits:
            sys.exit(f"no library font matches {name!r}")
        if len(hits) > 1:
            print(f"{name!r} matches {len(hits)} styles, using {labels[hits[0]]!r}", file=sys.stderr)
        return self.library["z"][hits[0]]


def resize_glyphs(glyphs, res):
    """[N, r, r] ink -> [N, res, res], as slice_specimen scales cells down."""
    if glyphs.shape[-1] == res:
        return np.asarray(glyphs, np.float32)
    return np.stack([np.asarray(Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8)).resize(
        (res, res), Image.BOX if g.shape[-1] > res else Image.BICUBIC), np.float32) / 255 for g in glyphs])


def shown_info(path, mask, evened=None):
    """What encode and finetune save of a specimen, so that decode can show the letters
    themselves to a renderer with references: the characters used, and their glyphs
    (evened: as brought to one scale)."""
    glyphs = slice_specimen(Image.open(path), SPECIMEN_CELL)[0] if evened is None else evened
    chars = np.flatnonzero(mask)
    return chars, (glyphs[chars] * 255).round().astype(np.uint8)


def specimen_of(spec):
    """(glyphs, mask) of the specimen an embedding, fine-tuned font or image comes from, or None."""
    if spec.startswith("lib:"):
        return None
    if not spec.endswith((".npz", ".pt")):
        return slice_specimen(Image.open(spec), SPECIMEN_CELL)
    f = np.load(spec) if spec.endswith(".npz") else torch.load(spec, map_location="cpu")
    if "shown_glyphs" not in f:
        return None
    chars, cells = np.asarray(f["shown_chars"]), np.asarray(f["shown_glyphs"])
    glyphs = np.zeros((N_GLYPHS,) + cells.shape[1:], np.float32)
    mask = np.zeros(N_GLYPHS, bool)
    glyphs[chars], mask[chars] = cells / 255.0, True
    return glyphs, mask


def load_embedding(run, spec, chars=None, refine=0, adjust=None, even=False):
    """Accepts .npz embedding, lib:NAME, or a canonical specimen image.
    even: bring the image's letters to one scale first, and keep them in run.evened."""
    if spec.startswith("lib:"):
        return run.lookup(spec[4:])
    if spec.endswith(".npz"):
        f = np.load(spec)
        if "forms" in f.files:
            run.form_override = observed_forms(f["forms"])
        return f["z"]
    if spec.endswith(".pt"):   # fine-tuned font: z plus its own decoder layers
        ft = torch.load(spec, map_location="cpu")
        if "forms" in ft:
            run.form_override = observed_forms(ft["forms"])
        if getattr(run, "_ft_applied", None) not in (None, spec):
            print(f"note: decoding with the fine-tuned decoder of {run._ft_applied}, not {spec}", file=sys.stderr)
        else:
            run.apply_decoder(ft["decoder"])
            run._ft_applied = spec
            if "z_style" in ft:
                run.style_z = ft["z_style"].numpy()
            elif str(ft.get("source", "")).endswith(".png") and os.path.exists(ft["source"]):
                # made before z_style was saved: the encoder's z of its specimen
                sg, sm = slice_specimen(Image.open(ft["source"]), run.res)
                for c in ft.get("holdout", "") or "":
                    if c in CHAR_INDEX:
                        sm[CHAR_INDEX[c]] = False
                run.style_z = run.encode(sg, sm)[0]
        return ft["z"].numpy()
    glyphs, mask = slice_specimen(Image.open(spec), run.res)
    if chars:
        keep = np.zeros(N_GLYPHS, bool)
        for c in chars:
            if c in CHAR_INDEX:
                keep[CHAR_INDEX[c]] = True
        mask &= keep
    if not mask.any():
        sys.exit(f"{spec}: no usable glyphs")
    if even:
        run.evened = run.even_out(slice_specimen(Image.open(spec), SPECIMEN_CELL)[0], mask)
        glyphs = resize_glyphs(run.evened, run.res)
    z = run.encode(glyphs, mask)[0]
    if adjust is not None:      # e.g. --match, before refining (which fits the shown glyphs only)
        z = adjust(z, glyphs, mask)
    if refine != 0:             # None: until it settles
        z = run.refine(z, glyphs, mask, steps=refine)
    run.form_override = run.match_forms(z, glyphs, mask)
    return z


def observed_forms(forms):
    """Stored forms (one per variable character, -1 where the specimen had none)
    -> {variant index: form}."""
    return {k: int(v) for k, v in enumerate(np.asarray(forms).ravel()) if v >= 0}


def load_font(run, spec):
    """(z, decoder state or None) without touching the run's decoder; for blending.
    A blend's a, g, J come from the model's reading of the blended z, so the
    inputs' own forms are not applied (use --form to force one)."""
    if spec.endswith(".pt"):
        ft = torch.load(spec, map_location="cpu")
        return ft["z"].numpy(), ft["decoder"]
    run._ft_applied = "(blend)"   # load_embedding must not swap decoders behind our back
    z = load_embedding(run, spec)
    run._ft_applied = None
    run.form_override = {}
    return z, None


def space_centre(run):
    """The average font: library mean if there is one, else the prior mean."""
    if run.library is not None:
        return run.library["z"].mean(0)
    return np.zeros(run.zdim, np.float32)


def combine(zs, w, centre, spherical=True):
    """Weighted combination of embeddings.

    Straight: the weighted mean, which cuts corners through the interior of the
    space towards the average font.  Spherical: directions from the average font
    are averaged on the sphere and the distance from it is the weighted mean
    distance, so the result stays as distinctive as its inputs.  For two inputs
    this is slerp (exactly, via the two-point formula).
    """
    zs = np.asarray(zs, np.float64); w = np.asarray(w, np.float64) / np.sum(w)
    if not spherical:
        return (w[:, None] * zs).sum(0).astype(np.float32)
    u = zs - centre
    r = np.linalg.norm(u, axis=1)
    dirs = u / np.maximum(r, 1e-8)[:, None]
    if len(zs) == 2:
        om = np.arccos(np.clip(dirs[0] @ dirs[1], -1, 1))
        if om > 1e-4:
            t = w[1]
            d = (np.sin((1 - t) * om) * dirs[0] + np.sin(t * om) * dirs[1]) / np.sin(om)
            return (centre + (w @ r) * d).astype(np.float32)
    d = (w[:, None] * dirs).sum(0)
    d /= max(np.linalg.norm(d), 1e-8)
    return (centre + (w @ r) * d).astype(np.float32)


def blend_decoders(run, decs, w):
    """Weighted average of fine-tuned decoder weights; inputs without one count as the shared decoder."""
    if all(d is None for d in decs):
        return None
    w = np.asarray(w, np.float64) / np.sum(w)
    keys = set().union(*(d.keys() for d in decs if d is not None))
    out = {}
    for k in keys:
        acc = 0
        for d, wi in zip(decs, w):
            v = d[k] if d is not None and k in d else run.base_dec[k]
            acc = acc + float(wi) * v.to(run.dev).float()
        out[k] = acc
    return out


def use_blend(run, state):
    sd = dict(run.base_dec)
    if state is not None:
        sd.update(state)
    run.model.dec.load_state_dict(sd)


def ghostliness(glyph):
    """Mid-grey ink away from the glyph's edges, as a share of its ink.

    A clean glyph is only grey along its anti-aliased rim; a superimposition of
    two incompatible forms (a 'g' halfway between double- and single-storey) has
    grey areas inside it.
    """
    from scipy import ndimage
    on = glyph > 0.5
    if on.sum() < 1:
        return 0.0
    rim = ndimage.binary_dilation(on, iterations=2) & ~ndimage.binary_erosion(on, iterations=2)
    return float(((glyph > 0.15) & (glyph < 0.85) & ~rim).sum() / on.sum())


def snap_ghosts(frames, threshold=0.012):
    """frames: [T, N_GLYPHS, H, W].  Replace ghosted glyphs by the nearest clean frame's glyph."""
    T = len(frames)
    out = frames.copy()
    for gi in range(frames.shape[1]):
        bad = np.array([ghostliness(frames[t, gi]) > threshold for t in range(T)])
        if not bad.any() or bad.all():
            continue
        clean = np.flatnonzero(~bad)
        for t in np.flatnonzero(bad):
            out[t, gi] = frames[clean[np.argmin(np.abs(clean - t))], gi]
    return out


def save_embedding(path, z, **info):
    np.savez(path, z=np.asarray(z, np.float32), **{k: str(v) for k, v in info.items()})
    print(f"wrote {path}", file=sys.stderr)


# ----------------------------------------------------------------------------- output
def text_image(glyphs, text, cell, gap=0.06, space=0.28):
    """Set a line of text from per-glyph cells (no spacing data: ink width + fixed gap)."""
    pieces = []
    for ch in text:
        if ch == " " or ch not in CHAR_INDEX:
            pieces.append(np.zeros((cell, int(space * cell)), np.float32))
            continue
        g = glyphs[CHAR_INDEX[ch]]
        cols = np.flatnonzero(g.max(0) > 0.2)   # ignore faint specks
        if len(cols):
            pieces.append(g[:, cols[0]:cols[-1] + 1])
        pieces.append(np.zeros((cell, int(gap * cell)), np.float32))
    a = np.concatenate([np.zeros((cell, int(gap * cell)), np.float32)] + pieces, 1)
    return Image.fromarray((255 - np.clip(a, 0, 1) * 255).astype(np.uint8))


def stack(images, pad=8):
    w = max(i.size[0] for i in images)
    h = sum(i.size[1] for i in images) + pad * (len(images) - 1)
    out = Image.new("L", (w, h), 255)
    y = 0
    for i in images:
        out.paste(i, (0, y))
        y += i.size[1] + pad
    return out


# ----------------------------------------------------------------------------- commands
def cmd_specimen(a):
    from .render import Style, list_styles, render_style
    styles = list_styles(a.font)
    if not styles:
        sys.exit("font lacks the Latin alphabet or could not be read")
    if len(styles) > 1:
        print("styles in this file (pick one with --style N):", file=sys.stderr)
        for i, x in enumerate(styles):
            print(f"  {i}: {x.label}", file=sys.stderr)
    if not 0 <= a.style < len(styles):
        sys.exit(f"--style {a.style}: the file has styles 0-{len(styles) - 1}")
    st = styles[a.style]
    coords = dict(kv.split("=") for kv in a.axis)
    if coords:
        st = Style(st.path, st.face, st.family, st.weight, st.italic, st.width,
                   {k: float(v) for k, v in coords.items()}, st.category)
    g, m = render_style(st, a.cell)
    compose_specimen(g / 255.0, m, a.cell).save(a.out)
    print(f"wrote {a.out} ({st.label}, {m.sum()} glyphs)", file=sys.stderr)


def cmd_extract(a):
    from .extract import extract
    g, m = extract(Image.open(a.image), open(a.lines, encoding="utf8").read(),
                   cap_frac=a.cap_frac, debug_path=a.debug)
    compose_specimen(g, m).save(a.out)
    print(f"wrote {a.out}", file=sys.stderr)


def cmd_encode(a, run):
    if a.even and (a.specimen.startswith("lib:") or a.specimen.endswith((".npz", ".pt"))):
        sys.exit("--even is for a specimen image")
    z = load_embedding(run, a.specimen, a.chars, a.refine,
                       adjust=lambda z, g, m: add_attrs(run, a, match_knobs(run, a, z, g, m)),
                       even=a.even)
    forms = np.full(len(VARIANT_CHARS), -1, np.int8)
    for k, v in run.form_override.items():
        forms[k] = v
    info = {}
    if not a.specimen.startswith("lib:") and not a.specimen.endswith((".npz", ".pt")):
        mask = slice_specimen(Image.open(a.specimen), run.res)[1]
        if a.chars:
            mask &= np.isin(np.arange(N_GLYPHS), [CHAR_INDEX[c] for c in a.chars if c in CHAR_INDEX])
        info["shown_chars"], info["shown_glyphs"] = shown_info(a.specimen, mask, run.evened)
    np.savez(a.out, z=np.asarray(z, np.float32), forms=forms, source=a.specimen,
             chars=a.chars or "all", refine="auto" if a.refine is None else str(a.refine), **info)
    print(f"wrote {a.out}", file=sys.stderr)


def cmd_finetune(a, run):
    glyphs, mask = slice_specimen(Image.open(a.specimen), run.res)
    holdout = np.zeros(N_GLYPHS, bool)
    for c in a.holdout or "":
        if c in CHAR_INDEX:
            holdout[CHAR_INDEX[c]] = True
    if a.chars:   # train only on these; everything else the font has is held out
        keep = np.zeros(N_GLYPHS, bool)
        for c in a.chars:
            if c in CHAR_INDEX:
                keep[CHAR_INDEX[c]] = True
        holdout |= ~keep
    z = z_enc = run.encode(glyphs, mask & ~holdout)[0]
    z = z_enc = add_attrs(run, a, match_knobs(run, a, z, glyphs, mask & ~holdout))
    if a.refine != 0:           # None (the default): until it settles
        z = run.refine(z, glyphs, mask & ~holdout, steps=a.refine)
    # the forms it is fitted in, all saved so that decoding draws the slots that were
    # trained and guarded: the specimen's own where it shows them, the others chosen
    # at the encoder's z, where keep draws its reference (a refined z can prefer a
    # form the shared decoder only half draws there)
    run.form_override = {**dict(enumerate(run.choose_forms(z_enc)[0])),
                         **run.match_forms(z, glyphs, mask & ~holdout)}
    forms = np.asarray(run.choose_forms(z)[0], np.int8)
    z, dec = run.finetune(z, glyphs, mask, holdout, a.steps, a.lr, a.scope, a.anchor, a.keep,
                          keep_z=z_enc, keep_sure=a.keep_sure,
                          recognize=a.recognize, recognize_threshold=a.recognize_threshold,
                          reach=a.reach, whole=a.whole, seed=a.seed,
                          rotate=a.rotate)
    torch.save(dict(z=torch.from_numpy(np.asarray(z, np.float32)), decoder=dec, forms=torch.from_numpy(forms),
                    z_style=torch.from_numpy(np.asarray(z_enc, np.float32)),
                    source=a.specimen, holdout=a.holdout or "",
                    **dict(zip(("shown_chars", "shown_glyphs"),
                               map(torch.from_numpy, shown_info(a.specimen, mask & ~holdout))))), a.out)
    print(f"wrote {a.out}", file=sys.stderr)


def match_knobs(run, a, z, glyphs, mask):
    """--match: move z so the characters the specimen lacks get its contrast, weight, width."""
    if not getattr(a, "match", None):
        return z
    if run.knobs is None:
        sys.exit(f"--match needs {run.path}/knobs.npz: python -m fontspace.knobs --run {run.path} --data DATA")
    from .knobs import match
    which = KNOBS if a.match == "all" else tuple(a.match.split(","))   # default contrast,weight
    bad = [k for k in which if k not in KNOBS]
    if bad:
        sys.exit(f"--match: unknown {', '.join(bad)}; known: {', '.join(KNOBS)}")
    return match(run, z, glyphs, mask, run.knobs, which)


def add_attrs(run, a, z):
    """--add NAME=AMOUNT on encode/finetune: move z along attribute directions before fitting,
    e.g. monospace=-1 to steer the glyphs the specimen lacks away from monospaced designs."""
    for kv in getattr(a, "add", None) or []:
        name, amt = kv.rsplit("=", 1) if "=" in kv else (kv, "1")
        z = z + float(amt) * _direction(run, name)
    return np.asarray(z, np.float32)


def cmd_decode(a, run):
    z = load_embedding(run, a.embedding)
    pick, probs = run.choose_forms(z)
    if run.forms_trained.any():
        print(f"forms: {describe(pick, probs)}  (model's probability of each form drawn)", file=sys.stderr)
    if run.diff and run.diff["net"].cfg.get("refs"):
        run.specimen = specimen_of(a.embedding)
        if run.specimen is None:
            print("note: no specimen saved with this font (library fonts, mixes, edits, and files from "
                  "before references have none), so it is drawn from its z alone", file=sys.stderr)
    if a.blander:
        if not 0 < a.blander <= 1:
            sys.exit("--blander: how far to go toward the average font, from 0 to 1")
        if not run.diff or run.specimen is None:
            sys.exit("--blander is for --diffusion with a renderer shown the specimen's letters: "
                     "without them there is nothing to bring the font's character back")
        if getattr(run, "_ft_applied", None) is not None:
            sys.exit("--blander is for an encoded .npz: a finetuned decoder already draws its own font")
    if a.only and not run.diff:
        sys.exit("--only is for --diffusion")
    if a.save_draws and not run.diff:
        sys.exit("--save-draws is for --diffusion: the decoder alone draws each glyph only one way")
    glyphs = run.decode(z, a.cell, a.sharpen, forms=pick)
    if a.save_draws:
        name = os.path.splitext(a.out)[0] + "-draws.png"
        drawings_sheet(*run.drawings, run.diff["only"]).save(name)
        print(f"wrote {name}", file=sys.stderr)
    if a.waist:
        glyphs = bend_waist(a, glyphs)
    img = compose_specimen(glyphs, None, a.cell)
    if a.text:
        img = stack([img] + [text_image(glyphs, t, a.cell) for t in a.text], pad=a.cell // 4)
    img.save(a.out)
    print(f"wrote {a.out}", file=sys.stderr)


def only_these(a):
    """--only: the places of its characters in CHARSET, in order, or None for all of them.
    'missing' is those the specimen does not show."""
    if not getattr(a, "only", None):
        return None
    if a.only == "missing":
        specimen = specimen_of(a.embedding)
        if specimen is None:
            sys.exit("--only missing: no specimen saved with this font; list the characters instead")
        chosen = np.flatnonzero(~np.asarray(specimen[1], bool)).tolist()
        if not chosen:
            sys.exit("--only missing: the specimen shows every character")
        return chosen
    unknown = [c for c in a.only if c not in CHAR_INDEX]
    if unknown:
        sys.exit(f"--only: not characters of the font: {' '.join(map(repr, unknown))}")
    return sorted({CHAR_INDEX[c] for c in a.only})


def drawings_sheet(draws, best, chars=None, rows=16, gap=6):
    """Every drawing of every character, to choose among: a row for each character with its
    drawings side by side, in columns of `rows` characters.  The cells are the size of the ones
    in the decoded picture, so one can be pasted there; the one it has is framed in black."""
    n, count, cell = draws.shape[:3]
    chars = range(count) if chars is None else chars
    label, step = cell // 2, cell + gap
    width = label + n * step + gap
    out = Image.new("L", (-(-count // rows) * width, min(rows, count) * step + gap), 200)
    pen, font = ImageDraw.Draw(out), ImageFont.load_default(cell // 3)
    for i in range(count):
        x, y = i // rows * width + label, i % rows * step + gap
        pen.text((x - label // 2, y + cell // 2), CHARSET[chars[i]], fill=0, font=font, anchor="mm")
        for k in range(n):
            if k == best[i]:
                pen.rectangle((x + k * step - gap, y - gap, x + k * step + cell + gap - 1, y + cell + gap - 1), fill=0)
        for k in range(n):
            ink = np.clip(draws[k, i], 0, 1)
            out.paste(Image.fromarray((255 - ink * 255).round().astype(np.uint8)), (x + k * step, y))
    return out


def bend_waist(a, glyphs):
    """--waist: bend the capitals the specimen lacks so their middle bars sit as high as
    the specimen's own E, F and H have them (waist.py)."""
    from . import waist
    spec, held = a.waist, ""
    if spec == "auto":            # the specimen the embedding or fine-tuned font came from
        if a.embedding.endswith(".pt"):
            ft = torch.load(a.embedding, map_location="cpu")
            spec, held = ft.get("source", ""), ft.get("holdout", "") or ""
        elif a.embedding.endswith(".npz"):
            f = np.load(a.embedding)
            spec = str(f["source"]) if "source" in f.files else ""
        else:
            spec = a.embedding
    if not spec or not os.path.exists(spec) or not spec.endswith(".png"):
        sys.exit(f"--waist: no specimen to measure ({spec or 'none recorded'}); give one: --waist SPEC.png")
    sg, shown = slice_specimen(Image.open(spec), a.cell)
    for c in held:
        if c in CHAR_INDEX:
            shown[CHAR_INDEX[c]] = False
    glyphs, msg = waist.apply(glyphs, shown, sg)
    print(msg, file=sys.stderr)
    return glyphs


def _direction(run, name):
    if name in run.attrs:
        return run.attrs[name]
    if run.knobs is not None and name in KNOBS:   # one unit: one standard deviation of the score
        return run.knobs["dirs"][KNOBS.index(name)]
    sys.exit(f"unknown attribute {name!r}; known: {', '.join(sorted(run.attrs))}")


def cmd_edit(a, run):
    z, dec = load_font(run, a.embedding)
    z = z.copy()
    for kv in a.add:
        name, amt = kv.rsplit("=", 1) if "=" in kv else (kv, "1")
        z += float(amt) * _direction(run, name)
    for kv in a.toward:          # move a fraction of the way towards another font
        name, amt = kv.rsplit("=", 1)
        z += float(amt) * (load_embedding(run, name) - z)
    edits = " ".join(a.add + a.toward)
    if dec is None:
        save_embedding(a.out, z, source=a.embedding, edits=edits)
        return
    out = a.out if a.out.endswith(".pt") else os.path.splitext(a.out)[0] + ".pt"
    torch.save(dict(z=torch.from_numpy(np.asarray(z, np.float32)), decoder=dec,
                    source=a.embedding, holdout="", edits=edits), out)
    print(f"wrote {out} (keeps the fine-tuned decoder)", file=sys.stderr)


def cmd_mix(a, run):
    fonts = [load_font(run, e) for e in a.embeddings]
    zs = np.stack([f[0] for f in fonts])
    w = np.array(a.weights if a.weights else [1.0] * len(zs), np.float32)
    if len(w) != len(zs):
        sys.exit("need one weight per embedding")
    z = combine(zs, w, space_centre(run), spherical=not a.straight)
    dec = blend_decoders(run, [f[1] for f in fonts], w)
    if dec is None:
        save_embedding(a.out, z, source=" ".join(a.embeddings), weights=list(w))
        return
    out = a.out if a.out.endswith(".pt") else os.path.splitext(a.out)[0] + ".pt"
    torch.save(dict(z=torch.from_numpy(z), decoder={k: v.cpu() for k, v in dec.items()},
                    source=" ".join(a.embeddings), holdout=""), out)
    print(f"wrote {out} (fine-tuned decoders blended too)", file=sys.stderr)


def cmd_interp(a, run):
    (za, da), (zb, db) = load_font(run, a.a), load_font(run, a.b)
    centre = space_centre(run)
    ts = np.linspace(0, 1, a.steps)
    frames = []
    for t in ts:
        z = combine([za, zb], [1 - t, t], centre, spherical=not a.straight)
        use_blend(run, blend_decoders(run, [da, db], [1 - t, t]))
        frames.append(run.decode(z, a.cell, a.sharpen))
    use_blend(run, None)
    frames = np.stack(frames)
    if a.snap:
        frames = snap_ghosts(frames)
    rows = [text_image(g, a.text, a.cell) for g in frames]
    stack(rows, pad=a.cell // 8).save(a.out)
    print(f"wrote {a.out}", file=sys.stderr)


def cmd_attrs(a, run):
    for k, v in sorted(run.attrs.items()):
        print(f"{k:12s} |v| = {np.linalg.norm(v):.2f}")


def cmd_library(a, run):
    for l in run.library["labels"]:
        if not a.search or a.search.lower() in l.lower():
            print(l)


def cmd_nearest(a, run):
    if run.library is None:
        sys.exit("this run has no library.npz (it is written at the end of training)")
    z = load_font(run, a.embedding)[0] if a.embedding.endswith(".pt") else load_embedding(run, a.embedding)
    lib, labels = run.library["z"], list(run.library["labels"])
    d = np.linalg.norm(lib - np.asarray(z, np.float32)[None], axis=1)
    order = np.argsort(d)
    if a.other_families:   # one style per family, and none of the query's own (lib:NAME)
        own = run.lookup(a.embedding[4:]) if a.embedding.startswith("lib:") else None
        fam = lambda l: l.rsplit(" w", 1)[0]
        seen, keep = set(), []
        if own is not None:
            seen.add(fam(labels[int(np.argmin(np.linalg.norm(lib - own[None], axis=1)))]))
        for i in order:
            f = fam(labels[i])
            if f not in seen:
                seen.add(f)
                keep.append(i)
        order = np.array(keep)
    order = order[:a.n]
    typical = np.median(np.linalg.norm(lib - lib.mean(0)[None], axis=1))
    for i in order:
        print(f"{d[i] / typical:6.3f}  lib:{labels[i]}")
    if a.out:
        run.form_override = {}
        lines = []
        for i in order:
            g = run.decode(lib[i], a.cell)
            lines.append(text_image(g, a.text, a.cell))
        stack(lines, pad=a.cell // 4).save(a.out)
        print(f"wrote {a.out}", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog="fontspace", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=os.environ.get("FONTSPACE_RUN", "runs/base"))
    p.add_argument("--device", default=None)
    p.add_argument("--form", action="append", default=[], metavar="CHAR=FORM",
                   help="force a form: a=double|single, g=single|double, J=baseline|descending, Q=1|2|3, 1=1|2, $=1|2, @=1|2|3, y=1|2, l=1|2, f=1|2")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("specimen", help="render a canonical specimen of a font file")
    s.add_argument("font"); s.add_argument("-o", "--out", required=True)
    s.add_argument("--axis", action="append", default=[], help="variable axis, e.g. wght=700")
    s.add_argument("--style", type=int, default=0,
                   help="which style of a collection (.ttc) or variable font (listed when there are several)")
    s.add_argument("--cell", type=int, default=SPECIMEN_CELL)

    s = sub.add_parser("extract", help="irregular specimen image -> canonical specimen")
    s.add_argument("image"); s.add_argument("--lines", required=True, help="transcription file")
    s.add_argument("-o", "--out", required=True); s.add_argument("--debug")
    s.add_argument("--cap-frac", type=float, help="cap height as a fraction of the cell "
                   "(default: training-set median, so all scans come out at the same size)")

    s = sub.add_parser("encode"); s.add_argument("specimen"); s.add_argument("-o", "--out", required=True)
    s.add_argument("--even", action="store_true",
                   help="bring letters of different sizes to one scale first, for uneven hand lettering, or "
                        "small figures beside large capitals; the rest of the font is drawn to that scale")
    s.add_argument("--chars", help="only use these glyphs from the specimen")
    s.add_argument("--refine", type=steps_arg, default=0, metavar="N|auto",
                   help="then fit z to the observed glyphs by gradient descent (try auto)")
    s.add_argument("--add", action="append", default=[], metavar="ATTR=AMOUNT",
                   help="move along an attribute direction before fitting, e.g. monospace=-1 (repeatable)")
    s.add_argument("--match", nargs="?", const="contrast,weight", metavar="KNOBS",
                   help="give the glyphs the specimen lacks its measured contrast and weight "
                        "('all' adds width; or list them, e.g. contrast); needs knobs.npz")

    for name in ("decode", "interp"):
        s = sub.add_parser(name)
        if name == "decode":
            s.add_argument("embedding")
            s.add_argument("--text", action="append", help="also set a line of text (repeatable)")
            s.add_argument("--only", metavar="CHARS",
                           help="diffusion: draw only these characters and leave the others blank, which is "
                                "much quicker; 'missing' for the ones the specimen does not show")
            s.add_argument("--blander", nargs="?", type=float, const=0.4, default=0.0, metavar="X",
                           help="diffusion: start from plain drawings X of the way to the average font "
                                "(0.4 if X is not given), so more of the style is taken from the specimen's "
                                "own letters; usually worse, but different, and sometimes better")
            s.add_argument("--save-draws", action="store_true",
                           help="diffusion: also save every drawing of every character, as OUT-draws.png, "
                                "to choose among (see --draws)")
            s.add_argument("--waist", nargs="?", const="auto", metavar="SPEC.png",
                           help="bend the capitals the specimen lacks so their middle bars sit as high as "
                                "in its E, F and H (default: the specimen the font was made from)")
        else:
            s.add_argument("a"); s.add_argument("b"); s.add_argument("--steps", type=int, default=7)
            s.add_argument("--text", default="Hamburgefonts")
            s.add_argument("--straight", action="store_true",
                           help="interpolate in a straight line (default: spherical, around the average font)")
            s.add_argument("--snap", action="store_true",
                           help="replace glyphs caught between two incompatible forms by the nearest clean step")
        s.add_argument("-o", "--out", required=True)
        s.add_argument("--cell", type=int, default=SPECIMEN_CELL)
        s.add_argument("--sharpen", type=float, default=None, metavar="X",
                       help="above 1 makes edges harder; 1 leaves them as drawn (default: 1, but drawings "
                            "made in one diffusion step are made crisp, each keeping its amount of ink)")
        s.add_argument("--diffusion", nargs="?", const="", default=None, metavar="PATH",
                       help="draw with the diffusion renderer (default location: <run>/diffusion)")
        s.add_argument("--guidance", type=float, default=2.0,
                       help="diffusion: >1 exaggerates what is specific to the font")
        s.add_argument("--diffusion-steps", type=int, default=None, metavar="N",
                       help="default 1 for a renderer shown the specimen's letters, else 25")
        s.add_argument("--diffusion-own-z", action="store_true",
                       help="diffusion on a finetuned .pt: take style from its finetuned z, not its "
                            "z before finetuning (the finetuned z can be far from any training font)")
        s.add_argument("--diffusion-from", type=float, default=None, metavar="T",
                       help="diffusion: start from the decoder's glyph noised to T (0-1) rather than "
                            "from pure noise (1), keeping more of what it drew; default 0.4 with a finetuned "
                            "font or --decoder, else 1")
        s.add_argument("--as-drawn", action="store_true",
                       help="diffusion: do not straighten stems that parts of different letters have pulled "
                            "out of line (plumb.py)")
        s.add_argument("--draws", type=int, default=None, metavar="N",
                       help="diffusion: draw each glyph N times and keep the drawing most like the "
                            "others (default 5 for a renderer shown the specimen's letters, else 1)")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--decoder", metavar="FONT.pt",
                       help="draw with a fine-tuned font's decoder (e.g. for edits of that font)")

    s = sub.add_parser("finetune", help="adapt the decoder to one font (writes a .pt usable as an embedding)")
    s.add_argument("specimen"); s.add_argument("-o", "--out", required=True)
    s.add_argument("--steps", type=steps_arg, default=None, metavar="N|auto",
                   help="decoder fitting steps (default auto: until the specimen's glyphs stop improving)")
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--scope", choices=["style", "all"], default="all")
    s.add_argument("--anchor", type=float, default=1e-2, help="pull towards the shared decoder")
    s.add_argument("--keep", type=float, default=1.0,
                   help="keep glyphs the specimen lacks free of strokes the shared decoder does not draw (0: off)")
    s.add_argument("--keep-sure", type=float, default=0.35,
                   help="how dark, relative to the glyph's darkest ink, a stroke the shared decoder "
                        "draws must be for keep to require it in glyphs the specimen lacks: lower "
                        "holds on to faint strokes (a 4's diagonal), and to hedged ones too (a foot "
                        "on r); higher lets both go.  The default keeps letters whole; try 0.5 if a "
                        "plain font's lowercase grows feet or serifs (default 0.35)")
    s.add_argument("--recognize", type=float, default=0.0, metavar="W",
                   help="keep glyphs the specimen lacks legible as themselves, judged by RUN/recognizer.pt "
                        "(python -m fontspace.recognize); with a lower --keep (e.g. 0.2) lets the "
                        "specimen's style spread further.  Try 1 (default 0: off)")
    s.add_argument("--seed", type=int, default=0,
                   help="seed for the glyphs the guards sample each step; a fit whose unseen "
                        "letters are loosely held (--keep 0) can come out differently with another")
    s.add_argument("--reach", type=float, default=0.0, metavar="W",
                   help="keep the ascenders and descenders of glyphs the specimen lacks at least half as "
                        "long as the shared decoder draws them, leaving their shape free; for use with "
                        "a low --keep (try 1)")
    s.add_argument("--whole", type=float, default=0.0, metavar="W",
                   help="keep glyphs the specimen lacks in one piece where the shared decoder draws "
                        "them so: a Q's tail or a v's foot cannot come loose (an i's dot, : and = are "
                        "left apart); for use with a low --keep (try 1)")
    s.add_argument("--related", "--rotate", dest="rotate", type=float, default=0.0, metavar="W",
                   help="draw letters the specimen lacks from related ones it shows: q p u 9 from b d n 6 "
                        "turned half round (and back), m from n (and back), r from n, j from i (and back), as far as "
                        "the design keeps to each relation (try 1)")
    s.add_argument("--recognize-threshold", type=float, default=0.9,
                   help="how sure the recogniser must stay of each such glyph (default 0.9)")
    s.add_argument("--add", action="append", default=[], metavar="ATTR=AMOUNT",
                   help="move along an attribute direction before fitting, e.g. monospace=-1 (repeatable)")
    s.add_argument("--match", nargs="?", const="contrast,weight", metavar="KNOBS",
                   help="give the glyphs the specimen lacks its measured contrast and weight "
                        "('all' adds width; or list them, e.g. contrast); needs knobs.npz")
    s.add_argument("--refine", type=steps_arg, default=None, metavar="N|auto",
                   help="steps fitting z alone first (default auto; 0 to skip)")
    s.add_argument("--holdout", help="glyphs to leave out of training, to test transfer")
    s.add_argument("--chars", help="train only on these glyphs (the rest of the font is held out)")

    s = sub.add_parser("edit"); s.add_argument("embedding"); s.add_argument("-o", "--out", required=True)
    s.add_argument("--add", action="append", default=[], help="attribute=amount, e.g. bold=1 italic=-0.5")
    s.add_argument("--toward", action="append", default=[], help="other=fraction, e.g. lib:Alegreya=0.3")

    s = sub.add_parser("mix"); s.add_argument("embeddings", nargs="+"); s.add_argument("-o", "--out", required=True)
    s.add_argument("--weights", type=float, nargs="+")
    s.add_argument("--straight", action="store_true", help="weighted mean instead of spherical averaging")

    sub.add_parser("attrs")
    s = sub.add_parser("library"); s.add_argument("--search")

    s = sub.add_parser("nearest", help="library fonts closest to a font (.npz, .pt, specimen image or lib:NAME)")
    s.add_argument("embedding")
    s.add_argument("-n", type=int, default=10)
    s.add_argument("--other-families", action="store_true",
                   help="only the closest style of each family, and not the font's own family")
    s.add_argument("-o", "--out", help="also draw a line of text in each, with the shared decoder")
    s.add_argument("--text", default="Hamburgefonts")
    s.add_argument("--cell", type=int, default=SPECIMEN_CELL)

    a = p.parse_args(argv)
    if a.cmd == "specimen":
        return cmd_specimen(a)
    if a.cmd == "extract":
        return cmd_extract(a)
    run = Run(a.run, a.device)
    run.cli_forms = parse_form_overrides(a.form)
    if getattr(a, "decoder", None):
        run.apply_decoder(torch.load(a.decoder, map_location="cpu")["decoder"])
        run._ft_applied = a.decoder
    if getattr(a, "diffusion", None) is not None:
        run.use_diffusion(a.diffusion or None, a.diffusion_steps, a.guidance, a.seed, a.diffusion_from, a.draws,
                          a.as_drawn, only_these(a), getattr(a, "blander", 0.0))
        run.own_z = a.diffusion_own_z
    globals()["cmd_" + a.cmd](a, run)


if __name__ == "__main__":
    main()
