# font-embeddings

Embeds fonts as points in a vector space, using images of their glyphs.

* **Encode** any number of glyphs: a full specimen, the letters of one word, or one letter.
  The result is a single vector `z`. The more glyphs it sees, the more precise `z` is.
* **Decode** `z` into every glyph of printable ASCII. The style of the glyphs it saw is
  carried over to the glyphs it didn't see.
* **Edit** embeddings arithmetically. You can average fonts, interpolate between them, or
  add and subtract directions such as `bold`, `italic`, `condensed` and `serif`.

Output is raster only, with no spacing or kerning.

## Results from a small test run

These come from a deliberately small model: 32 px glyphs, a quarter-width network,
6,000 steps on a 4-core CPU (about 75 minutes), trained on ~570 Google Fonts families
(2,553 styles). The default configuration below is 64 px and a larger network, trained
longer.

[Hit Parade](https://github.com/e-n-f/hit-parade) has no digits. Its 65 existing glyphs
were encoded with `--refine 300` and the digits generated. The Geneva embedding comes
from the scan via `extract`. The bold, italic and condensed vectors are learned from
paired styles in the training families. `serif` is a cruder category-mean direction.

![attribute arithmetic](docs/arithmetic.png)

This one interpolates from Geneva to Cormorant Garamond Italic:

![interpolation](docs/interpolation.png)

For 8 held-out families with both a regular and a bold, adding the `bold` vector to the
regular's embedding lands closer to the real bold. The remaining error has a median of
38 % of the regular-to-bold distance.

## How it works

```
glyph images (any subset) ─► encoder(image, which-character) ─► Gaussian opinion about z
                                                                     │ precision-weighted
                                                                     ▼ average
                                                                 font vector z (128-d)
                                                                     │
                                decoder(z, which-character) ─► any glyph, same style
```

* **Encoder.** Each glyph is encoded knowing which character it is, so it can separate
  style from letter shape. The opinions from different glyphs are combined by precision
  weighting (a product of Gaussians). This works for any number of glyphs, and a single
  `H` gives a vaguer `z` than a full alphabet.
* **Training splits each font.** Each step encodes a random subset of a font's glyphs,
  often only 1–5 of them, and must reconstruct *other* glyphs of that font. So `z` has to
  hold style that transfers between glyphs.
* **Shaping the space.**
  * A KL term (it's a VAE) keeps the space smooth, so averages of fonts are plausible fonts.
  * For evenly spaced weights of one family (e.g. 300/400/500), the middle weight's
    embedding is pulled to the midpoint of the other two, so weight changes in a straight
    line.
  * A *linear* probe predicts weight, italic and width from `z`, which encourages these to
    be linear directions.
* **Attribute vectors.** These are computed after training from styles of the same family,
  e.g. `bold` = mean over families of `z(700) − z(400)`. The `serif`, `display` and
  similar category directions are cruder: they are category means minus the overall mean.

## The canonical layout

All glyphs are stored and exchanged as a 16 × 6 grid of square cells, in the order
`!"#…}~`, black on white, with no labels. Specimen images use 128 px cells.

Each glyph sits in its cell with a fixed baseline (75 % down the cell) and a fixed em size
(66 % of the cell), centred horizontally. So relative size, x-height and descender depth
are kept.

Get specimens into this layout in either of two ways:

* **From a font file:** `python -m fontspace specimen Font.ttf -o spec.png [--axis wght=650]`
  (`.ttf`, `.otf`, `.ttc`/`.otc` collections and variable fonts; when a file holds several
  styles, they are listed and `--style N` picks one)
* **From an irregular scan:** write a transcription with one line per row of glyphs, then
  run `extract`. See `examples/geneva.txt` for
  [this Geneva scan](https://github.com/e-n-f/type-revivals/blob/71895706205ac15d38c46333856c633a8b3f8057/classic-mac/scans/geneva-upscaled.png).

  ```
  python -m fontspace extract geneva-upscaled.png --lines examples/geneva.txt -o geneva.png --debug dbg.png
  ```

  Rules for the transcription:
  * Spaces are ignored.
  * `#skip` marks a row to ignore, such as a header, a dotted rule, or accented letters
    you don't need.
  * Any non-ASCII character, such as `□` for a missing-glyph box, stands for one glyph in
    the image, which is then discarded.

  How extraction works:
  * The baseline is measured per row. Rows with no baseline glyphs, such as ``_`{|}~``,
    are placed by the spacing of the other rows.
  * The whole scan is scaled so its median cap height matches the training fonts. This
    means absolute size isn't recovered from scans; pass `--cap-frac` to override it.
  * If the row or glyph counts don't match the transcription, the `--debug` image shows
    what was detected.

  The Geneva scan comes out as:

  ![Geneva scan in the canonical layout](docs/geneva-extracted.png)

  Letters that touch or overlap are split at their thinnest point. Crop away frames
  and rules that touch the glyph rows, because they would be counted as ink.

  Pages with several fonts, like the Executive `ascii.png`, need cropping to one font per
  image first.

## Setup (macOS, Apple silicon)

```bash
python3 -m venv .venv && . .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
scripts/fetch_google_fonts.sh fonts/google
```

You can also add other fonts you own, e.g. `/System/Library/Fonts` or `~/Library/Fonts`.
These are passed to `build` as extra paths.

```bash
python -m fontspace.dataset build --fonts fonts/google --out data64 --res 64
```

Building takes a few minutes. It renders each static font, plus each variable font at
weights 100–900, roman/italic and wide/narrow widths where those axes exist, and removes
duplicates. Expect roughly 10k styles and about 4 GB at 64 px.

At the end, `build` marks the lowercase of small-caps families (`... SC`) and of
caps-only/unicase families (most styles' lowercase has no ascenders: b d h k l no
taller than a e n o x) as missing, and drops fonts that aren't text: dingbat, barcode and placeholder fonts, by name,
by Google Fonts' `SYMBOLS` classification, or because every letter is the same shape. Otherwise the model learns that lowercase may look like the capitals, and an
`n` or `r` inferred from capitals alone drifts toward a small capital. The list of
affected families goes to `data64/smallcaps.txt`. For a dataset built before this
step existed:

```bash
python -m fontspace.dataset unsmallcap --data data64
```

To check its choices by eye, draw one row per affected family, with families it
nearly flagged below a rule:

```bash
python -m fontspace.dataset smallcaps-sheet --data data64 --out smallcaps.png
```

Some letters come in structurally different forms, and averaging them gives a ghost
of each (a `g` with a faint second storey, a `Q` with a smear where its tail might go).
So the decoder has a slot for each form (106 slots for 94 characters), and a small
head predicts from `z` which form a font uses:

- `a` (double- or single-storey), `g` (single- or double-storey) and `J` (on the
  baseline or descending) are labelled by rule. The labels are computed the first time
  training loads the data and cached in `data64/forms.npy`.
- `Q` and `@` (three forms each), `1`, `$`, `y`, `l` and `f` (two each; for `y`, perhaps
  a straight tail and a curved one; for `l`, plain or with a curved foot; for `f`, standing
  on the baseline or with a tail curving below it) are learned. Training draws the glyph in
  every form and trains only the closest, so that each slot can specialise in one kind
  of design (for Q, perhaps tails that cross the bowl and tails that hang below it). The forms
  that lose get a small share of the loss (`--share`, default 0.05), so none goes
  unused.

To check the a/g/J labels by eye:

```bash
python -m fontspace.dataset forms-sheet --data data64 --out forms.png
```

A checkpoint from before this change is upgraded when resumed: each new slot starts
as a slightly perturbed copy of its letter's usual slot (slots it already has are kept), and the optimizer restarts
with a short warm-up. Until then, a character whose forms the checkpoint has not learned yet
(`y`, `l` and `f`, for models from before they had two) is drawn in its usual form only. The diffusion
renderer must be trained again after that; an older one still loads, drawing the new forms
like the usual one.

```bash
python -m fontspace.train --data data64 --out runs/base
```

Training uses the Mac GPU (MPS) automatically. It prints the time and memory use of each
of the first few steps, so you know within a minute whether it's working. With the
defaults (`--batch 16 --targets 16`) a step needs about 8 GB. Memory scales roughly
with batch × targets: lower them if the machine starts swapping, or raise them on a
big GPU. After that it logs every
100 steps, including steps per second. Every 2,000
steps it writes `runs/base/samples_*.png`. Each group of three rows in those images is:
held-out font, reconstruction from `Hamburgefonts` only, and reconstruction from all
glyphs.

The default is 60k steps; stop early with Ctrl-C, or continue later with `--resume`. At
the end, training writes `attributes.npz` (attribute directions) and `library.npz`
(embeddings of every training style, usable as `lib:NAME`). If you stop early, produce
them from the latest checkpoint with:

```bash
python -m fontspace.attributes --run runs/base --data data64
```

A quarter of the training subsets (`--p-case 0.25`) show one case only: a font's
capitals without its lowercase, or the reverse. This teaches the decoder to carry contrast,
serifs and so on from one case to the other, which a specimen of capitals alone needs.
It applies to a resumed run as well.

`--no-monospace` leaves monospaced fonts out of training and out of the library, so
that the letters a sign specimen lacks are not drawn from monospaced designs. Those
bend their letters to fill one width (slab-serifed i, l and r, cramped m and w), and the
cells keep no spacing that would tell them apart. A font counts as monospaced if Google
Fonts calls it MONOSPACE or all its letters have one advance width (from the font file;
the list is cached in the data directory as mono.npy). Given with `--resume`, it trains
them out of an existing run gradually. They still give the `monospace` attribute
direction. `train_diffusion` follows the VAE run's choice unless given the flag itself.

Trying it quickly before a full run: `--res 32` data and `--base 16` learn recognisable
fonts in a few thousand steps, even on a CPU.

### On AWS instead

Any single NVIDIA GPU instance works, e.g. `g6.xlarge` (L4) or `g5.xlarge` (A10G). The same
commands use CUDA automatically. A bigger GPU makes `--res 128 --batch 64` practical, for
sharper glyphs.

## Use

```bash
export FONTSPACE_RUN=runs/base
```

Embed a whole specimen, or only some of its glyphs:

```bash
python -m fontspace encode geneva.png -o geneva.npz
```

```bash
python -m fontspace encode geneva.png --chars Hamburg -o geneva_few.npz
```

For unusual designs, add `--refine auto`. The encoder's single pass tends to pull
uncommon styles toward the average font; refinement then adjusts `z` by gradient
descent until the decoder reproduces the glyphs it was given. The network itself is
not changed.

```bash
python -m fontspace encode hit-parade.png --refine auto -o hit-parade.npz
```

Render the full font:

```bash
python -m fontspace decode geneva_few.npz -o out.png --text "Sphinx of black quartz, judge my vow"
```

`decode` prints which form of each variable letter it chose. Where the specimen showed
the letter, its own form is kept: the one whose slot comes closest to the glyph.
Otherwise the model guesses. Override with `--form`:

```bash
python -m fontspace --form a=single --form g=double decode geneva_few.npz -o out.png
```

The form names are `a=double|single`, `g=single|double`, `J=baseline|descending`,
`Q=1|2|3`, `1=1|2`, `$=1|2`, `@=1|2|3`, `y=1|2`, `l=1|2` and `f=1|2`. The learned forms are numbered in no particular order;
try each to see what it is.

Find the library fonts closest to a font (a specimen image, `.npz`, `.pt` or `lib:NAME`).
Distances are relative to the library's typical distance from the average font:

```bash
python -m fontspace nearest hit-parade.png --other-families -n 10 -o nearest.png
```

`--other-families` keeps only the closest style of each family. `-o` sets a line of text
in each match, in the order listed. A `.pt` file's `z` is fitted along with its own decoder
and usually ends far from every library font (distances near 2), so search with its
specimen image instead.

Arithmetic:

```bash
python -m fontspace edit geneva.npz --add bold=1 --add italic=0.7 -o geneva_bi.npz
```

```bash
python -m fontspace attrs
```

Three knobs are measured from the glyphs rather than taken from the font's tags:
`contrast` (how much stroke widths vary within a letter), `weight` (median stroke width)
and `width`. One unit is one standard deviation across the training fonts, so
`edit --add contrast=1` works like the attributes above. Their directions are fitted at
the end of training, or by `attributes`, into `knobs.npz`. To fit them alone:

```bash
python -m fontspace.knobs --run runs/base --data data64
```

`encode --match` and `finetune --match` measure the specimen's glyphs, then move z
until the decoder draws the letters the specimen lacks with the same contrast and
weight. For example, the lowercase of a specimen of capitals alone. `--match all`
also matches width, and `--match contrast` matches contrast only. On training fonts
encoded from their capitals, this brings the lowercase's contrast and weight about a
quarter closer to the real lowercase's. It cannot invent contrast the decoder has never
drawn on that kind of letter, though: for the Brandes sign it finds no move that helps.
Training with `--p-case` (below) attacks that directly.

`encode --add` and `finetune --add` move z along attribute directions before fitting,
as `edit --add` does afterwards. `--add monospace=-1` steers the letters a specimen
lacks away from monospaced designs without retraining (the l loses its curled foot,
the m widens):

```bash
python -m fontspace finetune specimens/oakland-street-signs.png --add monospace=-1 -o out.pt
```

Averaging and interpolation; `lib:` names come from `python -m fontspace library --search NAME`:

```bash
python -m fontspace mix geneva.npz "lib:Alegreya w400" --weights 1 1 -o avg.npz
```

```bash
python -m fontspace interp geneva.npz "lib:Alegreya w700 italic" -o interp.png --steps 9
```

Both are spherical by default. They move around the average font (the mean of the
library) rather than in a straight line through it, keeping the distance from the average
between the inputs' distances. A straight line between two dissimilar fonts passes close
to the average font: the Times–Helvetica midpoint is more generic than 95% of training
fonts. Spherical keeps stroke contrast and terminal detail and commits to one form where
the inputs differ. Use `--straight` for a plain weighted mean.

Fine-tuned fonts (`.pt`) can be mixed and interpolated too; their decoders are blended
with the same weights, and `mix` then writes a `.pt`:

```bash
python -m fontspace interp times.pt helvetica.pt -o timesvetica.png --steps 11 --snap
```

Glyphs whose forms are incompatible, like Times's double-storey `g` and Helvetica's
single-storey one, still pass through a ghostly superimposition somewhere along the way.
`--snap` detects these (grey ink away from the glyph's edges) and replaces each with the
same glyph from the nearest clean step.

`decode` and `interp` upsample the decoder's logits before thresholding. This gives clean
128 px glyphs from a 64 px model; `--sharpen 2` makes edges harder.

## Fitting one unusual font: `finetune`

The shared decoder can only draw what it learned from the training fonts. A font with
quirks unlike anything in Google Fonts (curled terminals, swashes) comes out as the
nearest ordinary design, even with `--refine`.

`finetune` adapts the decoder to one font. It briefly trains the decoder on the glyphs
the font has, while an anchor term keeps it close to the shared model. The result is a `.pt` file that works anywhere an
embedding does.

Training on a partial specimen can change the glyphs it lacks: an E can lend its middle arm
to F and L. `--keep` (on by default; `--keep 0` turns it off) guards against this. The shared
decoder draws each missing glyph once, at the encoder's z, and the fine-tuned glyph may move
or restyle its strokes but not add, drop or fill in between them. `--keep-sure` sets how
faint a shared stroke can be and still be required. The default, 0.35, keeps letters whole
(a 4's diagonal, a double-storey g). Try 0.5 if a plain font's lowercase grows feet or
serifs.

`--recognize W` is a looser guard (experimental). A glyph classifier, trained once per run,
must still read each missing glyph as its own character. It does not care how the glyph is
drawn. With `--keep 0 --recognize 1` the fine-tuned decoder is free to restyle every letter,
and the classifier only stops letters from turning into the specimen's glyphs or into blobs.
Ink well away from anything the shared decoder draws is also penalised, since the classifier
would otherwise accept cheap marks there (a bar far above a capital, saying "tall, so not
lowercase").
This helps most when the specimen is far from anything in the library: Helen Keller's hand
gets legible thin-stroked capitals where `--keep` holds them to drawings that don't fit. It
does not make one glyph's quirk spread to other letters. A lower `--recognize-threshold`
(default 0.9) lets a little through, such as the North Cape H's curl on C, G and O, but
damages letters as it does. Build and train the classifier first. It needs about an hour on
four CPUs; `--data` adds real glyphs to the decoder's drawings.

```bash
python -m fontspace.recognize build --run runs/base --data data
python -m fontspace.recognize train --run runs/base
python -m fontspace.recognize test --run runs/base --data data
python -m fontspace finetune specimens/helen-keller-handwriting.png --keep 0 --recognize 1 -o hk.pt
```

`--reach W` keeps the ascenders and descenders of the letters the specimen lacks. Each
must reach at least half as far above the x-height, or below the baseline, as the shared
decoder draws it; its shape is otherwise free, so a short ascender in the specimen can
still spread. It is meant for a low `--keep`: with `--keep 0`, the Ray Guns button's q
(it shows no letter with a q-like descender) became its double-storey a, stopping at the
baseline, and `--reach 1` gave it back its descender.

`--whole W` keeps the letters the specimen lacks in one piece where the shared decoder
draws them so. If the fit draws one in pieces that the shared decoder's drawing joins at
half ink or more, it is asked for ink along the shortest way between them through that
drawing. Pieces the shared decoder draws apart (an i's dot, `:`, `=`, `%`) are left
alone. It is meant for a low `--keep`: with `--keep 0`, Times Semi Bold's Q tail came
loose as a blob under the bowl, and in another run its v's foot did; `--whole 1` kept
both attached.

`--related W` (experimental; also spelled `--rotate`) draws letters the specimen lacks
from related letters it shows:

- **q, p, u and 9** from b, d, n and 6 turned through 180°, and the other way round. In
  the training fonts a q is a turned b far more often than a d is a mirrored b, because
  turning keeps a letter's stress. The turned glyph is set on the font's x-height band
  and used only inside it. Above or below the band, the letter with the same kind of end
  lends its own, unturned: a q's foot for a p, a b's top for a d.
- **m from n:** the n's stems and arch, with the arch repeated and the counters narrowed
  to the shared decoder's m width. Only where the n's right side is a plain stem: a
  curl or swash, doubled or set at the m's right edge, made strange m's and pulled
  other letters askew.
- **n from m:** the m's first stem and arch, then its last stem.
- **r from n:** the n's first stem and the top of its arch, as wide as the shared
  decoder's r; its terminal is left free. On Dunstable–Luton this set the r upright
  like the n, where it had leaned.
- **i and j** from each other's dot and stem, leaving out the i's foot and the j's hook.
- **Q round O, G round C:** in the training fonts the O lies inside the Q and the C
  inside the G, and their upper parts add nothing to them. Above 70% of the O's height
  (50% of the C's, for the G) the Q is drawn as the O is. Below, it must have ink
  wherever the O has, and may add some only near where the shared decoder draws its tail
  (or spur and bar), so the tail can change shape but not swell. Allowing a pixel's
  leeway everywhere instead let Karnak's Q thicken its bowl on both sides and grow a
  blob under it. With `--whole` on, an O that is broken open is not taken for the Q
  until it is closed. The O is the specimen's, or else the
  fine-tuned decoder's own O, drawn once after 100 steps (when the fit has taken on the
  specimen's style) and then held fixed. Tying the Q to that O as it went broke both on
  the Strand sign: they share most of the decoder, so each moved the other. The shared
  decoder's O at the font's starting z was no better on Karnak: a sans O there, and the
  Q, caught between it and the round O the fit drew, came out pinched.

A letter that is itself only hinted can lend itself on (an n turned from a u can give
an m its stems and arch). Each relation is trusted only as far as
the shared decoder's own drawings of the two letters keep to it, so a design whose q is
no turned b gets no hint. These relations are hardwired: the decoder lays each glyph out
on a coarse grid first, so an n's arch is shared with the same-width h but not with the
wider m, and nothing links a letter to its turned partner.

`decode --waist` bends the capitals the specimen lacks so that their middle bars sit as
high as the specimen's E, F and H have them. The training fonts all bar their E within a
narrow band around half the cap height (the lowest is 0.40), so a low-waisted design like
the Malenia titles (0.24) is beyond what fine-tuning carries from the E to the F and H.
The bend is applied after decoding and is piecewise: the baseline, cap-height and bar
strokes keep their thickness. It applies only to letters with a bar at the waist (A E F H): in Manifesto, the face of
the Malenia titles, B has a small upper bowl over a large lower one, and P, R, G, K, X, Y
and S sit as in other fonts. With no argument it measures the specimen the font was made
from; you can also pass a specimen.

```bash
python -m fontspace decode malenia.pt --waist -o out.png
```

```bash
python -m fontspace finetune hp-spec.png -o hp.pt
```

It runs in two stages. First `--refine` fits z alone, the font's point in the space,
with the shared decoder frozen. Then `--steps` trains the decoder and z together.
Both default to `auto`: each stops when the error on the specimen's glyphs has improved
by less than 1% over the last 100 steps (at most 2000 and 3000 steps). The last line
of each says "(settled)". A number fixes the count instead, and `--refine 0` skips the
first stage.

```bash
python -m fontspace decode hp.pt -o hp-decoded.png --text "0123456789"
```

To check whether what it learns carries over to glyphs it hasn't seen, leave some out
with `--holdout`. Errors on the trained and held-out glyphs are printed as it goes.

```bash
python -m fontspace finetune hp-spec.png --holdout hnVYJR -o hp-test.pt
```

`--chars` trains on only some glyphs: everything else the font has is held out. For
example, `--chars ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789` generates the lowercase and
punctuation from capitals and digits alone.

Edits and mixes are saved as plain `.npz` vectors without the fine-tuned decoder. Draw
them with it using `decode … --decoder hp.pt`. `--scope style` trains only the layers
that turn z into drawing decisions. In tests it carried the style over to unseen glyphs
less well than the default, which trains the whole decoder.

With the small 32 px test model, Hit Parade fine-tuned with `hnVYJR` held out:

![fine-tuning on Hit Parade](docs/finetune-hit-parade.png)

* **Trained glyphs** (`m u W v y`) take on the font's quirks.
* **Held-out glyphs and digits** only partly do. They get the weight and the
  wedge-like serifs, but not the curls or hooks.

With a 64 px model (after 4,000 of 20,000 training steps), fine-tuned on all 65 of
Hit Parade's glyphs, the missing digits and symbols are generated in the font's style:

![Hit Parade completed by a fine-tuned 64 px model](docs/finetune-hit-parade-64.png)

The printed error on held-out glyphs can rise during fine-tuning even when they look
more like the font. The shared model hedges with blurry strokes, which this error
measure treats leniently; fine-tuned glyphs commit to sharp strokes and are penalised
heavily wherever those land slightly off. Judge by eye.

## Sharper glyphs: the diffusion renderer

The VAE decoder draws the *average* glyph for an embedding, so details that vary
between fonts (swashes, hairlines, ink traps) blur away. The diffusion renderer
fixes the drawing without changing the space:

* **Inputs:** a small U-Net trained by flow matching (a simpler variant of diffusion)
  draws each glyph from z, which character it is, and the VAE's blurry version of the
  glyph, which serves as a rough layout.
* **Frozen VAE:** the VAE's encoder and decoder are not changed. Embeddings, attribute
  vectors, mixing and interpolation work exactly as before.
* **Guidance:** `--guidance` above 1 (classifier-free guidance on z) exaggerates
  whatever is specific to the font. 1 turns it off.

Train it once the VAE run has finished:

```bash
python -m fontspace.train_diffusion --vae runs/base --data data64
```

It writes `runs/base/diffusion/` and a `samples_*.png` sheet every 2,000 steps. Each
font in the sheet gets three rows: the real font, the VAE's reconstruction from
"Hamburgefonts", and the diffusion reconstruction from the same letters. Diffusion
models need more steps than the VAE; give it at least 20–50k.

```bash
python -m fontspace decode hit-parade.npz --diffusion -o hp.png --guidance 2
```

For a font known only from a partial specimen, decode a fine-tuned `.pt` rather than an
embedding. The VAE drawing that guides diffusion then comes from the decoder fine-tuned
on that font, not the shared decoder's guess. The shared decoder hesitates between shapes
for glyphs the specimen lacks, and diffusion turns that hesitation into blocky fragments:

```bash
python -m fontspace finetune hit-parade-spec.png -o hit-parade.pt
python -m fontspace decode hit-parade.pt --diffusion -o hp.png
```

Starting from pure noise, the renderer redraws each glyph as z says fonts like this one
look, using the decoder's glyph only for layout. It was trained beside the shared
decoder, whose glyphs are blurry wherever fonts differ, so it takes small details such
as serifs from z. A fine-tuned decoder's serifs, which z alone does not imply, can be
redrawn away. `--diffusion-from T` starts instead from the decoder's glyph noised to
level T (0 to 1; 1 is pure noise). The renderer then only sharpens what the decoder
drew. A fine-tuned
`.pt` (or `--decoder`) starts at 0.4 by default: its decoder's glyphs are the best
evidence of the font, and for designs the training set barely covers (the tall, narrow
Beatles' Hits subtitle) starting from noise redraws them as something more ordinary.
Plain embeddings start from pure noise. Lower values keep more of the decoder's drawing:

```bash
python -m fontspace decode hit-parade.pt --diffusion --diffusion-from 0.3 -o hp.png
```

Fine-tuning fits the font's z along with its decoder, and z can end far from any training
font: twice the usual length for the Perfect Dentifrice ad, which had been among Bodoni
Oldstyle, IM Fell and Vollkorn before fine-tuning. The renderer therefore takes its style
from the font's z before fine-tuning, saved in the `.pt`; older `.pt` files re-encode the
specimen. It still takes its layout from the fine-tuned decoder. `--diffusion-own-z`
uses the fine-tuned z instead.

`--seed` picks the noise. The same seed is used for every glyph and every call, so
edits and interpolations stay comparable.

### Showing the renderer the specimen's own letters

z is one vector per font, and a detail like the curl on Hit Parade's `u` does not survive
it. With `--refs`, the renderer also looks at the letters themselves. For each letter the
specimen shows, it compares the shared decoder's drawing with the real one, finds the places
in the missing letters that look alike, and brings the differences over. Every shown letter
is offered turned through 180 degrees as well, so a `u` can lend to `h`, `m` and `n`. No
letter pairs are built in (`reference.py`).

No training font has that curl, so some fonts are given an invented detail while training,
put consistently wherever it belongs: curls, bent legs, low or high bars (`quirks.py`). It is
left out where there is no room, so that leaving a stroke alone is taught too.

```bash
python -m fontspace.train_diffusion --vae runs/base --data data64 --refs 8 --init runs/base/diffusion
python -m fontspace encode specimens/hit-parade.png -o hit-parade.npz
python -m fontspace decode hit-parade.npz --diffusion runs/base/diffusion-refs -o hp.png
```

It writes `runs/base/diffusion-refs/` and leaves the renderer that `--init` names as it is;
omit `--init` to start from nothing. If it does not fit in the
GPU's memory, `--accum 2` works through each batch in two parts, for about half the memory and
the same training. At every save it prints how well invented details carry
to unseen letters of held-out fonts, and how well letters without room for them are left alone.

Drawing starts from pure noise, or for a fine-tuned `.pt` from its decoder's glyph at 0.4, as
without references. With `--diffusion-from T` a plain embedding starts from the matcher's rough
guess instead of the decoder's glyph. That guess is blurry for characters unlike the ones shown,
and at 0.5 the renderer breaks the blur into square steps. `encode` and `finetune` save the
specimen's letters in their output for this; make older files again. Library fonts, mixes and
edits have no letters to show, and are drawn from z alone.

Each character is drawn five times, and the drawing most like the others is kept: a break or
a stray mark is seldom in the same place twice. `--draws 1` is five times as fast.
To choose for yourself, add `--save-draws`: beside `out.png` it writes `out-draws.png`, with every
drawing of each character in a row and the one that was kept framed in black. Its cells are the
same size as the ones in `out.png`, for pasting there. `--only missing` draws just the characters
the specimen lacks, and `--only '{|}~'` just those, leaving the rest blank: quicker for a font that
only wants a few.

If the specimen's letters are not all to one scale (uneven hand lettering, or figures much
smaller than the capitals), the drawings come out smeared. `encode --even` first resizes the odd
ones to suit the rest, keeping their strokes as thick as they were, and prints what it resized.
The font is then drawn to that one scale. Leave it off for an ordinary font, which it makes
slightly worse, and for a logo of a few letters whose sizes are part of the design.

`--blander` is another look at an unusual specimen. The renderer starts from the decoder's plain
drawing and brings in what is particular to the font from the letters shown. `--blander` moves
the plain drawing 0.4 of the way to an average font (`--blander 0.7` further), so more has to come
from the letters: one bowl-shaped `U` bows the sides of `H` and `N` more, and *Math and Design* has
cleaner `H`, `K` and `F`. It can also split or smear letters, and is worse on average: overlap 0.67
against 0.71 on 16 held-out fonts. Draw the font both ways and take the better letters from each.
The straightening described below takes out some of such a bow; `--as-drawn` keeps it.

It is drawn in a single step by default, then made crisp. The first step is an average of what
the renderer might draw, soft where it is unsure; later steps commit to something definite, and
where parts of a letter commit to different things it breaks. On 16 held-out fonts
one step was closer to the real letters than six (overlap 0.71 against 0.68).
`--diffusion-steps 6` is the other look, `--sharpen 1` shows the one step as drawn, and the soft
places in that are the ones to check. A specimen's letters are best on their usual baseline: a
`B` that hangs below the line gives the letters like it the same drop.

A letter that takes its parts from several others can have its stem pulled two ways: a narrow `P`
moves the stem of `b` beside the bowl and not above it, or a capital `M` lends its diagonals to
the legs of an `m`. Such stems are put back in line (`plumb.py`), each by itself and row by row,
so the bowl keeps its shape. The decoder's own drawing gives the slant,
large bends are taken to be borrowed on purpose, and stems are left as uneven as the specimen's
own. `--as-drawn` turns this off.

**So far:** after 12,000 steps from a renderer trained for 26,000, the 20 letters of
`specimens/hit-parade.png` give `h`, `m` and `n` their curl, and the characters are whole;
`J`, `W` and `@` are the least sure. Habits of structure carry over only in part:
Malenia's low `E` bar lowers the bar of `F`, but not of `H`.

## Limitations and next steps

* **Blur.** The VAE decoder averages where style is uncertain; use the diffusion
  renderer above. Diffusion can only draw detail that z carries, though. If the
  encoder ignores a feature because it barely affects the VAE's loss (thin swashes),
  the renderer will invent plausible detail instead of that font's.
* **Glyph set** is printable ASCII. Extending `CHARSET` in `layout.py` works if the
  training fonts cover the new glyphs.
* **Scale from scans** is normalised by cap height (see above).
* **Unusual designs** (display, handwriting) are where few-shot completion is weakest.
  With about 1,900 Google families the model has seen relatively few of these.

### Relation to FontDiffuser and Kondo et al. 2024

[FontDiffuser](https://github.com/yeungchenwa/FontDiffuser):
* The released weights appear to be trained on Chinese characters.
* It takes a single style reference image per generation, and has no single per-font
  vector to average or do arithmetic on.
* It targets CUDA, and its terms are non-commercial research only.

[Font Style Interpolation with Diffusion Models](https://arxiv.org/abs/2402.14311)
(Kondo et al. 2024):
* Interpolates between fonts by blending style vectors of one reference glyph per font,
  letter by letter.
* The authors note that this doesn't keep style consistent across the alphabet, and that
  the interpolation sometimes jumps.
* It does not do arithmetic like adding boldness.
* No code or weights are published.

This project targets the parts those leave open: one font-level vector from any number of
glyphs, consistency across the whole alphabet, and arithmetic. A diffusion decoder
conditioned on `z` would bring their image quality into this space.
