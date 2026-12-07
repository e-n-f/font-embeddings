"""Turn an irregular specimen (scan, screenshot, catalogue page) into the canonical layout.

You supply a transcription: a text file with one line per row of glyphs in the
image, top to bottom, giving the characters in that row in order.

  * spaces in the transcription are ignored (glyph gaps are found from the image)
  * any character outside printable ASCII (e.g. Ä, □, ¶) consumes one glyph in
    the image and is then dropped; use □ for "missing glyph" boxes
  * a line that is exactly  #skip  means "there is a row here, ignore it"
    (headers, captions, rules)

Rows are found from the horizontal ink profile, glyphs as connected components
grouped by horizontal overlap (so i, j, ;, " and % stay whole).  If a row has
more pieces than the transcription, the pieces that make the narrowest glyphs are
merged; if fewer (letters that touch or overlap), the widest is split at its
thinnest column of ink.  Each glyph is
then placed in a canonical cell with the baseline and cap height measured from
the specimen, so its proportions survive.

Write a --debug image to see what was detected if the row or glyph counts
don't match the transcription.
"""
from __future__ import annotations

import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .layout import (CHARSET, CHAR_INDEX, N_GLYPHS, BASELINE_SITTERS, CAP_FLAT_TOPS,
                     X_FLAT_TOPS, SPECIMEN_CELL, place_in_cell, compose_specimen)

# median cap height and x-height of the training fonts as a fraction of the cell
REF_CAP_FRAC = 0.47
REF_X_FRAC = 0.33
NO_BASELINE = set("gjpqyQ,;_()[]{}|/\\@$")


def _ink(img):
    a = np.asarray(img.convert("L"), np.float32)
    paper = np.percentile(a, 90)
    dark = np.percentile(a, 0.5)
    if paper - dark < 30:
        raise ValueError("image has almost no contrast")
    return np.clip((paper - a) / (paper - dark), 0, 1)


def _bands(profile, min_gap):
    on = profile > 0
    bands, start, gap = [], None, 0
    for y, v in enumerate(on):
        if v:
            if start is None:
                start = y
            gap = 0
            end = y
        elif start is not None:
            gap += 1
            if gap > min_gap:
                bands.append([start, end + 1])
                start, gap = None, 0
    if start is not None:
        bands.append([start, end + 1])
    return bands


def find_rows(binary, merge_small=0.35):
    prof = binary.sum(1)
    prof = np.where(prof > max(2, 0.002 * binary.shape[1]), prof, 0)
    bands = _bands(prof, min_gap=2)
    if not bands:
        return []
    # merge slivers (accents, underscores, dotted rules) into their nearest neighbour
    changed = True
    while changed and len(bands) > 1:
        changed = False
        hs = np.array([b[1] - b[0] for b in bands])
        med = np.median(hs)
        for i, (y0, y1) in enumerate(bands):
            if y1 - y0 < merge_small * med:
                gap_up = y0 - bands[i - 1][1] if i > 0 else 1e9
                gap_dn = bands[i + 1][0] - y1 if i + 1 < len(bands) else 1e9
                if min(gap_up, gap_dn) < 0.6 * med:
                    j = i - 1 if gap_up <= gap_dn else i + 1
                    bands[j] = [min(bands[j][0], y0), max(bands[j][1], y1)]
                    del bands[i]
                    changed = True
                    break
    return bands


def segment_row(binary, y0, y1, n_expected):
    """Returns a list of (x0, x1, component-mask-in-band) clusters, left to right."""
    band = binary[y0:y1]
    h = y1 - y0
    lab, n = ndimage.label(band)
    objs = ndimage.find_objects(lab)
    comps = []
    for k, sl in enumerate(objs, 1):
        area = (lab[sl] == k).sum()
        if area < max(3, 0.0004 * h * h):
            continue
        comps.append([sl[1].start, sl[1].stop, {k}])
    comps.sort()
    clusters = []
    for x0, x1, ks in comps:     # merge horizontally overlapping components
        if clusters and clusters[-1][1] - x0 > 0.3 * min(x1 - x0, clusters[-1][1] - clusters[-1][0]):
            c = clusters[-1]
            c[1] = max(c[1], x1)
            c[2] |= ks
        else:
            clusters.append([x0, x1, set(ks)])
    while len(clusters) > n_expected:  # merge the pair giving the narrowest glyph (e.g. the strokes of ")
        widths = [max(clusters[i + 1][1], clusters[i][1]) - clusters[i][0] for i in range(len(clusters) - 1)]
        i = int(np.argmin(widths))
        a, b = clusters[i], clusters.pop(i + 1)
        a[1] = max(a[1], b[1])
        a[2] |= b[2]
    # too few: glyphs that touch or overlap.  Split the widest cluster (relative to
    # the row's median width) at its thinnest column of ink, away from its edges.
    tries = 0
    while 0 < len(clusters) < n_expected and tries < 4 * n_expected:
        tries += 1
        widths = np.array([c[1] - c[0] for c in clusters], float)
        i = int(np.argmax(widths))
        x0, x1, ks = clusters[i]
        ink = np.isin(lab[:, x0:x1], list(ks)).sum(0).astype(float)
        lo, hi = int(0.25 * len(ink)), int(0.75 * len(ink))
        if hi - lo < 2:
            break
        cut = x0 + lo + int(np.argmin(ink[lo:hi]))
        clusters[i:i + 1] = [[x0, cut, set(ks)], [cut, x1, set(ks)]]
    return lab, clusters


def parse_transcription(text):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.strip() == "#skip":
            rows.append(None)
        else:
            rows.append([c for c in line if not c.isspace()])
    return rows


def extract(img: Image.Image, transcription: str, cap_frac=None, debug_path=None,
            cell=SPECIMEN_CELL, verbose=True):
    """Returns (glyphs [N_GLYPHS, cell, cell] in [0,1], mask [N_GLYPHS])."""
    ink = _ink(img)
    binary = ink > 0.5
    rows = parse_transcription(transcription)
    bands = find_rows(binary)
    if len(bands) != len(rows):
        if debug_path:
            _debug(img, bands, [], debug_path)
        raise ValueError(f"found {len(bands)} rows of ink but the transcription has {len(rows)} lines; "
                         f"see --debug to adjust (add #skip lines for headers/rules)")

    found = []   # (char, x0, x1, top, bottom, row_index, crop, crop_top)
    debug_boxes = []
    for r, ((y0, y1), chars) in enumerate(zip(bands, rows)):
        if chars is None:
            continue
        lab, clusters = segment_row(binary, y0, y1, len(chars))
        if len(clusters) != len(chars):
            print(f"row {r + 1}: found {len(clusters)} glyphs, expected {len(chars)} "
                  f"({''.join(chars)!r}); skipping row", file=sys.stderr)
            continue
        for ch, (x0, x1, ks) in zip(chars, clusters):
            m = np.isin(lab[:, x0:x1], list(ks))
            m = ndimage.binary_dilation(m, iterations=2)
            crop = ink[y0:y1, x0:x1] * m
            ys = np.flatnonzero(crop.max(1) > 0.5)
            top, bot = y0 + ys[0], y0 + ys[-1] + 1
            found.append((ch, x0, x1, top, bot, r, crop, y0))
            debug_boxes.append((x0, top, x1, bot, ch))

    # baseline per row, then one scale for the whole specimen
    baselines = {}
    rows_found = sorted({f[5] for f in found})
    for r in rows_found:
        sit = [f[4] for f in found if f[5] == r and f[0] in BASELINE_SITTERS]
        if sit:
            baselines[r] = float(np.median(sit))
    # rows with nothing that sits on the baseline (e.g. _`{|}~): assume even line spacing,
    # i.e. the same baseline position relative to the row's ink band as other rows' bottoms,
    # extrapolated from a straight-line fit of baseline against band centre
    known = sorted(baselines)
    for r in rows_found:
        if r in baselines:
            continue
        if len(known) >= 2:
            c = np.array([(bands[k][0] + bands[k][1]) / 2 for k in known])
            b = np.array([baselines[k] for k in known])
            if np.ptp(c) > 0:
                slope, icpt = np.polyfit(c, b, 1)
                baselines[r] = float(slope * (bands[r][0] + bands[r][1]) / 2 + icpt)
                continue
        sit = [f[4] for f in found if f[5] == r and f[0] not in NO_BASELINE]
        if sit:
            baselines[r] = float(np.median(sit))
    caps = [baselines[f[5]] - f[3] for f in found if f[0] in CAP_FLAT_TOPS and f[5] in baselines]
    xs = [baselines[f[5]] - f[3] for f in found if f[0] in X_FLAT_TOPS and f[5] in baselines]
    target = cap_frac or REF_CAP_FRAC
    if caps:
        scale = target * cell / np.median(caps)
    elif xs:
        scale = (target * REF_X_FRAC / REF_CAP_FRAC) * cell / np.median(xs)
    else:
        raise ValueError("need at least some of " + "".join(sorted(CAP_FLAT_TOPS | X_FLAT_TOPS))
                         + " to measure the size of the type")

    glyphs = np.zeros((N_GLYPHS, cell, cell), np.float32)
    mask = np.zeros(N_GLYPHS, bool)
    for ch, x0, x1, top, bot, r, crop, crop_top in found:
        if ch not in CHAR_INDEX or r not in baselines:
            continue
        glyphs[CHAR_INDEX[ch]] = place_in_cell(crop, baselines[r] - crop_top, scale, cell)
        mask[CHAR_INDEX[ch]] = True
    if verbose:
        missing = "".join(c for c in CHARSET if not mask[CHAR_INDEX[c]])
        print(f"extracted {mask.sum()} of {N_GLYPHS} glyphs; missing: {missing!r}", file=sys.stderr)
    if debug_path:
        _debug(img, bands, debug_boxes, debug_path, baselines)
    return glyphs, mask


def _debug(img, bands, boxes, path, baselines=None):
    im = img.convert("RGB")
    d = ImageDraw.Draw(im)
    w = im.size[0]
    for i, (y0, y1) in enumerate(bands):
        d.rectangle([0, y0, w - 1, y1], outline=(0, 0, 255), width=3)
        d.text((4, y0 + 2), str(i + 1), fill=(0, 0, 255))
        if baselines and i in baselines:
            d.line([0, baselines[i], w, baselines[i]], fill=(0, 180, 0), width=2)
    for x0, y0, x1, y1, ch in boxes:
        d.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=2)
        d.text((x0, max(0, y0 - 12)), ch, fill=(255, 0, 0))
    im.save(path)
