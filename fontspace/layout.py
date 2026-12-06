"""The canonical glyph set, cell geometry and specimen layout.

Every glyph lives in a square cell of `res` pixels.  The geometry is fixed in
units of the cell so that size, proportion, x-height, ascenders and descenders
are comparable across fonts:

  * the em square is EM_FRAC * res pixels tall
  * the baseline is BASELINE_FRAC * res pixels from the top of the cell
  * each glyph's ink is centred horizontally in the cell

The canonical specimen is a GRID_COLS x GRID_ROWS grid of such cells, in
CHARSET order, black ink on white, with no labels or rules.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

# Printable ASCII without space: 94 glyphs.
CHARSET = "".join(chr(c) for c in range(33, 127))
N_GLYPHS = len(CHARSET)
CHAR_INDEX = {c: i for i, c in enumerate(CHARSET)}

EM_FRAC = 0.66
BASELINE_FRAC = 0.75

GRID_COLS = 16
GRID_ROWS = (N_GLYPHS + GRID_COLS - 1) // GRID_COLS  # 6

SPECIMEN_CELL = 128  # pixel size of a cell in canonical specimen images

# Glyphs whose bottoms sit on the baseline / tops at cap height or x-height
# without overshoot; used to measure scans.
BASELINE_SITTERS = set("ABDEFHIKLMNPRTUVWXZbdfhiklmnrxz1247!.:?#%&")
CAP_FLAT_TOPS = set("BDEFHIKLMNPRTUVWXZ")
X_FLAT_TOPS = set("vwxz")

# Glyphs used by default for few-shot demos.
DEMO_WORD = "Hamburgefonts"


def specimen_size(cell: int = SPECIMEN_CELL) -> tuple[int, int]:
    return GRID_COLS * cell, GRID_ROWS * cell


def compose_specimen(glyphs: np.ndarray, mask: np.ndarray | None = None,
                     cell: int = SPECIMEN_CELL) -> Image.Image:
    """glyphs: [N_GLYPHS, r, r] ink coverage in [0, 1] (1 = ink).

    Returns a white-background grayscale specimen image.  Masked-out glyphs
    are left blank.
    """
    w, h = specimen_size(cell)
    out = Image.new("L", (w, h), 255)
    for i in range(N_GLYPHS):
        if mask is not None and not mask[i]:
            continue
        g = np.clip(glyphs[i], 0, 1)
        im = Image.fromarray((255 - g * 255).round().astype(np.uint8))
        if im.size[0] != cell:
            im = im.resize((cell, cell), Image.LANCZOS)
        r, c = divmod(i, GRID_COLS)
        out.paste(im, (c * cell, r * cell))
    return out


def slice_specimen(img: Image.Image, res: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut a canonical specimen back into glyph cells.

    Returns (glyphs [N_GLYPHS, res, res] float in [0,1], mask [N_GLYPHS] bool),
    where blank cells are reported as missing.
    """
    img = img.convert("L")
    w, h = img.size
    cw, ch = w / GRID_COLS, h / GRID_ROWS
    ink = 1.0 - np.asarray(img, dtype=np.float32) / 255.0
    glyphs = np.zeros((N_GLYPHS, res, res), np.float32)
    mask = np.zeros(N_GLYPHS, bool)
    for i in range(N_GLYPHS):
        r, c = divmod(i, GRID_COLS)
        x0, y0 = round(c * cw), round(r * ch)
        x1, y1 = round((c + 1) * cw), round((r + 1) * ch)
        cell = ink[y0:y1, x0:x1]
        if cell.max() < 0.25:
            continue
        im = Image.fromarray((cell * 255).astype(np.uint8)).resize((res, res), Image.BOX)
        glyphs[i] = np.asarray(im, np.float32) / 255.0
        mask[i] = True
    return glyphs, mask


def place_in_cell(ink: np.ndarray, baseline_y: float, scale: float, res: int) -> np.ndarray:
    """Place an ink crop into a canonical cell.

    ink: [h, w] coverage in [0,1] cropped tightly in x; baseline_y is the
    baseline position in the crop's pixel rows (may be outside the crop);
    scale converts crop pixels to *cell* pixels at resolution `res`.
    """
    h, w = ink.shape
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    im = Image.fromarray((np.clip(ink, 0, 1) * 255).astype(np.uint8))
    im = im.resize((nw, nh), Image.LANCZOS if scale < 1 else Image.BICUBIC)
    g = np.asarray(im, np.float32) / 255.0
    out = np.zeros((res, res), np.float32)
    top = round(BASELINE_FRAC * res - baseline_y * scale)
    left = round((res - nw) / 2)
    # paste with clipping
    sy0, sx0 = max(0, -top), max(0, -left)
    dy0, dx0 = max(0, top), max(0, left)
    hh = min(nh - sy0, res - dy0)
    ww = min(nw - sx0, res - dx0)
    if hh > 0 and ww > 0:
        out[dy0:dy0 + hh, dx0:dx0 + ww] = g[sy0:sy0 + hh, sx0:sx0 + ww]
    return out
