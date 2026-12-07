"""Render font files (including variable-font instances) into canonical glyph cells."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont, TTCollection

from .layout import CHARSET, N_GLYPHS, EM_FRAC, BASELINE_FRAC, place_in_cell

SUPERSAMPLE = 4
WIDTH_CLASS_PCT = {1: 50, 2: 62.5, 3: 75, 4: 87.5, 5: 100, 6: 112.5, 7: 125, 8: 150, 9: 200}
WEIGHT_STOPS = [100, 200, 300, 400, 500, 600, 700, 800, 900]
SKIP_NAME = re.compile(r"barcode|icon|emoji|symbol|ornament|dingbat|wingding|webdings|braille|"
                       r"flags|blank|redacted|material|bitmap|pixel ?art|"
                       # not text fonts, though their names don't say so
                       r"yarndings|libertinus keyboard|linefont|wavefont|^flow (block|circular|rounded)|"
                       r"betania patmos guide ?line|jsmath cm(ex|sy)10", re.I)


@dataclass
class Style:
    path: str
    face: int
    family: str
    weight: float
    italic: bool
    width: float
    coords: dict = field(default_factory=dict)   # variable-font axis tag -> value
    category: str = ""

    def to_json(self):
        return asdict(self)

    @property
    def label(self):
        s = f"{self.family} w{int(self.weight)}"
        if self.width != 100:
            s += f" wd{self.width:g}"
        if self.italic:
            s += " italic"
        return s


def _name(tt, *ids):
    for i in ids:
        n = tt["name"].getDebugName(i)
        if n:
            return n.strip()
    return "?"


def _gf_metadata(path):
    import os
    md = os.path.join(os.path.dirname(path), "METADATA.pb")
    try:
        return open(md, encoding="utf8").read()
    except OSError:
        return ""


def _gf_category(path):
    m = re.search(r'category:\s*"(\w+)"', _gf_metadata(path))
    return m.group(1) if m else ""


def is_excluded(path, family):
    """Not a text font: a dingbat, barcode, placeholder or symbol font, by name
    or by Google Fonts' own classification."""
    return bool(SKIP_NAME.search(family)) or 'classifications: "SYMBOLS"' in _gf_metadata(path)


def list_styles(path: str) -> list[Style]:
    """Enumerate the styles to render from one font file.

    Static fonts give one style.  Variable fonts give instances along the
    weight axis (and italic/slant and width axes when present), so the dataset
    contains evenly spaced weights of the same design.
    """
    if path.lower().endswith((".ttc", ".otc")):
        faces = [(i, f) for i, f in enumerate(TTCollection(path, lazy=True).fonts)]
    else:
        faces = [(0, TTFont(path, lazy=True))]
    out = []
    category = _gf_category(path)
    for idx, tt in faces:
        try:
            cmap = tt.getBestCmap() or {}
        except Exception:
            continue
        if not all(ord(c) in cmap for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"):
            continue
        family = _name(tt, 16, 1)
        if is_excluded(path, family) or "COLR" in tt or "CBDT" in tt or "sbix" in tt:
            continue
        os2 = tt["OS/2"] if "OS/2" in tt else None
        base_w = float(os2.usWeightClass) if os2 else 400.0
        if base_w < 50:   # some fonts use 1..9
            base_w *= 100
        base_w = min(max(base_w, 100), 1000)
        italic = bool((os2 and os2.fsSelection & 0x201) or tt["head"].macStyle & 2
                      or ("post" in tt and abs(tt["post"].italicAngle) > 0.5))
        width = WIDTH_CLASS_PCT.get(os2.usWidthClass if os2 else 5, 100)

        if "fvar" not in tt:
            out.append(Style(path, idx, family, base_w, italic, width, {}, category))
            continue
        axes = {a.axisTag: (a.minValue, a.defaultValue, a.maxValue) for a in tt["fvar"].axes}
        weights = [base_w]
        if "wght" in axes:
            lo, _, hi = axes["wght"]
            weights = [w for w in WEIGHT_STOPS if lo <= w <= hi] or [axes["wght"][1]]
        slants = [(None, italic)]
        if "ital" in axes and axes["ital"][2] >= 1:
            slants = [(("ital", 0.0), False), (("ital", 1.0), True)]
        elif "slnt" in axes and axes["slnt"][0] < -4:
            slants = [(("slnt", 0.0), False), (("slnt", axes["slnt"][0]), True)]
        widths = [None]
        if "wdth" in axes:
            lo, _, hi = axes["wdth"]
            widths = [None] + [w for w in (75, 125) if lo <= w <= hi and w != axes["wdth"][1]]
        for wd in widths:
            for w in weights:
                if wd is not None and w not in (400, 700):
                    continue
                for sl, it in slants:
                    coords = {}
                    if "wght" in axes:
                        coords["wght"] = w
                    if sl:
                        coords[sl[0]] = sl[1]
                    if wd is not None:
                        coords["wdth"] = wd
                    width_pct = wd if wd is not None else (axes["wdth"][1] if "wdth" in axes else width)
                    out.append(Style(path, idx, family, float(w), it, float(width_pct), coords, category))
    return out


def load_pil_font(style: Style, size: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(style.path, size, index=style.face)
    if style.coords:
        tt = TTFont(style.path, fontNumber=style.face, lazy=True) if style.path.lower().endswith(
            (".ttc", ".otc")) else TTFont(style.path, lazy=True)
        vals = []
        for a in tt["fvar"].axes:
            vals.append(style.coords.get(a.axisTag, a.defaultValue))
        font.set_variation_by_axes(vals)
    return font


def render_style(style: Style, res: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (glyphs uint8 [N_GLYPHS, res, res] with 255 = ink, mask bool [N_GLYPHS])."""
    ss = SUPERSAMPLE
    big = res * ss
    font = load_pil_font(style, round(EM_FRAC * big))
    tt = TTFont(style.path, fontNumber=style.face, lazy=True)
    cmap = tt.getBestCmap() or {}
    glyphs = np.zeros((N_GLYPHS, res, res), np.uint8)
    mask = np.zeros(N_GLYPHS, bool)
    W, H = big * 4, big
    baseline = BASELINE_FRAC * big
    for i, ch in enumerate(CHARSET):
        if ord(ch) not in cmap:
            continue
        canvas = Image.new("L", (W, H), 0)
        ImageDraw.Draw(canvas).text((big, baseline), ch, font=font, fill=255, anchor="ls")
        a = np.asarray(canvas, np.float32) / 255.0
        cols = np.where(a.max(0) > 0.02)[0]
        if len(cols) == 0:
            continue
        crop = a[:, cols[0]:cols[-1] + 1]
        g = place_in_cell(crop, baseline, 1.0 / ss, res)
        glyphs[i] = (g * 255).round().astype(np.uint8)
        mask[i] = True
    return glyphs, mask
