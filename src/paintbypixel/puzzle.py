"""Stage 4 - color-by-number: number the colors, draw the puzzle page, export a PDF."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .palette import compact, indexed_to_image, merge_similar_colors, quantize_sprite, simplify_regions


@dataclass
class Puzzle:
    index_map: np.ndarray  
    palette: np.ndarray 
    difficulty: str
    method: str

    @property
    def n_colors(self):
        return len(self.palette)

    def solution(self) -> Image.Image:
        """The finished sprite (one pixel per cell, transparent background)."""
        return indexed_to_image(self.index_map, self.palette)


def make_puzzle(snapped, cfg, difficulty="hard", method=None) -> Puzzle:
    method = method or cfg["palette"]["method"]
    if difficulty == "easy":
        n, min_region = cfg["puzzle"]["easy_n_colors"], cfg["puzzle"]["easy_min_region"]
    elif difficulty == "hard":
        n, min_region = cfg["palette"]["n_colors"], cfg["puzzle"]["hard_min_region"]
    else:
        raise ValueError(f"unknown difficulty: {difficulty}")
    idx, pal = quantize_sprite(snapped, method, n, cfg["palette"]["fixed_palette"])
    idx, pal = merge_similar_colors(idx, pal, cfg["puzzle"].get("min_color_delta_e", 0))
    idx, pal = compact(simplify_regions(idx, min_region), pal)
    return Puzzle(idx, pal, difficulty, method)


def count_small_regions(index_map, max_size=1) -> int:
    """How many same-color regions have <= max_size cells."""
    total = 0
    for v in np.unique(index_map[index_map >= 0]):
        labels, n = ndimage.label(index_map == v)
        if n:
            sizes = ndimage.sum(np.ones_like(labels), labels, index=np.arange(1, n + 1))
            total += int((sizes <= max_size).sum())
    return total


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_puzzle(p: Puzzle, cell_px=24, colored=False, margin=16) -> Image.Image:
    """Printable page: numbered grid, thick lines between colors, color legend."""
    h, w = p.index_map.shape
    rows = int(np.ceil(p.n_colors / 6)) if p.n_colors else 0
    legend_h = rows * (cell_px + 10) + (margin if rows else 0)
    W, H = w * cell_px + 2 * margin, h * cell_px + 2 * margin + legend_h
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    font = _font(max(8, int(cell_px * 0.5)))
    idx = p.index_map

    def xy(r, c):
        return margin + c * cell_px, margin + r * cell_px

    for r in range(h):
        for c in range(w):
            v = idx[r, c]
            if v < 0:
                continue
            x, y = xy(r, c)
            fill = tuple(int(t) for t in p.palette[v]) if colored else "white"
            d.rectangle([x, y, x + cell_px, y + cell_px], fill=fill, outline=(190, 190, 190))
            if not colored:
                d.text((x + cell_px / 2, y + cell_px / 2), str(v + 1), fill=(90, 90, 90), font=font, anchor="mm")
    for r in range(h):  # thick lines where the color changes or the sprite ends
        for c in range(w):
            v, (x, y) = idx[r, c], xy(r, c)
            right = idx[r, c + 1] if c + 1 < w else -1
            down = idx[r + 1, c] if r + 1 < h else -1
            if (v >= 0 or right >= 0) and v != right:
                d.line([x + cell_px, y, x + cell_px, y + cell_px], fill="black", width=2)
            if (v >= 0 or down >= 0) and v != down:
                d.line([x, y + cell_px, x + cell_px, y + cell_px], fill="black", width=2)
            if c == 0 and v >= 0:
                d.line([x, y, x, y + cell_px], fill="black", width=2)
            if r == 0 and v >= 0:
                d.line([x, y, x + cell_px, y], fill="black", width=2)
    top, slot = margin + h * cell_px + margin, (W - 2 * margin) // 6
    for i, col in enumerate(p.palette):
        rr, cc = divmod(i, 6)
        x, y = margin + cc * slot, top + rr * (cell_px + 10)
        d.rectangle([x, y, x + cell_px, y + cell_px], fill=tuple(int(t) for t in col), outline="black")
        d.text((x + cell_px + 6, y + cell_px / 2), str(i + 1), fill="black", font=font, anchor="lm")
    return img


def export_pdf(p: Puzzle, path: str, cell_px=24) -> str:
    """Two pages: the puzzle, then the colored answer key."""
    pages = [render_puzzle(p, cell_px), render_puzzle(p, cell_px, colored=True)]
    pages[0].save(path, "PDF", save_all=True, append_images=pages[1:], resolution=150)
    return path
