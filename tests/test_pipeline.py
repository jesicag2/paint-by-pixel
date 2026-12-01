"""Tests on a synthetic 'SD-like' image.
Run: pytest -q
"""
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from paintbypixel.cleanup import naive_downscale, remove_background, remove_edge_bars
from paintbypixel.config import load_config
from paintbypixel.palette import quantize_sprite, simplify_regions
from paintbypixel.pipeline import clean_sprite
from paintbypixel.puzzle import count_small_regions, export_pdf, make_puzzle, render_puzzle

CFG = load_config()


def sprite32():
    """A 32x32 'strawberry': red body, darker outline, green leaves, transparent background."""
    s = np.zeros((32, 32, 4), np.uint8)
    yy, xx = np.mgrid[:32, :32]
    body = (xx - 16) ** 2 / 100 + (yy - 18) ** 2 / 120 <= 1
    outline = ((xx - 16) ** 2 / 110 + (yy - 18) ** 2 / 132 <= 1) & ~body
    s[outline] = (120, 20, 30, 255)
    s[body] = (230, 50, 60, 255)
    s[(yy >= 6) & (yy <= 9) & (abs(xx - 16) <= 5)] = (60, 170, 70, 255)
    return Image.fromarray(s, "RGBA")


def sd_like(with_bar=False):
    """Enlarge to 512 on white, then blur + noise like a messy diffusion output."""
    big = Image.new("RGBA", (512, 512), (255, 255, 255, 255))
    big.alpha_composite(sprite32().resize((512, 512), Image.Resampling.NEAREST))
    if with_bar:
        ImageDraw.Draw(big).rectangle([0, 0, 40, 511], fill=(0, 0, 0, 255))  # the baseline's black bar
    big = big.convert("RGB").filter(ImageFilter.GaussianBlur(2))
    a = np.asarray(big).astype(int) + np.random.default_rng(0).integers(-6, 7, (512, 512, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def test_background_removed_and_grid():
    snapped = clean_sprite(sd_like(), CFG)
    assert snapped.size == (32, 32)
    orig = np.asarray(sprite32())[..., 3] > 0
    got = np.asarray(snapped)[..., 3] > 0
    assert (orig == got).mean() > 0.95


def test_edge_bar_removed():
    no_bg = remove_background(sd_like(with_bar=True), "floodfill", 30, edge_bars=False)
    assert np.asarray(no_bg)[256, 10, 3] == 255          # bar still there
    fixed = remove_edge_bars(no_bg)
    assert np.asarray(fixed)[256, 10, 3] == 0            # barremoved by the bar rule
    assert np.asarray(fixed)[256, 256, 3] == 255         # the object is kept


@pytest.mark.parametrize("method", ["kmeans", "median_cut", "fixed"])
def test_palette_methods(method):
    snapped = clean_sprite(sd_like(), CFG)
    idx, pal = quantize_sprite(snapped, method, 8)
    assert len(pal) <= 8 and idx.max() < len(pal)

def test_simplify_merges_single_cells():
    idx = np.zeros((5, 5), int)
    idx[2, 2] = 1
    assert (simplify_regions(idx, 2) == 0).all()


def test_puzzle_easy_vs_hard(tmp_path):
    snapped = clean_sprite(sd_like(), CFG)
    hard, easy = make_puzzle(snapped, CFG, "hard"), make_puzzle(snapped, CFG, "easy")
    assert easy.n_colors <= CFG["puzzle"]["easy_n_colors"]
    assert count_small_regions(easy.index_map) <= count_small_regions(hard.index_map)
    assert render_puzzle(hard).size[0] > 32 * 20
    export_pdf(hard, str(tmp_path / "p.pdf"))
    assert (tmp_path / "p.pdf").stat().st_size > 1000


def test_edge_bar_removed_even_with_background_specks():
    """Regression test: in real baseline images, faint background specks connected the black
    bar to the object.
    """
    rng = np.random.default_rng(0)
    im = Image.new("RGB", (512, 512), (245, 243, 240))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 38, 511], fill=(5, 5, 5))
    d.ellipse([150, 120, 400, 420], fill=(230, 60, 60))
    a = np.asarray(im).copy()
    a[rng.integers(0, 512, 4000), rng.integers(39, 512, 4000)] = (190, 185, 180)
    a[260, 39:150] = (180, 175, 170) 
    nb = np.asarray(remove_background(Image.fromarray(a), "floodfill", 30))
    assert nb[256, 10, 3] == 0 and nb[270, 275, 3] == 255


def test_object_touching_edge_is_kept():
    im = Image.new("RGB", (512, 512), (250, 250, 250))
    ImageDraw.Draw(im).ellipse([-60, 100, 300, 420], fill=(40, 160, 70))
    assert np.asarray(remove_background(im, "floodfill", 30))[260, 5, 3] == 255
