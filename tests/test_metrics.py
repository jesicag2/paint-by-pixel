"""Tests for the evaluation metrics on a synthetic 'SD-like' image.
Run: pytest -q
"""
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from paintbypixel.cleanup import naive_downscale
from paintbypixel.config import load_config
from paintbypixel.metrics import distinct_colors, grid_cleanliness, mean_ciede2000
from paintbypixel.pipeline import clean_sprite
from paintbypixel.puzzle import make_puzzle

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
        ImageDraw.Draw(big).rectangle([0, 0, 40, 511], fill=(0, 0, 0, 255))  # the baseline black bar
    big = big.convert("RGB").filter(ImageFilter.GaussianBlur(2))
    a = np.asarray(big).astype(int) + np.random.default_rng(0).integers(-6, 7, (512, 512, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def test_grid_cleanliness_orders_correctly():
    clean = Image.new("RGB", (512, 512), "white")
    big = sprite32().resize((512, 512), Image.Resampling.NEAREST)
    clean.paste(big, mask=big)
    assert grid_cleanliness(clean) == pytest.approx(0.0)
    assert grid_cleanliness(sd_like()) > 1.0


def test_naive_baseline_has_more_colors():
    raw = sd_like()
    assert distinct_colors(naive_downscale(raw)) > distinct_colors(make_puzzle(clean_sprite(raw, CFG), CFG).solution())



def test_palette_color_error_small():
    snapped = clean_sprite(sd_like(), CFG)
    assert mean_ciede2000(snapped, make_puzzle(snapped, CFG).solution()) < 10
