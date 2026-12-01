"""Stage 2 - pixel cleanup: raw 512x512 image -> 32x32 sprite with a transparent background."""
from __future__ import annotations

import warnings

import numpy as np
from PIL import Image
from scipy import ndimage


def pad_to_square(img: Image.Image) -> Image.Image:
    img = img.convert("RGBA")
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def remove_background_floodfill(img: Image.Image, tolerance: float = 30.0) -> Image.Image:
    rgba = np.array(img.convert("RGBA"))
    rgb = rgba[..., :3].astype(np.float32)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg_color = np.median(border, axis=0)
    close = np.linalg.norm(rgb - bg_color, axis=-1) <= tolerance
    labels, _ = ndimage.label(close)  # 4-connected regions of background-like pixels
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    bg_mask = np.isin(labels, np.unique(edge[edge != 0]))
    rgba[..., 3] = np.where(bg_mask, 0, rgba[..., 3])
    return Image.fromarray(rgba, "RGBA")


def remove_background_rembg(img: Image.Image) -> Image.Image:
    try:
        from rembg import remove
    except ImportError as e:  # pragma: no cover
        raise ImportError("bg_method='rembg' needs `pip install rembg`") from e
    return remove(img.convert("RGBA"))

def _clear_edge_bands(rgba: np.ndarray, max_thickness: float = 0.25, min_thickness: float = 0.02, full: float = 0.9, gap: int = 8) -> None:
    """Edge-bar check to clear it."""
    h, w = rgba.shape[:2]
    filled = rgba[..., 3] > 0
    cols, rows = filled.mean(axis=0), filled.mean(axis=1)
    for frac, size, side in ((cols, w, "left"), (cols[::-1], w, "right"), (rows, h, "top"), (rows[::-1], h, "bottom")):
        limit, k = int(max_thickness * size), 0
        while k < limit and frac[k] >= full:
            k += 1
        if min_thickness * size <= k < limit and frac[k:k + gap].mean() < 0.6:
            if side == "left":
                rgba[:, :k, 3] = 0
            elif side == "right":
                rgba[:, w - k:, 3] = 0
            elif side == "top":
                rgba[:k, :, 3] = 0
            else:
                rgba[h - k:, :, 3] = 0

def remove_edge_bars(img: Image.Image, max_thickness: float = 0.25, min_length: float = 0.5) -> Image.Image:
    """Make thin strips that touch the image border transparent."""
    rgba = np.array(img.convert("RGBA"))
    _clear_edge_bands(rgba)
    h, w = rgba.shape[:2]
    labels, n = ndimage.label(rgba[..., 3] > 0, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        top, bottom, left, right = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        bh, bw = bottom - top, right - left
        touches = top == 0 or left == 0 or bottom == h or right == w
        vertical_bar = bw <= max_thickness * w and bh >= min_length * h
        horizontal_bar = bh <= max_thickness * h and bw >= min_length * w
        if touches and (vertical_bar or horizontal_bar):
            rgba[..., 3][labels == i] = 0
    return Image.fromarray(rgba, "RGBA")


def remove_background(img, method="floodfill", tolerance=30.0, edge_bars=True) -> Image.Image:
    if method == "floodfill":
        out = remove_background_floodfill(img, tolerance)
    elif method == "rembg":
        out = remove_background_rembg(img)
    elif method == "none":
        out = img.convert("RGBA")
    else:
        raise ValueError(f"unknown bg_method: {method}")
    return remove_edge_bars(out) if edge_bars else out


def snap_to_grid(img: Image.Image, grid_size=32, method="median", alpha_threshold=0.5) -> Image.Image:
    """Collapse an image into grid_size x grid_size cells, one color per cell.

    A cell is filled if at least `alpha_threshold` of its pixels are opaque, its color is
    the per channel median (or mean, or center pixel) of its opaque pixels.
    """
    img = pad_to_square(img)
    cell = max(1, round(img.size[0] / grid_size))
    side = cell * grid_size
    if img.size[0] != side:
        img = img.resize((side, side), Image.Resampling.NEAREST)
    a = np.asarray(img).astype(np.float32)
    cells = a.reshape(grid_size, cell, grid_size, cell, 4).transpose(0, 2, 1, 3, 4).reshape(grid_size, grid_size, cell * cell, 4)
    opaque_px = cells[..., 3] >= 128
    filled = opaque_px.mean(-1) >= alpha_threshold
    rgb = np.where(opaque_px[..., None], cells[..., :3], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # fully transparent cells
        if method == "median":
            col = np.nanmedian(rgb, axis=2)
        elif method == "mean":
            col = np.nanmean(rgb, axis=2)
        elif method == "center":
            col = cells[:, :, (cell // 2) * cell + cell // 2, :3]
        else:
            raise ValueError(f"unknown snap_method: {method}")
    out = np.zeros((grid_size, grid_size, 4), np.uint8)
    out[..., :3] = np.clip(np.rint(np.nan_to_num(col)), 0, 255).astype(np.uint8)
    out[..., 3] = np.where(filled, 255, 0)
    return Image.fromarray(out, "RGBA")


def naive_downscale(img: Image.Image, grid_size: int = 32) -> Image.Image:
    """Baseline: plain bilinear shrink, no background removal, no palette."""
    return img.convert("RGB").resize((grid_size, grid_size), Image.Resampling.BILINEAR).convert("RGBA")


def upscale_nearest(img: Image.Image, scale: int) -> Image.Image:
    return img.resize((img.size[0] * scale, img.size[1] * scale), Image.Resampling.NEAREST)


def composite_on(img: Image.Image, color=(255, 255, 255)) -> Image.Image:
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, color + (255,))
    return Image.alpha_composite(bg, img).convert("RGB")
