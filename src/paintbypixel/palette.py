"""Stage 3 - palette reduction: hundreds of shades -> a few numbered colors."""
from __future__ import annotations

from collections import Counter

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import deltaE_ciede2000, rgb2lab
from sklearn.cluster import KMeans

PALETTES = {
    "pico8": ["#000000", "#1D2B53", "#7E2553", "#008751", "#AB5236", "#5F574F", "#C2C3C7", "#FFF1E8",
              "#FF004D", "#FFA300", "#FFEC27", "#00E436", "#29ADFF", "#83769C", "#FF77A8", "#FFCCAA"],
}


def _hex(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _lab(rgb):
    return rgb2lab(rgb.reshape(-1, 1, 3).astype(np.float64) / 255.0).reshape(-1, 3)


def _nearest(px_lab, pal_lab):
    return ((px_lab[:, None, :] - pal_lab[None, :, :]) ** 2).sum(-1).argmin(1)


def compact(index_map, palette):
    """Drop unused colors and sort the palette dark -> light."""
    used = np.unique(index_map[index_map >= 0])
    if len(used) == 0:
        return index_map, palette[:0]
    pal = palette[used]
    order = np.argsort(pal @ np.array([0.299, 0.587, 0.114]), kind="stable")
    remap = np.full(len(palette), -1)
    remap[used[order]] = np.arange(len(used))
    return np.where(index_map >= 0, remap[np.clip(index_map, 0, None)], -1), pal[order].astype(np.uint8)


def quantize_sprite(sprite, method="kmeans", n_colors=12, fixed_palette="pico8", random_state=0):
    arr = np.asarray(sprite.convert("RGBA"))
    mask = arr[..., 3] > 0
    index_map = np.full(arr.shape[:2], -1, dtype=int)
    px = arr[mask][:, :3]
    if len(px) == 0:
        return index_map, np.zeros((0, 3), np.uint8)
    uniq = np.unique(px, axis=0)
    k = min(n_colors, len(uniq))
    if method == "kmeans":
        if len(uniq) <= k:
            palette, labels = uniq, _nearest(_lab(px), _lab(uniq))
        else:
            labels = KMeans(n_clusters=k, n_init=4, random_state=random_state).fit(_lab(px)).labels_
            palette = np.clip(np.rint(np.stack([px[labels == i].mean(0) for i in range(k)])), 0, 255).astype(np.uint8)
    elif method == "median_cut":
        q = Image.fromarray(px.reshape(1, -1, 3).astype(np.uint8), "RGB").quantize(
            colors=k, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        labels = np.asarray(q).reshape(-1).astype(int)
        palette = np.array(q.getpalette()[: 3 * (labels.max() + 1)]).reshape(-1, 3).astype(np.uint8)
    elif method == "fixed":
        palette = np.array([_hex(h) for h in PALETTES[fixed_palette]], np.uint8)
        labels = _nearest(_lab(px), _lab(palette))
        counts = Counter(labels.tolist())
        if len(counts) > n_colors:  # keep the n most-used colors
            keep = np.array([c for c, _ in counts.most_common(n_colors)])
            labels = keep[_nearest(_lab(px), _lab(palette[keep]))]
    else:
        raise ValueError(f"unknown palette method: {method}")
    index_map[mask] = labels
    return compact(index_map, palette)


def merge_similar_colors(index_map, palette, min_delta_e=6.0):
    """Fold colors closer than `min_delta_e` (CIEDE2000) into their more common neighbor:
    two near-identical shades with different numbers are frustrating in a puzzle."""
    idx, pal = compact(index_map, palette)
    while len(pal) > 1 and min_delta_e > 0:
        lab = _lab(pal)
        d = deltaE_ciede2000(lab[:, None, :], lab[None, :, :])
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] >= min_delta_e:
            break
        counts = np.bincount(idx[idx >= 0], minlength=len(pal))
        keep, drop = (i, j) if counts[i] >= counts[j] else (j, i)
        idx, pal = compact(np.where(idx == drop, keep, idx), pal)
    return idx, pal


def simplify_regions(index_map, min_region=3, max_iters=3):
    """Merge same-color regions smaller than `min_region` cells into their most common
    neighboring color (easy puzzle mode)."""
    if min_region <= 1:
        return index_map
    idx = index_map.copy()
    cross = ndimage.generate_binary_structure(2, 1)
    for _ in range(max_iters):
        changed = False
        for v in np.unique(idx[idx >= 0]):
            labels, n = ndimage.label(idx == v)
            if not n:
                continue
            sizes = ndimage.sum(np.ones_like(labels), labels, index=np.arange(1, n + 1))
            for comp_id in np.nonzero(sizes < min_region)[0] + 1:
                comp = labels == comp_id
                ring = ndimage.binary_dilation(comp, structure=cross) & ~comp
                neigh = idx[ring]
                neigh = neigh[(neigh >= 0) & (neigh != v)]
                if len(neigh):
                    idx[comp] = Counter(neigh.tolist()).most_common(1)[0][0]
                    changed = True
        if not changed:
            break
    return idx


def indexed_to_image(index_map, palette):
    h, w = index_map.shape
    out = np.zeros((h, w, 4), np.uint8)
    m = index_map >= 0
    if len(palette):
        out[m, :3] = palette[index_map[m]]
    out[m, 3] = 255
    return Image.fromarray(out, "RGBA")
