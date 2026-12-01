"""raw image -> clean 32x32 sprite -> puzzle."""
from __future__ import annotations

from .cleanup import remove_background, snap_to_grid
from .puzzle import make_puzzle


def clean_sprite(raw, cfg, bg_method=None):
    """Stage 2: background removal at full size, then snap to the grid."""
    c = cfg["cleanup"]
    no_bg = remove_background(raw, bg_method or c["bg_method"], c["bg_tolerance"], c.get("remove_edge_bars", True))
    return snap_to_grid(no_bg, c["grid_size"], c["snap_method"], c["alpha_threshold"])


def raw_to_puzzle(raw, cfg, difficulty="hard", method=None):
    snapped = clean_sprite(raw, cfg)
    return snapped, make_puzzle(snapped, cfg, difficulty, method)
