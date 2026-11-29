"""Turn downloaded CC0 sprites into 512x512 LoRA training images."""
from __future__ import annotations

import argparse
import csv
import hashlib

import numpy as np
from PIL import Image

from paintbypixel.config import resolve


def to_training_image(img: Image.Image, grid: int = 32, out_size: int = 512):
    img = img.convert("RGBA")
    bbox = img.getchannel("A").getbbox()
    if bbox is None:
        return None, "empty"
    img = img.crop(bbox)
    w, h = img.size
    if max(w, h) > grid:
        return None, f"too large ({w}x{h} > {grid})"
    k = grid // max(w, h)  # biggest whole-number scale that still fits
    img = img.resize((w * k, h * k), Image.Resampling.NEAREST)
    canvas = Image.new("RGBA", (grid, grid), (255, 255, 255, 255))
    canvas.alpha_composite(img, ((grid - img.size[0]) // 2, (grid - img.size[1]) // 2))
    return canvas.convert("RGB").resize((out_size, out_size), Image.Resampling.NEAREST), "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--grid", type=int, default=32)
    args = ap.parse_args()

    raw, out = resolve(args.raw), resolve(args.out)
    (out / "train").mkdir(parents=True, exist_ok=True)
    seen, rows, skipped = set(), [], {}
    for f in sorted(raw.rglob("*.png")):
        source = f.relative_to(raw).parts[0]
        try:
            im = Image.open(f)
        except Exception:  # noqa: BLE001 - unreadable file
            skipped["unreadable"] = skipped.get("unreadable", 0) + 1
            continue
        res, why = to_training_image(im, args.grid)
        if res is None:
            key = why.split(" (")[0]
            skipped[key] = skipped.get(key, 0) + 1
            continue
        digest = hashlib.sha1(np.asarray(res).tobytes()).hexdigest()
        if digest in seen:  # exact duplicate after processing
            skipped["duplicate"] = skipped.get("duplicate", 0) + 1
            continue
        seen.add(digest)
        name = f"{source}_{f.stem}".replace(" ", "_") + ".png"
        res.save(out / "train" / name)
        rows.append({"file_name": name, "source": source, "orig_path": str(f.relative_to(raw)),
                     "orig_w": im.size[0], "orig_h": im.size[1], "sha1": digest})

    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file_name", "source", "orig_path", "orig_w", "orig_h", "sha1"])
        w.writeheader()
        w.writerows(rows)
    print(f"kept {len(rows)} -> {out/'train'}")
    print("skipped:", skipped or "none")


if __name__ == "__main__":
    main()
