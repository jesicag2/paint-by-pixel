"""Cut a regular sprite sheet into one file per sprite."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("--tile", type=int, required=True, help="tile width/height in px")
    ap.add_argument("--spacing", type=int, default=0, help="gap between tiles in px")
    ap.add_argument("--margin", type=int, default=0, help="border around the sheet in px")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sheet = Image.open(args.sheet).convert("RGBA")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    step = args.tile + args.spacing
    n = 0
    for r, y in enumerate(range(args.margin, sheet.height - args.tile + 1, step)):
        for c, x in enumerate(range(args.margin, sheet.width - args.tile + 1, step)):
            tile = sheet.crop((x, y, x + args.tile, y + args.tile))
            if tile.getchannel("A").getbbox() is None:  # nothing drawn in this tile
                continue
            tile.save(out / f"{Path(args.sheet).stem}_r{r:02d}c{c:02d}.png")
            n += 1
    print(f"wrote {n} tiles -> {out}")


if __name__ == "__main__":
    main()
