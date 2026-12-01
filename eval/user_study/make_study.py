"""Build the user study (a blind preference survey): base vs. LoRA sprites, same cleanup pipeline.

10 prompts (2 per category, fixed random choice), seed 0, cleaned 32x32 sprites shown
side by side as "A" and "B" with sides randomized. Each pair gets three questions:
  recog - "Which one looks more like a <subject>?"         (recognizability)
  pixel - "Which one is better pixel art?"                 (quality)
  color - "Which one would you rather color as a puzzle?"  (puzzle usability)
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

from paintbypixel.cleanup import composite_on, upscale_nearest
from paintbypixel.config import load_config, read_prompts, resolve

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--a", default="base")
    ap.add_argument("--b", required=True)
    ap.add_argument("--per-category", type=int, default=2)
    ap.add_argument("--seed", type=int, default=649)
    args = ap.parse_args()

    cfg = load_config(args.config)
    rng = random.Random(args.seed)
    sprites = resolve(cfg["eval"]["out_dir"]) / "sprites"
    s0 = cfg["generation"]["seeds"][0]
    items = HERE / "items"
    items.mkdir(exist_ok=True)

    by_cat = {}
    for p in read_prompts(cfg):
        by_cat.setdefault(p["category"], []).append(p)
    chosen = [p for cat in sorted(by_cat) for p in rng.sample(by_cat[cat], args.per_category)]
    rng.shuffle(chosen)

    key, md = [], ["# Form questions (one section per pair; add the image, then 3 multiple-choice questions A/B)\n"]
    for n, p in enumerate(chosen, 1):
        code = f"P{n:02d}"
        left, right = (args.a, args.b) if rng.random() < 0.5 else (args.b, args.a)
        pair = Image.new("RGB", (256 * 2 + 48, 256 + 36), "white")
        d = ImageDraw.Draw(pair)
        for i, v in enumerate((left, right)):
            im = Image.open(sprites / f"{v}_clean" / f"{p['id']:03d}_s{s0}.png")
            pair.paste(upscale_nearest(composite_on(im), 8), (i * (256 + 48), 36))
            d.text((i * (256 + 48) + 120, 8), "AB"[i], fill="black")
        pair.save(items / f"{code}.png")
        key.append({"code": code, "prompt_id": p["id"], "subject": p["subject"], "A": left, "B": right})
        md += [f"## {code} (image items/{code}.png)",
               f"- {code} recog: Which one looks more like a {p['subject']}?  (A / B)",
               f"- {code} pixel: Which one is better pixel art?  (A / B)",
               f"- {code} color: Which one would you rather color as a color-by-number puzzle?  (A / B)", ""]

    with open(HERE / "answer_key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    (HERE / "form_questions.md").write_text("\n".join(md))
    print(f"{len(chosen)} pairs -> {items}; questions in form_questions.md")


if __name__ == "__main__":
    main()
