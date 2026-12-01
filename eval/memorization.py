"""Memorization check: is a generated image a near-copy of a training sprite

For every raw output, find its most similar training image by CLIP image embedding
(cosine similarity). The base model never saw this dataset, so it is the control:
if the LoRA's similarities sit above base's, the LoRA is copying.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from PIL import Image

from paintbypixel.config import load_config, resolve
from paintbypixel.metrics import CLIPScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--train-dir", default="data/processed/train")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--top", type=int, default=6, help="closest pairs to show in the figure")
    args = ap.parse_args()

    cfg = load_config(args.config)
    scorer = CLIPScorer(cfg["eval"]["clip_model"])
    train = sorted(resolve(args.train_dir).glob("*.png"))
    small = lambda f: Image.open(f).convert("RGB").resize((224, 224))  # small copies keep memory low
    train_emb = scorer.embed_images([small(f) for f in train])
    res = resolve(cfg["eval"]["results_dir"])
    (res / "figures").mkdir(parents=True, exist_ok=True)

    rows = []
    for v in args.variants:
        files = sorted((resolve(cfg["eval"]["out_dir"]) / "raw" / v).glob("*.png"))
        sims = scorer.embed_images([small(f) for f in files]) @ train_emb.T
        nn, best = sims.argmax(1), sims.max(1)
        rows += [{"variant": v, "file": f.name, "nearest_train": train[j].name, "cosine": float(s)}
                 for f, j, s in zip(files, nn, best)]
        order = np.argsort(-best)[: args.top]
        fig = Image.new("RGB", (512, len(order) * 256), "white")
        for r, i in enumerate(order):
            fig.paste(Image.open(files[i]).convert("RGB").resize((256, 256)), (0, r * 256))
            fig.paste(Image.open(train[nn[i]]).convert("RGB").resize((256, 256), Image.Resampling.NEAREST), (256, r * 256))
        fig.save(res / "figures" / f"nearest_{v}.png")

    df = pd.DataFrame(rows)
    df.to_csv(res / "memorization.csv", index=False)
    print(df.groupby("variant").cosine.describe(percentiles=[0.5, 0.9, 0.99]).round(3))


if __name__ == "__main__":
    main()
