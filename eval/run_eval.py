"""Score every generated image under every pipeline configuration.

For each model variant V found in outputs/eval/raw/ (e.g. base, lora_r16):
  V_raw    the raw 512px image                  grid cleanliness, colors, CLIP
  V_naive  plain bilinear shrink to 32x32       colors, CLIP                    (naive baseline)
  V_clean  the SAME cleanup + palette for all   colors, CLIP, puzzle metrics
base_clean vs lora_clean isolates the effect of fine-tuning: same prompts, seeds,
sampler and cleanup pipeline.
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from paintbypixel.cleanup import composite_on, naive_downscale
from paintbypixel.config import load_config, read_prompts, resolve
from paintbypixel.metrics import CLIPScorer, distinct_colors, grid_cleanliness, mean_ciede2000, opaque_fraction
from paintbypixel.pipeline import clean_sprite
from paintbypixel.puzzle import count_small_regions, make_puzzle, render_puzzle


def md_table(df, fmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def tile(im, size=160):
    return composite_on(im).resize((size, size), Image.Resampling.NEAREST)


def contact_sheet(images, labels, cols=8, cell=128):
    rows = int(np.ceil(len(images) / cols))
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 16)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (im, lab) in enumerate(zip(images, labels)):
        r, c = divmod(i, cols)
        sheet.paste(tile(im, cell), (c * cell, r * (cell + 16)))
        d.text((c * cell + 2, r * (cell + 16) + cell + 2), lab[:22], fill="black")
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="re-score models already saved in results/cache/")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_root = resolve(cfg["eval"]["out_dir"]) / "raw"
    sprite_root = resolve(cfg["eval"]["out_dir"]) / "sprites"
    res = resolve(cfg["eval"]["results_dir"])
    (res / "figures").mkdir(parents=True, exist_ok=True)
    variants = args.variants or sorted(p.name for p in raw_root.iterdir() if (p / "manifest.csv").exists())
    method0, grid = cfg["palette"]["method"], cfg["cleanup"]["grid_size"]
    lo, hi = cfg["eval"]["usable_min_opaque"], cfg["eval"]["usable_max_opaque"]

    # score one at a time to not loose connection 
    cache = res / "cache"
    cache.mkdir(exist_ok=True)
    scorer, txt, pos = None, None, None
    frames, pal_frames, safety_rows = [], [], []
    for v in variants:
        man = pd.read_csv(raw_root / v / "manifest.csv").drop_duplicates("file", keep="last")
        if "safety_mode" not in man.columns:
            man["safety_mode"] = "on"
        safety_rows.append({"variant": v, "images": len(man), "flagged": int(man.nsfw_flag.sum()),
                            "flag_rate": float(man.nsfw_flag.mean())})
        done, done_pal = cache / f"per_image_{v}.csv", cache / f"palette_{v}.csv"
        if done.exists() and done_pal.exists() and not args.fresh:
            frames.append(pd.read_csv(done)); pal_frames.append(pd.read_csv(done_pal))
            print(f"{v}: already scored, loaded from {done.name}", flush=True)
            continue

        blank = (man.nsfw_flag == 1) & (man.safety_mode == "on")  # images replaced with black
        man = man[~blank]
        for stage in ("naive", "clean"):
            (sprite_root / f"{v}_{stage}").mkdir(parents=True, exist_ok=True)
        rows, pal_rows, clip_jobs = [], [], []
        for n, (_, m) in enumerate(man.iterrows(), 1):
            raw = Image.open(raw_root / v / m["file"]).convert("RGB")
            base = {"variant": v, "prompt_id": int(m["prompt_id"]), "category": m["category"], "subject": m["subject"],
                    "seed": int(m["seed"]), "file": m["file"], "gen_seconds": float(m["seconds"]),
                    "safety_flag": int(m["nsfw_flag"])}

            rows.append({**base, "config": f"{v}_raw", "grid_cleanliness": grid_cleanliness(raw, grid),
                         "n_colors": distinct_colors(raw)})
            clip_jobs.append((len(rows) - 1, raw.resize((224, 224), Image.Resampling.BICUBIC)))  # small copy

            naive = naive_downscale(raw, grid)
            naive.save(sprite_root / f"{v}_naive" / m["file"])
            rows.append({**base, "config": f"{v}_naive", "n_colors": distinct_colors(naive)})
            clip_jobs.append((len(rows) - 1, naive))

            snapped = clean_sprite(raw, cfg)
            hard = make_puzzle(snapped, cfg, "hard", method0)
            easy = make_puzzle(snapped, cfg, "easy", method0)
            final = hard.solution()
            final.save(sprite_root / f"{v}_clean" / m["file"])
            op = opaque_fraction(final)
            rows.append({**base, "config": f"{v}_clean", "n_colors": hard.n_colors,
                         "ciede2000": mean_ciede2000(snapped, final),
                         "one_cell_regions_hard": count_small_regions(hard.index_map, 1),
                         "one_cell_regions_easy": count_small_regions(easy.index_map, 1),
                         "n_colors_easy": easy.n_colors, "opaque_frac": op, "auto_usable": int(lo <= op <= hi)})
            clip_jobs.append((len(rows) - 1, final))

            for method in cfg["eval"]["palette_methods"]:
                p = hard if method == method0 else make_puzzle(snapped, cfg, "hard", method)
                pal_rows.append({"variant": v, "method": method, "ciede2000": mean_ciede2000(snapped, p.solution()),
                                 "n_colors": p.n_colors, "one_cell_regions": count_small_regions(p.index_map, 1)})
            del raw, snapped
            if n % 25 == 0:
                print(f"  {v}: {n}/{len(man)} images", flush=True)

        vdf = pd.DataFrame(rows)
        if not args.no_clip and len(vdf):
            if scorer is None:
                print("loading CLIP...", flush=True)
                scorer = CLIPScorer(cfg["eval"]["clip_model"])
                prompts = read_prompts(cfg)
                pos = {p["id"]: i for i, p in enumerate(prompts)}
                txt = scorer.embed_texts([p["subject"] for p in prompts])
            idxs = [i for i, _ in clip_jobs]
            emb = scorer.embed_images([im for _, im in clip_jobs])
            own = np.array([pos[vdf.loc[i, "prompt_id"]] for i in idxs])
            vdf.loc[idxs, "clip_score"] = scorer.clip_score(emb, txt[own])
            vdf.loc[idxs, "clip_top1"] = scorer.top1_retrieval(emb, own, txt)
        vdf.to_csv(done, index=False)
        pd.DataFrame(pal_rows).to_csv(done_pal, index=False)
        frames.append(vdf); pal_frames.append(pd.DataFrame(pal_rows))
        print(f"scored {v}: {len(man)} images ({int(blank.sum())} blank skipped) -> saved {done.name}", flush=True)
        del clip_jobs, rows

    df = pd.concat(frames, ignore_index=True)
    pal_rows = pd.concat(pal_frames, ignore_index=True).to_dict("records")
    df.to_csv(res / "per_image.csv", index=False)

    metrics = [c for c in ["clip_score", "clip_top1", "grid_cleanliness", "n_colors", "ciede2000",
                           "one_cell_regions_hard", "one_cell_regions_easy", "auto_usable", "gen_seconds"] if c in df]
    summary = df.groupby("config")[metrics].mean().reset_index()
    summary.to_csv(res / "summary.csv", index=False)
    by_cat = df[df.config.str.endswith("_clean")].groupby(["config", "category"])[[m for m in ["clip_score", "auto_usable"] if m in df]].mean().reset_index()
    by_cat.to_csv(res / "summary_by_category.csv", index=False)
    pal = pd.DataFrame(pal_rows).groupby(["variant", "method"]).mean(numeric_only=True).reset_index()
    pal.to_csv(res / "palette_ablation.csv", index=False)
    safety = pd.DataFrame(safety_rows)
    safety.to_csv(res / "safety_filter.csv", index=False)

    tests = []
    from scipy.stats import wilcoxon
    for stage, metric in [("raw", "grid_cleanliness"), ("raw", "n_colors"), ("raw", "clip_score"),
                          ("clean", "clip_score"), ("clean", "one_cell_regions_hard"), ("clean", "auto_usable")]:
        if metric not in df:
            continue
        for a, b in itertools.combinations(variants, 2):
            A = df[df.config == f"{a}_{stage}"].set_index(["prompt_id", "seed"])[metric]
            B = df[df.config == f"{b}_{stage}"].set_index(["prompt_id", "seed"])[metric]
            j = pd.concat([A, B], axis=1, keys=["a", "b"]).dropna()
            if len(j) < 5 or (j.a - j.b).abs().sum() == 0:
                continue
            tests.append({"stage": stage, "metric": metric, "a": a, "b": b, "pairs": len(j),
                          "mean_a": j.a.mean(), "mean_b": j.b.mean(), "diff_b_minus_a": (j.b - j.a).mean(),
                          "wilcoxon_p": wilcoxon(j.a, j.b).pvalue})
    tests = pd.DataFrame(tests)
    tests.to_csv(res / "paired_tests.csv", index=False)

    # Figures: contact sheets (seed 0, first 16 prompts) + one comparison figure for slides
    s0 = df[df.seed == df.seed.min()]
    for config, g in s0.groupby("config"):
        v, stage = config.rsplit("_", 1)
        folder = raw_root / v if stage == "raw" else sprite_root / config
        g = g.sort_values("prompt_id").head(16)
        contact_sheet([Image.open(folder / f) for f in g.file], list(g.subject)).save(res / "figures" / f"contact_{config}.png")

    if len(variants) >= 2:
        a, b = variants[0], variants[-1]
        pids = sorted(set(s0[s0.variant == a].prompt_id) & set(s0[s0.variant == b].prompt_id))[::5][:10]
        cols = [(f"{a} raw", raw_root / a), (f"{a} clean", sprite_root / f"{a}_clean"),
                (f"{b} raw", raw_root / b), (f"{b} clean", sprite_root / f"{b}_clean"), (f"{b} puzzle", None)]
        S = 160
        fig = Image.new("RGB", (len(cols) * S + 150, len(pids) * S + 24), "white")
        d = ImageDraw.Draw(fig)
        for c, (lab, _) in enumerate(cols):
            d.text((150 + c * S + 4, 4), lab, fill="black")
        for r, pid in enumerate(pids):
            name = f"{pid:03d}_s{int(df.seed.min())}.png"
            d.text((4, 24 + r * S + S // 2), s0[s0.prompt_id == pid].subject.iloc[0][:22], fill="black")
            for c, (lab, folder) in enumerate(cols):
                if folder is None:
                    snapped = clean_sprite(Image.open(raw_root / b / name).convert("RGB"), cfg)
                    im = render_puzzle(make_puzzle(snapped, cfg, "easy"), cell_px=8, margin=4).resize((S, S))
                else:
                    im = tile(Image.open(folder / name), S)
                fig.paste(im, (150 + c * S, 24 + r * S))
        fig.save(res / "figures" / "comparison.png")

    with open(res / "RESULTS.md", "w") as f:
        f.write("# Results\n\n## Summary by configuration (means)\n\n" + md_table(summary) + "\n\n")
        f.write("## Safety filter flags (images flagged by SD's built-in checker)\n\n" + md_table(safety) + "\n\n")
        if len(by_cat):
            f.write("## Cleaned sprites by category\n\n" + md_table(by_cat) + "\n\n")
        f.write("## Palette-reduction ablation\n\n" + md_table(pal) + "\n\n")
        if len(tests):
            f.write("## Paired tests (Wilcoxon signed-rank, matched on prompt + seed)\n\n" + md_table(tests, "{:.4g}") + "\n")
    print(f"wrote {res}/RESULTS.md")


if __name__ == "__main__":
    main()
