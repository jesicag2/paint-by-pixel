# Paint by Pixel: detailed results

Everything summarized in the [README](../README.md#results). Auto-generated tables for every model and metric are in
[`RESULTS.md`](RESULTS.md), per-image scores are in `per_image.csv`.

## Main comparison

| Metric | Base SD 1.5 | LoRA v1 0.5 | LoRA v1 1.0 | **LoRA v2 0.5** | LoRA v2 1.0 |
|---|---|---|---|---|---|
| Raw grid cleanliness ↓ (within-cell color std) | 24.9 | 12.3 | 2.2 | 14.3 | 2.4 |
| Single-square regions, hard puzzle ↓ | 50.4 | 7.9 | 0.1 | 10.8 | 9.9 |
| Single-square regions, easy puzzle ↓ | 0.23 | 0.12 | 0.00 | 0.28 | 0.04 |
| Usable sprites ↑ | 66.5% | 85.5% | 98.0% | 90.0% | 95.0% |
| CLIP score, cleaned sprite ↑ | 27.4 | 26.3 | 26.0 | **26.5** | 25.8 |
| CLIP top-1 among 50 subjects ↑ | 57.0% | 43.5% | 35.0% | **48.0%** | 39.5% |
| Safety-filter false flags | 6% | 37% | 75.5% | 36.5% | 61% |
| Generation time (s/image) | 5.3 | 5.2 | 5.2 | 5.4 | 5.6 |

**Takeaways**
- **The LoRA makes generations puzzle-ready.** Every LoRA variant cuts raw grid noise by 43–91% and single-square regions
  in hard puzzles by 79–100% compared with the base model (all p < 1e-10), and raises the share of usable sprites from 66.5% to 85–98%.
- **Recognizability costs a little.** All LoRAs score below base on CLIP (base 27.4). Full strength trades the most
  recognizability for the cleanest pixels; **half strength (0.5) is the best balance**.
- **v2 (rebalanced data) at 0.5 is the best LoRA overall:** highest CLIP and top-1 of any LoRA, 90% usable. Its overall
  CLIP gain over v1 0.5 is small and not significant (+0.17, p = 0.39), with slightly less crisp pixels (p < 0.001).

## Why a v2: training data balance

v1's training set was 75% food (188 food icons + 60 furniture tiles). v2 is balanced and cozier: 173 sprites
(49 food, 60 furniture, 32 creatures, 32 plants); see [`SOURCES.md`](../SOURCES.md). LoRA settings were unchanged.

CLIP score of cleaned sprites by category:

| Category | Base | v1 0.5 | v2 0.5 | v2 − v1 |
|---|---|---|---|---|
| Creatures | 28.1 | 27.9 | **28.4** | +0.5 (now above base) |
| Plants | 28.3 | 27.0 | **27.7** | +0.7 |
| Food | 27.5 | 25.3 | **26.2** | +1.0 |
| Furniture | 27.7 | **26.8** | 25.7 | −1.2 |
| Accessories | 25.6 | 24.7 | 24.5 | −0.2 |

**What the LoRA gets good at follows its training data.** Adding creatures and plants improved exactly those
categories, creatures now beat the base model, and food stopped dominating. Furniture, now the largest category
(35%) and made mostly of front-facing cabinets, what got worse was the bias moved rather than vanished. Accessories had
no training data in either version and did not change.

## Memorization (is the LoRA copying its training data?)

For each output, the cosine similarity (CLIP ViT-B/32) to its most similar training sprite. The base model never saw
the data, so it is the control.

| Model | Mean | Std (spread) | Max |
|---|---|---|---|
| Base (vs. v1 set) | 0.73 | 0.084 | — |
| LoRA v1 0.5 | 0.85 | 0.063 | — |
| LoRA v1 1.0 | 0.91 | 0.025 | — |
| Base (vs. v2 set) | 0.73 | 0.079 | 0.88 |
| LoRA v2 0.5 | 0.84 | 0.041 | 0.92 |
| LoRA v2 1.0 | 0.88 | 0.029 | 0.96 |

No near-copies were found (see `results/figures/nearest_*.png`). Full-strength v2 sits closer to the base model than v1 did
(0.88 vs 0.91), but both full-strength LoRAs show a very narrow spread: outputs converge on one "house style",
which is why 0.5 is recommended.

## User study (human rating)

A blind A/B survey ([`eval/user_study/`](../eval/user_study/)): **15 raters, 422 answers**, 10 random test prompts (2 per category,
seed 0), base vs. LoRA v2 0.5, both through the same cleanup pipeline. Sides were randomized, raters saw only "A" and "B".

Three questions per pair: 
- which looks more like the subject (with a "Neither" option)
- which is better pixel art
- which they would rather color

Two-sided binomial test against 50/50. Results: [`results/user_study.csv`](user_study.csv),
per pair: [`results/user_study_by_pair.csv`](user_study_by_pair.csv).

| Question | LoRA v2 0.5 wins | Base wins | Votes | p |
|---|---|---|---|---|
| Looks like the subject | 30% (37) | **70% (85)** | 122 (+28 "Neither") | < 0.001 |
| Better pixel art | 32% (48) | **68% (102)** | 150 | < 0.001 |
| Rather color as a puzzle | 42% (63) | 58% (87) | 150 | 0.06 (not significant) |

**People preferred the base model's cleaned sprites** for recognizability and for pixel art, for coloring, the difference
was not significant. Recognizability agrees with CLIP (base also had the highest CLIP score and top-1). The pixel-art
result is the opposite of the automatic grid metrics, which is exactly the risk the grid-cleanliness metric carries that 
once *both* models go through the same snapping and palette pipeline, base's detailed images become convincing pixel art,
and the LoRA's cleaner raw output no longer shows. In this study the LoRA's advantage is reliability which is more usable
sprites, fewer tedious single squares, fewer failed cleanups, not human-preferred looks.

**Per pair:** three pairs where LoRA v2 clearly failed (sneakers drawn in a frame, a stool drawn as a box, and "hair bow",
where 11 of 15 raters chose "Neither") account for much of base's lead (base won 87–91% of those votes). On the other
7 pairs, base still won recognizability (62%, p = 0.03), pixel art was closer (59% base, p = 0.08), and slightly more
raters chose to color the LoRA's sprites (54%, p = 0.44). This split was made after seeing the data, so it is an
explanation, not a separate result.

Limitations: 15 raters and only 10 prompts at one seed, 4 of the 10 pairs came from furniture and accessories, LoRA v2's
two weakest categories. The study compares cleaned sprites only, so it can't show the raw-image failures that the
usable-rate metric captures. Overall, the randomization honored the study, but caused it to based on models weakest categories.

## Palette reduction

k-means in CIELAB preserves color best (mean ΔE2000 0.7–0.9 on LoRA sprites, 2.6 on base), median cut is
second (1.9–2.3), a fixed PICO-8 palette distorts colors heavily (ΔE ≈ 10–12) but gives the fewest colors.

