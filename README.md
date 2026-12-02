# Paint by Pixel 🍓🧩

ECE 649 Generative AI · Fall 2026 · Jesica Garcia

**Fine-tuning Stable Diffusion 1.5 with LoRA for cozy pixel-art sprites, then turning each sprite into a color-by-number puzzle.**

> **Current status:** complete. LoRA v2 at strength 0.5 for the demo model. Evaluation, memorization check and user study are in [`results/`](results/).

## Problem
General text-to-image models can be asked for "pixel art" but what they produce rarely resembles actual pixel art.

First, I generated a baseline of 200 images with plain Stable Diffusion 1.5 with 50 test prompts × 4 seeds, asking every time for a "pixel art sprite, single object, centered, plain white background."

What came back (seed 0):
- **Photos instead of pixel art:** 16 of 50 prompts came out as photographs, especially food (7/10).
- **Not clean pixel art:** even pixel-style outputs have uneven pixel sizes, soft edges, and too many shades.
- **Artifacts:** a black bar along the left edge in roughly 25 of 50 images.
- **Off-prompt subjects:** for instance "hair bow" became a face and busy backgrounds instead of plain white.
- **Safety-filter false positives:** 12 of 200 images were blank, for example "cozy armchair".

None of these can be dropped into a game or turned into a coloring page as-is,
which is what this project sets out to fix.

![Baseline: plain SD 1.5, seed 0](results/figures/baseline_grid_seed0.png)

**Goal:** turn a short text prompt ("potted cactus") into a clean sprite on an exact 32×32 grid with a small palette,
then into a numbered puzzle - either easy or hard with a printable PDF.

**Success means:** recognizable sprites (the right object), real pixel art, and colorable puzzles, measured against base SD 1.5 with identical prompts, seeds and post-processing.

## Approach

### Architecture
![Paint by Pixel architecture](results/figures/architecture.png)

### Inhereted components and my contributions

### Building blocks vs. my contributions
 
| Stage | Inhereted | My contribution |
|---|---|---|
| **Data** | CC0 / CC-BY sprite packs ([`SOURCES.md`](SOURCES.md)) | Curated two datasets (248 → 173 sprites), split sheets, removed backgrounds, wrote captions, removed a test-prompt overlap |
| **Fine-tuning** | Hugging Face Diffusers `train_text_to_image_lora.py` (v0.32.2, unchanged), PEFT | Training config and two rank-16 LoRAs: the v1 → v2 data-balance experiment ([`scripts/train_lora.sh`](scripts/train_lora.sh)) |
| **Generation** | Stable Diffusion 1.5, Diffusers, PyTorch | Prompt template, fixed seeds, LoRA strength, safety-checker on report mode ([`generate.py`](src/paintbypixel/generate.py)) |
| **Cleanup** | Pillow, NumPy, SciPy | Border flood-fill background removal, edge-bar removal, 32×32 grid snapping ([`cleanup.py`](src/paintbypixel/cleanup.py)) |
| **Palette** | scikit-learn (k-means), scikit-image (CIELAB, ΔE2000) | k-means in CIELAB, median cut, fixed palette, similar-color merging ([`palette.py`](src/paintbypixel/palette.py)) |
| **Puzzle** | Pillow | Region numbering, easy/hard modes, printable PDF with answer key ([`puzzle.py`](src/paintbypixel/puzzle.py)) |
| **Evaluation** | OpenAI CLIP ViT-B/32, SciPy statistics | Test set, 8 metrics, Wilcoxon tests, palette ablation, memorization check, user study tool ([`eval/`](eval/)) |
| **Demo** | Gradio | Web app with LoRA toggle, strength slider and a CPU upload fallback ([`app.py`](app.py)) |
 
**Course connections:** 
- latent diffusion, U-Net and text conditioning, 
- the noise-prediction loss and classifier-free guidance
- attention Q/K/V, where the LoRA adapters attach 
- fine-tuning a pretrained modelwith a low-rank update, the PCA idea of keeping the main directions
 
**LoRA fine-tuning.** SD 1.5 stays frozen; rank-16 adapters in the U-Net's attention layers are trained with the standard diffusion
loss (predict the noise added to a training sprite, minimize ‖ε − ε̂‖²): 1,200 steps, learning rate 1e-4, effective batch 4, fp16,
about ~60 min on a T4. At generation time the **LoRA strength** scales the adapter (0 = base model, 1 = full), 0.5 works best.


## Data

- **Training sprites:** openly licensed pixel-art packs (CC0 and CC-BY 4.0). Every pack, author, link, license and count is in
  [`SOURCES.md`](SOURCES.md). Images are not contained here, the exact files and captions used for training are listed in
  [`results/dataset/training_captions_v2.jsonl`](results/dataset/training_captions_v2.jsonl) (v1: `training_captions.jsonl`).
- **v1 (248 sprites):** 188 food icons + 60 Kenney furniture tiles, so 75% food.
- **v2 (173 sprites):** 49 food, 60 furniture, 32 creatures, 32 plants.
- **Processing:** sheets cut into single sprites, Tiny Creatures'
  opaque black background removed by flood fill from the border, one pack shrunk back from 10× without loss, sprites over 32 px skipped, exact duplicates removed, and one sprite "bonsai tree" dropped because it matched a held-out test prompt.
- **Preparation:** each sprite is scaled up by a whole number (nearest neighbor), centered on a white 32×32 canvas, and enlarged to
  512×512 so every training pixel is a 16×16 block. Captions use the same template as the test prompts.
- **Test set:** 50 held-out prompts ([`eval/prompts.csv`](eval/prompts.csv)), 10 per category (food, plants, furniture, accessories,
  creatures), seeds 0–3. No test prompt appears as a training caption.


## Setup
 
**Hardware.** Generation and training need an NVIDIA GPU (developed on Google Colab **T4**). Cleanup, puzzles, evaluation scoring and the demo's upload mode can run on CPU.
 
**Install** (Colab or other machine):
```bash
git clone https://github.com/jesicag2/paint-by-pixel.git
cd paint-by-pixel
pip uninstall -y torchao        # Colab's preinstalled torchao conflicts with PEFT
pip install -r requirements.txt
pip install -e .
```
**Models download automatically:** SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`, ~4 GB) and CLIP from the
Hugging Face Hub on first use. No API keys or tokens are needed. The trained LoRA is in `models/lora_v2/`.
 
**Tests:** `pytest -q` (12 tests).
 
## Run the demo
 
```bash
PBP_LORA=models/lora_v2 PBP_LORA_SCALE=0.5 python app.py --share
```
Open the printed `gradio.live` link (in Colab: run the same line with `!` in a GPU notebook, or use
[`notebooks/07_demo.ipynb`](notebooks/07_demo.ipynb)). Type a prompt or click an example, choose easy/hard, and click **Make my puzzle**. Untick the LoRA box to compare with base SD 1.5, move the strength slider to see 0.5 vs 1.0.
 
**No GPU?** Run `python app.py` and use **"No GPU? Upload an image instead"**: the cleanup → palette → puzzle stages run on CPU
for any uploaded image (for example, files from `outputs/eval/raw/`).
 
## Reproduce the results
 
The notebooks are this projects workflow. Colab with Google Drive was used for storage (`outputs/`, `data/` and `results/` are linked to Drive).
 
| Notebook | What it does | Hardware |
|---|---|---|
| `01_generate_baseline` | Base SD 1.5 on the 50 test prompts × 4 seeds | T4 |
| `02_dataset_and_lora` | Dataset v1 (248 sprites) and LoRA v1 training | T4, training |
| `03_lora_test_set` | Test images for LoRA v1 at 1.0 and 0.5 | T4 |
| `04_sprites_and_puzzles` | Cleanup, palette and puzzles; tuning edge-bar removal | CPU |
| `05_evaluate` | Scores all models, palette ablation, memorization, user-study materials | CPU |
| `06_dataset_v2` | Dataset v2 (173 sprites), LoRA v2 training, v2 test sets and scoring | T4 for training + generation |
| `07_demo` | Launches the demo app | T4 (or CPU upload mode) |


## Evaluation
- Test set: 50 held-out prompts (`eval/prompts.csv`), 10 per category, seeds 0–3.
- Baseline: plain SD 1.5, same prompts/seeds/settings. Generation run details are in `results/baseline/manifest.csv`.
- Every model's output goes through the same cleanup → palette → puzzle pipeline, so differences come from the model.

### Metrics
 
All metrics are computed per image, then averaged over the 200 test images (50 prompts × 4 seeds) of each model.
 
| Metric | Measured on | Definition | Better |
|---|---|---|---|
| **Grid cleanliness** | raw 512×512 generation, *before* any cleanup | Split the image into the 32×32 grid of 16×16-px cells, take the standard deviation of RGB values inside each cell, average over cells. 0 = every cell one flat color (perfect pixel art). Measured before snapping so the pipeline can't fake it. | lower |
| **Distinct colors** | raw generation / cleaned sprite | Number of unique RGB values. | lower |
| **CLIP score** | cleaned sprite (also raw and naive) | 100 × max(cosine similarity, 0) between the CLIP ViT-B/32 embedding of the image and of the test subject text (ex. "potted cactus"). Measures prompt match. | higher |
| **CLIP top-1** | cleaned sprite | Share of images whose most similar subject, among all 50 test subjects, is the correct one. A stricter recognizability check. | higher |
| **ΔE2000** | snapped sprite → final palette | Mean CIEDE2000 color difference between each cell's color before and after palette reduction. Measures how much the palette changes the colors (below ~2 is barely visible). | lower |
| **Single-square regions** | puzzle | Number of color regions that are exactly one cell. These are tedious to color. Reported for hard mode (up to 12 colors) and easy mode (6 colors, regions under 3 cells merged). | lower |
| **Auto-usable** | cleaned sprite | Share of sprites whose object covers 5–90% of the 32×32 grid after background removal (i.e. not empty, not a full-frame scene). | higher |
| **Memorization** | raw generation vs. training set | Cosine similarity (CLIP ViT-B/32) to the most similar training sprite. Near 1 = possible copy. | lower |
 
**Baselines.** *Base* = SD 1.5 with the same prompt template, no LoRA. *Naive* = the raw image simply downscaled to 32×32, with no
background removal, edge cleanup or palette, to show what the cleanup pipeline adds.


## Results
 
All models were evaluated on the same 50 held-out prompts × 4 seeds (200 images each), with identical generation settings and the
same cleanup → palette → puzzle pipeline. Full tables: [`results/ANALYSIS.md`](results/ANALYSIS.md) and [`results/RESULTS.md`](results/RESULTS.md).
 
| Metric | Base SD 1.5 | LoRA v1 0.5 | LoRA v1 1.0 | **LoRA v2 0.5** | LoRA v2 1.0 |
|---|---|---|---|---|---|
| Raw grid noise ↓ | 24.9 | 12.3 | 2.2 | 14.3 | 2.4 |
| Single-square regions, hard puzzle ↓ | 50.4 | 7.9 | 0.1 | 10.8 | 9.9 |
| Usable sprites ↑ | 66.5% | 85.5% | 98.0% | 90.0% | 95.0% |
| CLIP score, cleaned sprite ↑ | 27.4 | 26.3 | 26.0 | **26.5** | 25.8 |
| CLIP top-1 among 50 subjects ↑ | 57.0% | 43.5% | 35.0% | **48.0%** | 39.5% |
 
**Key findings**
1. **The LoRA makes generations puzzle-ready.** Every LoRA cuts raw grid noise by 43–91% and tedious single-square regions by
   79–100% vs. base, and raises usable sprites from 66.5% to 85–98%. The cost is some recognizability (lower CLIP).
2. **Data balance mattered more than data size.** v1 (75% food) collapsed plants and animals into food shapes. v2 (173 sprites,
   four balanced categories) is the best LoRA on CLIP and top-1, and creatures now beat the base model; furniture, now the
   largest category, got worse. *(This data ablation replaced the planned rank ablation.)*
3. **Strength 0.5 is the sweet spot.** Full strength gives the cleanest grids but overfits ("pink cat" → a pig) and converges on one
   style, the memorization check found no near-copies of training sprites.
4. **People preferred base's cleaned sprites.** In a blind study (15 raters, 422 answers), base won on recognizability (70%) and pixel
   art (68%), both p < 0.001; for coloring the difference was not significant (58% vs. 42%, p = 0.06). Much of base's lead came from three
   pairs where v2 failed. Grid metrics alone overstate quality, the LoRA's value is **reliability**, not looks.
5. **k-means in CIELAB is the best palette method** (ΔE2000 ≈ 0.7–0.9 on LoRA sprites vs. ≈ 2 for median cut and ≈ 10–12 for a fixed palette).


## Limitations
 
- Small LoRA datasets (173–248 sprites) at 1,200 steps: full strength overfits to a narrow style.
- Many cozy furniture packs draw pieces larger than 32 px, which don't fit the 32×32 grid, furniture stayed Kenney-only.
- No CC0 accessory sprites were found in time, therefore accessories remain the weakest category.
- SD 1.5's safety checker misfires on flat pixel art (up to 75% false flags), it runs in "report" mode (flag logged, image kept).
- Edge-bar removal still misses a few base images where a busy background touches the bar.
- CLIP is an automatic proxy for recognizability, the user study (~15 reponses) agrees with it but disagrees with the grid metrics on pixel-art quality.


## Lessons learned
 
- **Data balance mattered more than data size.** v1 was 75% food and the LoRA turned cacti into cabbages, rebalancing to four
  categories (with *fewer* images) fixed the categories that gained data and hurt the one that became dominant.
- **One metric can mislead.** The cleanest-grid model (v1 at full strength) was the least recognizable, and people preferred base's
  cleaned sprites even though the grid metrics favored the LoRA. Measuring cleanliness *before* snapping, pairing it with CLIP,
  and running a human study were all necessary.
- **The post-processing pipeline is half the system.** Snapping, palette and region merging turn even base SD outputs into usable
  puzzles, the LoRA's main value is making that pipeline succeed more often.
- **Tooling details matter in practice:** the safety checker misfired on pixel art (report mode), Colab disconnects required
  resumable training and cached evaluation, and Drive I/O made local copies necessary.


## Changes from the proposal
 
- **Ablation:** the planned LoRA rank 4 vs 16 comparison was replaced by a **data-balance ablation (v1 vs v2)** after the first
  evaluation showed overfitting to food, LoRA strength (0.5 vs 1.0) and palette method were also compared. Rank 4 is future work
  (`RANK=4 bash scripts/train_lora.sh`).
- **Dataset size:** 173–248 sprites instead of 300–500.
- **Web app:** built with Gradio instead of React + API, to spend the time on modeling and evaluation. A React front end calling
  the same pipeline is future work.


## Future work
 
Rank 4 LoRA, accessory and flatter "kawaii" training data, a 16×16 grid option and a shared-palette mode tuned for the inspiration look,
a React front end, and a larger user study.
 

## Acknowledgments
 
Citations and attribution for everything this project builds on:
 
- **Stable Diffusion v1.5:** Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022.
  Weights `stable-diffusion-v1-5/stable-diffusion-v1-5` (CreativeML OpenRAIL-M license).
- **LoRA:** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- **Diffusers** (Hugging Face, Apache-2.0), including `examples/text_to_image/train_text_to_image_lora.py` at tag v0.32.2, downloaded
  unchanged by `scripts/train_lora.sh`. **PEFT** (Hugging Face, Apache-2.0).
- **DDPM:** Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020. **Classifier-free guidance:** Ho & Salimans, 2022.
- **CLIP:** Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 (ViT-B/32).
- **CIEDE2000:** Sharma et al., 2005. **Gradio**, **scikit-learn**, **scikit-image**, **SciPy**, **Pillow**, **PyTorch**.
- **Sprite art:** all packs, authors, links and licenses (CC0 and CC-BY 4.0) are listed in [`SOURCES.md`](SOURCES.md). Sprite images
  are not redistributed in this repository.


<!-- ## Current status
**v2 evaluated** rebalanced data improves a few of the categories -->
