"""Paint by Pixel demo: prompt -> 32x32 sprite -> color-by-number puzzle (+ printable PDF)."""
from __future__ import annotations

import argparse
import os
import tempfile
import time

import gradio as gr

from paintbypixel.cleanup import upscale_nearest
from paintbypixel.config import load_config
from paintbypixel.pipeline import clean_sprite
from paintbypixel.puzzle import count_small_regions, export_pdf, make_puzzle, render_puzzle

CFG = load_config(os.environ.get("PBP_CONFIG"))
LORA = os.environ.get("PBP_LORA") or CFG["model"]["lora_path"]
LORA_SCALE = float(os.environ.get("PBP_LORA_SCALE", 0.5))   # 0.5 scored best in the eval
_PIPES = {}


def get_pipe(use_lora):
    import torch

    if not torch.cuda.is_available():
        raise gr.Error("No GPU here. Upload an image instead, or run on Colab with a GPU.")
    if use_lora and not LORA:
        raise gr.Error("No LoRA set. Start the app with PBP_LORA=outputs/lora_v2.")
    key = "lora" if use_lora else "base"
    if key not in _PIPES:
        from paintbypixel.generate import load_pipeline
        _PIPES[key] = load_pipeline(CFG, LORA if use_lora else None)
    return _PIPES[key]


def run(prompt, seed, use_lora, lora_scale, upload, method, n_colors, difficulty):
    cfg = {**CFG, "palette": {**CFG["palette"], "n_colors": int(n_colors)}}
    t0, gen_s, flagged = time.perf_counter(), 0.0, False
    if upload is not None:
        raw = upload.convert("RGB")
    else:
        if not prompt or not prompt.strip():
            raise gr.Error("Type something to draw, or upload an image.")
        from paintbypixel.generate import generate_image
        raw, info = generate_image(get_pipe(use_lora), cfg, prompt, int(seed), lora_scale=float(lora_scale))
        gen_s, flagged = info["seconds"], info["nsfw_flag"]
    snapped = clean_sprite(raw, cfg)
    puzzle = make_puzzle(snapped, cfg, difficulty, method)
    pdf = export_pdf(puzzle, tempfile.mktemp(suffix=".pdf"), cfg["puzzle"]["cell_px"])
    stats = (f"**{puzzle.n_colors} colors** · {count_small_regions(puzzle.index_map)} single-square regions · "
             f"generation {gen_s:.1f}s · total {time.perf_counter() - t0:.1f}s")
    if flagged:
        stats += "  \n⚠️ SD's safety filter flagged this image (it misfires on flat pixel art; see README)."
    return raw, upscale_nearest(puzzle.solution(), 8), render_puzzle(puzzle, cfg["puzzle"]["cell_px"]), pdf, stats


with gr.Blocks(title="Paint by Pixel") as demo:
    gr.Markdown("# Paint by Pixel\nType a cozy object, get a 32×32 pixel sprite and a color-by-number puzzle.")
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="What should I draw?", placeholder="strawberry shortcake slice")
            seed = gr.Number(label="Seed", value=0, precision=0)
            use_lora = gr.Checkbox(label="Use my pixel-art LoRA", value=bool(LORA))
            lora_scale = gr.Slider(0.0, 1.0, value=LORA_SCALE, step=0.1, label="LoRA strength")
            upload = gr.Image(label="…or upload an image instead (no GPU needed)", type="pil")
            method = gr.Dropdown(["kmeans", "median_cut", "fixed"], value=CFG["palette"]["method"], label="Palette method")
            n_colors = gr.Slider(2, 16, value=CFG["palette"]["n_colors"], step=1, label="Max colors (hard mode)")
            difficulty = gr.Radio(["easy", "hard"], value="easy", label="Puzzle difficulty")
            go = gr.Button("Make my puzzle", variant="primary")
        with gr.Column(scale=2):
            stats = gr.Markdown()
            with gr.Row():
                raw_out = gr.Image(label="1. Raw generation")
                sprite_out = gr.Image(label="2. Clean 32×32 sprite")
            puzzle_out = gr.Image(label="3. Color-by-number puzzle")
            pdf_out = gr.File(label="Printable PDF (puzzle + answer key)")
    go.click(run, [prompt, seed, use_lora, lora_scale, upload, method, n_colors, difficulty],
             [raw_out, sprite_out, puzzle_out, pdf_out, stats])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    demo.launch(share=ap.parse_args().share)
