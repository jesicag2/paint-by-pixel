"""Paint by Pixel demo: prompt -> 32x32 sprite -> color-by-number puzzle (+ printable PDF)."""
from __future__ import annotations

import argparse
import html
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

EXAMPLES = ["potted cactus", "mug of hot cocoa", "red mushroom with white spots",
            "pink orchid in a vase", "cupcake with a cherry", "sunflower"]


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


PINK = "#f472a6"

def stat_cards(items, note=""):
    """Small stat cards, like the tracker's 'already done / time / goal' boxes."""
    cards = "".join(f'<div class="pbp-card"><div class="pbp-eyebrow">{html.escape(k)}</div>'
                    f'<div class="pbp-value">{html.escape(v)}</div></div>' for k, v in items)
    note_html = f'<div class="pbp-note">{html.escape(note)}</div>' if note else ""
    return f'<div class="pbp-cards">{cards}</div>{note_html}'

EMPTY_STATS = stat_cards([("Colors", "–"), ("Single squares", "–"), ("Generation", "–"), ("Model", "–")])

HEADER = """
<div class="pbp-header">
  <div class="pbp-eyebrow">ECE 649 · Generative AI · Stable Diffusion 1.5 + LoRA</div>
  <h1 class="pbp-title">Paint by Pixel</h1>
  <p class="pbp-sub">Type a cozy object. Get a 32×32 pixel sprite and a color-by-number puzzle you can print.</p>
  <div class="pbp-steps">
    <span>text prompt</span><i>→</i><span class="hot">SD 1.5 + LoRA</span><i>→</i>
    <span class="hot">pixel snap + background removal</span><i>→</i><span class="hot">palette</span><i>→</i><span>puzzle</span>
  </div>
</div>
"""

def section(num, title):
    return gr.HTML(f'<div class="pbp-section"><span class="pbp-eyebrow">{num}</span> {title}</div>')

CSS = """
.gradio-container { max-width: 1200px !important; }
.pbp-header { padding: 8px 4px 4px; }
.pbp-eyebrow { font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 12px; letter-spacing: .12em;
               text-transform: uppercase; color: #f472a6; }
.pbp-title { font-family: 'Silkscreen', 'Press Start 2P', monospace; font-weight: 400; font-size: 46px;
             line-height: 1.1; margin: 10px 0 6px; color: #f3f3f3; }
.pbp-sub { color: #a3a3a3; font-size: 16px; margin: 0 0 14px; }
.pbp-steps { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.pbp-steps span { border: 1px solid #3a3a3a; border-radius: 8px; padding: 5px 10px; font-size: 13px; color: #e5e5e5; }
.pbp-steps span.hot { border-color: #f472a6; background: rgba(244,114,166,.10); color: #ffd6e7; }
.pbp-steps i { color: #6b6b6b; font-style: normal; }
.pbp-section { font-family: 'Silkscreen', monospace; font-size: 17px; color: #f3f3f3; margin: 4px 0 -4px; }
.pbp-section .pbp-eyebrow { margin-right: 6px; }
.pbp-cards { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.pbp-card { border: 1px solid #2f2f2f; border-radius: 12px; padding: 10px 12px; background: #1b1b1b; }
.pbp-value { font-size: 18px; color: #f3f3f3; margin-top: 4px; }
.pbp-note { margin-top: 8px; font-size: 12px; color: #c98aa6; }
.pbp-pixel img { image-rendering: pixelated; object-fit: contain; width: 100%; height: 100%; }
#pbp-go { font-family: 'Silkscreen', monospace; font-size: 16px; letter-spacing: .03em; }
footer { opacity: .6; }
#pbp-examples { background: transparent !important; }
#pbp-examples button { border: 1px solid #f472a6 !important; border-radius: 999px !important;
                       background: rgba(244,114,166,.10) !important; color: #ffd6e7 !important;
                       padding: 3px 12px !important; margin: 3px !important; font-size: 13px !important; }
#pbp-examples button:hover { background: rgba(244,114,166,.25) !important; }
"""

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Silkscreen&family=JetBrains+Mono:wght@400;600'
        '&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">')


FORCE_DARK = """() => { const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'dark') { u.searchParams.set('__theme', 'dark'); window.location.replace(u.href); } }"""

THEME = gr.themes.Base(primary_hue="pink", neutral_hue="neutral",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"]).set(
    body_background_fill_dark="#141414",
    background_fill_primary_dark="#1b1b1b",
    background_fill_secondary_dark="#161616",
    block_background_fill_dark="#1b1b1b",
    block_border_color_dark="#2f2f2f",
    block_border_width="1px",
    block_radius="14px",
    block_label_background_fill_dark="#1b1b1b",
    block_label_text_color_dark="#a3a3a3",
    block_title_text_color_dark="#d4d4d4",
    body_text_color_dark="#ececec",
    body_text_color_subdued_dark="#a3a3a3",
    input_background_fill_dark="#121212",
    input_border_color_dark="#333333",
    border_color_primary_dark="#2f2f2f",
    button_primary_background_fill_dark=PINK,
    button_primary_background_fill_hover_dark="#f78bb6",
    button_primary_text_color_dark="#1a1a1a",
    button_secondary_background_fill_dark="#222222",
    button_secondary_text_color_dark="#ececec",
    slider_color_dark=PINK,
    checkbox_background_color_selected_dark=PINK,
    checkbox_border_color_selected_dark=PINK,
    color_accent=PINK,
    color_accent_soft_dark="rgba(244,114,166,.15)",
)


def run(prompt, seed, use_lora, lora_scale, upload, method, n_colors, difficulty):
    cfg = {**CFG, "palette": {**CFG["palette"], "n_colors": int(n_colors)}}
    t0, gen_s, flagged = time.perf_counter(), 0.0, False
    if upload is not None:
        raw = upload.convert("RGB")
        model = "Uploaded image"
    else:
        if not prompt or not prompt.strip():
            raise gr.Error("Type something to draw, or upload an image.")
        from paintbypixel.generate import generate_image
        raw, info = generate_image(get_pipe(use_lora), cfg, prompt, int(seed), lora_scale=float(lora_scale))
        gen_s, flagged = info["seconds"], info["nsfw_flag"]
        model = f"LoRA {os.path.basename(str(LORA).rstrip('/'))} · {float(lora_scale):.1f}" if use_lora else "Base SD 1.5"
    snapped = clean_sprite(raw, cfg)
    puzzle = make_puzzle(snapped, cfg, difficulty, method)
    pdf = export_pdf(puzzle, tempfile.mktemp(suffix=".pdf"), cfg["puzzle"]["cell_px"])
    note = "SD's safety filter flagged this image (it misfires on flat pixel art; see README)." if flagged else ""
    stats = stat_cards([("Colors", str(puzzle.n_colors)),
                        ("Single squares", str(count_small_regions(puzzle.index_map))),
                        ("Generation", f"{gen_s:.1f}s" if gen_s else "–"),
                        ("Model", model)], note)
    sprite = upscale_nearest(puzzle.solution(), 16)   
    return raw, sprite, render_puzzle(puzzle, cfg["puzzle"]["cell_px"]), pdf, stats


with gr.Blocks(title="Paint by Pixel", theme=THEME, css=CSS, head=HEAD, js=FORCE_DARK) as demo:
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=320):
            section("01", "Describe")
            with gr.Group():
                prompt = gr.Textbox(label="What should I draw?", placeholder="strawberry shortcake slice")
                gr.Examples(EXAMPLES, inputs=prompt, label="Try one", elem_id="pbp-examples")
                seed = gr.Number(label="Seed (same seed = same picture)", value=0, precision=0)
                use_lora = gr.Checkbox(label="Use my pixel-art LoRA (untick to see the base model)", value=bool(LORA))
                lora_scale = gr.Slider(0.0, 1.0, value=LORA_SCALE, step=0.1, label="LoRA strength")
            section("02", "Puzzle")
            with gr.Group():
                difficulty = gr.Radio(["easy", "hard"], value="easy", label="Difficulty")
                method = gr.Dropdown(["kmeans", "median_cut", "fixed"], value=CFG["palette"]["method"],
                                     label="Palette method (fixed = one shared palette)")
                n_colors = gr.Slider(2, 16, value=CFG["palette"]["n_colors"], step=1, label="Max colors (hard mode)")
            with gr.Accordion("No GPU? Upload an image instead", open=False):
                upload = gr.Image(label="Raw image (runs cleanup + puzzle on CPU)", type="pil")
            go = gr.Button("Make my puzzle", variant="primary", elem_id="pbp-go")
        with gr.Column(scale=2):
            section("03", "Result")
            stats = gr.HTML(EMPTY_STATS)
            with gr.Row():
                raw_out = gr.Image(label="Raw generation", elem_classes="pbp-pixel", height=380)
                sprite_out = gr.Image(label="Clean 32×32 sprite", elem_classes="pbp-pixel", height=380)
            puzzle_out = gr.Image(label="Color-by-number puzzle", elem_classes="pbp-pixel")
            pdf_out = gr.File(label="Printable PDF (puzzle + answer key)")
    go.click(run, [prompt, seed, use_lora, lora_scale, upload, method, n_colors, difficulty],
             [raw_out, sprite_out, puzzle_out, pdf_out, stats])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    demo.launch(share=ap.parse_args().share)
