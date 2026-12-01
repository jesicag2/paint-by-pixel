"""Generate raw 512x512 images for every (test prompt x seed) for one model variant.

Run on a GPU (Colab).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform

import pandas as pd

from paintbypixel.config import load_config, read_prompts, resolve
from paintbypixel.generate import generate_image, load_pipeline

FIELDS = ["file", "prompt_id", "category", "subject", "seed", "seconds", "nsfw_flag", "safety_mode"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, help="folder name for this model, e.g. base, lora_r16")
    ap.add_argument("--lora", default=None, help="LoRA folder or Hugging Face repo id (omit for base)")
    ap.add_argument("--lora-scale", type=float, default=None, help="override model.lora_scale")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    ap.add_argument("--redo-flagged", action="store_true",
                    help="delete and regenerate images the safety filter blanked earlier")
    args = ap.parse_args()

    cfg = load_config(args.config)
    prompts = read_prompts(cfg)[: args.limit]
    out_dir = resolve(cfg["eval"]["out_dir"]) / "raw" / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"

    if args.redo_flagged and manifest.exists():
        man = pd.read_csv(manifest)
        if "safety_mode" not in man.columns:
            man["safety_mode"] = "on"  
        blanked = (man.nsfw_flag == 1) & (man.safety_mode == "on")
        for f in man.loc[blanked, "file"]:
            (out_dir / f).unlink(missing_ok=True)
        man[~blanked].to_csv(manifest, index=False)
        print(f"removed {blanked.sum()} blanked images; regenerating them")

    import diffusers
    import torch

    (out_dir / "run_config.json").write_text(json.dumps({
        "variant": args.variant, "lora": args.lora, "lora_scale": args.lora_scale, "config": cfg,
        "torch": torch.__version__, "diffusers": diffusers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": platform.python_version(),
    }, indent=2))

    pipe = load_pipeline(cfg, args.lora)
    mode = cfg["generation"].get("safety_checker", "on")
    if manifest.exists():  
        old = pd.read_csv(manifest)
        if "safety_mode" not in old.columns:
            old["safety_mode"] = "on"
            old.to_csv(manifest, index=False)
    new_file = not manifest.exists()
    with open(manifest, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(FIELDS)
        for p in prompts:
            for seed in cfg["generation"]["seeds"]:
                name = f"{p['id']:03d}_s{seed}.png"
                if (out_dir / name).exists():
                    continue
                img, info = generate_image(pipe, cfg, p["subject"], seed, lora_scale=args.lora_scale)
                img.save(out_dir / name)
                w.writerow([name, p["id"], p["category"], p["subject"], seed,
                            f"{info['seconds']:.3f}", int(info["nsfw_flag"]), mode])
                f.flush()
                print(f"[{args.variant}] {name} {p['subject']!r} {info['seconds']:.1f}s"
                      + ("  (safety flag)" if info["nsfw_flag"] else ""))
    print("done ->", out_dir)


if __name__ == "__main__":
    main()
