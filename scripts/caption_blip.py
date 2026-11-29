"""Caption the training images: BLIP writes a draft, it is edited, then build metadata.jsonl."""
from __future__ import annotations

import argparse
import csv
import json
import re

from paintbypixel.config import build_prompt, load_config, read_prompts, resolve

PREFIX = "a pixel art of"  # BLIP continues this sentence


def clean(caption: str) -> str:
    """Strip BLIP's filler so only the object is left: 'a pixel art of a red apple' -> 'red apple'."""
    c = caption.lower().strip()
    c = re.sub(r"^(a pixel art of|pixel art of|a pixel art)\s*", "", c)
    c = re.sub(r"^(an?|the)\s+", "", c)
    c = re.sub(r"\b(on|with|against) a white background\b|\bwhite background\b", "", c)
    c = re.sub(r"\b(pixel art|pixelated|8-bit|8 bit)\b", "", c)
    return re.sub(r"\s+", " ", c).strip(" ,.")


def run_blip(train_dir, out_csv):
    import torch
    from PIL import Image
    from transformers import BlipForConditionalGeneration, BlipProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "Salesforce/blip-image-captioning-base"
    proc = BlipProcessor.from_pretrained(name)
    model = BlipForConditionalGeneration.from_pretrained(name).to(device).eval()
    files = sorted(train_dir.glob("*.png"))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "blip_caption", "subject"])
        for i, fp in enumerate(files):
            inp = proc(Image.open(fp).convert("RGB"), PREFIX, return_tensors="pt").to(device)
            with torch.no_grad():
                ids = model.generate(**inp, max_new_tokens=25)
            cap = proc.decode(ids[0], skip_special_tokens=True)
            w.writerow([fp.name, cap, clean(cap)])
            if i % 25 == 0:
                print(f"{i}/{len(files)} {fp.name}: {cap}")
    print(f"{len(files)} drafts -> {out_csv}")


def build_metadata(cfg, train_dir, review_csv):
    test_subjects = {p["subject"].lower() for p in read_prompts(cfg)}
    with open(review_csv, newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if (r["subject"] or "").strip()]
    # Dropped images (empty subject) move out of train/: every image left there needs a caption.
    dropped_dir = train_dir.parent / "dropped"
    for r in all_rows:
        if not (r["subject"] or "").strip() and (train_dir / r["file_name"]).exists():
            dropped_dir.mkdir(exist_ok=True)
            (train_dir / r["file_name"]).rename(dropped_dir / r["file_name"])
    clashes = sorted({r["subject"] for r in rows if r["subject"].strip().lower() in test_subjects})
    if clashes:
        print("WARNING: training subjects identical to held-out test prompts:", clashes)
    with open(train_dir / "metadata.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"file_name": r["file_name"], "text": build_prompt(cfg, r["subject"])}) + "\n")
    print(f"wrote {len(rows)} captions -> {train_dir/'metadata.jsonl'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--from-review", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    data = resolve(args.data)
    review = data / "captions_review.csv"
    if args.from_review:
        build_metadata(load_config(args.config), data / "train", review)
    else:
        run_blip(data / "train", review)


if __name__ == "__main__":
    main()
