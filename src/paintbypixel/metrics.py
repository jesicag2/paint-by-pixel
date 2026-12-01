"""Evaluation metrics.

grid_cleanliness(raw)   Split the raw 512x512 image into 32x32 cells of 16x16 px. For each cell,
                        take the standard deviation of each RGB channel over its 256 pixels and
                        average the 3 channels; then average over all 1,024 cells.
                        Units: RGB levels (0-255). 0 = every cell is one flat color.
                        Only meaningful on RAW images: after grid snapping it is 0 by design
                        (which is why there is also a user study).
distinct_colors(img)    Number of different RGB values among filled pixels.
mean_ciede2000(a, b)    Average CIEDE2000 color difference between two same-size sprites over
                        cells filled in both (color error from palette reduction).
                        ~1 = barely visible, >5 = clearly different.
CLIP score              100 * max(cos(image embedding, text embedding), 0) with CLIP ViT-B/32.
                        Text = the plain subject ("strawberry shortcake slice"). Sprites are put
                        on white and enlarged with nearest-neighbor to 224 px (32 x 7).
CLIP top-1 retrieval    Share of images whose most similar subject, out of all 50 test
                        subjects, is their own.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab

from .cleanup import composite_on, upscale_nearest


def grid_cleanliness(img, grid_size=32) -> float:
    a = np.asarray(img.convert("RGB")).astype(np.float64)
    side = a.shape[0]
    if a.shape[0] != a.shape[1] or side % grid_size:
        raise ValueError("grid_cleanliness expects a square image divisible by grid_size")
    s = side // grid_size
    cells = a.reshape(grid_size, s, grid_size, s, 3).transpose(0, 2, 1, 3, 4).reshape(grid_size, grid_size, s * s, 3)
    return float(cells.std(axis=2).mean())


def distinct_colors(img) -> int:
    a = np.asarray(img.convert("RGBA"))
    px = a[a[..., 3] > 0][:, :3]
    return int(len(np.unique(px, axis=0))) if len(px) else 0


def mean_ciede2000(a, b) -> float:
    A, B = np.asarray(a.convert("RGBA")), np.asarray(b.convert("RGBA"))
    m = (A[..., 3] > 0) & (B[..., 3] > 0)
    if not m.any():
        return float("nan")
    la = rgb2lab(A[m][:, :3].reshape(-1, 1, 3) / 255.0)
    lb = rgb2lab(B[m][:, :3].reshape(-1, 1, 3) / 255.0)
    return float(deltaE_ciede2000(la, lb).mean())


def opaque_fraction(img) -> float:
    return float((np.asarray(img.convert("RGBA"))[..., 3] > 0).mean())


def prepare_for_clip(img):
    img = composite_on(img)
    if img.size[0] <= 64:
        img = upscale_nearest(img, max(1, 224 // img.size[0]))
    return img


class CLIPScorer:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)

    def embed_images(self, images, batch_size=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images), batch_size):
                inp = self.proc(images=[prepare_for_clip(im) for im in images[i:i + batch_size]],
                                return_tensors="pt").to(self.device)
                e = self.model.get_image_features(**inp)
                out.append(self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512))

    def embed_texts(self, texts, batch_size=64):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                inp = self.proc(text=texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True).to(self.device)
                e = self.model.get_text_features(**inp)
                out.append(self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512))

    @staticmethod
    def clip_score(img_emb, txt_emb):
        return 100.0 * np.clip((img_emb * txt_emb).sum(-1), 0, None)

    @staticmethod
    def top1_retrieval(img_emb, own_idx, all_txt_emb):
        return (np.argmax(img_emb @ all_txt_emb.T, axis=1) == own_idx).astype(int)
