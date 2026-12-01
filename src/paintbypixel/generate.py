"""Stage 1 — text to image with Stable Diffusion 1.5 (+ optional LoRA). Needs a GPU."""
from __future__ import annotations

import time

import numpy as np

from .config import build_prompt

SCHEDULERS = {
    "dpmpp": "DPMSolverMultistepScheduler",
    "euler_a": "EulerAncestralDiscreteScheduler",
    "ddim": "DDIMScheduler",
}


def load_pipeline(cfg, lora_path=None, device=None):
    import diffusers
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = diffusers.StableDiffusionPipeline.from_pretrained(cfg["model"]["base_model"], torch_dtype=dtype)
    sched_cls = getattr(diffusers, SCHEDULERS[cfg["generation"]["scheduler"]])
    pipe.scheduler = sched_cls.from_config(pipe.scheduler.config)
    if lora_path:
        pipe.load_lora_weights(lora_path)
    pipe._pbp_has_lora = bool(lora_path)

    mode = cfg["generation"].get("safety_checker", "on")
    pipe._pbp_safety_mode = mode
    pipe._pbp_checker = pipe.safety_checker  
    if mode in ("report", "off"):
        pipe.safety_checker = None 

    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    if pipe._pbp_checker is not None:
        pipe._pbp_checker.to(device)  
    return pipe


def safety_flag(pipe, img) -> bool:
    """Run SD's safety checker on one image without changing it. True = flagged."""
    checker = getattr(pipe, "_pbp_checker", None)
    if checker is None or pipe.feature_extractor is None:
        return False
    clip_input = pipe.feature_extractor([img], return_tensors="pt").pixel_values.to(pipe.device, checker.dtype)
    arr = np.asarray(img, dtype=np.float32)[None] / 255.0
    _, flags = checker(images=arr.copy(), clip_input=clip_input)
    return bool(flags[0])


def generate_image(pipe, cfg, subject, seed, lora_scale=None):
    """Generate one 512x512 image. Same (subject, seed, cfg) -> same image."""
    import torch

    g = cfg["generation"]
    generator = torch.Generator(device=pipe.device.type).manual_seed(int(seed))  
    kwargs = {}
    if getattr(pipe, "_pbp_has_lora", False):
        kwargs["cross_attention_kwargs"] = {"scale": lora_scale if lora_scale is not None else cfg["model"].get("lora_scale", 1.0)}
    t0 = time.perf_counter()
    out = pipe(
        prompt=build_prompt(cfg, subject),
        negative_prompt=g["negative_prompt"],
        num_inference_steps=g["num_inference_steps"],
        guidance_scale=g["guidance_scale"],
        height=g["height"], width=g["width"],
        generator=generator,
        **kwargs,
    )
    if pipe.device.type == "cuda":
        torch.cuda.synchronize()  
    seconds = time.perf_counter() - t0
    img = out.images[0]
    mode = getattr(pipe, "_pbp_safety_mode", "on")
    if mode == "on":
        nsfw = getattr(out, "nsfw_content_detected", None)
        flag = bool(nsfw[0]) if nsfw else False
    elif mode == "report":
        flag = safety_flag(pipe, img)
    else:
        flag = False
    return img, {"seconds": seconds, "nsfw_flag": flag}
