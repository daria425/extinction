# /// script
# dependencies = ["torch", "numpy", "pillow", "diffusers", "transformers", "accelerate"]
# ///
"""Redraw a sketch with an old Stable Diffusion model. Needs a GPU.

python scripts/dream.py inputs/trex-2.png OUT_DIR

Makes one image for every combination of the settings below, plus labelled
contact sheets. Use a new OUT_DIR for each round. Filenames hold the settings,
and the full list (prompt included) is stored inside each PNG.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
    StableDiffusionImg2ImgPipeline,
)
from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL.PngImagePlugin import PngInfo

# ---- Settings to play with ----
# Anything in [square brackets] is a list: add values to try them all.
# Lists multiply, so 3 strengths x 3 guidance values = 9 images.
PROMPT = "a colorized photograph of a living creature, high detail, realistic, soft, clean lighting, clean plain white background"
# things to keep out of the picture. Just list them, without "no". "" = off
NEGATIVE = "shadow, watermark, text, logo, stock photo, camera icon"
MODELS = ["1.1"]                # "1.1" is the roughest, "1.4" a bit cleaner
# how far to stray from the sketch. 0 = not at all, 1 = ignore it
STRENGTHS = [0.6]
# CFG, how hard to push the prompt. Low = dreamy, high = fried
GUIDANCE = [10]
# noise added to the sketch first. 0 = none, 0.3 = plenty
GRAIN = [0]
# ControlNet, how hard to hold on to the lines. 0 = off, 0.3 = light, 1 = strict
CONTROL = [0.9]
SEEDS = [0]                     # each seed is a different roll of the dice
# "euler-a" or "dpm-sde", both add fresh noise as they go
SAMPLERS = ["euler-a"]

# ---- Best left alone ----
SIZE = 512                      # what these models were trained on
STEPS = 40                      # img2img only runs part of these: steps x strength
SHEET_COLUMNS = 8               # most columns on a contact sheet
SHEET_IMAGES = 64               # most images on a contact sheet

REPOS = {
    "1.1": "CompVis/stable-diffusion-v1-1",
    "1.4": "CompVis/stable-diffusion-v1-4",
}
# made for detailed line drawings
CONTROL_REPO = "lllyasviel/control_v11p_sd15_lineart"


def load_model(name):
    gpu = torch.cuda.is_available()
    options = {
        "variant": "fp16",
        "use_safetensors": True,
        "dtype": torch.float16 if gpu else torch.float32,
    }
    kind, extra = StableDiffusionImg2ImgPipeline, {}
    if any(CONTROL):
        kind = StableDiffusionControlNetImg2ImgPipeline
        extra = {"controlnet": ControlNetModel.from_pretrained(
            CONTROL_REPO, **options)}
    pipe = kind.from_pretrained(
        REPOS[name],
        **options,
        **extra,
        # The built-in filter turns images it misjudges black, so it's left out.
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda" if gpu else "cpu")


def make_sampler(name, config):
    if name == "euler-a":
        return EulerAncestralDiscreteScheduler.from_config(config)
    if name == "dpm-sde":
        return DPMSolverMultistepScheduler.from_config(
            config, algorithm_type="sde-dpmsolver++", use_karras_sigmas=True
        )
    raise SystemExit(f"Unknown sampler: {name}")


def load_sketch(path):
    """Fit the whole sketch on a white square, without cropping or stretching."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    img = Image.alpha_composite(white, img).convert("RGB")
    return ImageOps.pad(img, (SIZE, SIZE), Image.LANCZOS, color="white")


def add_grain(img, amount, seed):
    """Mix fine speckle with soft blotches. The model barely notices speckle alone."""
    if not amount:
        return img
    rng = np.random.default_rng(seed)
    fine = rng.normal(size=(SIZE, SIZE, 3))
    small = rng.normal(size=(SIZE // 16, SIZE // 16, 3)).astype(np.float32)
    blotches = np.stack(
        [
            np.asarray(Image.fromarray(small[:, :, c]).resize(
                (SIZE, SIZE), Image.BICUBIC))
            for c in range(3)
        ],
        axis=2,
    )
    noisy = np.asarray(img) / 255 + amount * (fine + blotches) / 2
    return Image.fromarray((noisy.clip(0, 1) * 255).astype(np.uint8))


def save_sheets(done, columns, out):
    """Contact sheets, reading left to right in the order the images were made."""
    cell, label = 384, 28
    font = ImageFont.load_default(16)
    for page, start in enumerate(range(0, len(done), SHEET_IMAGES), 1):
        part = done[start: start + SHEET_IMAGES]
        rows = -(-len(part) // columns)
        sheet = Image.new(
            "RGB", (cell * columns, (cell + label) * rows), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (path, text) in enumerate(part):
            x, y = i % columns * cell, i // columns * (cell + label)
            with Image.open(path) as img:
                sheet.paste(img.resize((cell, cell)), (x, y))
            draw.text((x + 6, y + cell + 4), text, fill="black", font=font)
        sheet.save(out / f"sheet-{page}.png")


def dream(sketch, out_dir):
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(
            f"{out} already has files in it. Use a new folder for each round.")
    base = load_sketch(sketch)
    out.mkdir(parents=True, exist_ok=True)

    lists = {
        "model": MODELS,
        "sampler": SAMPLERS,
        "strength": STRENGTHS,
        "cfg": GUIDANCE,
        "grain": GRAIN,
        "control": CONTROL,
        "seed": SEEDS,
    }
    # Label the sheets with only the settings that change.
    # The last of those runs across the columns.
    varying = [k for k, v in lists.items() if len(v) > 1] or ["seed"]
    columns = min(len(lists[varying[-1]]), SHEET_COLUMNS)

    combos = [dict(zip(lists, c)) for c in itertools.product(*lists.values())]
    done, pipe, loaded = [], None, None
    for n, s in enumerate(combos, 1):
        if s["model"] != loaded:
            pipe = None  # free the old model before loading the next
            pipe, loaded = load_model(s["model"]), s["model"]
        pipe.scheduler = make_sampler(s["sampler"], pipe.scheduler.config)
        control = {}
        if any(CONTROL):
            # ControlNet wants white lines on black, without the grain.
            control = {
                "control_image": ImageOps.invert(base),
                "controlnet_conditioning_scale": float(s["control"]),
            }
        img = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE,
            image=add_grain(base, s["grain"], s["seed"]),
            strength=s["strength"],
            guidance_scale=s["cfg"],
            num_inference_steps=STEPS,
            # Rolling the dice on the CPU gives the same start on any GPU.
            generator=torch.Generator("cpu").manual_seed(s["seed"]),
            **control,
        ).images[0]

        info = PngInfo()
        for k, v in {**s, "prompt": PROMPT, "negative": NEGATIVE, "steps": STEPS, "sketch": Path(sketch).name}.items():
            info.add_text(k, str(v))
        name = "_".join(
            [Path(sketch).stem, *(f"{k}-{v}" for k, v in s.items())])
        path = out / f"{name}.png"
        img.save(path, pnginfo=info)
        done.append((path, "  ".join(f"{k} {s[k]}" for k in varying)))
        print(f"{n}/{len(combos)} {path.name}", flush=True)

    save_sheets(done, columns, out)
    print(f"{len(done)} images and contact sheets saved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("sketch")
    p.add_argument("out_dir")
    dream(**vars(p.parse_args()))
