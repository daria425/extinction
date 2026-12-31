# /// script
# dependencies = ["torch", "numpy", "pillow", "opencv-python-headless"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Turn fossil edges into images with a trained model. No GPU needed.

uv run scripts/generate.py inputs/trex-edges.png MODELS OUT_DIR --variants 3

MODELS is one .pt file or a folder of them. Saves one image per model and
variant, plus sheet.png with everything (rows = models, first column = edges).
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from prepare import SIZE, edges, load, sketch
from train import Generator, to_image, to_tensor


def generate(drawing, models, out_dir, variants=1):
    models = Path(models)
    files = [models] if models.is_file() else sorted(models.glob("*.pt"))
    if not files:
        raise SystemExit(f"No .pt models in {models}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Same line filter as the training edges, so the drawing looks familiar to the model.
    drawn = edges(load(drawing)[0], sketch)
    x = to_tensor(drawn)[None]
    # Left in training mode on purpose: that keeps dropout on, so variants differ.
    gen = Generator()
    sheet = Image.new("RGB", (SIZE * (variants + 1), SIZE * len(files)), "white")
    for row, f in enumerate(files):
        gen.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        sheet.paste(drawn, (0, row * SIZE))
        for v in range(variants):
            torch.manual_seed(v)
            with torch.no_grad():
                img = to_image(gen(x)[0])
            img.save(out / f"{Path(drawing).stem}_{f.stem}_v{v}.png")
            sheet.paste(img, ((v + 1) * SIZE, row * SIZE))
    sheet.save(out / "sheet.png")
    print(f"{len(files) * variants} images and sheet.png saved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("drawing")
    p.add_argument("models")
    p.add_argument("out_dir")
    p.add_argument("--variants", type=int, default=1)
    generate(**vars(p.parse_args()))
