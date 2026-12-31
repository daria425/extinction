# /// script
# dependencies = ["pillow", "opencv-python-headless", "numpy"]
# ///
"""Pad images to square, resize to 256px, and preview edge styles.

uv run scripts/prepare.py squares RAW_DIR OUT_DIR
uv run scripts/prepare.py pairs RAW_DIR OUT_DIR
uv run scripts/prepare.py preview RAW_DIR OUT.png REL_PATH [REL_PATH ...]
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

SIZE = 256


def load(path):
    """Upright image scaled so its long side is SIZE, plus its median border colour."""
    img = Image.open(path)
    img.draft("RGB", (SIZE * 4, SIZE * 4))  # decode big JPEGs small, much faster
    img = ImageOps.exif_transpose(img).convert("RGB")
    a = np.asarray(img)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    fill = tuple(int(v) for v in np.median(border, axis=0))
    return ImageOps.contain(img, (SIZE, SIZE), Image.LANCZOS), fill


def pad(img, fill):
    out = Image.new("RGB", (SIZE, SIZE), fill)
    out.paste(img, ((SIZE - img.width) // 2, (SIZE - img.height) // 2))
    return out


def edges(img, style):
    """Find edges before padding, so the padding seam never becomes a line."""
    lines = style(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY))
    return pad(Image.fromarray(lines).convert("RGB"), (255,) * 3)


def make_squares(raw, out):
    rows = list(csv.DictReader(open(raw / "manifest.csv", encoding="utf-8")))

    def one(name):
        dest = (out / name).with_suffix(".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        pad(*load(raw / name)).save(dest)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, [r["filename"] for r in rows]))
    print(f"{len(rows)} squares written to {out}")


# Edge styles: all return black lines on white.
def canny(gray, sigma, scale):
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    hi = max(20.0, float(np.percentile(np.hypot(gx, gy), 90)) * scale)
    return 255 - cv2.Canny(blur, hi * 0.4, hi, L2gradient=True)


def detailed(gray):
    return canny(gray, 1.0, 0.9)


def simple(gray):
    """Smoothed first, small fragments dropped, slightly thicker line."""
    smooth = cv2.bilateralFilter(gray, 9, 60, 9)
    lines = 255 - canny(smooth, 2.0, 1.0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    keep = np.isin(lab, [i for i in range(1, n) if stats[i, 4] >= 25])
    return 255 - cv2.dilate(keep.astype(np.uint8) * 255, np.ones((2, 2), np.uint8))


def sketch(gray):
    """Difference of Gaussians: soft, pencil-like lines of varying weight."""
    g = gray.astype(np.float32) / 255
    d = cv2.GaussianBlur(g, (0, 0), 1.0) - 0.98 * cv2.GaussianBlur(g, (0, 0), 1.8)
    out = np.where(d > 0, 1.0, 1 + np.tanh(40 * d))
    return (out * 255).astype(np.uint8)


STYLES = {"A detailed": detailed, "B simple": simple, "C sketch": sketch}


def make_pairs(raw, out):
    """512x256 images, sketch edges on the left and the animal on the right."""
    rows = list(csv.DictReader(open(raw / "manifest.csv", encoding="utf-8")))
    out.mkdir(parents=True, exist_ok=True)

    def one(name):
        img, fill = load(raw / name)
        pair = Image.new("RGB", (SIZE * 2, SIZE))
        pair.paste(edges(img, sketch), (0, 0))
        pair.paste(pad(img, fill), (SIZE, 0))
        pair.save(out / (Path(name).stem + ".png"))

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, [r["filename"] for r in rows]))
    print(f"{len(rows)} pairs written to {out}")


def preview(raw, out, names):
    rows = []
    for name in names:
        img, fill = load(raw / name)
        cells = [pad(img, fill)] + [edges(img, f) for f in STYLES.values()]
        cells = [np.asarray(c)[:, :, ::-1] for c in cells]
        rows.append(np.hstack([cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(128,) * 3) for c in cells]))
    head = np.full((32, rows[0].shape[1], 3), 255, np.uint8)
    for i, t in enumerate(["original", *STYLES]):
        cv2.putText(head, t, (i * (SIZE + 8) + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([head, *rows]))


if __name__ == "__main__":
    cmd, src, dst, *names = sys.argv[1:]
    if cmd == "squares":
        make_squares(Path(src), Path(dst))
    elif cmd == "pairs":
        make_pairs(Path(src), Path(dst))
    elif cmd == "preview":
        preview(Path(src), Path(dst), names)
    else:
        sys.exit(__doc__)
