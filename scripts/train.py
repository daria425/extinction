# /// script
# dependencies = ["torch", "numpy", "pillow"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Train pix2pix: edges in, animal out.

python scripts/train.py PAIRS_DIR OUT_DIR

PAIRS_DIR holds 512x256 images, edges on the left and the animal on the right
(made by prepare.py). OUT_DIR gets the saved models and losses.csv.
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

# ---- Settings to play with ----
EPOCHS = 200         # passes over all the images. Fewer = rougher, more = closer copies
L1_WEIGHT = 100      # "stay close to the real picture". Lower = sharper, stranger, more invented
SAVE_EVERY = 25      # save a model every this many passes
FLIP = True          # randomly mirror images
CROP_FROM = 286      # enlarge to this, then crop a random 256 square. 256 = no cropping
SEED = 0             # same seed = roughly the same training run

# ---- Standard pix2pix values, best left alone ----
SIZE = 256
BATCH = 1
LEARNING_RATE = 0.0002
DROPOUT = 0.5


def norm(channels):
    # With one image per batch this is the same as the paper's batch norm.
    return nn.InstanceNorm2d(channels, affine=True)


class Generator(nn.Module):
    """U-Net: squeeze the drawing down to a tiny summary, then build it back up.

    Each step up also sees the matching step down, so the lines carry through.
    """

    def __init__(self):
        super().__init__()
        widths = [64, 128, 256, 512, 512, 512, 512, 512]
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        before = 3
        for i, w in enumerate(widths):
            has_norm = 0 < i < 7
            layers = [nn.LeakyReLU(0.2)] if i else []
            layers.append(nn.Conv2d(before, w, 4, 2, 1, bias=not has_norm))
            if has_norm:
                layers.append(norm(w))
            self.down.append(nn.Sequential(*layers))
            before = w
        for i in range(7, 0, -1):
            incoming = widths[i] if i == 7 else widths[i] * 2
            layers = [nn.ReLU(), nn.ConvTranspose2d(incoming, widths[i - 1], 4, 2, 1, bias=False), norm(widths[i - 1])]
            if i in (4, 5, 6):
                layers.append(nn.Dropout(DROPOUT))  # the model's only randomness
            self.up.append(nn.Sequential(*layers))
        self.last = nn.Sequential(nn.ReLU(), nn.ConvTranspose2d(128, 3, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        steps = []
        for layer in self.down:
            x = layer(x)
            steps.append(x)
        x = steps.pop()
        for layer in self.up:
            x = torch.cat([layer(x), steps.pop()], 1)
        return self.last(x)


class Discriminator(nn.Module):
    """The fake-spotter: judges overlapping 70x70 patches, given the edges too."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), norm(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False), norm(256), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 1, 1, bias=False), norm(512), nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, 4, 1, 1),
        )

    def forward(self, edges, image):
        return self.net(torch.cat([edges, image], 1))


def start_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.InstanceNorm2d):
        nn.init.normal_(m.weight, 1, 0.02)
        nn.init.zeros_(m.bias)


def to_tensor(img):
    """Picture to numbers between -1 and 1."""
    a = np.array(img.convert("RGB"), dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(a).permute(2, 0, 1)


def to_image(t):
    a = ((t.detach().cpu().permute(1, 2, 0).numpy() + 1) * 127.5).round().clip(0, 255)
    return Image.fromarray(a.astype(np.uint8))


def load_pairs(folder, limit=None):
    pairs = []
    for f in sorted(Path(folder).glob("*.png"))[:limit]:
        img = Image.open(f).convert("RGB")
        if img.size != (SIZE * 2, SIZE):
            raise SystemExit(f"{f} is {img.size}, expected {(SIZE * 2, SIZE)}")
        halves = img.crop((0, 0, SIZE, SIZE)), img.crop((SIZE, 0, SIZE * 2, SIZE))
        pairs.append([h.resize((CROP_FROM, CROP_FROM), Image.BICUBIC) for h in halves])
    if not pairs:
        raise SystemExit(f"No .png pairs in {folder}")
    return pairs


def random_view(pair):
    """Same random crop and flip for the edges and the animal."""
    x, y = (random.randint(0, CROP_FROM - SIZE) for _ in range(2))
    flip = FLIP and random.random() < 0.5
    out = []
    for img in pair:
        img = img.crop((x, y, x + SIZE, y + SIZE))
        out.append(to_tensor(img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img))
    return out


def train(pairs_dir, out_dir, epochs=EPOCHS, l1_weight=L1_WEIGHT, save_every=SAVE_EVERY, limit=None):
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(pairs_dir, limit)
    print(f"{len(pairs)} pairs, {epochs} passes, L1 weight {l1_weight}, on {device}", flush=True)

    gen, dis = Generator().to(device), Discriminator().to(device)
    gen.apply(start_weights)
    dis.apply(start_weights)
    opts = [torch.optim.Adam(n.parameters(), LEARNING_RATE, betas=(0.5, 0.999)) for n in (gen, dis)]
    gen_opt, dis_opt = opts
    # Full speed for the first half, then slow down to zero.
    slow = [torch.optim.lr_scheduler.LambdaLR(o, lambda e: min(1.0, 2 * (1 - e / epochs))) for o in opts]
    bce = nn.BCEWithLogitsLoss()

    def verdict(scores, real):
        return bce(scores, torch.full_like(scores, float(real)))

    with open(out / "losses.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "fool_the_spotter", "l1", "spotter", "seconds"])
        for epoch in range(1, epochs + 1):
            began, totals, steps = time.time(), torch.zeros(3, device=device), 0
            random.shuffle(pairs)
            for i in range(0, len(pairs), BATCH):
                views = [random_view(p) for p in pairs[i:i + BATCH]]
                edges = torch.stack([v[0] for v in views]).to(device)
                real = torch.stack([v[1] for v in views]).to(device)
                fake = gen(edges)

                # 1. The spotter practises telling real from fake.
                dis_loss = (verdict(dis(edges, real), 1) + verdict(dis(edges, fake.detach()), 0)) / 2
                dis_opt.zero_grad()
                dis_loss.backward()
                dis_opt.step()

                # 2. The generator tries to fool it while staying close to the real picture.
                dis.requires_grad_(False)
                fool = verdict(dis(edges, fake), 1)
                l1 = (fake - real).abs().mean()
                gen_opt.zero_grad()
                (fool + l1_weight * l1).backward()
                gen_opt.step()
                dis.requires_grad_(True)

                totals += torch.stack([fool, l1, dis_loss]).detach()
                steps += 1
            for s in slow:
                s.step()

            means = (totals / steps).tolist()
            if not np.isfinite(means).all():
                raise SystemExit(f"Training broke at pass {epoch}: {means}")
            row = [epoch, *(round(v, 4) for v in means), round(time.time() - began, 1)]
            log.writerow(row)
            f.flush()
            print("pass {}/{}  fool {}  l1 {}  spotter {}  {}s".format(epoch, epochs, *row[1:]), flush=True)
            if epoch % save_every == 0 or epoch == epochs:
                torch.save(gen.state_dict(), out / f"model_{epoch:04d}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pairs_dir")
    p.add_argument("out_dir")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--l1-weight", type=float, default=L1_WEIGHT)
    p.add_argument("--save-every", type=int, default=SAVE_EVERY)
    p.add_argument("--limit", type=int, help="only use the first N pairs, for quick tests")
    train(**vars(p.parse_args()))
