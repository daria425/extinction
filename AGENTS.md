# Extinction

I would like to do an AI Art project surrounded on the idea of extinction.

The aim is to use an image of a fossil (e.g a T-rex) and have the model generate versions of what the animal may have looked like from the fossil. I would like to run multiple iterations and will later composite them in a video editing software, so smooth transitions between images are not necessary, as a matter of fact I'd rather they be different.

I have two ideas, which can be built separately, they are loosely developed but should have enough to get going. Verify feasibility of each so that we don't run into crap in the middle of something.

## 1. Custom trained pix2pix (Tried, parked)

I would like to train pix2pix image to image model a few hundred photos of animals that have suffered from HUMAN made extinction (e.g Quagga, Steller's sea cow) paired with their edge outlines. Then I would feed it the image of a fossil and essentially see what is cooked. If we get any interesting output I'd like to generate variants.

I don't have a set of images just yet and I'd rather not store it all on my laptop so we should think this through

## 2. Stable Diffusion 1.x (Current priority)

I would like to run SD 1.4 or 1.5 over multiple iterations, changing the seed and other parameters relevant to image variance.

I think both of these can be done on a rented runpod GPU (need to check size + approximate cost)

---

# Plan

**Status:** Stable Diffusion first. pix2pix was tried on 2026-12-31 and parked: it followed the outline too closely. Abstract/eerie output is fine, this is an experiment.

## Decisions

- Illustrations, taxidermy and museum specimens are OK in the training set, not just photos. Several species have few or no photos (Steller's sea cow: none, quagga: one live animal).
- pix2pix gives roughly one output per input, so variety comes from feeding it **different fossils** (plus different checkpoints, edge settings and crops).
- For Stable Diffusion, variety comes from **parameters** (seed, prompt, strength, etc).
- Stable Diffusion results should be loose and a bit "off", not a coloured-in drawing. That's why we use the oldest models (1.1, then 1.4).

# Stable Diffusion plan (current)

- Script: `scripts/dream.py`, img2img, settings at the top.
- **Locked settings (2027-01-01):** SD 1.1, strength 0.6, CFG 10, ControlNet lineart 0.9, no grain, Euler a sampler.
- Strength is the main dial: 0.5 stays close to the sketch but nearly colourless, 0.6 is the middle ground, 0.7 and up invents new animals.
- Prompt: Daria's, set in `scripts/dream.py`. No extinct animals for now, in the prompt or as training images.
- White backgrounds, so the animals are easy to cut out.
- Input: one image, `inputs/elignia.png`, drawn by Daria. `inputs/trex-2.png` was the stand-in for testing.
- Rented RunPod GPU rather than an API: whichever of the RTX 4090, RTX PRO 4000 or A40 is in stock, $0.57-0.89/hr secure cloud (checked 2027-01-01, stock low). 500 images took about 13 minutes on the A40.
- Outputs go to the private Hugging Face dataset `daria425/extinction-sd`, never in git.

Done: test rounds on the T-rex outline, then six rounds on Daria's sketch (`elignia/round-1` to `round-6`). Round 6 is the long run: 500 images, seeds 0-499, with the locked settings. All six cost about $0.30.

Next:

1. Daria picks favourites by seed number from the round 6 contact sheets.
2. Upscale the favourites for video.

Not using: grain, CLIP skip, SDXL. Maybe later: IP-Adapter to blend in non-animal textures, the DPM++ 2M SDE sampler, more fossils, upscaling for video.

# pix2pix plan (parked)

Run 1 is done: 162 images, about $0.60 of GPU time. Models and outputs are in the private Hugging Face repo `daria425/extinction-pix2pix`.

## Phase 1: Gather images (Claude in the cloud, reviewed by Daria)

- Target 200 usable images for the first test.
- Only these species, whose extinction was mainly caused by humans:
  - Quagga
  - Western black rhinoceros
  - Steller's sea cow
  - Thylacine
  - Great auk
  - Dodo
  - Passenger pigeon
  - Carolina parakeet
  - Bluebuck
  - Caribbean monk seal
  - Tasmanian emu
  - Tarpan
  - Falkland Islands wolf
  - Moa
  - Pinta Island tortoise
- No species should make up more than 15% of the set (max 30 of 200). If a species runs short, spread the gap across the others and report the final count per species.
- Sources: any site (museum collections, GBIF, Wikimedia Commons, Internet Archive, Flickr Commons, etc), as long as the image is public domain or CC licensed for reuse, in case the dataset is made public again. Follow each site's API and rate limits.
- Whole animal visible, one main subject, plain background preferred, at least 512px on the short side. No skeletons, maps, stamps or near-duplicates. Avoid AI-generated images, but a few having slipped in is fine.
- Images showing several views of an animal: save one crop per view, don't keep the original.
- Save originals in one folder per species, plus `manifest.csv`: filename, species, type (photo / illustration / taxidermy), source URL, author, licence, reviewed (blank).
- Output: images, manifest and a contact sheet per species for quick review.
- Storage: a **private Hugging Face dataset** named `daria425/extinction-images`, uploaded using `HF_ACCESS_TOKEN`. Images never go in git (this repo is public).
- Start with a pilot of 10 images, uploaded end to end, then stop for review before gathering the rest.

## Phase 2: Prepare pairs

1. Claude: drop rejected images, pad to square, resize to 256px, then show 2-3 edge styles on a few animals.
2. Daria: pick a style, then make the fossil edges by hand in image editing software to match it (square canvas). Start with one fossil, `inputs/trex.jpg`.
3. Claude: generate edges for all training images in that style, save as side-by-side pairs, upload to the Hugging Face dataset.

- Compare the fossil edges with the training edges by eye before paying for a GPU.

## Phase 3: Small training test

- RunPod, 24GB GPU (RTX 3090 $0.50/hr or 4090 $0.89/hr secure cloud, checked 2026-12-30, stock low).
- Train on the ~200 images, save checkpoints along the way, run every fossil through each one.
- Rough guess: 1-3 hours per run, $5-15 total with retries.
- **Stop and look:** is it interesting enough to continue?

## Phase 4: Scale up

- More images, more fossils, maybe 512px. Export stills for video editing.
