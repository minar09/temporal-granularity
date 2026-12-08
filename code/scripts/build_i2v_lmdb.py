"""Build a native-i2v LMDB from real (image, prompt) pairs.

Each input image is VAE-encoded to its clean first-frame latent and stored in the
exact layout the trainer expects:

    ode_latent  ->  per-sample latents of shape (steps=1, frames=1, C, H, W)

At train time the i2v path reads `ode_latent[:, -1][:, 0:1]` as the conditioning
image latent — identical to what inference produces via `vae.encode_to_latent`.
So the model is conditioned on your REAL scene images (static stability), and the
video dynamics are still learned data-free by DMD (no ground-truth video needed).

Input formats (pick one):
  1) --metadata file.jsonl   # one JSON object per line: {"image": "...", "prompt": "..."}
     --metadata file.json    # OR a JSON list of such objects
     (use --image_root to resolve relative image paths)
  2) --images_dir DIR        # all images in DIR; prompt from sidecar "<stem>.txt",
                             # else --default_prompt

Example:
  python scripts/build_i2v_lmdb.py \
    --metadata data/i2v_scenes.jsonl --image_root data/i2v_scenes/images \
    --lmdb_path dataset/i2v_scenes_lmdb
"""
import argparse
import glob
import json
import os
import sys

# This file lives in scripts/, so Python puts scripts/ (not the repo root) on the
# path. Prepend the repo root so `utils.*` resolves to the repo (and isn't shadowed
# by any same-named package in site-packages).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lmdb
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from utils.lmdb import store_arrays_to_lmdb

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def parse_pairs(args):
    """Return a list of (image_path, prompt)."""
    pairs = []
    if args.metadata:
        with open(args.metadata, "r", encoding="utf-8") as f:
            if args.metadata.endswith(".jsonl"):
                items = [json.loads(line) for line in f if line.strip()]
            else:
                items = json.load(f)
        for it in items:
            img = it["image"]
            if args.image_root and not os.path.isabs(img):
                img = os.path.join(args.image_root, img)
            pairs.append((img, str(it["prompt"])))
    elif args.images_dir:
        files = sorted(
            p for p in glob.glob(os.path.join(args.images_dir, "*"))
            if p.lower().endswith(IMG_EXTS))
        for img in files:
            stem = os.path.splitext(img)[0]
            txt = stem + ".txt"
            if os.path.exists(txt):
                with open(txt, "r", encoding="utf-8") as f:
                    prompt = f.read().strip()
            elif args.default_prompt:
                prompt = args.default_prompt
            else:
                print(f"[build_i2v_lmdb][skip] no prompt for {img} "
                      f"(add a sidecar .txt or --default_prompt)")
                continue
            pairs.append((img, prompt))
    else:
        raise ValueError("Provide --metadata or --images_dir.")
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=str, default=None,
                    help="JSON list or JSONL of {image, prompt}.")
    ap.add_argument("--image_root", type=str, default=None,
                    help="Base dir for relative image paths in --metadata.")
    ap.add_argument("--images_dir", type=str, default=None,
                    help="Directory of images (prompt from <stem>.txt or --default_prompt).")
    ap.add_argument("--default_prompt", type=str, default=None)
    ap.add_argument("--lmdb_path", type=str, required=True)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--device", type=str, default=None, help="cuda|cpu (auto if unset)")
    # Region (flow) masks for the region-aware training losses.
    ap.add_argument("--region_mask", dest="region_mask", action="store_true", default=True,
                    help="Compute a CLIPSeg flow mask per image (default on).")
    ap.add_argument("--no_region_mask", dest="region_mask", action="store_false",
                    help="Skip mask computation (latents + prompts only).")
    ap.add_argument("--mask_threshold", type=float, default=0.0,
                    help="0 = soft probability mask (recommended for training); "
                         ">0 = binarize the flow region at this threshold.")
    ap.add_argument("--vae_downsample", type=int, default=8,
                    help="VAE spatial downsample factor (latent H = height/this).")
    args = ap.parse_args()

    pairs = parse_pairs(args)
    if not pairs:
        raise SystemExit("[build_i2v_lmdb] no (image, prompt) pairs found.")
    print(f"[build_i2v_lmdb] {len(pairs)} pairs -> {args.lmdb_path}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Encode in float32: the VAE loads in float32, so bf16 input would mismatch its
    # conv bias ("Input type BFloat16 and bias type float should be the same").
    # The latent is stored as float16 anyway, so there is no precision loss here.
    dtype = torch.float32

    # Same preprocessing as inference i2v: resize -> [0,1] -> [-1,1].
    transform = transforms.Compose([
        transforms.Resize((args.height, args.width)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    from utils.wan_wrapper import WanVAEWrapper
    vae = WanVAEWrapper().to(device).eval()

    # Latent spatial resolution the masks must match (e.g. 480/8=60, 832/8=104).
    h_lat = args.height // args.vae_downsample
    w_lat = args.width // args.vae_downsample

    if args.region_mask:
        # torchao is uninstalled in this stack, so the torchao stub is unneeded AND
        # harmful (it poisons sys.modules -> breaks torchvision's inspect walk). Plain
        # CLIPSeg import works.
        from scripts.make_region_mask import (
            generate_flow_mask_clipseg, extract_flow_queries)
        print(f"[build_i2v_lmdb] region masks ON (CLIPSeg, "
              f"{'soft' if args.mask_threshold <= 0 else f'thresh={args.mask_threshold}'}, "
              f"latent {h_lat}x{w_lat})")

    latents, prompts, masks = [], [], []
    with torch.no_grad():
        for img_path, prompt in pairs:
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"[build_i2v_lmdb][skip] cannot read {img_path}: {repr(e)}")
                continue
            # [3,H,W] -> [B=1, C=3, F=1, H, W]
            pixel = transform(img).unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype)
            try:
                lat = vae.encode_to_latent(pixel)  # [1, 1, 16, 60, 104] (B,F,C,H,W)
            except Exception as e:
                print(f"[build_i2v_lmdb][skip] VAE encode failed for {img_path}: {repr(e)}")
                continue
            row = lat[0].float().cpu().numpy().astype(np.float16)  # [F=1, C, H, W]
            row = row[None, ...]                                   # [steps=1, frames=1, C, H, W]

            if args.region_mask:
                # 1 = flow/dynamic, 0 = static. On failure fall back to all-ones
                # (whole frame treated as dynamic -> no static constraint; safe).
                try:
                    queries = extract_flow_queries(prompt)
                    mpil = generate_flow_mask_clipseg(
                        img, queries, device, threshold=args.mask_threshold)
                    m = torch.from_numpy(np.array(mpil)).float() / 255.0   # [H,W]
                    m = F.interpolate(m[None, None], size=(h_lat, w_lat),
                                      mode="bilinear", align_corners=False)[0]  # [1,h,w]
                    mask_row = m.clamp(0, 1).cpu().numpy().astype(np.float16)
                except Exception as e:
                    print(f"[build_i2v_lmdb][warn] mask failed for {img_path}: {repr(e)}; "
                          f"using all-ones (no static constraint).")
                    mask_row = np.ones((1, h_lat, w_lat), dtype=np.float16)
                masks.append(mask_row)

            latents.append(row)
            prompts.append(prompt)

    if not latents:
        raise SystemExit("[build_i2v_lmdb] all images failed; nothing to write.")

    latents = np.stack(latents, axis=0)            # [N, 1, 1, C, H, W] float16
    prompts_arr = np.array(prompts)                # [N] str
    n = latents.shape[0]
    arrays = {"latents": latents, "prompts": prompts_arr}
    if args.region_mask:
        arrays["region_masks"] = np.stack(masks, axis=0)   # [N, 1, h_lat, w_lat] float16
        print(f"[build_i2v_lmdb] region_masks shape {arrays['region_masks'].shape}")
    print(f"[build_i2v_lmdb] writing {n} samples, latent row shape {latents.shape[1:]}")

    # Generous map size: latent bytes/sample + margin.
    bytes_per = int(np.prod(latents.shape[1:])) * 2
    if "region_masks" in arrays:
        bytes_per += int(np.prod(arrays["region_masks"].shape[1:])) * 2
    map_size = max(2 << 30, n * (bytes_per + 4096) * 4)  # >= 2GB
    os.makedirs(os.path.dirname(os.path.abspath(args.lmdb_path)) or ".", exist_ok=True)
    env = lmdb.open(args.lmdb_path, map_size=map_size)

    store_arrays_to_lmdb(env, arrays, start_index=0)
    with env.begin(write=True) as txn:
        for key, val in arrays.items():
            shape = np.array(val.shape)
            shape[0] = n
            txn.put(f"{key}_shape".encode(), " ".join(map(str, shape)).encode())
    env.sync()
    env.close()
    print(f"[build_i2v_lmdb] done. latents_shape = ({n}, "
          f"{', '.join(map(str, latents.shape[1:]))})")


if __name__ == "__main__":
    main()
