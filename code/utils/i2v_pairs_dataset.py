"""Dataset over the synthetic native-i2v pairs produced by scripts/gen_i2v_pairs.py.

Each .pt holds (channels-first latents):
  video_latent [16, F, h, w], image_latent [16, 1, h, w], clip_fea [257, 1280], prompt.

CRITICAL: training must use a FIXED latent shape. The teacher generated per-image
aspect ratios (heterogeneous h/w), but (a) inference always runs 60x104, and (b)
flex_attention recompiles per shape -> dynamo cache-limit -> materialized O(N^2)
attention -> OOM. So we resize every latent to (train_h, train_w) and crop to a
fixed train_frames (1 + k*nfpb). One shape -> one compiled kernel, and train==inference.

Returns latents in [F, C, h, w] layout (matching the [B, F, C, H, W] noise tensor).
"""
import glob
import os

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class I2VPairsLatentDataset(Dataset):
    def __init__(self, pairs_dir, num_frame_per_block=6, train_frames=19,
                 train_h=None, train_w=None):
        cand = os.path.join(pairs_dir, "pairs")
        self.dir = cand if os.path.isdir(cand) else pairs_dir
        self.files = sorted(glob.glob(os.path.join(self.dir, "*.pt")))
        if not self.files:
            raise FileNotFoundError(f"no .pt pairs under {self.dir}")
        self.nfpb = int(num_frame_per_block)
        # clamp train_frames to a valid 1 + k*nfpb
        k = max(1, (int(train_frames) - 1) // self.nfpb)
        self.Ft = 1 + k * self.nfpb
        # Adopt the corpus's native latent shape (pairs are uniform after gen --canvas_hw)
        # so NO resize/blur is ever needed. INFERENCE must feed the same shape: resize the
        # input image to (8*H, 8*W) px (e.g. 58x104 latent <- 464x832 px).
        if train_h and train_w:
            self.H, self.W = int(train_h), int(train_w)
        else:
            _, _, h0, w0 = torch.load(self.files[0], map_location="cpu",
                                      weights_only=False)["video_latent"].shape
            self.H, self.W = int(h0), int(w0)
        print(f"[i2v-pairs] {len(self.files)} pairs in {self.dir} -> FIXED "
              f"[{self.Ft} frames, {self.H}x{self.W}] (nfpb={self.nfpb}); "
              f"inference must resize inputs to {self.H*8}x{self.W*8} px")

    def __len__(self):
        return len(self.files)

    _warned = False

    def _resize(self, lat):
        # lat [C, F, h, w] -> [C, F, H, W]. With canvased pairs (gen --canvas_hw) every
        # latent is already (H, W), so this is a no-op. If it ever fires, bilinear-on-
        # latents reintroduces the blur we fixed in gen — so warn loudly, once.
        C, Fn, h, w = lat.shape
        if (h, w) == (self.H, self.W):
            return lat
        if not I2VPairsLatentDataset._warned:
            print(f"[i2v-pairs][WARN] latent {h}x{w} != corpus {self.H}x{self.W}; bilinear-resizing "
                  f"(BLUR). Pairs are not uniform — regenerate with a fixed gen --canvas_hw.")
            I2VPairsLatentDataset._warned = True
        return F.interpolate(lat, size=(self.H, self.W), mode="bilinear",
                             align_corners=False)

    def __getitem__(self, idx):
        d = torch.load(self.files[idx], map_location="cpu", weights_only=False)
        video = d["video_latent"].float()        # [16, F, h, w]
        image = d["image_latent"].float()         # [16, 1, h, w]
        clip_fea = d["clip_fea"].float()          # [257, 1280]

        # fixed frame count: crop (or repeat-pad if a pair is unexpectedly short)
        Fn = video.shape[1]
        if Fn >= self.Ft:
            video = video[:, :self.Ft]
        else:
            pad = video[:, -1:].repeat(1, self.Ft - Fn, 1, 1)
            video = torch.cat([video, pad], dim=1)

        video = self._resize(video)               # [16, Ft, H, W]
        image = self._resize(image)               # [16, 1,  H, W]

        return {
            "video_latent": video.permute(1, 0, 2, 3).contiguous(),   # [Ft, 16, H, W]
            "image_latent": image.permute(1, 0, 2, 3).contiguous(),   # [1,  16, H, W]
            "clip_fea": clip_fea,                                     # [257, 1280]
            "prompt": d["prompt"],
            "file_name": d.get("file_name", os.path.basename(self.files[idx])),
        }
