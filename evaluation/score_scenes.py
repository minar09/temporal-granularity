#!/usr/bin/env python3
"""Score the videos of one scene with the paper's measures.

All configurations of a scene must be scored in one call, because the shared still region is the
intersection of the videos' own still regions.

    python evaluation/score_scenes.py \
        --photo path/to/photo.jpg \
        --video base@6=videos/base6/scene.mp4 --video S6@6=videos/s6/scene.mp4 \
        --raft-dir path/to/vbench/third_party/RAFT --raft-weights path/to/raft-things.pth \
        --out scores/scene00 [--appearance]

Writes <out>.json and <out>_masks.npz (the format of data/scores/common_support) and, with
--appearance, <out>_<config>_frames.json (the format of data/scores/common_frames).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measures  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--photo', required=True, help='the conditioning photo')
    ap.add_argument('--video', action='append', required=True, metavar='LABEL=PATH')
    ap.add_argument('--raft-dir', required=True, help='folder containing RAFT core/')
    ap.add_argument('--raft-weights', required=True, help='raft-things.pth')
    ap.add_argument('--out', required=True, help='output prefix')
    ap.add_argument('--appearance', action='store_true', help='also score appearance (needs lpips==0.1.4)')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    videos = dict(v.split('=', 1) for v in a.video)
    model = measures.load_raft(a.raft_dir, a.raft_weights, a.device)
    rec, masks = measures.score_scene(model, a.device, videos, a.photo)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(rec))
    np.savez_compressed(f'{out}_masks.npz', **masks)
    for label, c in rec['configs'].items():
        print(f'{label:10s} drift {c["own_mask_fBD_recomputed"]}  displacement {c["shared_fBD_source_ref"]}  '
              f'motion {c["fg_flow_comp_late_px_per_pair"]}  raw PSNR {c["psnr_late_vs_source"]}')

    if a.appearance:
        import lpips
        lp = lpips.LPIPS(net='alex', spatial=True, verbose=False).eval()
        S = measures.unpack_mask(np.load(f'{out}_masks.npz'), 'shared_static')
        for label, path in videos.items():
            r = measures.appearance(path, a.photo, S, lp)
            Path(f'{out}_{label}_frames.json').write_text(json.dumps(r))


if __name__ == '__main__':
    main()
