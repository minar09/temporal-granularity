# Block size in DMD fine-tuning of a causal image-to-video model

Code, configurations, per-scene scores and the pre-registered check protocol for the paper

> **Temporal Block Size in DMD Fine-Tuning of a Causal Image-to-Video Model: Findings and Failures with a Fixed Camera**

We fine-tune one causal video model (Causal-Forcing++, frame-wise, two steps) with DMD at block sizes 1, 3 and 6. We then run every model at every block size and animate still photos with a fixed camera for one and two minutes. The release lets you:

1. **check the paper's tables** from the per-scene scores, on a CPU, in seconds;
2. **score your own videos** with the same measures;
3. **train and run** the models with the configurations we used.

## Quick check

```bash
pip install numpy
python evaluation/reproduce_tables.py
```

This recomputes the four main result tables from `data/` and compares each number with the printed one:
- the 12-configuration matrix at one and two minutes;
- the shared-noise matrix and its six contrasts, with the two-minute repeat;
- the size-6 specialist against the base model on three kinds of regions;
- the robustness checks.

It ends with `308/308 printed values reproduced.`

## Layout

```
code/          training and inference (a fork of Causal-Forcing, Apache-2.0)
configs/
  train/       DMD fine-tuning at block sizes 1, 3, 6; the image-term run
  train/controls/  repeat seeds, no-replacement pair, half guidance (configured; see the paper)
  infer/       inference at block sizes 1, 3, 6
evaluation/
  measures.py        drift, displacement, motion, fidelity (same functions as the paper)
  score_scenes.py    command-line scorer for one scene
  stats.py           sign-flip test, bootstrap interval, Holm
  reproduce_tables.py
data/          per-scene scores, scene table, hand-drawn masks (see data/README.md)
protocol/      the dated protocol for the robustness checks, written before scoring
```

## Names

| Label | Meaning |
|---|---|
| `base@d` | base model (Causal-Forcing++ frame-wise two-step) run at block size *d* |
| `St@d` | specialist fine-tuned at block size *t*, run at block size *d* (EMA weights) |
| `S6-earlier@6` | an earlier size-6 run (no image term) |
| `S6-image-term@6` | the same run with the image-referenced loss (λ = 0.2) |
| `reference@1` | SceneTether, a public method compared in the paper, at block size 1 |
| `60s/NN`, `120s/NN` | scene *NN* of the one- or two-minute set |

## Setup

Python 3.10, one or more A100-class GPUs.

```bash
git clone https://github.com/minar09/temporal-granularity
cd temporal-granularity/code
pip install -r requirements.txt
pip install -e .
# base model and Wan2.1 weights (paths match the configs)
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir ../ckpt/wan_models/Wan2.1-T2V-1.3B
hf download Wan-AI/Wan2.1-T2V-14B  --local-dir ../ckpt/wan_models/Wan2.1-T2V-14B
hf download zhuhz22/Causal-Forcing causal-forcing++/framewise-2step.pt --local-dir ../ckpt
```

## Training

Training reads an LMDB of photo latents and captions. We cannot redistribute our training photos. To build an LMDB from your own photos, use `code/scripts/build_i2v_lmdb.py`; its docstring gives the input formats.

```bash
python scripts/build_i2v_lmdb.py --metadata my_pairs.jsonl --image_root my_images \
    --lmdb_path dataset/i2v_scenes_lmdb
```

Each run takes five GPUs: the 14B teacher, the 1.3B critic and the student share them.

```bash
torchrun --nproc_per_node=5 train.py --config_path ../configs/train/dmd_b6.yaml \
    --logdir runs/dmd_b6 --disable-wandb --max_steps 500
```

The paper deploys step 500 with EMA weights: `runs/dmd_b6/checkpoint_model_000500/model.pt`. Once the EMA starts (step 100), checkpoints keep only the EMA weights. Fill in the `wandb_*` fields of a config only if you want logging.

## Inference

The prompt folder holds `target_crop_info_16-9.json` (file name, caption, crop) and a `16-9/` folder of photos. The duration comes from the marker at the end of each caption, e.g. `[60s]`. Clip *k* of the list uses seed + *k*.

```bash
python inference.py --config_path ../configs/infer/size6.yaml \
    --checkpoint_path runs/dmd_b6/checkpoint_model_000500/model.pt \
    --data_path my_prompts/60s --output_folder videos/S6_at6 --i2v --use_ema --seed 0
```

- `inference.py` also has flags from other experiments (region forcing, anchor initialization, native image-to-video). The paper uses none of them.
- For the base model, pass `--checkpoint_path ../ckpt/causal-forcing++/framewise-2step.pt`. Keep `--use_ema`: the loader falls back to whichever weights the file holds.
- For shared noise across block sizes (the paper's second matrix), set `SNF_LATENT_NOISE=1` and use `--seed 2000`.

`data/scenes_*.csv` lists each scene's caption, its position in the prompt list (`prompt_list_index`), the crop, and the photo's SHA-256. If you have the same photo, the hash lets you confirm it.

## Scoring

Score all configurations of a scene together. The shared still region is the intersection of their own still regions.

```bash
python evaluation/score_scenes.py --photo photo.jpg \
    --video base@6=videos/base_at6/clip.mp4 --video S6@6=videos/S6_at6/clip.mp4 \
    --raft-dir path/to/RAFT --raft-weights path/to/raft-things.pth \
    --out scores/scene00 --appearance
```

RAFT is the code vendored by VBench (`vbench/third_party/RAFT`) with the `raft-things.pth` weights. `--appearance` also needs `lpips==0.1.4`. The output has the format of `data/scores/common_support` and `data/scores/common_frames`.

## Not included

- **The photos.** The scene table gives captions and hashes instead.
- **The training photos and LMDB.**
- **The generated videos.**
- **The fine-tuned checkpoints.** These are available from the authors on reasonable request.

The scorer for the CoTracker2 check and the VBench scores are not included. Their per-scene outputs are in `data/scores/point_tracker`.

## Citation

See `CITATION.cff`.

## License

Apache-2.0 (see `LICENSE`). Third-party code and its terms are listed in `THIRD_PARTY.md`.
