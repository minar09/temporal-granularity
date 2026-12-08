# Data

All numbers in the paper's result tables come from these files. `evaluation/reproduce_tables.py` shows how each table is built.

## Scenes

`scenes_60s.csv` (25 scenes) and `scenes_120s.csv` (20 scenes) have one row per scene:

| Column | Meaning |
|---|---|
| `scene_id` | `60s/NN` or `120s/NN`, used in every other file |
| `prompt_list_index` | position in the prompt list used for generation; clip *k* uses seed + *k* |
| `caption` | the prompt, with its duration marker |
| `category` | a short scene label |
| `photo_sha256`, `photo_width`, `photo_height` | the input photo (not released) |
| `crop_bbox`, `crop_ratio` | the crop applied before resizing to 832×480 |
| `excluded_near_duplicate` | 1 for the one-minute scene that nearly duplicates a training photo. It is excluded from every analysis, which leaves 24 scenes. |
| `synthetic_photo` | `verified` if the photo is confirmed AI-generated, `suspected` if it may be, else `no`. The paper uses these flags for the one-minute set only. |

## Scores

Scene files are named by scene index (`NN`). Configurations are named as in the main README (`base@6`, `S6@6`, ...).

| Folder or file | What it holds | Used for |
|---|---|---|
| `matrix_v11_{60s,120s}.csv` | SNF-Bench v1.1 measures per video: drift `fBD` (%), background motion `NBF` (per sampled pair; ×8 gives the paper's per-second value), foreground motion `MCFF_early`/`MCFF_late` (px), persistence `FP` | the matrix tables; drift in the size-6 table |
| `common_support/<dur>/NN.json` | all configurations of a scene scored on shared regions: own-region drift, displacement from the photo (`shared_fBD_source_ref`), foreground motion (`fg_flow_comp_late_px_per_pair`), raw PSNR, and a 2 Hz PSNR curve | size-6 table, fidelity |
| `common_support/<dur>/NN_masks.npz` | the shared still and moving regions and each video's own still region, bit-packed (`measures.unpack_mask`) | |
| `common_frames/<dur>/NN_<config>.json` | per late frame, on the shared still region: displacement, raw / mean-matched / gain-matched PSNR (Eq. 3), Lab differences and CIE76, edge strength, LPIPS | appearance results |
| `hand_masks_{author,expert}/<dur>/NN/<config>_{A,B}.json` | the same measures on hand-drawn regions. `A`: drift from the first frame (`orb_first_ref`) and foreground motion (`act`). `B`: per-frame displacement, PSNR and LPIPS. | size-6 table |
| `shared_noise/<dur>/NN.json` | the 12-configuration matrix with noise shared across block sizes (seed 2000), scored on regions shared by its 12 videos | shared-noise table, two-minute repeat, checks |
| `new_seed/<dur>_NN.json` | S6@6 and base@6 with seed 1000, and the same code on seed 0 | checks |
| `same_scenes_first_minute/NN.json` | the first minute of the two-minute videos | checks |
| `point_tracker/<dur>_NN.json` | CoTracker2 displacement from the photo on shared, expert and author regions | checks |
| `frozen_photo/<dur>_NN.json` | the measures on videos that repeat the photo (`F_input`) or base@6's first frame (`F_gen_base6`) | calibration |
| `image_term/<dur>/<config>/` | S6-earlier@6, S6-image-term@6 and base@6 on shared regions | image-term section |
| `reference/<dur>/<config>/` | the public reference method, base@1, base@6 and S6@6 on regions shared by these four | comparison table |

`None` (JSON `null`) means a measure could not be computed. For example, ORB found too few matches.

## Hand-drawn masks

`hand_masks/{author,expert}/<dur>/NN.png` are 832×480 masks with three values:
- 0: still;
- 255: should move;
- 128: neither.

Two reviewers marked the masks, seeing only the photo and its caption. Both sets were frozen before scoring.
- **Expert:** not an author; started from blank masks.
- **Author:** knew the hypotheses; edited masks drafted with CLIPSeg.

`manifest.json` gives the photo hash and the status of each mask. For the author's masks, the status is `accepted` (the draft kept as it was) or `edited`.

Before scoring, the still region is eroded and a 4% border is removed, as for the video-derived regions. Scenes whose base@6 still region covers less than 5% of the frame are skipped.
