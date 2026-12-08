# Protocol for the robustness checks

This is the protocol the authors wrote before scoring the checks reported in the paper. It is lightly
edited for release:
- machine, scheduling and file-path details are removed;
- internal model and folder names are replaced by the labels used in the paper and in `data/`;
- config names point to the files in `configs/`.

Dates and reading rules are unchanged. Sections were written on the dates given, before the videos
they describe were generated or scored. Later changes are dated addenda.

**Wording.** "Clear" means p < .05 after Holm's correction in the stated family, or p < .05 for a
single pre-specified contrast. "Inconclusive" means not clear. The paper writes *significant* and
*not significant* for these.

**Names.**
- `base@d` is the base model run at block size d.
- `S1`, `S3` and `S6` are the specialists fine-tuned at block sizes 1, 3 and 6.
- `St@d` is specialist t run at size d.
- The *expert's masks* are the second, independent set of hand-drawn masks. The *author's masks* are the first set.

---

Written 30 November 2026, before any of these checks were scored.

All three checks in §1 use stored videos only, with no training or generation. Statistics match the
paper:
- paired two-sided sign-flip tests with 10,000 flips;
- Holm's correction within the family of nine specialist-versus-base contrasts for each measure and window;
- 5,000-sample bootstrap intervals.

The headline contrast is S6@6 against base@6.

## 1A. Same scenes, both durations

**Question.** Does the one-minute result change when duration is no longer tied to the scene set?

- **Data.** The 20 two-minute scenes and all 12 configurations. Each video is cut after its first 961 frames (60 s at 16 fps). Generation is block-causal with a fixed 21-latent attention window, so this is a valid one-minute rollout.
- **Scoring.** Identical to the 60-second protocol, with the scoring functions reused unchanged.
  - SNF-Bench v1.1 masks come from the first 12% of the cut video.
  - The late window is its last 12% (about 52.75–60 s).
  - Shared regions are rebuilt from the 12 cut videos.
- **Measures.**
  - Own-mask drift.
  - On shared regions: drift from the first frame, displacement from the input, raw PSNR, and foreground and background flow.
  - On the expert's masks, for scenes that pass the 5% rule: displacement from the input and foreground motion.
- **Comparison.** Each minute-1 value is paired with the existing minute-2 value from the same videos.
- **Validation.** Before any cut video is scored, the same code scores one uncut 60-second scene (60s/00, all 12 configurations). It must reproduce the archived shared-region values to 1e-6. On 30 November 2026 it reproduced them exactly, with a maximum difference of 0.
- **Reading.**
  - Suppose the size-6 effects at 60 s on the 20 two-minute scenes match the 24 one-minute scenes in sign and in clear or inconclusive status. Then duration and scene set were not driving the one-minute result.
  - If they differ, the paper says that the one-minute result depends on the scene set.

## 1B. Frozen-frame control

**Question.** What do the measures return for a video in which nothing moves?

- **Videos.** For each of the 44 scenes, two frozen videos with the same frame count as the real ones (961 or 1,921 frames):
  - **F-input:** the input photo, resized to 832×480 as at inference.
  - **F-gen:** the first generated frame of base@6.
- **Scoring.** As in 1A.
  - Own-mask drift. SNF-Bench's mask rule may define no moving region; if so, record the value as undefined.
  - On shared regions from the 12 real videos: displacement from the input, raw PSNR, LPIPS, and foreground and background flow.
- **Reading.** A descriptive calibration row only, with no tests. It shows the floor and ceiling each measure gives to a scene that does not move.

## 1C. Second tracker (CoTracker2)

**Question.** Does the displacement result depend on ORB, given that the size-6 specialist sharpens edges?

- **Tracker.** CoTracker2 (offline mode, official weights), run with no tuning.
- **Clip.** The input photo at 832×480 as frame 0, followed by video frames sampled at 2 Hz up to the end of the video.
- **Queries.** A regular grid with 16-pixel spacing at 832×480. Points are kept where the region's still mask is true and are all queried at frame 0.
- **Displacement from the input.**
  - For each late frame (last 12% of the video timeline), take the median distance of the visible points from their frame-0 positions, in percent of the frame diagonal.
  - Average over the late frames that have at least 12 visible points.
- **Coverage.** The share of late frames that qualify, reported alongside the displacement.
- **Regions.**
  - Shared regions (video-derived, all scenes).
  - The expert's masks and the author's masks, each with its own 5% eligibility rule.
- **Configurations.** All 12, so the Holm family of nine contrasts matches the paper.
- **Reading.**
  - The ORB result is **corroborated** where the tracker shows a lower mean for the size-6 specialist with the same clear or inconclusive status.
  - It is **contradicted** where the tracker's sign flips, or where a clear ORB result has a tracker estimate near zero.
  - The paper reports whichever outcome occurs.

## What these checks cannot show

They do not address variation between training runs. One training run per block size remains the
main limitation unless replicate runs are added.

## 2. Replicate training runs

Approved by the authors on 30 November 2026. This rule was written before any replicate was trained.

- **Runs.** Sizes 1 and 6, with seeds 101 and 202 (`configs/train/controls/repeat_b{1,6}_seed{101,202}.yaml`).
  - Each config is identical to its matrix run except for the fixed seed and the save interval.
  - Five GPUs. Step 500 is deployed with EMA weights.
- **Videos.** All videos use the full 60-s and 120-s prompt lists, the matrix's inference configs and the matrix seed, so noise matches the matrix videos at the same inference size.
  - The size-6 replicates are run at size 6.
  - The size-1 replicates are run at sizes 1 and 6.
- **Scoring.** The same code as the matrix, on the cohort scenes (24 and 20):
  - own-mask drift;
  - drift and displacement on the existing matrix shared regions;
  - foreground motion and raw PSNR on shared regions;
  - displacement and foreground motion on the expert's masks.
- **Reported.** For each measure, at inference size 6:
  - each run's mean;
  - the spread across the three size-6 runs and across the three size-1 runs (matrix run plus two replicates);
  - each replicate's paired difference from the base model, with the paper's Holm family.
- **Reading, fixed now.**
  - The one-minute drift reduction of the size-6 specialist is **replicated** if both new size-6 runs have lower mean own-mask drift than base@6, with the Holm-adjusted test clear for each.
  - It is **partly replicated** if both are lower but only one is clear.
  - Otherwise it is **not replicated**.
  - The same rule applies separately to foreground motion (lower) and raw PSNR (lower).
  - The paper reports the outcome whatever it is.
- **If not all four runs finish by 20 December:** the paper reports the runs that finished and says how many were planned.

**Addendum, 1 December 2026, before any replicate run had started.** The replicates cannot reuse
the paper's nine-contrast family, because there is no replicate at size 3.

- **Family.** For each measure and duration, the Holm family is the six replicate-versus-base contrasts at equal inference size:
  - each size-6 replicate against base@6;
  - each size-1 replicate against base@6;
  - each size-1 replicate against base@1.

  If a run is missing, the family shrinks to the contrasts that exist, and the paper says so.
- **Statistics.** Sign flips (10,000) and bootstrap (5,000), as in the paper.
- **The "replicated" rule above** uses the Holm-adjusted p of the size-6 replicates' contrasts within this family.
- **Scoring.** After generation, with the functions that scored the matrix, on the matrix's shared regions and the frozen expert masks.
- **Run accounting.** A run counts as done only if it exits with code 0.

## 3. Sampling-seed check

**Added 2 December 2026, before any of these videos was generated.** It does not replace the
training replicates in §2. It asks a smaller question: does the headline contrast survive a
different noise draw at inference?

- **Arms.** Two existing models only: S6 (step 500, EMA) and the base model, both run at size 6 with the matrix config (`configs/infer/size6.yaml`).
- **Seed.** 1000 instead of the matrix's 0.
  - Video *k* is seeded with seed + *k*, so 1000 reuses no matrix noise.
  - Both arms get the same noise for the same scene, as in the matrix.
- **Videos.** The full 60-s and 120-s prompt lists, written as new videos; no matrix video is touched.
- **Scoring.** The same code and cohorts as §2 (24 and 20 scenes):
  - own-mask drift;
  - drift and displacement on the matrix's shared regions;
  - foreground motion and raw PSNR on shared regions;
  - displacement and foreground motion on the expert's masks.
- **Statistics.** One pre-specified contrast per measure and duration: the specialist minus the base model.
  - Two-sided sign flips (10,000) and bootstrap (5,000).
  - No Holm family, because there is no family.
- **Also reported.** For each arm, the paired difference between seed 1000 and seed 0. This shows how much one noise draw moves each measure.
- **Reading, fixed now.** For each measure and duration where the paper's result is clear:
  - it **holds** under a new seed if the sign is the same and p < .05;
  - it **weakens** if the sign is the same and p ≥ .05;
  - it **flips** if the sign changes.

  The paper reports the outcome whatever it is.

---

# Addendum, 3 December 2026: answers to internal reviews

Three internal reviews asked to:
- separate block size from training-run variation and from how often the photo latent is replaced;
- test the "no single matching rule" claim with noise shared across inference sizes;
- test the text-only-teacher explanation directly;
- compare masks on one common set of scenes and time points.

The sections below were written before any of their videos was generated or scored.

## 4. Shared-noise matrix

- **Why.** Noise differs between inference sizes in the first matrix, so that matrix can only be read descriptively.
- **Code.** An opt-in flag, `SNF_LATENT_NOISE=1`, in `inference.py` and the causal pipeline.
  - The initial noise and three re-noise fields for the whole video are drawn once and sliced by latent index.
  - Every block size therefore receives the same noise at the same latent frame.
  - With the flag off, the code path is unchanged.
- **Validation before use.**
  - With the flag off, base@6 must reproduce archived videos bit for bit.
  - With the flag on, sizes 1 and 6 must run cleanly.
  - The matrix starts only if both pass.
- **Videos.** All 12 cells (the base model and the three specialists, each at sizes 1, 3 and 6) on the 60-s and 120-s lists, with seed 2000.
- **Scoring.** As for the matrix, on the same cohorts (24 and 20 scenes):
  - own-mask drift;
  - foreground motion on shared regions rebuilt from the 12 shared-noise videos of each scene;
  - raw PSNR on those shared regions.
- **Tests.**
  - For each specialist trained at size *t*, the two contrasts *t*@*t* − *t*@*d* (*d* ≠ *t*), paired over scenes.
  - That gives six contrasts per measure and duration, with Holm over the six.
  - The base model's three pairwise contrasts are reported without a family.
- **Reading, fixed now** (applied to drift).
  - Matching is **supported** for a specialist if drift at its own size is lower than at both other sizes, with both contrasts clear.
  - It is **contradicted** if another size is clearly lower.
  - Otherwise it is **inconclusive**.
  - "No single matching rule" stands unless matching is supported for all three specialists.
- **Also reported.**
  - Whether each model's ranking of the three inference sizes agrees between the seed-0 matrix and the shared-noise matrix (descriptive).
  - The headline contrast (S6@6 minus base@6) as a third noise draw, read with the §3 rule.

## 5. Image-referenced loss (existing videos, no new training)

- **Pair.** Two size-6 runs from July 2026, launched with the same script. Their configs differ only in `lambda_region_static`:
  - `S6-earlier`, the "earlier size-6 run" in the paper, with weight 0;
  - `S6-image-term` (`configs/train/image_term_b6.yaml`), with weight 0.2: a mean-squared penalty that pulls the still region of each generated latent toward the input-image latent, with the still region taken from CLIPSeg masks.

  Both configs equal the matrix's size-6 config except for this weight and the save interval.
- **Videos.** Step-500 EMA videos already exist for both at 60 s and 120 s.
  - They were generated with the matrix's size-6 inference config and seed 0.
  - The checkpoints were not kept, so no new videos can be made.
- **Contrast.** S6-image-term minus S6-earlier at size 6.
  - One pre-specified contrast per measure and duration (sign flips, no family).
  - Each run against base@6 is also reported, with Holm over the two.
- **Measures.**
  - own-mask drift;
  - displacement and foreground motion on the matrix's shared regions;
  - raw PSNR and color-matched PSNR;
  - CIE76 color error and LPIPS against the photo;
  - edge strength of late frames relative to the photo.
- **Reading, fixed now.**
  - The paper's explanation is that the missing image signal drives the color shift. It is **supported** if the image-referenced loss clearly lowers color error and clearly raises raw PSNR.
  - It is **partly supported** if only one of the two changes clearly, in that direction.
  - It is **not supported** if neither changes clearly or either moves the other way.
  - Foreground motion is reported whatever it does.
- **Limits stated in the paper:** one run per arm; not a matrix run; the masks come from CLIPSeg; the loss acts in latent space.

## 6. Matched-anchor training control

- **Configs.** The controls are `configs/train/controls/no_replacement_b{1,6}.yaml`. They are identical to the replicate configs except for the rollout length (see the later addendum).
- **Videos.**
  - The size-6 control runs at size 6.
  - The size-1 control runs at sizes 1 and 6.
  - Both use the 60-s and 120-s lists and the matrix inference configs with seed 0, as in §2.
- **Contrasts at inference size 6:**
  - size-6 control minus base;
  - size-1 control minus base;
  - size-6 control minus size-1 control.

  Holm over the three, for each measure and duration. The §2 measures apply.
- **Reading, fixed now** (one-minute own-mask drift).
  - Block size has an effect **beyond photo-latent exposure** if two things hold:
    - the size-6 control drifts clearly less than the size-1 control at size 6;
    - the difference is at least as large as the spread between the size-6 runs (the matrix run, S6-earlier and any finished replicates).
  - **Exposure explains it** if that difference is inconclusive and under half of the matrix's size-6 minus size-1 difference at size 6.
  - Otherwise it is **unresolved**.

## 7. Common-population mask analysis (existing videos)

- **Contrast.** The headline contrast only.
- **Population.**
  - Scenes eligible on shared, expert and author regions at once.
  - Late frames where ORB has valid matches in both videos on all three region types.
- **Reported:**
  - displacement from the input per region type on that common population, with Holm over the three region types;
  - ORB match coverage for each model and region type, to show whether matches survive less often on the base model;
  - for each scene, whether lower displacement and lower raw PSNR occur together;
  - foreground motion on the reviewers' moving regions alone.
- This analysis is descriptive. It changes no earlier reading.

## Not run, and why

- **An image-conditioned teacher (Wan2.1-I2V-14B).** The student takes 16 latent channels. The image-to-video teacher also needs a CLIP image embedding and a 20-channel masked-image input. Wiring it into DMD is new, unvalidated code. The paper keeps the teacher explanation as a hypothesis, tested only through §5.
- **A sweep over teacher guidance.** Each value is another training run. §6 and the replicates come first. A single lower-guidance config is provided (`configs/train/controls/half_guidance_b6.yaml`, w = 1.5).

## Addendum, 3 December 2026 (later), before any §4 or §6 video or run existed

An internal audit found two problems and one gap. They were fixed before any job started.

- **§4 noise coupling (bug).** For a 60-s video, size 1 draws 239 latent frames while sizes 3 and 6 draw 240. At 120 s it is 479 against 480.
  - The first patch drew the four noise fields one after another from one generator, each at its run's own length. Size 1 would therefore have had different re-noise values at the same latent index.
  - **Fix.** Each field now has its own generator, seeded (seed + clip index) × 10 + field. Each field is drawn at a length that is the same for sizes 1, 3 and 6 (the latent count rounded up to a multiple of 6), then cut to the run's length.
  - **Validation now compares the noise itself.** On short prompts, per-latent checksums of all four fields must agree at every shared latent index across sizes 1, 3 and 6. The flag-off path must still reproduce archived videos bit for bit.
  - **What stays different.** Block 0 uses a four-step schedule over 1, 3 or 6 latents depending on block size, so the first few latents cannot share the same steps. The paper says so.
- **§4 scope.** The one-minute tier runs first. The two-minute tier runs only after the authors approve it.
- **§6 rollout length (gap).** Under the first configs, size 1 rolled out 21 latents and size 6 rolled out 19.
  - A new opt-in training option, `fixed_num_generated_frames`, now sets 18 generated latents for both sizes. Every rollout is therefore 1 photo latent plus 18 generated latents.
  - This removes replacement (0%), equalizes length, and gives both sizes the same gradient path.
  - When the option is unset, the original sampling is unchanged.
- **Training order:**
  1. size-6 repeats, seeds 101 and 202;
  2. size-6 and size-1 controls;
  3. size-1 repeats.

## Addendum, 7 December 2026: EMA control

Reading rule fixed at 06:14 UTC, before any raw-weight video was scored.

- **Videos.** Raw generator weights (no EMA) of S6 and S1, step 500, both run at size 6, seed 0, default noise, 60-s set. They pair clip for clip with the archived EMA videos (S6@6, S1@6) and with base@6.
- **Scoring.** The same code as the new-seed check: archived matrix shared regions, own regions and the expert's masks.
- **Contrasts.** One sign-flip test each, no family (as for the other replications):
  - (a) S6-raw@6 − base@6 for own drift, displacement (shared), foreground motion (shared) and raw PSNR;
  - (b) S1-raw@6 − base@6 for foreground motion (shared);
  - (c) raw − EMA for S6 and S1 on the same measures, descriptive.
- **Reading.** A paper result is a significant S6-versus-base or S1-versus-base difference.
  - It **holds** if (a) or (b) keeps its sign with p < .05.
  - It **weakens** if the sign is the same with p ≥ .05.
  - It **flips** if the sign changes.
  - If every result holds, the findings are not an artifact of deploying the EMA.

**Outcome, 8 December 2026: not run.** The training code keeps only the EMA weights in every checkpoint after the EMA starts (step 100). Without `--use_ema`, the loader fell back to those same EMA weights, so the "raw" videos were identical to the archived EMA videos (raw − EMA = 0 on every scene and measure). Raw step-500 weights do not exist, so this control cannot be run without retraining. It is reported as not run.
