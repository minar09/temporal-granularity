# Third-party code

| Component | Where | Source | License |
|---|---|---|---|
| Training and inference code | `code/` | Causal-Forcing (thu-ml), which builds on CausVid, Self Forcing, Rolling Forcing and Wan2.1 | Apache-2.0 for Causal-Forcing; see the other projects for their own terms |
| Wan2.1 modules | `code/wan/` | Wan2.1 (Wan-Video) | Apache-2.0 |
| GPU memory helpers | `code/demo_utils/memory.py` | FramePack (lllyasviel) | Apache-2.0 |
| Region and drift functions | `evaluation/measures.py` (`build_masks`, `orb_drift`) | SNF-Bench v1.1 | copied unchanged |

Not included, but needed for scoring:
- **RAFT** (princeton-vl, BSD-3-Clause), as vendored by VBench, with the `raft-things.pth` weights.
- **LPIPS** 0.1.4 (BSD-2-Clause).

Model weights are not included. Wan2.1 and Causal-Forcing++ weights are downloaded from their Hugging Face pages under their own licenses.

Changes to the Causal-Forcing code:
- image-to-video conditioning on a photo latent with an attention cache;
- DMD fine-tuning at block sizes 1, 3 and 6, with optional fixed rollout length (`fixed_num_generated_frames`);
- the opt-in shared-noise flag `SNF_LATENT_NOISE=1`;
- the optional image-referenced loss (`lambda_region_static`).
