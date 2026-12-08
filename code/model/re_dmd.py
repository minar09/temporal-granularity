import torch
import torch.nn.functional as F
from typing import Optional, Tuple

from model.dmd import DMD


class ReDMD(DMD):
    """Reward-weighted DMD (Re-DMD).

    Standard data-free DMD, with the generator loss scaled by a VideoAlign
    motion-quality reward computed on the decoded student video:

        loss = exp(beta * normalized_reward) * dmd_loss

    The reward model (a frozen Qwen-VL VideoReward) is requires_grad_(False) and
    the decoded pixels are produced under no_grad, so the reward is a *detached*
    scalar weight — it only rescales the DMD gradient and adds no data dependency
    (still fully data-free). Reward dimension defaults to "MQ" (motion quality),
    which directly targets the fluid-motion naturalness / anti-stagnation goal.

    Robustness: if the reward model cannot be loaded, or reward computation fails
    for a step, the weight falls back to 1.0 (i.e. plain DMD) with a warning, so
    training never crashes on the reward path.
    """

    def __init__(self, args, device):
        super().__init__(args, device)
        self.reward_beta = float(getattr(args, "beta", 1.0))
        self.reward_dim = getattr(args, "reward_dim", "MQ")
        self.reward_use_norm = bool(getattr(args, "reward_use_norm", True))
        self.reward_weight_clip = float(getattr(args, "reward_weight_clip", 10.0))
        # reward_strict: a failed reward load HARD-CRASHES instead of silently
        # degrading to plain DMD (so a long run can't train without the reward).
        self.reward_strict = bool(getattr(args, "reward_strict", False))
        self.inferencer = None
        # Track reward-forward health so a long run can't silently become plain DMD.
        self._reward_fail_streak = 0
        self._reward_calls = 0
        self._reward_fails = 0

        reward_path = getattr(args, "reward_model_path", None)
        if reward_path:
            try:
                from videoalign.wan_inference import VideoVLMRewardInference
                self.inferencer = VideoVLMRewardInference(
                    reward_path, device=device, dtype=self.dtype)
                self.inferencer.model.requires_grad_(False)
                print(f"[Re-DMD] loaded VideoReward from '{reward_path}' "
                      f"(reward_dim={self.reward_dim}, beta={self.reward_beta})")
            except Exception as e:
                msg = (f"could not load reward model '{reward_path}': {repr(e)}")
                if self.reward_strict:
                    raise RuntimeError(
                        f"[Re-DMD] {msg}. reward_strict=True -> aborting (run "
                        f"scripts/check_reward_model.py to diagnose).")
                print(f"[Re-DMD][WARN] {msg}. Falling back to plain DMD (weight=1.0).")
                self.inferencer = None
        else:
            if self.reward_strict:
                raise RuntimeError(
                    "[Re-DMD] distribution_loss=rewardeddmd but reward_model_path is "
                    "unset and reward_strict=True.")
            print("[Re-DMD][WARN] reward_model_path not set; running as plain DMD.")

    @torch.no_grad()
    def _reward_weight(self, pred_image: torch.Tensor, text_prompts) -> float:
        """Detached exp(beta * reward) weight. Returns 1.0 on any failure.

        pred_image: [B, F, C, H, W] generator latents (we decode the first sample).
        """
        if self.inferencer is None or text_prompts is None:
            return 1.0
        try:
            # Decode the first sample to pixels and convert to the [0, 255] range
            # the VideoReward processor expects (do_rescale=True). Our VAE decode
            # returns [-1, 1], so map it explicitly (this differs from the source
            # Reward-Forcing repo whose decode was already [0, 1]).
            pixels = self.vae.decode_to_pixel(pred_image[:1]).to(self.dtype)  # [1, F, C, H, W]
            video = (pixels[0] * 0.5 + 0.5).clamp(0, 1) * 255.0               # [F, C, H, W] in [0,255]
            # Subsample to a small EVEN number of frames: Qwen2-VL has
            # temporal_patch_size=2 (needs even T; the raw 81-frame decode is odd and
            # crashes the reshape), and VideoReward was trained on ~fps=2 sampling, so
            # all ~81 frames are both wrong-parity and needlessly expensive per step.
            F = video.shape[0]
            n = min(int(getattr(self, "reward_num_frames", 16)), F)
            n = max(2, n - (n % 2))                                  # force even, >=2
            idx = torch.linspace(0, F - 1, n, device=video.device).round().long()
            video = video[idx]                                       # [n, C, H, W]
            reward = self.inferencer.reward_from_frames(
                [video], [text_prompts[0]], use_norm=self.reward_use_norm)
            val = reward[self.reward_dim]
            val = val.float().mean() if torch.is_tensor(val) else torch.tensor(float(val))
            self._reward_calls += 1
            if not torch.isfinite(val):
                self._note_reward_failure("non-finite reward")
                return 1.0
            weight = torch.exp(self.reward_beta * val).clamp(
                1.0 / self.reward_weight_clip, self.reward_weight_clip)
            self._reward_fail_streak = 0                              # healthy
            return float(weight.detach().cpu())
        except Exception as e:
            # Per-step failures must NOT raise here: in distributed training a single
            # rank raising while the others wait at the next FSDP collective deadlocks
            # the whole job (-> NCCL watchdog timeout / SIGABRT). Warn loudly and fall
            # back to weight=1.0 so all ranks stay in lockstep. (Systematic load
            # failures are still caught at init by reward_strict, before the loop.)
            self._reward_calls += 1
            self._note_reward_failure(repr(e))
            return 1.0

    def _note_reward_failure(self, reason):
        """Count reward failures and escalate so a run can't quietly become plain DMD."""
        self._reward_fails += 1
        self._reward_fail_streak += 1
        print(f"[Re-DMD][WARN] reward failed ({reason}); weight=1.0 "
              f"[streak={self._reward_fail_streak}, "
              f"{self._reward_fails}/{self._reward_calls} total]")
        if self._reward_fail_streak in (10, 50) or self._reward_fail_streak % 100 == 0:
            print(f"[Re-DMD][ALERT] {self._reward_fail_streak} consecutive reward "
                  f"failures -> training is effectively PLAIN DMD (no reward signal). "
                  f"Check GPU memory / the reward forward.")

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
        text_prompts: Optional[list] = None,
        beta: Optional[float] = None,
        region_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, dict]:
        """DMD generator loss, scaled by the (detached) VideoAlign reward weight."""
        if beta is not None:
            self.reward_beta = float(beta)

        # Step 1: Unroll generator to obtain fake videos (same as DMD).
        pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent
        )

        # Step 2: Standard DMD loss.
        dmd_loss, dmd_log_dict = self.compute_distribution_matching_loss(
            image_or_video=pred_image,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            gradient_mask=gradient_mask,
            denoised_timestep_from=denoised_timestep_from,
            denoised_timestep_to=denoised_timestep_to
        )

        # Step 3: Reward-weight the loss (detached scalar -> rescales the gradient).
        weight = self._reward_weight(pred_image, text_prompts)
        dmd_log_dict["reward_weight"] = torch.tensor(float(weight))

        # Step 4: Optional static-image faithfulness (i2v only; off by default).
        # Added OUTSIDE the reward weight — it's a fixed constraint, not reward-modulated.
        faith_loss, faith_log = self.static_faithfulness_loss(
            pred_image, initial_latent, region_mask=region_mask)
        dmd_log_dict.update(faith_log)
        if getattr(self, "viz_capture", False):
            self._viz_pred_image = pred_image.detach()
        return weight * dmd_loss + faith_loss, dmd_log_dict
