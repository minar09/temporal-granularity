from typing import List, Optional
import time
import math
import torch

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper

from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller, move_model_to_device_with_memory_preservation
import tqdm

class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None
    ):
        super().__init__()
        # Step 1: Initialize all models
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True) if generator is None else generator
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper() if vae is None else vae

        # Step 2: Initialize all causal hyperparmeters
        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        # Optional: separate denoising schedule for the first chunk (block 0).
        # If the config does not provide `denoising_step_list_first_chunk`, the
        # first chunk uses the same schedule as the rest (backwards compatible).
        if hasattr(args, "denoising_step_list_first_chunk") and args.denoising_step_list_first_chunk is not None:
            self.denoising_step_list_first_chunk = torch.tensor(
                args.denoising_step_list_first_chunk, dtype=torch.long)
            if args.warp_denoising_step:
                timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
                self.denoising_step_list_first_chunk = timesteps[1000 - self.denoising_step_list_first_chunk]
        else:
            self.denoising_step_list_first_chunk = None

        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.independent_first_frame = args.independent_first_frame
        self.local_attn_size = self.generator.model.local_attn_size

        # Timing state; populated only when `report_timing=True` is passed to
        # `inference()`. Kept as attributes so callers can read them afterward.
        self.last_generation_time = None
        self.first_chunk_time = None

        print(f"KV inference with {self.num_frame_per_block} frames per block")

        # Report the *effective* attention config so a missing/unapplied
        # `model_kwargs` block is obvious (e.g. local_attn_size=-1 means no KV
        # eviction -> the fixed cache overflows past 21 frames for long videos).
        _sa = self.generator.model.blocks[0].self_attn
        print(
            f"[attn cfg] local_attn_size={_sa.local_attn_size} sink_size={_sa.sink_size} "
            f"relativistic_rope={_sa.relativistic_rope} ema_sink={_sa.ema_sink} "
            f"compression_alpha={_sa.compression_alpha}"
        )

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        # Optional periodic KV-cache flush ("semantic purification"): every
        # `kv_flush_period` blocks, drop the accumulated middle context and keep
        # only the frame-0 anchor + the last `kv_flush_keep_frames` frames. This
        # pulls generation back toward the initial-quality regime to shed
        # accumulated artifacts/drift. Default OFF.
        #
        # SAFETY: only valid with relativistic_rope=True. That path caches *raw*
        # keys and re-ropes the window relatively at read time, so physically
        # moving keys to new slots is consistent. With the original path (roped
        # keys cached) moving keys would corrupt positions -> color flashing, so
        # we hard-disable the flush there.
        self.kv_flush_period = int(getattr(args, "kv_flush_period", 0))
        # Optional latent-indexed re-noise fields (coupled-noise matrix, protocol section 4). When set by
        # the caller to a list of tensors shaped like `noise`, the re-noise between denoising
        # steps is sliced by latent index instead of drawn per block, so every block size
        # sees the same noise at the same latent frame. None = original behaviour.
        self.renoise_fields = None
        self.kv_flush_keep_frames = int(
            getattr(args, "kv_flush_keep_frames", self.num_frame_per_block))
        self._relativistic_rope = bool(
            getattr(self.generator.model.blocks[0].self_attn, "relativistic_rope", False))
        if self.kv_flush_period > 0 and not self._relativistic_rope:
            print("[kv_flush] disabled: requires model_kwargs.relativistic_rope: true "
                  "(raw-K cache). Flushing roped keys would cause color flashing.")
            self.kv_flush_period = 0
        if self.kv_flush_period > 0:
            print(f"[kv_flush] enabled: every {self.kv_flush_period} blocks, keep "
                  f"anchor + last {self.kv_flush_keep_frames} frames")

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        initial_latent: Optional[torch.Tensor] = None,
        return_latents: bool = False,
        profile: bool = False,
        low_memory: bool = False,
        rectified_tf = False,
        report_timing: bool = False,
        region_freeze: Optional[torch.Tensor] = None,
        region_cfg: Optional[dict] = None,
        color_cfg: Optional[dict] = None,
        anchor_cfg: Optional[dict] = None,
        clip_fea: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            initial_latent (torch.Tensor): The initial latent tensor of shape
                (batch_size, num_input_frames, num_channels, height, width).
                If num_input_frames is 1, perform image to video.
                If num_input_frames is greater than 1, perform video extension.
            return_latents (bool): Whether to return the latents.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
                It is normalized to be in the range [0, 1].
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        # Derive tokens-per-latent-frame from the ACTUAL latent shape (patchify stride),
        # overriding the 60x104 default. Wrong stride -> KV-cache index/width mismatch
        # (e.g. 58x104 needs 29*52=1508, not 30*52=1560).
        _ps = getattr(self.generator.model, "patch_size", (1, 2, 2))
        self.frame_seq_length = (height // _ps[1]) * (width // _ps[2])
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            # default here
            # self.independent_first_frame: False
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        else:
            # Using a [1, 4, 4, 4, 4, 4, ...] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames

        # Guard: with global attention (local_attn_size == -1) there is no KV
        # eviction, but the cache is a fixed 32760 tokens (== 21 latent frames).
        # Long videos that exceed that would otherwise overflow mid-run with a
        # cryptic width-0 slice error. Fail early with an actionable message.
        if self.local_attn_size == -1:
            max_global_frames = 21  # global cache holds 21 latent frames (21 * frame_seq_length)
            if num_output_frames > max_global_frames:
                raise ValueError(
                    f"local_attn_size=-1 (global attention) supports at most "
                    f"{max_global_frames} latent frames, but {num_output_frames} were "
                    f"requested. The rolling KV cache is not active — your config's "
                    f"`model_kwargs` (e.g. local_attn_size: 21, sink_size: 3) are not "
                    f"being applied to the model. Check that the run loads "
                    f"causal_forcing_dmd_f2s_steady.yaml and that model_kwargs reach "
                    f"WanDiffusionWrapper."
                )

        # Optional: start generation timer (excludes VAE decode). Only runs
        # when the caller explicitly opts in.
        if report_timing:
            torch.cuda.synchronize()
            self._gen_start_time = time.time()

        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )

        # Native-i2v conditioning: CLIP image features (constant across the rollout)
        # ride in conditional_dict; the per-block `y` (image-latent concat) is sliced
        # to each block's frames inside the loop below. T2V leaves both None.
        if clip_fea is not None:
            conditional_dict["clip_fea"] = clip_fea

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(self.text_encoder, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)

        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Set up profiling if requested
        if profile:
            init_start = torch.cuda.Event(enable_timing=True)
            init_end = torch.cuda.Event(enable_timing=True)
            diffusion_start = torch.cuda.Event(enable_timing=True)
            diffusion_end = torch.cuda.Event(enable_timing=True)
            vae_start = torch.cuda.Event(enable_timing=True)
            vae_end = torch.cuda.Event(enable_timing=True)
            block_times = []
            block_start = torch.cuda.Event(enable_timing=True)
            block_end = torch.cuda.Event(enable_timing=True)
            init_start.record()

        # Step 1: Initialize KV cache to all zeros
        if self.kv_cache1 is None:
            self._initialize_kv_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
            self._initialize_crossattn_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
        else:
            # reset cross attn cache
            for block_index in range(self.num_transformer_blocks):
                self.crossattn_cache[block_index]["is_init"] = False
            # reset kv cache
            for block_index in range(len(self.kv_cache1)):
                self.kv_cache1[block_index]["global_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)
                self.kv_cache1[block_index]["local_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)

        # Step 2: Cache context feature
        current_start_frame = 0
        if initial_latent is not None:
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            if self.independent_first_frame:
                # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
                assert (num_input_frames - 1) % self.num_frame_per_block == 0
                num_input_blocks = (num_input_frames - 1) // self.num_frame_per_block
                output[:, :1] = initial_latent[:, :1]
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                )
                current_start_frame += 1
            else:
                # Assume num_input_frames is self.num_frame_per_block * num_input_blocks
                assert num_input_frames % self.num_frame_per_block == 0
                num_input_blocks = num_input_frames // self.num_frame_per_block

            for _ in range(num_input_blocks):
                current_ref_latents = \
                    initial_latent[:, current_start_frame:current_start_frame + self.num_frame_per_block]
                output[:, current_start_frame:current_start_frame + self.num_frame_per_block] = current_ref_latents
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                )
                current_start_frame += self.num_frame_per_block

        if profile:
            init_end.record()
            torch.cuda.synchronize()
            diffusion_start.record()

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        for block_index, current_num_frames in enumerate(tqdm.tqdm(all_num_frames)):
            # Optional: time the first block (TTFC). Excludes the KV-cache
            # refresh pass that follows the main denoising.
            if report_timing and block_index == 0:
                torch.cuda.synchronize()
                _first_block_start = time.time()

            if profile:
                block_start.record()

            # Optional periodic KV flush (semantic purification). Runs at block
            # start, only after one full local window has formed (warmup), on a
            # fixed block period. No-op unless kv_flush_period > 0.
            if (self.kv_flush_period > 0 and block_index > 0
                    and current_start_frame >= self.local_attn_size
                    and block_index % self.kv_flush_period == 0):
                self._kv_flush()

            noisy_input = noise[
                :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]

            # Native-i2v: slice the conditioning latent `y` to exactly the frames this
            # block generates (frame 0 carries the input image, later frames are masked).
            # Misalignment here = identity smear, so it tracks current_start_frame.
            if y is not None:
                conditional_dict["y"] = y[:, current_start_frame:current_start_frame + current_num_frames]

            # Select denoising schedule: block 0 may use a dedicated schedule
            # when provided by the config; otherwise all blocks share the same list.
            current_denoising_list = (
                self.denoising_step_list_first_chunk
                if block_index == 0 and self.denoising_step_list_first_chunk is not None
                else self.denoising_step_list
            )

            # Step 3.1: Spatial denoising loop
            for index, current_timestep in enumerate(current_denoising_list):
                # set current timestep
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device,
                    dtype=torch.int64) * current_timestep

                _, denoised_pred = self.generator(
                    noisy_image_or_video=noisy_input,
                    conditional_dict=conditional_dict,
                    timestep=timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length
                )

                # TTC-style image anchor (training-free, inference-only): pull the STATIC
                # region of the CLEAN prediction toward the input image, then let the next
                # step re-noise + assimilate it. Operating on x0 (not noisy_input) avoids the
                # fresh-noise granularity; region-gating keeps the fluid region free (no
                # motion tug-of-war). No-op when anchor_cfg is None/disabled.
                denoised_pred = self._anchor_correct(
                    denoised_pred, anchor_cfg, current_timestep,
                    index, len(current_denoising_list))

                if index < len(current_denoising_list) - 1:
                    next_timestep = current_denoising_list[index + 1]
                    if self.renoise_fields is not None:
                        eps = self.renoise_fields[index][
                            :, current_start_frame - num_input_frames:
                            current_start_frame + current_num_frames - num_input_frames
                        ].to(denoised_pred.dtype).flatten(0, 1)
                    else:
                        eps = torch.randn_like(denoised_pred.flatten(0, 1))
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        eps,
                        next_timestep * torch.ones(
                            [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                    ).unflatten(0, denoised_pred.shape[:2])

            # Region-forcing (static-drift control): pull the static background
            # toward a reference, leaving the masked flow region free. `corrected`
            # is what we save/decode; `denoised_pred` is the model's own latent.
            corrected = denoised_pred
            if region_freeze is not None and initial_latent is not None:
                _rcfg = region_cfg or {}
                if _rcfg.get("reference", "anchor") == "prev":
                    # Drift-relative: pull toward the previous committed frame.
                    ref = output[:, current_start_frame - 1:current_start_frame]
                else:
                    ref = initial_latent[:, :1]  # anchor: input image (frame 0)
                corrected = self._region_correct(denoised_pred, ref, region_freeze, _rcfg)

            # Global color anchor (static-drift control, color/illumination only):
            # pull the per-channel DC / low-frequency of the WHOLE frame toward the
            # input image. Touches only the color band, so it holds color identity
            # without constraining motion texture (unlike a spatial freeze). Output
            # only — never written to the cache.
            if color_cfg is not None and color_cfg.get("enabled") and initial_latent is not None:
                if color_cfg.get("reference", "anchor") == "prev" and current_start_frame > 0:
                    cref = output[:, current_start_frame - 1:current_start_frame]
                else:
                    cref = initial_latent[:, :1]
                corrected = self._color_anchor_correct(corrected, cref, color_cfg)

            # Step 3.2: record the (corrected) output
            output[:, current_start_frame:current_start_frame + current_num_frames] = corrected

            # Record first-chunk latency (denoising only, before KV cache refresh).
            if report_timing and block_index == 0:
                torch.cuda.synchronize()
                self.first_chunk_time = time.time() - _first_block_start
                print(f"First chunk time: {self.first_chunk_time:.2f}s")

            # Step 3.3: rerun with timestep zero to update KV cache using clean context.
            # By default the cache is refreshed with the model's OWN latent (not the
            # corrected one) to avoid feeding it an out-of-distribution spliced latent
            # that would compound artifacts. --region_freeze_cache opts into the old
            # behavior (cache the corrected latent -> stronger but riskier).
            context_timestep = torch.ones_like(timestep) * self.args.context_noise
            cache_input = corrected if (region_cfg is not None and region_cfg.get("write_cache")) else denoised_pred

            self.generator(
                noisy_image_or_video=cache_input,
                conditional_dict=conditional_dict,
                timestep=context_timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=current_start_frame * self.frame_seq_length,
            )

            if profile:
                block_end.record()
                torch.cuda.synchronize()
                block_time = block_start.elapsed_time(block_end)
                block_times.append(block_time)

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        if profile:
            # End diffusion timing and synchronize CUDA
            diffusion_end.record()
            torch.cuda.synchronize()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            init_time = init_start.elapsed_time(init_end)
            vae_start.record()
        if rectified_tf:
            mean = torch.load('laboratory/mean.pt').to(output.device)
            std = torch.load('laboratory/std.pt').to(output.device)
            noise = torch.randn_like(output).to(output.device)
            output -= mean

        # Record diffusion time (excluding VAE decode).
        if report_timing:
            torch.cuda.synchronize()
            self.last_generation_time = time.time() - self._gen_start_time

        # Step 4: Decode the output
        video = self.vae.decode_to_pixel(output, use_cache=False)
        # In-place denorm/clamp: a fresh (video*0.5+0.5).clamp() allocates a 2nd full
        # pixel tensor (~18 GB for a 240s / 3840-frame clip) and OOMs on long horizons.
        # Numerically identical to the out-of-place form, so shorter clips are unaffected.
        video = video.mul_(0.5).add_(0.5).clamp_(0, 1)

        if profile:
            # End VAE timing and synchronize CUDA
            vae_end.record()
            torch.cuda.synchronize()
            vae_time = vae_start.elapsed_time(vae_end)
            total_time = init_time + diffusion_time + vae_time

            print("Profiling results:")
            print(f"  - Initialization/caching time: {init_time:.2f} ms ({100 * init_time / total_time:.2f}%)")
            print(f"  - Diffusion generation time: {diffusion_time:.2f} ms ({100 * diffusion_time / total_time:.2f}%)")
            for i, block_time in enumerate(block_times):
                print(f"    - Block {i} generation time: {block_time:.2f} ms ({100 * block_time / diffusion_time:.2f}% of diffusion)")
            print(f"  - VAE decoding time: {vae_time:.2f} ms ({100 * vae_time / total_time:.2f}%)")
            print(f"  - Total time: {total_time:.2f} ms")

        if return_latents:
            return video, output
        else:
            return video

    @staticmethod
    def _latent_lowpass(x, sigma):
        """Gaussian low-pass over the spatial (H, W) dims of a latent
        [B, F, C, H, W]. Done in float32 for stability, returned in x's dtype."""
        import torchvision.transforms.functional as TF
        b, f, c, h, w = x.shape
        k = int(2 * math.ceil(2 * sigma) + 1)
        xb = x.reshape(b * f, c, h, w).float()
        xb = TF.gaussian_blur(xb, kernel_size=[k, k], sigma=[sigma, sigma])
        return xb.reshape(b, f, c, h, w).to(x.dtype)

    def _anchor_correct(self, pred, cfg, current_timestep, index, n_steps):
        """TTC-style training-free image anchor on the CLEAN prediction.

        Softly pulls `pred` toward the input-image latent, optionally only in the
        static region (so the fluid region stays free) and only at low-noise steps.
        Correcting x0 (not the noisy input) and letting the loop re-noise/assimilate
        avoids the granularity of mixing fresh noise into noisy_input; region-gating
        avoids the global-anchor motion tug-of-war.

        cfg keys: enabled, strength (w in [0,1]), latent [B,1,C,H,W],
          mask [1,1,1,H,W] (1=anchor/static, 0=free/fluid; None=global anchor),
          tmax (anchor only steps with timestep<=tmax), skip_last (skip final step).
        """
        if cfg is None or not cfg.get("enabled"):
            return pred
        w = max(0.0, min(1.0, float(cfg.get("strength", 0.0))))
        if w <= 0.0:
            return pred
        tmax = cfg.get("tmax", None)
        if tmax is not None and int(current_timestep) > int(tmax):
            return pred
        if cfg.get("skip_last", False) and index == n_steps - 1:
            return pred
        img = cfg["latent"][:, :1].to(pred.dtype)   # [B,1,C,H,W] -> broadcasts over frames
        mask = cfg.get("mask", None)                # [1,1,1,H,W] static-anchor weight, or None
        gate = w if mask is None else (w * mask.to(pred.dtype))
        return pred + gate * (img - pred)

    def _color_anchor_correct(self, pred, ref, cfg):
        """Global color/illumination stabilizer toward `ref` (the input image).

        Shifts only the per-channel DC (spatial mean), or a large-sigma low-pass
        field, of the *whole* frame toward the reference. Motion lives in the
        spatial/temporal variation, which is untouched — so `strength` can be high
        (up to 1.0 = exact per-frame DC match) without flattening the flow.

        pred: [B, F, C, H, W]; ref: [B, 1, C, H, W]; cfg: strength, sigma.
        """
        beta = float(cfg.get("strength", 0.5))
        sigma = float(cfg.get("sigma", 0.0))
        if sigma and sigma > 0:
            ref_c = self._latent_lowpass(ref, sigma)
            pred_c = self._latent_lowpass(pred, sigma)
        else:
            ref_c = ref.mean(dim=(-1, -2), keepdim=True)    # [B,1,C,1,1]
            pred_c = pred.mean(dim=(-1, -2), keepdim=True)   # [B,F,C,1,1]
        return pred + beta * (ref_c - pred_c)

    def _region_correct(self, pred, ref, freeze, cfg):
        """Pull the static region of `pred` toward reference `ref`.

        pred   : [B, F, C, H, W] model latent for the current block
        ref    : [B, 1, C, H, W] anchor (frame 0) or previous committed frame
        freeze : [1, 1, 1, H, W] in [0, 1] (1 => fully corrected)
        cfg    : dict with strength, lowfreq, lowfreq_sigma

        - strength (alpha): soft pull instead of a hard overwrite.
        - lowfreq: correct only the low-frequency (color/illumination) component,
          keeping the model's own high-frequency texture; best for color drift.
        """
        strength = float(cfg.get("strength", 1.0)) if cfg else 1.0
        eff = (strength * freeze).clamp(0, 1)
        if cfg and cfg.get("lowfreq"):
            sigma = float(cfg.get("lowfreq_sigma", 1.5))
            lp_ref = self._latent_lowpass(ref, sigma)
            lp_pred = self._latent_lowpass(pred, sigma)
            # shift only the low-frequency band toward the reference
            return pred + eff * (lp_ref - lp_pred)
        return eff * ref + (1.0 - eff) * pred

    def _kv_flush(self):
        """Compact every layer's self-attention KV cache to
        ``[frame-0 anchor | last K frames]`` and discard the middle context.

        Used for periodic "semantic purification" of long rollouts: the static
        frame-0 anchor is preserved and the last ``kv_flush_keep_frames`` frames
        provide a smooth motion tail, while accumulated middle context (where
        drift/artifacts build up) is dropped so the window re-grows from a clean
        state. ``global_end_index`` is deliberately left untouched so the model's
        local/global delta bookkeeping continues to line up on the next block.

        Only valid with relativistic_rope (raw-K cache). Cross-attention is left
        alone — the text prompt is unchanged, so re-encoding it would be a no-op.
        """
        fs = self.frame_seq_length
        anchor = fs                                   # frame 0 (hard anchor)
        keep = self.kv_flush_keep_frames * fs
        for i in range(len(self.kv_cache1)):
            c = self.kv_cache1[i]
            local_end = int(c["local_end_index"].item())
            # Nothing to purify yet: cache hasn't grown past anchor + tail.
            if local_end <= anchor + keep:
                continue
            # .clone() the source so the (anchor, tail) regions can't alias.
            c["k"][:, anchor:anchor + keep] = c["k"][:, local_end - keep:local_end].clone()
            c["v"][:, anchor:anchor + keep] = c["v"][:, local_end - keep:local_end].clone()
            c["local_end_index"].fill_(anchor + keep)

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []
        if self.local_attn_size != -1:
            # Use the local attention size to compute the KV cache size
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            # Global attention: cache 21 latent frames' worth of tokens (shape-derived,
            # 32760 for 60x104). frame_seq_length is set from the real latent in inference().
            kv_cache_size = 21 * self.frame_seq_length

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
